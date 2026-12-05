from __future__ import annotations

import os
import re
import sys
import sysconfig
import threading
import time
import urllib.request
import warnings
from dataclasses import dataclass
from pathlib import Path

# Suppress noisy third-party startup warnings before importing torch / hf_hub / onnxruntime
warnings.filterwarnings("ignore", category=FutureWarning)
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("HF_HUB_VERBOSITY", "error")

import numpy as np
import onnxruntime as ort
import torch
from kokoro_onnx import Kokoro
from moonshine_voice import (
    ModelArch,
    Transcriber,
    TranscriptEventListener,
    get_model_for_language,
)
from openai import OpenAI
from rich.console import Console
from silero_vad import VADIterator, load_silero_vad

from voice_agent.audio_io import FullDuplexAudioEngine
from voice_agent.config import PERSONA_PROMPTS, AgentConfig
from voice_agent.telemetry import SessionTelemetry, TurnMetrics

if hasattr(ort, "set_default_logger_severity"):
    ort.set_default_logger_severity(3)


def _register_nvidia_dll_dirs() -> None:
    """Adds pip-installed NVIDIA CUDA/cuDNN bin folders to the Windows DLL search path."""
    if sys.platform != "win32":
        return
    site_packages = Path(sysconfig.get_paths()["purelib"])
    nvidia_root = site_packages / "nvidia"
    if not nvidia_root.exists():
        return
    for bin_dir in nvidia_root.glob("*/bin"):
        if bin_dir.is_dir():
            os.add_dll_directory(str(bin_dir))
            os.environ["PATH"] = f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}"


console = Console()
SENTENCE_END = re.compile(r"(?<=[.!?])\s+")

KOKORO_MODEL_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx"
)
KOKORO_VOICES_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin"
)

MOONSHINE_ARCH_MAP: dict[str, ModelArch] = {
    "tiny": ModelArch.TINY,
    "base": ModelArch.BASE,
    "tiny-streaming": ModelArch.TINY_STREAMING,
    "base-streaming": ModelArch.BASE_STREAMING,
    "small-streaming": ModelArch.SMALL_STREAMING,
    "medium-streaming": ModelArch.MEDIUM_STREAMING,
}


def ensure_kokoro_assets(kokoro_dir: Path) -> tuple[Path, Path]:
    kokoro_dir.mkdir(parents=True, exist_ok=True)
    model_path = kokoro_dir / "kokoro-v1.0.onnx"
    voices_path = kokoro_dir / "voices-v1.0.bin"

    for url, target in [(KOKORO_MODEL_URL, model_path), (KOKORO_VOICES_URL, voices_path)]:
        if not target.exists():
            console.print(f"[cyan]Downloading {target.name}...[/cyan]")
            urllib.request.urlretrieve(url, target)

    return model_path, voices_path


def ensure_moonshine_assets(config: AgentConfig) -> tuple[str, ModelArch]:
    """Resolves or downloads Moonshine v2 streaming weights into config.moonshine_dir."""
    arch = MOONSHINE_ARCH_MAP[config.moonshine_arch]
    config.moonshine_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MOONSHINE_VOICE_CACHE", str(config.moonshine_dir.resolve()))

    # Reuse weights if already downloaded via `python -m moonshine_voice.download --root <moonshine_dir>`
    expected_dir = (
        config.moonshine_dir
        / "download.moonshine.ai"
        / "model"
        / f"{config.moonshine_arch}-{config.moonshine_language}"
        / "quantized"
    )
    if expected_dir.exists():
        return str(expected_dir), arch

    model_path, resolved_arch = get_model_for_language(
        wanted_language=config.moonshine_language,
        wanted_model_arch=arch,
    )
    return str(model_path), resolved_arch


def clean_transcript(text: str) -> str:
    text = re.sub(r"\bsequel\b", "SQL", text, flags=re.IGNORECASE)
    text = re.sub(r"\bnon[- ]?sql\b", "NoSQL", text, flags=re.IGNORECASE)
    return text.strip()


class _TurnTranscriptCollector(TranscriptEventListener):
    """Collects finalized transcript lines emitted while a VAD speech turn is active."""

    def __init__(self) -> None:
        self.completed_lines: list[str] = []

    def reset(self) -> None:
        self.completed_lines.clear()

    def on_line_completed(self, event) -> None:
        text = (event.line.text or "").strip()
        if text:
            self.completed_lines.append(text)


@dataclass
class _ActiveTurnState:
    """Tracks interruption state for a turn across generation and post-generation playback."""

    interrupted: bool = False
    metrics: TurnMetrics | None = None


class VoiceConversationPipeline:
    """Coordinates Silero VAD, Moonshine Voice streaming STT, LLM, Kokoro CUDA TTS, and telemetry."""

    def __init__(self, config: AgentConfig, audio: FullDuplexAudioEngine) -> None:
        self.config = config
        self.audio = audio
        self.telemetry = SessionTelemetry()
        self.client = OpenAI(base_url=config.base_url, api_key="not-needed")

        self.system_prompt = PERSONA_PROMPTS[config.persona]
        self.conversation_history: list[dict[str, str]] = [
            {"role": "system", "content": self.system_prompt}
        ]

        console.print(
            f"[cyan]Loading Silero VAD, Moonshine Voice ({config.moonshine_arch}), and Kokoro-82M (CUDA)...[/cyan]"
        )
        _register_nvidia_dll_dirs()
        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()

        self.vad_model = load_silero_vad()
        stt_model_path, stt_model_arch = ensure_moonshine_assets(config)
        self.transcriber = Transcriber(
            model_path=stt_model_path,
            model_arch=stt_model_arch,
        )

        model_path, voices_path = ensure_kokoro_assets(config.kokoro_dir)
        sess_opts = ort.SessionOptions()
        sess_opts.log_severity_level = 3  # Suppress ORT graph-partitioning warnings
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        session = ort.InferenceSession(str(model_path), sess_options=sess_opts, providers=providers)
        self.kokoro = Kokoro.from_session(session, str(voices_path))

        self._turn_counter = 0
        self._turn_lock = threading.Lock()
        self._active_turn: _ActiveTurnState | None = None
        self._stop_event = threading.Event()
        self._last_playback_end = 0.0

    def _mark_barge_in_interrupted(self) -> None:
        """Marks the active or currently playing turn as interrupted by barge-in."""
        with self._turn_lock:
            if self._active_turn is not None:
                self._active_turn.interrupted = True
                if self._active_turn.metrics is not None:
                    self._active_turn.metrics.barge_in_interrupted = True

    def _generate_turn(self, user_text: str, stt_ms: float) -> None:
        turn_state = _ActiveTurnState()
        with self._turn_lock:
            self._turn_counter += 1
            turn_idx = self._turn_counter
            self._active_turn = turn_state
            self.audio.interrupt_event.clear()

        turn_start = time.perf_counter()
        self.conversation_history.append({"role": "user", "content": user_text})
        recent_messages = [self.conversation_history[0]] + self.conversation_history[1:][
            -(self.config.history_window_turns * 2) :
        ]

        stream = self.client.chat.completions.create(
            model="local-model",
            messages=recent_messages,
            stream=True,
            max_tokens=self.config.max_tokens,
            temperature=self.config.temperature,
        )

        buffer = ""
        full_sentences: list[str] = []
        llm_ttft_ms: float | None = None
        tts_first_ms = 0.0
        tts_total_ms = 0.0
        first_audio_out_ms: float | None = None
        output_tokens = 0
        interrupted = False

        for chunk in stream:
            if self.audio.interrupt_event.is_set() or turn_state.interrupted or self._stop_event.is_set():
                interrupted = True
                break

            delta = chunk.choices[0].delta.content or ""
            if not delta:
                continue

            if llm_ttft_ms is None:
                llm_ttft_ms = (time.perf_counter() - turn_start) * 1000.0

            output_tokens += 1
            buffer += delta

            parts = SENTENCE_END.split(buffer)
            while len(parts) > 1:
                sentence = parts.pop(0).strip()
                buffer = parts[0]
                if not sentence:
                    continue
                if self.audio.interrupt_event.is_set() or turn_state.interrupted:
                    interrupted = True
                    break

                full_sentences.append(sentence)
                t_tts = time.perf_counter()
                wav, _ = self.kokoro.create(
                    sentence,
                    voice=self.config.kokoro_voice,
                    speed=self.config.kokoro_speed,
                    lang="en-us",
                )
                tts_elapsed = (time.perf_counter() - t_tts) * 1000.0
                tts_total_ms += tts_elapsed

                if self.audio.interrupt_event.is_set() or turn_state.interrupted:
                    interrupted = True
                    break

                if first_audio_out_ms is None:
                    tts_first_ms = tts_elapsed
                    first_audio_out_ms = (time.perf_counter() - turn_start) * 1000.0
                    console.print(
                        f"[bold magenta]AI[/bold magenta] "
                        f"[dim](TTFT {llm_ttft_ms:.0f}ms | 1st Audio {first_audio_out_ms:.0f}ms)[/dim]: "
                        f"{sentence}",
                        end=" ",
                    )
                else:
                    console.print(sentence, end=" ")
                self.audio.enqueue_audio(wav)

            if interrupted:
                break

        if buffer.strip() and not self.audio.interrupt_event.is_set() and not turn_state.interrupted and not interrupted:
            sentence = buffer.strip()
            full_sentences.append(sentence)
            t_tts = time.perf_counter()
            wav, _ = self.kokoro.create(
                sentence,
                voice=self.config.kokoro_voice,
                speed=self.config.kokoro_speed,
                lang="en-us",
            )
            tts_elapsed = (time.perf_counter() - t_tts) * 1000.0
            tts_total_ms += tts_elapsed

            if self.audio.interrupt_event.is_set() or turn_state.interrupted:
                interrupted = True
                console.print(" [yellow][interrupted][/yellow]")
            else:
                if first_audio_out_ms is None:
                    tts_first_ms = tts_elapsed
                    first_audio_out_ms = (time.perf_counter() - turn_start) * 1000.0
                    console.print(
                        f"[bold magenta]AI[/bold magenta] "
                        f"[dim](TTFT {llm_ttft_ms or 0:.0f}ms | 1st Audio {first_audio_out_ms:.0f}ms)[/dim]: "
                        f"{sentence}"
                    )
                else:
                    console.print(sentence)
                self.audio.enqueue_audio(wav)
        else:
            console.print(" [yellow][interrupted][/yellow]" if interrupted else "")

        total_gen_ms = (time.perf_counter() - turn_start) * 1000.0
        pure_llm_ms = max(1.0, total_gen_ms - tts_total_ms)
        assistant_text = " ".join(full_sentences)
        if assistant_text:
            self.conversation_history.append({"role": "assistant", "content": assistant_text})

        with self._turn_lock:
            is_interrupted = interrupted or turn_state.interrupted or self.audio.interrupt_event.is_set()
            metrics = TurnMetrics(
                turn_index=turn_idx,
                user_text=user_text,
                assistant_text=assistant_text,
                stt_ms=round(stt_ms, 1),
                llm_ttft_ms=round(llm_ttft_ms or 0.0, 1),
                tts_first_sentence_ms=round(tts_first_ms, 1),
                first_audio_out_ms=round(first_audio_out_ms or total_gen_ms, 1),
                total_generation_ms=round(pure_llm_ms, 1),
                output_tokens=output_tokens,
                barge_in_interrupted=is_interrupted,
            )
            self.telemetry.record(metrics)
            turn_state.metrics = metrics

    def summarize_session(self) -> str:
        """Generates structured Markdown study notes from the full session transcript."""
        if not self.telemetry.turns:
            return ""

        transcript = self.telemetry.full_transcript_markdown()
        try:
            resp = self.client.chat.completions.create(
                model="local-model",
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Distill this spoken learning session into clean, structured Markdown study notes. "
                            "Include sections for Key Concepts Covered, Core Trade-Offs & Mechanisms, and Open Questions to Revisit."
                        ),
                    },
                    {"role": "user", "content": transcript},
                ],
                max_tokens=700,
                temperature=0.3,
            )
            return (resp.choices[0].message.content or "").strip()
        except Exception as exc:
            console.print(f"[yellow]Could not generate AI summary ({exc}); saving raw transcript only.[/yellow]")
            return "## Summary Unavailable\n\n*(LLM server was unreachable during export; full transcript preserved below.)*"

    def run_forever(self) -> None:
        vad_iterator = VADIterator(
            self.vad_model,
            threshold=self.config.vad_threshold,
            sampling_rate=self.config.vad_sample_rate,
            min_silence_duration_ms=self.config.min_silence_ms,
            speech_pad_ms=self.config.speech_pad_ms,
        )

        stt_stream = self.transcriber.create_stream()
        transcript_collector = _TurnTranscriptCollector()
        stt_stream.add_listener(transcript_collector)

        pre_roll: list[np.ndarray] = []
        pre_roll_chunks = 8
        speech_samples = 0
        is_speaking = False
        barge_in_counter = 0
        min_utterance_samples = int(0.40 * self.config.vad_sample_rate)

        def _begin_speech_stream(initial_chunks: list[np.ndarray]) -> None:
            nonlocal is_speaking, speech_samples
            is_speaking = True
            speech_samples = 0
            transcript_collector.reset()
            stt_stream.start()
            for frame in initial_chunks:
                stt_stream.add_audio(frame, self.config.vad_sample_rate)
                speech_samples += len(frame)

        self.audio.start()
        console.print(
            "\n[bold green]Listening...[/bold green] Speak naturally or interrupt mid-sentence (Ctrl+C to stop).\n"
        )

        try:
            while not self._stop_event.is_set():
                chunk = self.audio.mic_queue.get()

                if self.audio.is_ai_speaking.is_set() and not is_speaking:
                    self._last_playback_end = time.perf_counter()
                    if self.config.speaker_gate_mode:
                        pre_roll.clear()
                        continue

                    prob = self.vad_model(torch.from_numpy(chunk), self.config.vad_sample_rate).item()
                    if prob >= self.config.barge_in_threshold:
                        barge_in_counter += 1
                        pre_roll.append(chunk)
                        if barge_in_counter >= self.config.barge_in_frames:
                            self.audio.flush_output()
                            self._mark_barge_in_interrupted()
                            vad_iterator.reset_states()
                            _begin_speech_stream(pre_roll)
                            pre_roll.clear()
                            barge_in_counter = 0
                    else:
                        barge_in_counter = 0
                        pre_roll.append(chunk)
                        if len(pre_roll) > pre_roll_chunks:
                            pre_roll.pop(0)
                    continue

                if (
                    self.config.speaker_gate_mode
                    and (time.perf_counter() - self._last_playback_end) < 0.25
                ):
                    continue

                speech_dict = vad_iterator(chunk, return_seconds=False)
                if speech_dict:
                    if "start" in speech_dict:
                        _begin_speech_stream(pre_roll + [chunk])
                        pre_roll.clear()
                    elif "end" in speech_dict and is_speaking:
                        stt_stream.add_audio(chunk, self.config.vad_sample_rate)
                        speech_samples += len(chunk)
                        is_speaking = False
                        vad_iterator.reset_states()

                        t0 = time.perf_counter()
                        stt_stream.stop()
                        stt_ms = (time.perf_counter() - t0) * 1000.0

                        if speech_samples < min_utterance_samples:
                            continue

                        raw_text = " ".join(transcript_collector.completed_lines)
                        user_text = clean_transcript(raw_text)

                        if user_text:
                            console.print(f"\n[bold cyan]You[/bold cyan] [dim](STT {stt_ms:.0f}ms)[/dim]: {user_text}")
                            threading.Thread(
                                target=self._generate_turn,
                                args=(user_text, stt_ms),
                                daemon=True,
                            ).start()
                else:
                    if is_speaking:
                        stt_stream.add_audio(chunk, self.config.vad_sample_rate)
                        speech_samples += len(chunk)
                    else:
                        pre_roll.append(chunk)
                        if len(pre_roll) > pre_roll_chunks:
                            pre_roll.pop(0)
        except KeyboardInterrupt:
            console.print("\n[yellow]Stopping voice session...[/yellow]")
        finally:
            self._stop_event.set()
            if is_speaking:
                stt_stream.stop()
            stt_stream.close()
            self.audio.stop()