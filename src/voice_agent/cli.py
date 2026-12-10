from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import sounddevice as sd
from rich.console import Console
from rich.table import Table
from rich.prompt import IntPrompt

from voice_agent.audio_io import FullDuplexAudioEngine, resolve_audio_devices
from voice_agent.config import AgentConfig
from voice_agent.pipeline import VoiceConversationPipeline
from voice_agent.server import LlamaServerManager

console = Console()

def parse_device_arg(value: str | None) -> int | str | None:
    """Convert numeric CLI device indices to int while keeping device-name substrings as str."""
    if value is None:
        return None
    stripped = value.strip()
    if not stripped:
        return None
    try:
        return int(stripped)
    except ValueError:
        return stripped

def pick_device(kind: str) -> int:
    """kind: 'input' or 'output'. Show a numbered menu of usable devices, return chosen index."""
    key = f"max_{kind}_channels"
    hostapis = sd.query_hostapis()
    wasapi = next((i for i, a in enumerate(hostapis) if "WASAPI" in a["name"]), None)

    choices = [
        (i, d) for i, d in enumerate(sd.query_devices())
        if d[key] > 0
        and (wasapi is None or d["hostapi"] == wasapi)
        and not d["name"].strip().endswith("()")
    ]
    valid = {str(i) for i, _ in choices}

    default = sd.default.device[0 if kind == "input" else 1]
    default = default if str(default) in valid else int(min(valid, key=int))

    for i, d in choices:
        mark = " [green](default)[/green]" if i == default else ""
        console.print(f"  [cyan]{i:>3}[/cyan]  {d['name'].strip()}{mark}")

    return IntPrompt.ask(f"Select {kind} device", choices=sorted(valid, key=int), default=default)

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="voice-agent",
        description="Local full-duplex voice agent powered by Silero VAD, Moonshine, Gemma 4, and Kokoro-82M.",
    )
    parser.add_argument(
        "--persona",
        choices=["peer", "tutor", "concise"],
        default=None,
        help="Conversational style (default: peer)",
    )
    parser.add_argument(
        "--hf-model",
        default=None,
        help="Hugging Face GGUF repo:quant passed to llama-server -hf",
    )
    parser.add_argument(
        "--input-device",
        default=None,
        help="Audio input device index or name substring (useful for splitting mic from Truke OWS output)",
    )
    parser.add_argument(
        "--output-device",
        default=None,
        help="Audio output device index or name substring (e.g., Truke Buds Liberty output)",
    )
    parser.add_argument("--select-devices", action="store_true",
                    help="Interactively choose input/output devices")
    parser.add_argument(
        "--no-spawn",
        action="store_true",
        help="Connect to an already-running OpenAI-compatible server instead of spawning llama-server",
    )
    parser.add_argument(
        "--speaker-gate",
        action="store_true",
        help="Mute mic while AI speaks instead of full-duplex barge-in (useful on loud bare speakers)",
    )
    parser.add_argument(
        "--save-notes",
        action="store_true",
        help="Automatically export Markdown study notes and telemetry JSONL on exit",
    )
    return parser.parse_args()


def print_telemetry_table(summary: dict[str, float | int]) -> None:
    if summary.get("total_turns", 0) == 0:
        return

    table = Table(title="Session Latency Telemetry", show_header=True, header_style="bold cyan")
    table.add_column("Metric")
    table.add_column("Value", justify="right")

    table.add_row("Total Turns", str(summary["total_turns"]))
    table.add_row("Barge-In Interruptions", str(summary["interruptions"]))
    table.add_row("Moonshine STT (p50)", f"{summary['stt_p50_ms']} ms")
    table.add_row("Gemma-4 TTFT (p50)", f"{summary['llm_ttft_p50_ms']} ms")
    table.add_row("1st Audio Out (p50)", f"{summary['first_audio_p50_ms']} ms")
    table.add_row("1st Audio Out (p95)", f"{summary['first_audio_p95_ms']} ms")
    table.add_row("LLM Throughput (avg)", f"{summary['llm_avg_tok_s']} tok/s")
    console.print()
    console.print(table)


def export_session_artifacts(pipeline: VoiceConversationPipeline, sessions_dir: Path) -> None:
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    sessions_dir.mkdir(parents=True, exist_ok=True)

    console.print("[cyan]Generating structured study notes from full session transcript...[/cyan]")
    notes_md = pipeline.summarize_session()
    transcript_md = pipeline.telemetry.full_transcript_markdown()

    note_path = sessions_dir / f"{stamp}_notes.md"
    note_path.write_text(f"{notes_md}\n\n---\n\n{transcript_md}", encoding="utf-8")

    telemetry_path = sessions_dir / f"{stamp}_telemetry.jsonl"
    pipeline.telemetry.export_telemetry_jsonl(telemetry_path)

    console.print(f"[green]Saved study notes:[/green] {note_path}")
    console.print(f"[green]Saved telemetry:[/green]   {telemetry_path}")


def main() -> None:
    args = parse_args()

    config = AgentConfig()

    if args.persona:
        config.persona = args.persona
    if args.hf_model:
        config.hf_model = args.hf_model
    if args.select_devices:
        console.print("[bold]Input devices[/bold]")
        config.input_device = pick_device("input")
        console.print("[bold]Output devices[/bold]")
        config.output_device = pick_device("output")
    else:
        if args.input_device is not None:
            config.input_device = parse_device_arg(args.input_device)
        if args.output_device is not None:
            config.output_device = parse_device_arg(args.output_device)
    if args.no_spawn:
        config.auto_spawn_server = False
    if args.speaker_gate:
        config.speaker_gate_mode = True

    devices = resolve_audio_devices(config.input_device, config.output_device)
    console.print(
        f"[dim]Audio In:[/dim] {devices.input_name} ({devices.input_samplerate} Hz) | "
        f"[dim]Audio Out:[/dim] {devices.output_name}"
    )

    server = LlamaServerManager(config)
    try:
        server.ensure_running()
        audio = FullDuplexAudioEngine(
            devices=devices,
            vad_sample_rate=config.vad_sample_rate,
            vad_chunk_size=config.vad_chunk_size,
            tts_sample_rate=config.tts_sample_rate,
        )
        pipeline = VoiceConversationPipeline(config=config, audio=audio)
        pipeline.run_forever()

        summary = pipeline.telemetry.summary()
        print_telemetry_table(summary)

        if summary.get("total_turns", 0) > 0:
            if args.save_notes:
                export_session_artifacts(pipeline, config.sessions_dir)
            else:
                choice = console.input("\nExport study notes & telemetry for this session? [Y/N]: ").strip().lower()
                if choice in {"y", "yes"}:
                    export_session_artifacts(pipeline, config.sessions_dir)
    finally:
        server.stop()


if __name__ == "__main__":
    main()