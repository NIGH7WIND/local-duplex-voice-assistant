from __future__ import annotations

import queue
import threading
from dataclasses import dataclass
import numpy as np
import sounddevice as sd


@dataclass
class AudioDevices:
    input_id: int | None
    input_name: str
    input_samplerate: int
    output_id: int | None
    output_name: str


def resolve_audio_devices(
    preferred_in: int | str | None = None,
    preferred_out: int | str | None = None,
) -> AudioDevices:
    """Auto-discovers low-latency WASAPI devices when available, falling back to OS defaults."""
    devices = sd.query_devices()
    hostapis = sd.query_hostapis()

    wasapi_idx = next(
        (i for i, api in enumerate(hostapis) if "WASAPI" in api["name"].upper()),
        None,
    )

    in_id: int | None = preferred_in if isinstance(preferred_in, int) else None
    out_id: int | None = preferred_out if isinstance(preferred_out, int) else None

    if isinstance(preferred_in, str):
        for idx, dev in enumerate(devices):
            if dev["max_input_channels"] > 0 and preferred_in.lower() in dev["name"].lower():
                in_id = idx
                break

    if isinstance(preferred_out, str):
        for idx, dev in enumerate(devices):
            if dev["max_output_channels"] > 0 and preferred_out.lower() in dev["name"].lower():
                out_id = idx
                break

    if in_id is None and wasapi_idx is not None:
        for idx, dev in enumerate(devices):
            if dev["hostapi"] == wasapi_idx and dev["max_input_channels"] > 0:
                in_id = idx
                break

    if out_id is None and wasapi_idx is not None:
        for idx, dev in enumerate(devices):
            if dev["hostapi"] == wasapi_idx and dev["max_output_channels"] > 0:
                out_id = idx
                break

    in_info = sd.query_devices(in_id, "input")
    out_info = sd.query_devices(out_id, "output")

    return AudioDevices(
        input_id=in_id,
        input_name=str(in_info["name"]),
        input_samplerate=int(in_info["default_samplerate"]),
        output_id=out_id,
        output_name=str(out_info["name"]),
    )


class FullDuplexAudioEngine:
    """Handles resampled mic capture and non-blocking speaker playback with instant barge-in flush."""

    def __init__(
        self,
        devices: AudioDevices,
        vad_sample_rate: int = 16000,
        vad_chunk_size: int = 512,
        tts_sample_rate: int = 24000,
    ) -> None:
        self.devices = devices
        self.vad_sr = vad_sample_rate
        self.vad_chunk_size = vad_chunk_size
        self.tts_sr = tts_sample_rate

        self.native_in_sr = devices.input_samplerate
        self.native_in_block = max(1, int(round(self.native_in_sr * (vad_chunk_size / vad_sample_rate))))

        self.mic_queue: queue.Queue[np.ndarray] = queue.Queue()
        self._playback_buffer = np.zeros(0, dtype=np.float32)
        self._playback_lock = threading.Lock()
        self.interrupt_event = threading.Event()
        self.is_ai_speaking = threading.Event()

        self._in_stream: sd.InputStream | None = None
        self._out_stream: sd.OutputStream | None = None

    def _resample_to_vad_sr(self, frame: np.ndarray) -> np.ndarray:
        if self.native_in_sr == self.vad_sr:
            return frame
        if self.native_in_sr % self.vad_sr == 0:
            step = self.native_in_sr // self.vad_sr
            return frame[::step]
        return np.interp(
            np.linspace(0, len(frame) - 1, self.vad_chunk_size),
            np.arange(len(frame)),
            frame,
        ).astype(np.float32)

    def _mic_callback(self, indata: np.ndarray, frames: int, time_info: object, status: object) -> None:
        self.mic_queue.put(self._resample_to_vad_sr(indata[:, 0]).copy())

    def _speaker_callback(self, outdata: np.ndarray, frames: int, time_info: object, status: object) -> None:
        with self._playback_lock:
            if self.interrupt_event.is_set() or len(self._playback_buffer) == 0:
                outdata.fill(0)
                self.is_ai_speaking.clear()
                return

            n = min(len(self._playback_buffer), frames)
            outdata[:n, 0] = self._playback_buffer[:n]
            if n < frames:
                outdata[n:].fill(0)
            self._playback_buffer = self._playback_buffer[n:]
            self.is_ai_speaking.set()

    def start(self) -> None:
        try:
            self._out_stream = sd.OutputStream(
                device=self.devices.output_id,
                samplerate=self.tts_sr,
                channels=1,
                dtype="float32",
                blocksize=480,
                callback=self._speaker_callback,
            )
        except Exception:
            self._out_stream = sd.OutputStream(
                samplerate=self.tts_sr,
                channels=1,
                dtype="float32",
                blocksize=480,
                callback=self._speaker_callback,
            )
        self._out_stream.start()

        self._in_stream = sd.InputStream(
            device=self.devices.input_id,
            samplerate=self.native_in_sr,
            channels=1,
            dtype="float32",
            blocksize=self.native_in_block,
            callback=self._mic_callback,
        )
        self._in_stream.start()

    def enqueue_audio(self, wav: np.ndarray) -> None:
        if self.interrupt_event.is_set():
            return
        with self._playback_lock:
            self._playback_buffer = np.concatenate([self._playback_buffer, wav.astype(np.float32)])
            self.is_ai_speaking.set()

    def flush_output(self) -> None:
        self.interrupt_event.set()
        with self._playback_lock:
            self._playback_buffer = np.zeros(0, dtype=np.float32)
        self.is_ai_speaking.clear()

    def stop(self) -> None:
        self.flush_output()
        if self._in_stream is not None:
            self._in_stream.stop()
            self._in_stream.close()
        if self._out_stream is not None:
            self._out_stream.abort()
            self._out_stream.close()