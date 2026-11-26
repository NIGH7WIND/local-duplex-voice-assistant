# Local Duplex Voice Assistant

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![CUDA 12](https://img.shields.io/badge/CUDA-12.x-76B900.svg)](https://developer.nvidia.com/cuda-toolkit)
[![Code style: uv](https://img.shields.io/badge/package%20manager-uv-DE5FE9.svg)](https://docs.astral.sh/uv/)

**100% local, full-duplex spoken dialogue pipeline** with real-time Silero VAD barge-in, Moonshine STT, Gemma-4 E2B (`llama.cpp`), and Kokoro-82M CUDA TTS—running entirely on a single 6 GB VRAM consumer GPU with zero cloud dependencies.

---

## Features

- **Full-Duplex Barge-In:** Continuously monitors microphone input via Silero VAD while speaking; speaking over the assistant immediately flushes the playback buffer and captures your interruption.
- **Zero-Config Model Provisioning:** Automatically spawns `llama-server` using Hugging Face `-hf` GGUF downloads on first launch and fetches Kokoro-82M ONNX assets automatically.
- **Cross-Platform Audio & GPU Runtime:** Discovers low-latency audio devices (WASAPI on Windows, OS defaults on macOS/Linux) with dynamic sample-rate conversion to 16 kHz, and registers pip-installed CUDA 12 / cuDNN 9 DLL directories on Windows automatically.
- **Split Memory Architecture:** Sends a fast sliding window (`8` turns) to the LLM to keep KV-cache prompt processing and TTFT low, while retaining the complete session transcript in memory to generate structured Markdown study notes on exit.
- **Per-Turn & Session Telemetry:** Logs STT latency, LLM TTFT, pure LLM throughput (`tok/s`), and end-to-end `1st Audio Out` latency (`p50` / `p95`), exporting `.jsonl` metrics alongside Markdown notes.

---

## Architecture

```mermaid
flowchart LR
    AudioIn(["Audio Input<br/>(Mic + VAD)"]) --> STT["Speech-to-Text<br/>(Moonshine ONNX)"]
    STT --> LLM["Reasoning Engine<br/>(Gemma-4 E2B)"]
    LLM --> TTS["Text-to-Speech<br/>(Kokoro-82M)"]
    TTS --> AudioOut(["Audio Output<br/>+ Session Notes"])
```

## Benchmarks

Measured across live multi-turn voice sessions on an **NVIDIA RTX 3060 Laptop GPU (6 GB VRAM)** running `unsloth/gemma-4-E2B-it-qat-GGUF:UD-Q4_K_XL` (`llama.cpp`), `moonshine/base`, and `kokoro-v1.0.onnx` (`CUDAExecutionProvider`):

| Metric | Value |
| :--- | ---: |
| **Moonshine STT (p50)** | `63 – 213 ms` |
| **Gemma-4 E2B TTFT (p50)** | `341 – 372 ms` |
| **1st Audio Out (p50)** | `861 – 1285 ms` |
| **1st Audio Out (p95)** | `1270 – 1430 ms` |
| **LLM Throughput (avg)** | `119.8 tok/s` |

---

## Prerequisites

1. **Python 3.11+** and [`uv`](https://docs.astral.sh/uv/)
2. **`llama-server`** from [`llama.cpp`](https://github.com/ggml-org/llama.cpp) on your `PATH` (or set `VOICE_AGENT_LLAMA_SERVER_BIN` in `.env`):
   - **Windows:** `winget install ggml.llamacpp`
   - **macOS / Linux:** `brew install llama.cpp`

---

## Installation

```bash
git clone https://github.com/NIGH7WIND/local-duplex-voice-assistant.git
cd local-duplex-voice-assistant
uv sync
```

*(Optional)* Copy `.env.example` to `.env` to customize local paths or model parameters:

```bash
cp .env.example .env
```

---

## Usage

Start the assistant with automatic model downloading and `llama-server` lifecycle management:

```bash
uv run voice-agent --persona peer
```

### CLI Options

| Flag | Description | Default |
| :--- | :--- | :--- |
| `--persona {peer,tutor,concise}` | Conversational style and pacing | `peer` |
| `--hf-model REPO:QUANT` | Override the Hugging Face GGUF repository passed to `llama-server -hf` | `unsloth/gemma-4-E2B-it-qat-GGUF:UD-Q4_K_XL` |
| `--no-spawn` | Connect to an already-running OpenAI-compatible server on `127.0.0.1:8080` | `False` |
| `--speaker-gate` | Mute microphone capture while audio plays (recommended when using bare speakers without headphones) | `False` |
| `--save-notes` | Automatically export Markdown study notes and `.jsonl` telemetry on exit without prompting | `False` |

---

## Configuration

All settings can be overridden via environment variables or a `.env` file using the `VOICE_AGENT_` prefix:

```env
VOICE_AGENT_HF_MODEL=unsloth/gemma-4-E2B-it-qat-GGUF:UD-Q4_K_XL
VOICE_AGENT_SERVER_HOST=127.0.0.1
VOICE_AGENT_SERVER_PORT=8080
# VOICE_AGENT_LLAMA_SERVER_BIN=C:\tools\llama.cpp\llama-server.exe

VOICE_AGENT_KOKORO_DIR=.models/kokoro
VOICE_AGENT_KOKORO_VOICE=af_sarah
VOICE_AGENT_MIN_SILENCE_MS=900
VOICE_AGENT_BARGE_IN_THRESHOLD=0.78
```

---

## Project Structure

```text
local-duplex-voice-assistant/
├── pyproject.toml              # Cross-platform dependencies & uv environment constraints
├── .env.example                # Environment configuration template
├── README.md
└── src/
    └── voice_agent/
        ├── __init__.py
        ├── cli.py              # CLI argument parser, Rich telemetry table & session exporter
        ├── config.py           # Pydantic settings & persona system prompts
        ├── server.py           # Managed llama-server subprocess & health-check lifecycle
        ├── audio_io.py         # Full-duplex sounddevice streams, resampling & ring-buffer flush
        ├── pipeline.py         # Silero VAD, Moonshine STT, streaming LLM & Kokoro CUDA TTS
        └── telemetry.py        # Per-turn metrics, p50/p95 aggregation & transcript formatter
```

---

## Troubleshooting

- **Echo / self-triggering on speakers:** Use headphones for true full-duplex barge-in, or pass `--speaker-gate` when using laptop speakers.
- **Bluetooth headset audio quality:** Windows switches Bluetooth earbuds into Hands-Free Profile (`16 kHz` mono) while the microphone stream is open; wired headphones or a dedicated USB mic preserve full `24 kHz` TTS playback clarity.
- **Custom `llama-server` binary path:** Set `VOICE_AGENT_LLAMA_SERVER_BIN=/path/to/llama-server` in `.env` if `llama-server` is not on your system `PATH`.
- **Reusing an Existing Model Cache:** Set `LLAMA_CACHE` in your environment to share GGUF downloads across projects without duplicating weights.

---

## Contributing

Contributions, bug reports, and pull requests are welcome:

1. Fork the repository and create a feature branch (`git checkout -b feat/your-feature`).
2. Commit your changes with clear, descriptive messages.
3. Open a pull request detailing the motivation and test results.

---

## License

Distributed under the MIT License. See [LICENSE](LICENSE) for more information.