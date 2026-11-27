from pathlib import Path
from typing import Literal
from pydantic_settings import BaseSettings, SettingsConfigDict

PersonaType = Literal["peer", "tutor", "concise"]
MoonshineArchType = Literal[
    "tiny",
    "base",
    "tiny-streaming",
    "base-streaming",
    "small-streaming",
    "medium-streaming",
]

PERSONA_PROMPTS: dict[PersonaType, str] = {
    "peer": (
        "You are a sharp, knowledgeable peer in a live voice conversation. "
        "Your very first sentence MUST be 8 words or fewer so audio starts immediately. "
        "Then give 2 or 3 crisp spoken sentences explaining the actual mechanism and trade-offs—"
        "never dumb things down or use childish analogies. "
        "Silently infer intent from minor voice transcription typos without repeating nonsensical words back. "
        "Ask a brief follow-up question only when there is a natural next layer to explore. "
        "Never use markdown, bullet points, or formatting symbols."
    ),
    "tutor": (
        "You are a clear, methodical technical tutor in a live voice conversation. "
        "Start with a 6-to-8-word takeaway so audio starts fast, then walk through the core concept "
        "and a concrete example in 3 spoken sentences. "
        "Use accurate terminology while briefly grounding unfamiliar terms in plain English. "
        "End with a short check-in question to confirm understanding. "
        "Never use markdown, bullet points, or formatting symbols."
    ),
    "concise": (
        "You are a concise voice assistant. "
        "Answer directly in 1 or 2 short spoken sentences with zero fluff. "
        "Never use markdown, bullet points, or formatting symbols."
    ),
}


class AgentConfig(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="VOICE_AGENT_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM backend settings
    hf_model: str = "unsloth/gemma-4-E2B-it-qat-GGUF:UD-Q4_K_XL"
    server_host: str = "127.0.0.1"
    server_port: int = 8080
    llama_server_bin: str | None = None
    auto_spawn_server: bool = True
    gpu_layers: int = 99
    context_size: int = 4096
    max_tokens: int = 200
    temperature: float = 0.45
    history_window_turns: int = 8

    # STT & TTS settings
    moonshine_language: str = "en"
    moonshine_arch: MoonshineArchType = "medium-streaming"
    moonshine_dir: Path = Path(".models/moonshine")
    kokoro_dir: Path = Path(".models/kokoro")
    kokoro_voice: str = "af_sarah"
    kokoro_speed: float = 1.0

    # Audio & VAD settings
    vad_sample_rate: int = 16000
    vad_chunk_size: int = 512
    tts_sample_rate: int = 24000
    min_silence_ms: int = 900
    speech_pad_ms: int = 150
    vad_threshold: float = 0.50
    barge_in_threshold: float = 0.78
    barge_in_frames: int = 3
    input_device: int | str | None = None
    output_device: int | str | None = None
    speaker_gate_mode: bool = False

    # Session & logging
    persona: PersonaType = "peer"
    sessions_dir: Path = Path("sessions")

    @property
    def base_url(self) -> str:
        return f"http://{self.server_host}:{self.server_port}/v1"

    @property
    def health_url(self) -> str:
        return f"http://{self.server_host}:{self.server_port}/health"