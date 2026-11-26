from __future__ import annotations

import json
import statistics
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path


@dataclass
class TurnMetrics:
    turn_index: int
    user_text: str
    assistant_text: str
    stt_ms: float
    llm_ttft_ms: float
    tts_first_sentence_ms: float
    first_audio_out_ms: float
    total_generation_ms: float
    output_tokens: int
    barge_in_interrupted: bool = False
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    @property
    def tokens_per_sec(self) -> float:
        if self.total_generation_ms <= 0:
            return 0.0
        return self.output_tokens / (self.total_generation_ms / 1000.0)


class SessionTelemetry:
    """Tracks full conversation transcript and per-turn latency metrics."""

    def __init__(self) -> None:
        self.turns: list[TurnMetrics] = []
        self.started_at = datetime.now(timezone.utc)

    def record(self, metrics: TurnMetrics) -> None:
        self.turns.append(metrics)

    def summary(self) -> dict[str, float | int]:
        if not self.turns:
            return {"total_turns": 0}

        first_audio = [t.first_audio_out_ms for t in self.turns]
        stt = [t.stt_ms for t in self.turns]
        ttft = [t.llm_ttft_ms for t in self.turns]
        tps = [t.tokens_per_sec for t in self.turns if t.tokens_per_sec > 0]

        def pct(values: list[float], p: float) -> float:
            if len(values) == 1:
                return values[0]
            ordered = sorted(values)
            idx = min(len(ordered) - 1, int(round((p / 100.0) * (len(ordered) - 1))))
            return ordered[idx]

        return {
            "total_turns": len(self.turns),
            "interruptions": sum(1 for t in self.turns if t.barge_in_interrupted),
            "stt_p50_ms": round(statistics.median(stt), 1),
            "llm_ttft_p50_ms": round(statistics.median(ttft), 1),
            "first_audio_p50_ms": round(statistics.median(first_audio), 1),
            "first_audio_p95_ms": round(pct(first_audio, 95), 1),
            "llm_avg_tok_s": round(statistics.mean(tps), 1) if tps else 0.0,
        }

    def full_transcript_markdown(self) -> str:
        lines = [f"# Voice Study Session ({self.started_at.strftime('%Y-%m-%d %H:%M UTC')})\n"]
        for t in self.turns:
            lines.append(f"**You:** {t.user_text}\n")
            suffix = " *(interrupted)*" if t.barge_in_interrupted else ""
            lines.append(f"**AI{suffix}:** {t.assistant_text}\n")
        return "\n".join(lines)

    def export_telemetry_jsonl(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            for t in self.turns:
                row = asdict(t)
                row["tokens_per_sec"] = round(t.tokens_per_sec, 2)
                f.write(json.dumps(row) + "\n")