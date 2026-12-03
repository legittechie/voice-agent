"""Per-stage latency baseline capture (Track C).

Re-exports join-token helpers stay in ``webrtc_auth``; this module owns
JSONL baseline I/O and stage log helpers used by the bot.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from loguru import logger

from voice_agent.webrtc_auth import (  # noqa: F401 — re-export for bot import path
    BASELINE_PATH,
    SPIKE_DIR,
    latency_baseline_enabled,
    maybe_append_baseline,
)


def log_stage_latencies(*, call_id: str, call_stats: Any, retrieval_ms: float = 0.0) -> None:
    """Emit one structured line for WebRTC / baseline comparison."""
    logger.info(
        "stage_latency call_id={} vad_segments={} asr_final_avg_ms={:.0f} "
        "retrieval_ms={:.0f} llm_ttft_ms={:.0f} tts_ttfb_ms={:.0f}",
        call_id,
        getattr(call_stats, "speech_segments", 0),
        float(getattr(call_stats, "asr_latency_avg_ms", 0.0) or 0.0),
        float(retrieval_ms or 0.0),
        float(getattr(call_stats, "llm_last_ttft_ms", 0.0) or 0.0),
        float(getattr(call_stats, "tts_last_ttfb_ms", 0.0) or 0.0),
    )


def write_synthetic_baseline_row(
    *,
    transport: str = "webrtc",
    in_sample_rate: int = 16000,
    out_sample_rate: int = 16000,
    narrowband: bool = False,
    stages: dict[str, Any] | None = None,
    session_id: str | None = None,
) -> Path:
    """Append a row (used by narrowband smoke script without a live call)."""
    SPIKE_DIR.mkdir(parents=True, exist_ok=True)
    row = {
        "ts": time.time(),
        "session_id": session_id or f"synthetic-{int(time.time())}",
        "transport": transport,
        "in_sample_rate": in_sample_rate,
        "out_sample_rate": out_sample_rate,
        "narrowband": narrowband,
        "stages": stages
        or {
            "vad_segments": 0,
            "total_speech_ms": 0.0,
            "asr_latency_avg_ms": 0.0,
            "retrieval_ms": 0.0,
            "llm_ttft_ms": 0.0,
            "tts_ttfb_ms": 0.0,
            "note": "synthetic_or_scripted",
        },
    }
    with BASELINE_PATH.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return BASELINE_PATH


def baseline_path() -> Path:
    return BASELINE_PATH


def force_baseline() -> bool:
    return latency_baseline_enabled() or (os.getenv("TRANSPORT") or "webrtc").strip().lower() == "webrtc"
