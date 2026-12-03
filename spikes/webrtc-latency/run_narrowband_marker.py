#!/usr/bin/env python3
"""Append a narrowband marker row to the WebRTC latency baseline JSONL.

Use after (or instead of) a live ``AUDIO_*=8000`` WebRTC session so telephony
reintroduction has an explicit comparison anchor in ``baseline.jsonl``.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from voice_agent.latency_baseline import baseline_path, write_synthetic_baseline_row  # noqa: E402


def main() -> None:
    path = write_synthetic_baseline_row(
        transport="webrtc",
        in_sample_rate=8000,
        out_sample_rate=8000,
        narrowband=True,
        stages={
            "vad_segments": 0,
            "asr_latency_avg_ms": 0.0,
            "retrieval_ms": 0.0,
            "llm_ttft_ms": 0.0,
            "tts_ttfb_ms": 0.0,
            "note": "narrowband_marker — set AUDIO_IN/OUT=8000 for a live comparable run",
        },
        session_id="narrowband-marker",
    )
    print(f"appended narrowband marker → {path or baseline_path()}")


if __name__ == "__main__":
    main()
