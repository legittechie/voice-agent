"""Phase 7a prototype reliability helpers (timeouts / filler / barge-in knobs).

Track A only — short spoken filler text for slow local ASR; not Runpod fillers.
Barge-in env readers live in ``voice_agent.barge_in`` and are surfaced here.
"""

from __future__ import annotations

import os
from typing import Any


def asr_soft_timeout_s() -> float:
    try:
        return max(1.0, float(os.getenv("ASR_SOFT_TIMEOUT_S", "8")))
    except ValueError:
        return 8.0


def filler_phrase() -> str:
    return (
        os.getenv(
            "PROTOTYPE_FILLER_PHRASE",
            "Ek second, main sun raha hoon.",
        ).strip()
        or "Ek second, main sun raha hoon."
    )


def reliability_config() -> dict[str, Any]:
    from voice_agent.barge_in import barge_in_config

    return {
        "asr_soft_timeout_s": asr_soft_timeout_s(),
        "filler_phrase": filler_phrase(),
        "phase": "7a",
        "barge_in": barge_in_config(),
    }
