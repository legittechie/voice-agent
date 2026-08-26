"""Phase 7a prototype reliability helpers (timeouts / filler / barge-in knobs).

Track A only — short spoken filler text for slow local ASR; not Runpod fillers.
FAQ lookup fillers cover Qdrant/RAG wait during ``lookup_faq``.
Barge-in env readers live in ``voice_agent.barge_in`` and are surfaced here.
"""

from __future__ import annotations

import os
from typing import Any

_DEFAULT_ASR_FILLER = "एक सेकंड, मैं सुन रही हूँ।"
_DEFAULT_FAQ_FILLER_HI = "एक सेकंड, मैं दस्तावेज़ देख रही हूँ।"
_DEFAULT_FAQ_FILLER_EN = "One second, let me check that."


def asr_soft_timeout_s() -> float:
    try:
        return max(1.0, float(os.getenv("ASR_SOFT_TIMEOUT_S", "8")))
    except ValueError:
        return 8.0


def filler_phrase() -> str:
    """ASR soft-timeout filler (listening) — not the FAQ lookup filler."""
    return (
        os.getenv("PROTOTYPE_FILLER_PHRASE", _DEFAULT_ASR_FILLER).strip()
        or _DEFAULT_ASR_FILLER
    )


def faq_lookup_filler_phrase(lang: str | None = None) -> str:
    """Short non-committal line spoken before/while FAQ retrieval waits.

    Empty string disables. Language follows REPLY_LANGUAGE / ToolStats.reply_language
    (``hi`` Devanagari default, ``en`` Latin).
    """
    code = (lang or "hi").strip().lower()
    if code == "en":
        return (
            os.getenv("FAQ_LOOKUP_FILLER_PHRASE_EN", _DEFAULT_FAQ_FILLER_EN).strip()
        )
    return os.getenv("FAQ_LOOKUP_FILLER_PHRASE_HI", _DEFAULT_FAQ_FILLER_HI).strip()


def reliability_config() -> dict[str, Any]:
    from voice_agent.barge_in import barge_in_config

    return {
        "asr_soft_timeout_s": asr_soft_timeout_s(),
        "filler_phrase": filler_phrase(),
        "faq_lookup_filler_hi": faq_lookup_filler_phrase("hi"),
        "faq_lookup_filler_en": faq_lookup_filler_phrase("en"),
        "phase": "7a",
        "barge_in": barge_in_config(),
    }
