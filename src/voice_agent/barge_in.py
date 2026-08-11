"""Three-way barge-in gate: noise / genuine / uncertain (Track A latency addendum).

While the agent is generating or speaking, VAD no longer auto-interrupts.
After ASR, we classify the fragment and either keep speaking, hard-stop for a
real redirect, or speak a short bilingual check-in.
"""

from __future__ import annotations

import asyncio
import os
import re
import time
from dataclasses import dataclass
from enum import Enum
from typing import Any

from loguru import logger

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    Frame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    TranscriptionFrame,
    TTSSpeakFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

DEFAULT_MIN_DURATION_MS = 450
DEFAULT_MIN_WORDS = 2
DEFAULT_NOISE_LEXICON = "um,uh,hmm,ah,oh,bye,mm"
DEFAULT_CHECK_IN = (
    "Excuse me, are you trying to speak something? Kya aap kuch kehna chahte the?"
)

_GENUINE_CUES = frozenset(
    {
        "wait",
        "stop",
        "no",
        "nahi",
        "nahin",
        "hold",
        "listen",
        "sunno",
        "ruko",
        "ruk",
        "excuse",
        "sorry",
        "actually",
        "kisan",
        "ayushman",
        "ration",
        "scheme",
        "yojana",
        "eligible",
        "income",
        "pm",
        "pmkisan",
    }
)

_GARBAGE_RE = re.compile(
    r"^(\[blank_audio\]|blank_audio|\.+|…+|[^\w\s]{2,})$",
    re.IGNORECASE,
)
_REPEATED_CHAR_RE = re.compile(r"^(.)\1{3,}$", re.UNICODE)


class BargeDecision(str, Enum):
    NOISE = "noise"
    GENUINE = "genuine"
    UNCERTAIN = "uncertain"


@dataclass
class AgentActivityState:
    """Shared busy flag for LLM generation and TTS playout."""

    llm_active: bool = False
    bot_speaking: bool = False

    @property
    def busy(self) -> bool:
        return self.llm_active or self.bot_speaking

    def clear(self) -> None:
        self.llm_active = False
        self.bot_speaking = False


@dataclass
class BargeInStats:
    barge_in_noise: int = 0
    barge_in_genuine: int = 0
    barge_in_uncertain: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "barge_in_noise": self.barge_in_noise,
            "barge_in_genuine": self.barge_in_genuine,
            "barge_in_uncertain": self.barge_in_uncertain,
        }


def barge_min_duration_ms() -> int:
    try:
        return max(0, int(os.getenv("BARGE_IN_MIN_DURATION_MS", str(DEFAULT_MIN_DURATION_MS))))
    except ValueError:
        return DEFAULT_MIN_DURATION_MS


def barge_min_words() -> int:
    try:
        return max(1, int(os.getenv("BARGE_IN_MIN_WORDS", str(DEFAULT_MIN_WORDS))))
    except ValueError:
        return DEFAULT_MIN_WORDS


def barge_noise_lexicon() -> set[str]:
    raw = os.getenv("BARGE_IN_NOISE_LEXICON", DEFAULT_NOISE_LEXICON).strip() or DEFAULT_NOISE_LEXICON
    return {t.strip().lower() for t in raw.split(",") if t.strip()}


def barge_check_in_phrase() -> str:
    return (
        os.getenv("BARGE_IN_CHECK_IN_PHRASE", DEFAULT_CHECK_IN).strip() or DEFAULT_CHECK_IN
    )


def barge_in_config() -> dict[str, Any]:
    return {
        "min_duration_ms": barge_min_duration_ms(),
        "min_words": barge_min_words(),
        "noise_lexicon": sorted(barge_noise_lexicon()),
        "check_in_phrase": barge_check_in_phrase(),
    }


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())


def _tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-zA-Z\u0900-\u097F0-9']+", text.lower()) if t]


def classify_barge_in(text: str, *, duration_ms: float | None = None) -> BargeDecision:
    """Duration + semantic classifier (no second LLM)."""
    raw = _normalize(text)
    if not raw or raw.upper() == "[BLANK_AUDIO]" or _GARBAGE_RE.match(raw):
        return BargeDecision.NOISE
    # Collapse obvious ASR loops / repeated glyphs (e.g. Bengali ব loops).
    compact = re.sub(r"\s+", "", raw)
    if _REPEATED_CHAR_RE.match(compact) or (len(set(compact)) <= 2 and len(compact) >= 4):
        return BargeDecision.NOISE

    tokens = _tokens(raw)
    if not tokens:
        return BargeDecision.NOISE

    lexicon = barge_noise_lexicon()
    if all(t in lexicon for t in tokens):
        return BargeDecision.NOISE

    min_dur = barge_min_duration_ms()
    if duration_ms is not None and duration_ms < min_dur and len(tokens) < barge_min_words():
        return BargeDecision.NOISE

    if any(t in _GENUINE_CUES for t in tokens):
        return BargeDecision.GENUINE

    min_words = barge_min_words()
    if len(tokens) >= min_words:
        # Multi-word non-filler → treat as genuine redirect / question.
        return BargeDecision.GENUINE

    # Single non-filler word (or short) while agent busy → check in.
    return BargeDecision.UNCERTAIN


class AgentActivityProbe(FrameProcessor):
    """Updates shared activity from LLM/TTS lifecycle frames (downstream of LLM)."""

    def __init__(self, activity: AgentActivityState):
        super().__init__()
        self._activity = activity

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, LLMFullResponseStartFrame):
            self._activity.llm_active = True
        elif isinstance(frame, LLMFullResponseEndFrame):
            self._activity.llm_active = False
        elif isinstance(frame, BotStartedSpeakingFrame):
            self._activity.bot_speaking = True
        elif isinstance(frame, BotStoppedSpeakingFrame):
            self._activity.bot_speaking = False
        elif isinstance(frame, InterruptionFrame):
            self._activity.clear()
        await self.push_frame(frame, direction)


class BargeInGateProcessor(FrameProcessor):
    """Gate transcripts while agent is busy; classify noise / genuine / uncertain."""

    def __init__(
        self,
        call_id: str,
        *,
        activity: AgentActivityState | None = None,
        stats: BargeInStats | None = None,
    ):
        super().__init__()
        self._call_id = call_id
        self._activity = activity or AgentActivityState()
        self.stats = stats or BargeInStats()
        self._vad_started_at: float | None = None
        self._last_duration_ms: float | None = None

    @property
    def activity(self) -> AgentActivityState:
        return self._activity

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)

        # Busy markers may arrive upstream from transport output.
        if isinstance(frame, BotStartedSpeakingFrame):
            self._activity.bot_speaking = True
            await self.push_frame(frame, direction)
            return
        if isinstance(frame, BotStoppedSpeakingFrame):
            self._activity.bot_speaking = False
            await self.push_frame(frame, direction)
            return
        if isinstance(frame, InterruptionFrame):
            self._activity.clear()
            await self.push_frame(frame, direction)
            return

        if direction != FrameDirection.DOWNSTREAM:
            await self.push_frame(frame, direction)
            return

        busy = self._activity.busy

        if isinstance(frame, VADUserStartedSpeakingFrame):
            self._vad_started_at = time.monotonic()
            self._last_duration_ms = None
            if busy:
                # Don't let aggregator start a turn / auto-path while we decide.
                return
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, VADUserStoppedSpeakingFrame):
            if self._vad_started_at is not None:
                self._last_duration_ms = (time.monotonic() - self._vad_started_at) * 1000.0
            self._vad_started_at = None
            if busy:
                return
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, TranscriptionFrame) and frame.text:
            if not busy:
                await self.push_frame(frame, direction)
                return
            duration_ms = self._last_duration_ms
            if duration_ms is None and self._vad_started_at is not None:
                duration_ms = (time.monotonic() - self._vad_started_at) * 1000.0
            decision = classify_barge_in(frame.text, duration_ms=duration_ms)
            await self._handle_busy_transcript(frame, decision, duration_ms)
            return

        await self.push_frame(frame, direction)

    async def _handle_busy_transcript(
        self,
        frame: TranscriptionFrame,
        decision: BargeDecision,
        duration_ms: float | None,
    ) -> None:
        text = (frame.text or "").strip()
        logger.info(
            "barge_in_gate call_id={} decision={} duration_ms={} text={!r}",
            self._call_id,
            decision.value,
            round(duration_ms, 1) if duration_ms is not None else None,
            text[:120],
        )
        if decision == BargeDecision.NOISE:
            self.stats.barge_in_noise += 1
            return

        if decision == BargeDecision.UNCERTAIN:
            self.stats.barge_in_uncertain += 1
            await self.broadcast_interruption()
            self._activity.clear()
            # Defer check-in so InterruptionFrame can drain TTS/LLM queues first;
            # pushing TTSSpeakFrame in the same tick often yields silence only.
            self.create_task(self._emit_check_in())
            return

        # genuine
        self.stats.barge_in_genuine += 1
        await self.broadcast_interruption()
        self._activity.clear()
        # Copy fields — re-emit after interrupt drain so the turn isn't dropped.
        self.create_task(
            self._emit_genuine_turn(
                text=frame.text,
                user_id=str(getattr(frame, "user_id", "") or ""),
                timestamp=str(getattr(frame, "timestamp", "") or ""),
                language=getattr(frame, "language", None),
            )
        )

    async def _emit_check_in(self) -> None:
        await asyncio.sleep(0.15)
        phrase = barge_check_in_phrase()
        logger.info(
            "barge_in_check_in call_id={} text={!r}",
            self._call_id,
            phrase[:120],
        )
        await self.push_frame(
            TTSSpeakFrame(text=phrase, append_to_context=False),
            FrameDirection.DOWNSTREAM,
        )

    async def _emit_genuine_turn(
        self,
        *,
        text: str,
        user_id: str,
        timestamp: str,
        language: Any = None,
    ) -> None:
        await asyncio.sleep(0.15)
        await self.push_frame(VADUserStartedSpeakingFrame(), FrameDirection.DOWNSTREAM)
        await self.push_frame(
            TranscriptionFrame(
                text=text,
                user_id=user_id,
                timestamp=timestamp,
                language=language,
            ),
            FrameDirection.DOWNSTREAM,
        )
        await self.push_frame(VADUserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
