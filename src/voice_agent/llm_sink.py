"""LLM text logger + optional grounding guard before TTS."""

from __future__ import annotations

import time
from collections.abc import Callable

from loguru import logger

from pipecat.frames.frames import (
    Frame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from voice_agent.llm_graph import ToolStats, guard_ungrounded_scheme_reply


class LLMTextSink(FrameProcessor):
    """Pass-through logger for Groq token stream (no audio until TTS).

    When ``tool_stats`` is set and a scheme turn needs FAQ grounding, buffers
    text tokens until response end, then optionally replaces ungrounded
    digit/scheme claims with an honest miss line before TTS sees them.
    """

    def __init__(
        self,
        call_id: str,
        *,
        on_reply: Callable[[str], None] | None = None,
        tool_stats: ToolStats | None = None,
    ):
        super().__init__()
        self._call_id = call_id
        self._on_reply = on_reply
        self._tool_stats = tool_stats
        self._buf: list[str] = []
        self._started_at: float | None = None
        self._ttft_ms: float | None = None
        self._replies = 0
        self.last_reply: str = ""
        self._buffer_for_guard = False

    @property
    def llm_stats(self) -> dict:
        return {
            "llm_replies": self._replies,
            "llm_last_ttft_ms": self._ttft_ms or 0.0,
        }

    def _should_buffer(self) -> bool:
        stats = self._tool_stats
        if stats is None:
            return False
        return bool(stats.must_lookup_faq and not stats.faq_ok_this_turn)

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)

        if isinstance(frame, LLMFullResponseStartFrame):
            self._buf = []
            self._started_at = time.monotonic()
            self._ttft_ms = None
            self._buffer_for_guard = self._should_buffer()
            logger.info("llm_response_start call_id={}", self._call_id)
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, LLMTextFrame) and frame.text:
            if self._started_at is not None and self._ttft_ms is None:
                self._ttft_ms = (time.monotonic() - self._started_at) * 1000.0
                logger.info(
                    "llm_ttft call_id={} ttft_ms={:.0f}",
                    self._call_id,
                    self._ttft_ms,
                )
            self._buf.append(frame.text)
            if self._buffer_for_guard:
                # Hold tokens until End so we can replace ungrounded claims.
                return
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, LLMFullResponseEndFrame):
            text = "".join(self._buf).strip()
            overridden = False
            if self._tool_stats is not None:
                text, overridden = guard_ungrounded_scheme_reply(
                    text,
                    must_lookup_faq=self._tool_stats.must_lookup_faq,
                    faq_ok_this_turn=self._tool_stats.faq_ok_this_turn,
                )
                if overridden:
                    self._tool_stats.faq_grounding_overrides += 1
                    self._tool_stats.faq_failure_class = "grounding"
                    logger.warning(
                        "faq_grounding_override call_id={} failure_class=grounding",
                        self._call_id,
                    )
            if self._buffer_for_guard and text:
                await self.push_frame(LLMTextFrame(text=text), direction)

            self._replies += 1
            self.last_reply = text
            logger.info(
                "llm_reply call_id={} reply={} ttft_ms={:.0f} grounded_override={} text={!r}",
                self._call_id,
                self._replies,
                self._ttft_ms or 0.0,
                overridden,
                text,
            )
            if text and self._on_reply is not None:
                try:
                    self._on_reply(text)
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "llm_reply_hook_failed call_id={} err={}",
                        self._call_id,
                        exc,
                    )
            self._buf = []
            self._started_at = None
            self._buffer_for_guard = False
            await self.push_frame(frame, direction)
            return

        await self.push_frame(frame, direction)
