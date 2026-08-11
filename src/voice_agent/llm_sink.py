"""LLM text logger + optional grounding guard before TTS."""

from __future__ import annotations

import re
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

from voice_agent.llm_graph import (
    HONEST_MISS_LINE,
    ToolStats,
    execute_text_embedded_lookup_faq,
    guard_ungrounded_scheme_reply,
)
from voice_agent.tts_normalize import strip_tool_call_text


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
        # Always buffer when FAQ tools are wired — Llama often streams
        # ``lookup_faq{...}`` / ``<function=...>`` mid-utterance; late buffering
        # still leaks prefixes like ``lookup_f`` into TTS.
        return self._tool_stats is not None

    def _sanitize_spoken(self, text: str) -> str:
        t = (text or "").strip()
        # Drop leaked tool-call prefixes / fragments.
        t = re.sub(
            r"(?is)^(?:<)?(?:function\s*=\s*)?lookup_f(?:aq)?[^\w\u0900-\u097F]*",
            "",
            t,
        ).strip()
        t = re.sub(r"(?is)<function\b[^>]*>.*$", "", t).strip()
        return t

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
            faq_payload = None
            if self._tool_stats is not None:
                text, faq_payload = execute_text_embedded_lookup_faq(
                    text,
                    call_id=self._call_id,
                    stats=self._tool_stats,
                )
                if faq_payload is not None and faq_payload.get("status") == "miss":
                    text = HONEST_MISS_LINE
                    overridden = True
                    self._tool_stats.faq_grounding_overrides += 1
                    self._tool_stats.faq_failure_class = "retrieval"
                    logger.warning(
                        "faq_text_tool_miss call_id={} failure_class=retrieval",
                        self._call_id,
                    )
                elif (
                    faq_payload is not None
                    and faq_payload.get("status") == "ok"
                    and (faq_payload.get("answer") or "").strip()
                ):
                    # Prefer grounded FAQ answer over invented prose around the markup.
                    text = str(faq_payload.get("answer") or "").strip()
                else:
                    text, _ = strip_tool_call_text(text)
                    text = text.strip()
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
            else:
                text, _ = strip_tool_call_text(text)
                text = text.strip()

            text = self._sanitize_spoken(text)
            # Never speak tool-call residue or emoji-only junk.
            if re.fullmatch(r"[\s😂🤣😆😁😄.]*", text or ""):
                text = ""

            if self._buffer_for_guard and text:
                await self.push_frame(LLMTextFrame(text=text), direction)
            elif overridden and text:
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
            # #region agent log
            try:
                import json as _json, time as _time
                _stats = self._tool_stats
                _low = (text or "").lower()
                with open(
                    "/Users/dhananjayarya/Research/voice-agent/.cursor/debug-fe7702.log",
                    "a",
                    encoding="utf-8",
                ) as _f:
                    _f.write(
                        _json.dumps(
                            {
                                "sessionId": "fe7702",
                                "runId": "post-fix",
                                "hypothesisId": "F,G",
                                "location": "llm_sink.py:llm_reply",
                                "message": "spoken reply after FAQ turn",
                                "data": {
                                    "call_id": self._call_id,
                                    "reply_n": self._replies,
                                    "grounded_override": overridden,
                                    "must_lookup_faq": bool(
                                        _stats.must_lookup_faq if _stats else False
                                    ),
                                    "faq_ok_this_turn": bool(
                                        _stats.faq_ok_this_turn if _stats else False
                                    ),
                                    "faq_doc_path": (
                                        _stats.faq_path if _stats else ""
                                    ),
                                    "faq_lex": (
                                        _stats.faq_lex_score if _stats else 0.0
                                    ),
                                    "faq_sem": (
                                        _stats.faq_sem_score if _stats else 0.0
                                    ),
                                    "faq_overall": (
                                        _stats.faq_overall if _stats else 0.0
                                    ),
                                    "text_tool_status": (
                                        (faq_payload or {}).get("status")
                                        if faq_payload
                                        else None
                                    ),
                                    "mentions_ayushman": (
                                        "आयुष्मान" in (text or "")
                                        or "ayushman" in _low
                                        or "pm-jay" in _low
                                        or "पीएम-जे" in (text or "")
                                    ),
                                    "mentions_pmkisan": (
                                        "पीएम-किसान" in (text or "")
                                        or "pm-kisan" in _low
                                        or "pmkisan" in _low
                                    ),
                                    "text": (text or "")[:200],
                                },
                                "timestamp": int(_time.time() * 1000),
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
            except Exception:
                pass
            # #endregion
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
