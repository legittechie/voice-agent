"""Per-turn Redis session capture (Stage A): every user/assistant utterance."""

from __future__ import annotations

from loguru import logger

from pipecat.frames.frames import Frame, TranscriptionFrame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from voice_agent.memory_session import append_turn


class SessionTurnCapture(FrameProcessor):
    """Append each finalized user transcript to Redis for the caller phone."""

    def __init__(self, call_id: str, caller_from: str = ""):
        super().__init__()
        self._call_id = call_id
        self._caller_from = caller_from

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, TranscriptionFrame) and frame.text and self._caller_from:
            try:
                append_turn(self._caller_from, "user", frame.text)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "session_turn_append_failed call_id={} role=user err={}",
                    self._call_id,
                    exc,
                )
        await self.push_frame(frame, direction)
