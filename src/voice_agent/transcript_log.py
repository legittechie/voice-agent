"""Log TranscriptionFrame text for Phase 2a observability."""

from __future__ import annotations

from loguru import logger

from pipecat.frames.frames import Frame, TranscriptionFrame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor


class TranscriptLogger(FrameProcessor):
    """Pass-through logger for finalized ASR transcripts."""

    def __init__(self, call_id: str):
        super().__init__()
        self._call_id = call_id

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, TranscriptionFrame) and frame.text:
            logger.info(
                "transcript call_id={} text={!r}",
                self._call_id,
                frame.text,
            )
        await self.push_frame(frame, direction)
