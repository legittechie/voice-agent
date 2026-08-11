"""Convert inbound mic audio into playable outbound frames for Phase 1 echo."""

from __future__ import annotations

from pipecat.frames.frames import Frame, InputAudioRawFrame, OutputAudioRawFrame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor


class EchoProcessor(FrameProcessor):
    """Mirror InputAudioRawFrame as OutputAudioRawFrame.

    Pipecat's output transport only writes OutputAudioRawFrame. Input audio is a
    SystemFrame, so piping it straight to transport.output() never reaches Plivo
    playAudio — the call stays up, VAD fires, but the handset hears silence.
    """

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)

        if isinstance(frame, InputAudioRawFrame) and direction == FrameDirection.DOWNSTREAM:
            # Keep the input frame for metrics; emit OutputAudioRawFrame for Plivo.
            await self.push_frame(frame, direction)
            await self.push_frame(
                OutputAudioRawFrame(
                    audio=frame.audio,
                    sample_rate=frame.sample_rate,
                    num_channels=frame.num_channels,
                ),
                direction,
            )
            return

        await self.push_frame(frame, direction)
