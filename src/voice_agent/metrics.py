"""Per-call VAD / ASR / LLM / TTS / transport metrics."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from loguru import logger

from pipecat.frames.frames import (
    Frame,
    InputAudioRawFrame,
    OutputAudioRawFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor


@dataclass
class CallMetrics:
    """In-memory counters for a single Plivo call."""

    call_id: str
    connected_at: float = field(default_factory=time.monotonic)
    speech_segments: int = 0
    last_speech_start: float | None = None
    total_speech_ms: float = 0.0
    audio_frames_in: int = 0
    audio_frames_out: int = 0
    last_audio_log_at: float = field(default_factory=time.monotonic)
    asr_backend: str = ""
    asr_segments: int = 0
    asr_latency_total_ms: float = 0.0
    asr_latency_avg_ms: float = 0.0
    llm_backend: str = ""
    llm_model: str = ""
    llm_replies: int = 0
    llm_last_ttft_ms: float = 0.0
    langgraph_turns: int = 0
    tts_backend: str = ""
    tts_utterances: int = 0
    tts_audio_bytes: int = 0
    tts_last_ttfb_ms: float = 0.0
    retrieval_last_ms: float = 0.0
    memory_backend: str = ""
    memory_faq_calls: int = 0
    memory_caller_calls: int = 0
    memory_faq_hits: int = 0
    memory_caller_hits: int = 0
    memory_mem0_write_errors: int = 0
    memory_pii_skipped: int = 0
    faq_path: str = ""
    faq_lex_score: float = 0.0
    faq_sem_score: float = 0.0
    faq_overall: float = 0.0
    faq_failure_class: str = ""
    faq_grounding_overrides: int = 0
    barge_in_noise: int = 0
    barge_in_genuine: int = 0
    barge_in_uncertain: int = 0

    def on_speech_start(self) -> None:
        self.last_speech_start = time.monotonic()
        logger.info(
            "vad_start call_id={} segment={}",
            self.call_id,
            self.speech_segments + 1,
        )

    def on_speech_stop(self) -> None:
        now = time.monotonic()
        duration_ms = 0.0
        if self.last_speech_start is not None:
            duration_ms = (now - self.last_speech_start) * 1000.0
            self.total_speech_ms += duration_ms
        self.speech_segments += 1
        self.last_speech_start = None
        logger.info(
            "vad_stop call_id={} segment={} duration_ms={:.0f} total_speech_ms={:.0f}",
            self.call_id,
            self.speech_segments,
            duration_ms,
            self.total_speech_ms,
        )

    def on_audio_frame_in(self) -> None:
        self.audio_frames_in += 1
        self._maybe_log_audio_flow()

    def on_audio_frame_out(self) -> None:
        self.audio_frames_out += 1
        self._maybe_log_audio_flow()

    def _maybe_log_audio_flow(self) -> None:
        now = time.monotonic()
        if now - self.last_audio_log_at >= 5.0:
            elapsed = now - self.connected_at
            logger.info(
                "audio_flow call_id={} frames_in={} frames_out={} elapsed_s={:.1f} segments={}",
                self.call_id,
                self.audio_frames_in,
                self.audio_frames_out,
                elapsed,
                self.speech_segments,
            )
            self.last_audio_log_at = now

    def merge_asr(self, stats: dict[str, Any]) -> None:
        self.asr_backend = str(stats.get("asr_backend") or "")
        self.asr_segments = int(stats.get("asr_segments") or 0)
        self.asr_latency_total_ms = float(stats.get("asr_latency_total_ms") or 0.0)
        self.asr_latency_avg_ms = float(stats.get("asr_latency_avg_ms") or 0.0)

    def merge_llm(self, stats: dict[str, Any]) -> None:
        self.llm_backend = str(stats.get("llm_backend") or "")
        self.llm_model = str(stats.get("llm_model") or "")
        self.llm_replies = int(stats.get("llm_replies") or 0)
        self.llm_last_ttft_ms = float(stats.get("llm_last_ttft_ms") or 0.0)
        self.langgraph_turns = int(stats.get("langgraph_turns") or 0)

    def merge_tts(self, stats: dict[str, Any]) -> None:
        self.tts_backend = str(stats.get("tts_backend") or "")
        self.tts_utterances = int(stats.get("tts_utterances") or 0)
        self.tts_audio_bytes = int(stats.get("tts_audio_bytes") or 0)
        self.tts_last_ttfb_ms = float(stats.get("tts_last_ttfb_ms") or 0.0)

    def merge_memory(self, stats: dict[str, Any]) -> None:
        self.memory_backend = str(stats.get("memory_backend") or "")
        self.memory_faq_calls = int(stats.get("memory_faq_calls") or 0)
        self.memory_caller_calls = int(stats.get("memory_caller_calls") or 0)
        self.memory_faq_hits = int(stats.get("memory_faq_hits") or 0)
        self.memory_caller_hits = int(stats.get("memory_caller_hits") or 0)
        self.memory_mem0_write_errors = int(stats.get("memory_mem0_write_errors") or 0)
        self.memory_pii_skipped = int(stats.get("memory_pii_skipped") or 0)
        self.faq_path = str(stats.get("faq_path") or "")
        self.faq_lex_score = float(stats.get("faq_lex_score") or 0.0)
        self.faq_sem_score = float(stats.get("faq_sem_score") or 0.0)
        self.faq_overall = float(stats.get("faq_overall") or 0.0)
        self.faq_failure_class = str(stats.get("faq_failure_class") or "")
        self.faq_grounding_overrides = int(stats.get("faq_grounding_overrides") or 0)
        self.retrieval_last_ms = float(stats.get("retrieval_last_ms") or 0.0)

    def merge_barge_in(self, stats: dict[str, Any]) -> None:
        self.barge_in_noise = int(stats.get("barge_in_noise") or 0)
        self.barge_in_genuine = int(stats.get("barge_in_genuine") or 0)
        self.barge_in_uncertain = int(stats.get("barge_in_uncertain") or 0)

    def summary(self) -> None:
        elapsed_ms = (time.monotonic() - self.connected_at) * 1000.0
        logger.info(
            "call_summary call_id={} elapsed_ms={:.0f} segments={} "
            "total_speech_ms={:.0f} frames_in={} frames_out={} "
            "ASR_BACKEND={} asr_segments={} asr_latency_ms={:.0f} "
            "retrieval_ms={:.0f} "
            "LLM_BACKEND={} llm_model={} llm_replies={} llm_ttft_ms={:.0f} "
            "langgraph_turns={} TTS_BACKEND={} tts_utterances={} "
            "tts_ttfb_ms={:.0f} tts_audio_bytes={} MEMORY_BACKEND={} "
            "memory_faq_calls={} memory_caller_calls={} "
            "memory_mem0_write_errors={} memory_pii_skipped={} "
            "faq_path={} faq_lex_score={:.3f} faq_sem_score={:.3f} "
            "faq_overall={:.3f} faq_failure_class={} faq_grounding_overrides={} "
            "barge_in_noise={} barge_in_genuine={} barge_in_uncertain={}",
            self.call_id,
            elapsed_ms,
            self.speech_segments,
            self.total_speech_ms,
            self.audio_frames_in,
            self.audio_frames_out,
            self.asr_backend or "-",
            self.asr_segments,
            self.asr_latency_avg_ms,
            self.retrieval_last_ms,
            self.llm_backend or "-",
            self.llm_model or "-",
            self.llm_replies,
            self.llm_last_ttft_ms,
            self.langgraph_turns,
            self.tts_backend or "-",
            self.tts_utterances,
            self.tts_last_ttfb_ms,
            self.tts_audio_bytes,
            self.memory_backend or "-",
            self.memory_faq_calls,
            self.memory_caller_calls,
            self.memory_mem0_write_errors,
            self.memory_pii_skipped,
            self.faq_path or "-",
            self.faq_lex_score,
            self.faq_sem_score,
            self.faq_overall,
            self.faq_failure_class or "-",
            self.faq_grounding_overrides,
            self.barge_in_noise,
            self.barge_in_genuine,
            self.barge_in_uncertain,
        )


class VADMetricsProcessor(FrameProcessor):
    """Logs VAD segment boundaries and rough audio-flow heartbeats.

    Uses ``_call_stats`` — not FrameProcessor's reserved ``_metrics``.
    """

    def __init__(self, call_id: str):
        super().__init__()
        self._call_stats = CallMetrics(call_id=call_id)

    @property
    def call_stats(self) -> CallMetrics:
        return self._call_stats

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)

        if isinstance(frame, VADUserStartedSpeakingFrame):
            self._call_stats.on_speech_start()
        elif isinstance(frame, VADUserStoppedSpeakingFrame):
            self._call_stats.on_speech_stop()
        elif isinstance(frame, InputAudioRawFrame):
            self._call_stats.on_audio_frame_in()
        elif isinstance(frame, OutputAudioRawFrame):
            self._call_stats.on_audio_frame_out()

        await self.push_frame(frame, direction)
