"""Track A ASR: Pipecat SegmentedSTT → local whisper.cpp HTTP /inference."""

from __future__ import annotations

import asyncio
import json
import os
import time
from collections.abc import AsyncGenerator
from typing import Any

import aiohttp
from loguru import logger

from pipecat.frames.frames import ErrorFrame, Frame, TranscriptionFrame, TTSSpeakFrame
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.stt_service import SegmentedSTTService
from pipecat.utils.time import time_now_iso8601

from voice_agent.reliability import asr_soft_timeout_s, filler_phrase


def require_whisper_cpp_config() -> tuple[str, str, float]:
    """Fail closed when Track A whisper.cpp settings are missing/invalid."""
    backend = os.getenv("ASR_BACKEND", "whisper_cpp").strip().lower() or "whisper_cpp"
    if backend != "whisper_cpp":
        raise RuntimeError(
            f"Unsupported ASR_BACKEND={backend!r} for Track A. "
            "Use ASR_BACKEND=whisper_cpp (Runpod is Track B Phase 8a)."
        )
    base = os.getenv("WHISPER_CPP_URL", "http://127.0.0.1:8080").strip().rstrip("/")
    if not base:
        raise RuntimeError("WHISPER_CPP_URL must be set (e.g. http://127.0.0.1:8080).")
    language = os.getenv("WHISPER_CPP_LANGUAGE", "auto").strip() or "auto"
    timeout_s = float(os.getenv("WHISPER_CPP_TIMEOUT_S", "60").strip() or "60")
    model_path = os.getenv("WHISPER_CPP_MODEL_PATH", "").strip()
    if model_path.endswith(".en.bin"):
        raise RuntimeError(
            f"WHISPER_CPP_MODEL_PATH looks English-only ({model_path}). "
            "Download a multilingual ggml model (no .en) for Hinglish."
        )
    return base, language, timeout_s


class WhisperCppSTTService(SegmentedSTTService):
    """Send each VAD speech segment as WAV to whisper.cpp /inference."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        language: str | None = None,
        timeout_s: float | None = None,
        call_id: str = "unknown",
        sample_rate: int | None = None,
        **kwargs,
    ):
        super().__init__(sample_rate=sample_rate, **kwargs)
        cfg_url, cfg_lang, cfg_timeout = require_whisper_cpp_config()
        self._base_url = (base_url or cfg_url).rstrip("/")
        self._language = language or cfg_lang
        self._timeout = aiohttp.ClientTimeout(total=timeout_s or cfg_timeout)
        self._call_id = call_id
        self._session: aiohttp.ClientSession | None = None
        self._asr_segments = 0
        self._asr_latency_total_ms = 0.0
        self._inflight = 0
        self._closing = False
        self._filler_soft_timeout_s = asr_soft_timeout_s()
        self._filler_phrase = filler_phrase()
        self._filler_emitted = 0

    @property
    def asr_stats(self) -> dict[str, Any]:
        return {
            "asr_backend": "whisper_cpp",
            "asr_segments": self._asr_segments,
            "asr_latency_total_ms": self._asr_latency_total_ms,
            "asr_latency_avg_ms": (
                self._asr_latency_total_ms / self._asr_segments if self._asr_segments else 0.0
            ),
            "asr_filler_emitted": self._filler_emitted,
        }

    async def _emit_filler_after_timeout(self, segment_no: int) -> None:
        """Push a short filler if this segment hasn't returned within soft timeout."""
        try:
            await asyncio.sleep(max(0.5, self._filler_soft_timeout_s))
        except asyncio.CancelledError:
            return
        if self._closing or not self._filler_phrase:
            return
        try:
            await self.push_frame(
                TTSSpeakFrame(text=self._filler_phrase, append_to_context=False),
                FrameDirection.DOWNSTREAM,
            )
            self._filler_emitted += 1
            logger.info(
                "asr_filler_emitted call_id={} segment={} after_s={:.1f} text={!r}",
                self._call_id,
                segment_no,
                self._filler_soft_timeout_s,
                self._filler_phrase[:80],
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "asr_filler_push_failed call_id={} err={}", self._call_id, exc
            )

    async def _session_get(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(timeout=self._timeout)
        return self._session

    async def cleanup(self):
        """Drain in-flight /inference before closing the HTTP session.

        Closing mid-request aborts whisper.cpp ("failed to decode" /
        "client disconnected") and drops the last transcript.
        """
        self._closing = True
        drain_s = float(os.getenv("WHISPER_CPP_DRAIN_S", "20").strip() or "20")
        deadline = time.monotonic() + max(0.0, drain_s)
        while self._inflight > 0 and time.monotonic() < deadline:
            await asyncio.sleep(0.05)
        if self._inflight > 0:
            logger.warning(
                "whisper_cpp_drain_timeout call_id={} inflight={} drain_s={}",
                self._call_id,
                self._inflight,
                drain_s,
            )
        if self._session and not self._session.closed:
            await self._session.close()
        await super().cleanup()

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
        if not audio:
            return

        url = f"{self._base_url}/inference"
        self._inflight += 1
        form = aiohttp.FormData()
        form.add_field(
            "file",
            audio,
            filename="segment.wav",
            content_type="audio/wav",
        )
        form.add_field("response_format", "json")
        form.add_field("language", self._language)
        form.add_field("temperature", "0.0")

        started = time.monotonic()
        payload: Any = None
        segment_no = self._asr_segments + 1
        filler_task = asyncio.create_task(self._emit_filler_after_timeout(segment_no))
        try:
            await self.start_processing_metrics()
            session = await self._session_get()
            async with session.post(url, data=form) as resp:
                body_text = await resp.text()
                if resp.status >= 400:
                    logger.error(
                        "whisper_cpp_http_error call_id={} status={} body={}",
                        self._call_id,
                        resp.status,
                        body_text[:500],
                    )
                    yield ErrorFrame(
                        error=f"whisper.cpp HTTP {resp.status}: {body_text[:200]}"
                    )
                    return
                payload = json.loads(body_text)
        except Exception as exc:
            if self._closing and isinstance(
                exc,
                (
                    aiohttp.ServerDisconnectedError,
                    aiohttp.ClientConnectionError,
                    asyncio.CancelledError,
                ),
            ):
                logger.info(
                    "whisper_cpp_aborted_on_hangup call_id={} err={}",
                    self._call_id,
                    exc,
                )
                return
            logger.error(
                "whisper_cpp_request_failed call_id={} err={}",
                self._call_id,
                exc,
            )
            yield ErrorFrame(error=f"whisper.cpp request failed: {exc}")
            return
        finally:
            self._inflight = max(0, self._inflight - 1)
            if not filler_task.done():
                filler_task.cancel()
            await self.stop_processing_metrics()

        latency_ms = (time.monotonic() - started) * 1000.0
        text = ""
        if isinstance(payload, dict):
            text = str(payload.get("text") or "").strip()
        elif isinstance(payload, str):
            text = payload.strip()

        self._asr_segments += 1
        self._asr_latency_total_ms += latency_ms
        logger.info(
            "asr_done call_id={} backend=whisper_cpp segment={} latency_ms={:.0f} text={!r}",
            self._call_id,
            self._asr_segments,
            latency_ms,
            text,
        )

        # Skip whisper placeholder tokens
        if text and text.strip("[]").upper() != "BLANK_AUDIO":
            yield TranscriptionFrame(text, self._user_id, time_now_iso8601(), result=payload)
