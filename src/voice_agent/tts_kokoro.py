"""Track A Phase 4a — local Kokoro TTS (kokoro-onnx via Pipecat)."""

from __future__ import annotations

import os
import re
import time
from collections.abc import AsyncGenerator
from pathlib import Path

from loguru import logger

from pipecat.frames.frames import Frame, TTSAudioRawFrame
from pipecat.services.kokoro.tts import KokoroTTSService
from pipecat.transcriptions.language import Language

DEFAULT_TTS_BACKEND = "kokoro"
DEFAULT_HI_VOICE = "hf_alpha"
DEFAULT_EN_VOICE = "af_heart"
DEFAULT_HI_LANG = "hi"
DEFAULT_EN_LANG = "en-us"

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_NLTK_READY = False


def _nltk_data_dir() -> Path:
    """Prefer project-local data so Kokoro/misaki find punkt_tab reliably."""
    override = os.getenv("NLTK_DATA", "").strip()
    if override:
        return Path(override).expanduser()
    # voice_agent/ → src/ → repo root → data/nltk_data
    return Path(__file__).resolve().parents[2] / "data" / "nltk_data"


def _download_nltk_zip(resource: str, data_dir: Path) -> bool:
    """Fetch an NLTK data zip via certifi SSL (system Python often lacks certs)."""
    import ssl
    import urllib.request
    import zipfile
    from io import BytesIO

    try:
        import certifi
    except ImportError:
        certifi = None  # type: ignore[assignment]

    url = (
        "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/"
        f"tokenizers/{resource}.zip"
    )
    ctx = (
        ssl.create_default_context(cafile=certifi.where())
        if certifi is not None
        else ssl.create_default_context()
    )
    try:
        with urllib.request.urlopen(url, context=ctx, timeout=120) as resp:
            blob = resp.read()
    except Exception as exc:  # noqa: BLE001
        logger.warning("nltk_zip_download_failed resource={} err={}", resource, exc)
        return False

    tokenizers = data_dir / "tokenizers"
    tokenizers.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(BytesIO(blob)) as zf:
        zf.extractall(tokenizers)
    return (tokenizers / resource).exists()


def ensure_nltk_punkt() -> Path:
    """Download NLTK punkt_tab (Kokoro sentence split) if missing. Idempotent."""
    global _NLTK_READY
    if _NLTK_READY:
        return _nltk_data_dir()

    import nltk

    data_dir = _nltk_data_dir()
    data_dir.mkdir(parents=True, exist_ok=True)
    data_dir_str = str(data_dir)
    if data_dir_str not in nltk.data.path:
        nltk.data.path.insert(0, data_dir_str)

    try:
        nltk.data.find("tokenizers/punkt_tab")
        _NLTK_READY = True
        logger.info("nltk_punkt_ready path={}", data_dir_str)
        return data_dir
    except LookupError:
        pass

    logger.info("nltk_punkt_download starting resource=punkt_tab dir={}", data_dir_str)
    # Prefer certifi-backed zip fetch — macOS python.org builds often fail
    # nltk.download() with CERTIFICATE_VERIFY_FAILED.
    ok = _download_nltk_zip("punkt_tab", data_dir)
    if not ok:
        # Last resort: stock downloader (works when system certs are fine).
        ok = bool(nltk.download("punkt_tab", download_dir=data_dir_str, quiet=True))
    if not ok:
        ok = _download_nltk_zip("punkt", data_dir) or bool(
            nltk.download("punkt", download_dir=data_dir_str, quiet=True)
        )
    if not ok:
        raise RuntimeError(
            "Failed to download NLTK punkt_tab (required by Kokoro TTS). "
            "Check network/SSL, then retry bot startup."
        )
    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        nltk.data.find("tokenizers/punkt")
    _NLTK_READY = True
    logger.info("nltk_punkt_ready path={} downloaded=1", data_dir_str)
    return data_dir


def require_kokoro_config() -> tuple[str, str, str, str, str]:
    """Return (backend, hi_voice, en_voice, hi_lang, en_lang). Fail closed if not kokoro."""
    backend = (
        os.getenv("TTS_BACKEND", DEFAULT_TTS_BACKEND).strip().lower() or DEFAULT_TTS_BACKEND
    )
    if backend != "kokoro":
        raise RuntimeError(
            f"TTS_BACKEND={backend!r} is not supported in Track A Phase 4a. "
            "Use TTS_BACKEND=kokoro (XTTS is Track B Phase 8b)."
        )
    hi_voice = os.getenv("KOKORO_VOICE_HI", DEFAULT_HI_VOICE).strip() or DEFAULT_HI_VOICE
    en_voice = os.getenv("KOKORO_VOICE_EN", DEFAULT_EN_VOICE).strip() or DEFAULT_EN_VOICE
    hi_lang = os.getenv("KOKORO_LANG_HI", DEFAULT_HI_LANG).strip() or DEFAULT_HI_LANG
    en_lang = os.getenv("KOKORO_LANG_EN", DEFAULT_EN_LANG).strip() or DEFAULT_EN_LANG
    ensure_nltk_punkt()
    return backend, hi_voice, en_voice, hi_lang, en_lang


def pick_voice_lang(
    text: str,
    *,
    hi_voice: str,
    en_voice: str,
    hi_lang: str,
    en_lang: str,
) -> tuple[str, str, str]:
    """Pick Kokoro voice/lang for a spoken chunk (Hinglish-aware).

    Returns (voice, lang, reason). Prefer Hindi when Devanagari is present or
    scripts are mixed; English voice for Latin-only clauses.
    """
    dev = len(_DEVANAGARI_RE.findall(text))
    lat = len(_LATIN_RE.findall(text))
    if dev == 0 and lat == 0:
        return hi_voice, hi_lang, "empty_default_hi"
    if dev > 0 and lat > 0:
        return hi_voice, hi_lang, "mixed_hinglish"
    if dev > 0:
        return hi_voice, hi_lang, "devanagari"
    return en_voice, en_lang, "latin"


class HinglishKokoroTTSService(KokoroTTSService):
    """Kokoro TTS with per-utterance Hindi/English voice switching + logs."""

    def __init__(
        self,
        *,
        call_id: str,
        hi_voice: str = DEFAULT_HI_VOICE,
        en_voice: str = DEFAULT_EN_VOICE,
        hi_lang: str = DEFAULT_HI_LANG,
        en_lang: str = DEFAULT_EN_LANG,
        model_path: str | None = None,
        voices_path: str | None = None,
    ):
        super().__init__(
            model_path=model_path,
            voices_path=voices_path,
            settings=KokoroTTSService.Settings(
                voice=hi_voice,
                language=Language.HI if hi_lang == "hi" else hi_lang,
            ),
        )
        self._call_id = call_id
        self._hi_voice = hi_voice
        self._en_voice = en_voice
        self._hi_lang = hi_lang
        self._en_lang = en_lang
        self._utterances = 0
        self._audio_bytes = 0
        self._last_ttfb_ms: float | None = None
        self._utt_started: float | None = None

    @property
    def tts_stats(self) -> dict:
        return {
            "tts_backend": "kokoro",
            "tts_utterances": self._utterances,
            "tts_audio_bytes": self._audio_bytes,
            "tts_last_ttfb_ms": self._last_ttfb_ms or 0.0,
        }

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        voice, lang, reason = pick_voice_lang(
            text,
            hi_voice=self._hi_voice,
            en_voice=self._en_voice,
            hi_lang=self._hi_lang,
            en_lang=self._en_lang,
        )
        self._settings.voice = voice
        self._settings.language = lang
        self._utt_started = time.monotonic()
        self._last_ttfb_ms = None
        logger.info(
            "tts_start call_id={} backend=kokoro voice={} lang={} reason={} text={!r}",
            self._call_id,
            voice,
            lang,
            reason,
            text[:160],
        )
        async for frame in super().run_tts(text, context_id):
            if isinstance(frame, TTSAudioRawFrame) and frame.audio:
                if self._utt_started is not None and self._last_ttfb_ms is None:
                    self._last_ttfb_ms = (time.monotonic() - self._utt_started) * 1000.0
                    logger.info(
                        "tts_ttfb call_id={} ttfb_ms={:.0f} voice={} lang={}",
                        self._call_id,
                        self._last_ttfb_ms,
                        voice,
                        lang,
                    )
                self._audio_bytes += len(frame.audio)
            yield frame
        self._utterances += 1
        logger.info(
            "tts_done call_id={} utterance={} voice={} lang={} audio_bytes={} ttfb_ms={:.0f}",
            self._call_id,
            self._utterances,
            voice,
            lang,
            self._audio_bytes,
            self._last_ttfb_ms or 0.0,
        )


def build_kokoro_tts(call_id: str) -> HinglishKokoroTTSService:
    """Construct Kokoro TTS from env; models auto-download on first use."""
    backend, hi_voice, en_voice, hi_lang, en_lang = require_kokoro_config()
    model_path = os.getenv("KOKORO_MODEL_PATH", "").strip() or None
    voices_path = os.getenv("KOKORO_VOICES_PATH", "").strip() or None
    if model_path and not Path(model_path).exists():
        raise RuntimeError(f"KOKORO_MODEL_PATH does not exist: {model_path}")
    if voices_path and not Path(voices_path).exists():
        raise RuntimeError(f"KOKORO_VOICES_PATH does not exist: {voices_path}")
    logger.info(
        "kokoro_config call_id={} backend={} hi_voice={} en_voice={} hi_lang={} en_lang={}",
        call_id,
        backend,
        hi_voice,
        en_voice,
        hi_lang,
        en_lang,
    )
    return HinglishKokoroTTSService(
        call_id=call_id,
        hi_voice=hi_voice,
        en_voice=en_voice,
        hi_lang=hi_lang,
        en_lang=en_lang,
        model_path=model_path,
        voices_path=voices_path,
    )
