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
# Female defaults (Kokoro: h/a = Hindi/American, f = female): hf_alpha, af_heart.
# Male alternatives exist (hm_*, am_*) — do not swap unless product asks.
DEFAULT_HI_VOICE = "hf_alpha"
DEFAULT_EN_VOICE = "af_heart"
DEFAULT_HI_LANG = "hi"
DEFAULT_EN_LANG = "en-us"
# Kokoro create()/create_stream() multiplier; >1.0 speaks faster.
# Pipecat hardcodes speed=1.0 — we inject via a thin create_stream wrap.
DEFAULT_TTS_SPEED = 1.25
_TTS_SPEED_MIN = 0.5
_TTS_SPEED_MAX = 2.0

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


def resolve_tts_speed() -> float:
    """Kokoro speaking-rate multiplier from env (applies to all voices).

    Prefers ``TTS_SPEED``, then ``KOKORO_SPEED``, else ``DEFAULT_TTS_SPEED`` (1.25).
    Clamped to [0.5, 2.0].
    """
    raw = os.getenv("TTS_SPEED", "").strip() or os.getenv("KOKORO_SPEED", "").strip()
    if not raw:
        return DEFAULT_TTS_SPEED
    try:
        speed = float(raw)
    except ValueError:
        logger.warning(
            "tts_speed_invalid value={!r}; using default={}",
            raw,
            DEFAULT_TTS_SPEED,
        )
        return DEFAULT_TTS_SPEED
    if speed < _TTS_SPEED_MIN or speed > _TTS_SPEED_MAX:
        clamped = min(_TTS_SPEED_MAX, max(_TTS_SPEED_MIN, speed))
        logger.warning(
            "tts_speed_clamped raw={} clamped={}",
            speed,
            clamped,
        )
        return clamped
    return speed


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


def _char_script(ch: str) -> str:
    """Return hi | en | neutral for one character."""
    o = ord(ch)
    if 0x0900 <= o <= 0x097F:
        return "hi"
    if ("A" <= ch <= "Z") or ("a" <= ch <= "z"):
        return "en"
    return "neutral"


def split_script_segments(text: str) -> list[tuple[str, str]]:
    """Split mixed text into (script, substring) runs for per-voice TTS.

    ``script`` is ``hi`` (Devanagari) or ``en`` (Latin letters). Neutrals
    (spaces, punctuation, ASCII digits, currency) inherit the nearest letter
    script so loanwords like ``PM-Kisan`` / ``OTP`` use English voice while
    surrounding Hindi uses Hindi voice.
    """
    s = text or ""
    if not s.strip():
        return []
    raw = [_char_script(ch) for ch in s]
    n = len(s)
    resolved: list[str] = []
    for i, cls in enumerate(raw):
        if cls != "neutral":
            resolved.append(cls)
            continue
        j = i - 1
        while j >= 0 and raw[j] == "neutral":
            j -= 1
        if j >= 0:
            resolved.append(raw[j])
            continue
        j = i + 1
        while j < n and raw[j] == "neutral":
            j += 1
        resolved.append(raw[j] if j < n else "en")

    segments: list[tuple[str, str]] = []
    cur = resolved[0]
    buf = [s[0]]
    for i in range(1, n):
        if resolved[i] == cur:
            buf.append(s[i])
            continue
        piece = "".join(buf)
        if piece.strip():
            segments.append((cur, piece))
        elif segments:
            prev_s, prev_t = segments[-1]
            segments[-1] = (prev_s, prev_t + piece)
        else:
            cur = resolved[i]
            buf = [*piece, s[i]]
            continue
        cur = resolved[i]
        buf = [s[i]]
    piece = "".join(buf)
    if piece.strip():
        segments.append((cur, piece))
    elif segments:
        prev_s, prev_t = segments[-1]
        segments[-1] = (prev_s, prev_t + piece)
    return segments


def script_split_enabled() -> bool:
    # Default off: Hindi mode uses full Devanagari + single hi voice.
    return os.getenv("TTS_SCRIPT_SPLIT", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def pick_voice_lang(
    text: str,
    *,
    hi_voice: str,
    en_voice: str,
    hi_lang: str,
    en_lang: str,
) -> tuple[str, str, str]:
    """Pick Kokoro voice/lang for a single-script chunk.

    Returns (voice, lang, reason). Mixed Devanagari+Latin is tagged
    ``mixed_hinglish`` here; ``run_tts`` splits those via ``split_script_segments``.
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
    """Kokoro TTS with session reply-language + Devanagari Hindi wire text."""

    def __init__(
        self,
        *,
        call_id: str,
        hi_voice: str = DEFAULT_HI_VOICE,
        en_voice: str = DEFAULT_EN_VOICE,
        hi_lang: str = DEFAULT_HI_LANG,
        en_lang: str = DEFAULT_EN_LANG,
        speed: float | None = None,
        model_path: str | None = None,
        voices_path: str | None = None,
        reply_language_ref: dict | None = None,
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
        self._speed = float(speed) if speed is not None else resolve_tts_speed()
        self._reply_language_ref = reply_language_ref if reply_language_ref is not None else {}
        self._utterances = 0
        self._audio_bytes = 0
        self._last_ttfb_ms: float | None = None
        self._utt_started: float | None = None
        # Pipecat KokoroTTSService.run_tts hardcodes speed=1.0; override both
        # entry points so Hindi + English (and script-split) share one rate.
        self._install_speed_override(self._speed)

    def _install_speed_override(self, speed: float) -> None:
        """Force kokoro-onnx create/create_stream to use ``speed``."""
        orig_stream = self._kokoro.create_stream
        orig_create = self._kokoro.create
        configured = float(speed)

        def create_stream(text, voice, speed=1.0, lang="en-us", **kwargs):  # noqa: ARG001
            return orig_stream(text, voice, speed=configured, lang=lang, **kwargs)

        def create(text, voice, speed=1.0, lang="en-us", **kwargs):  # noqa: ARG001
            return orig_create(text, voice, speed=configured, lang=lang, **kwargs)

        self._kokoro.create_stream = create_stream
        self._kokoro.create = create

    def _reply_language(self) -> str:
        lang = str(self._reply_language_ref.get("lang") or "hi").strip().lower()
        return "en" if lang.startswith("en") else "hi"

    @property
    def tts_stats(self) -> dict:
        return {
            "tts_backend": "kokoro",
            "tts_speed": self._speed,
            "tts_utterances": self._utterances,
            "tts_audio_bytes": self._audio_bytes,
            "tts_last_ttfb_ms": self._last_ttfb_ms or 0.0,
            "reply_language": self._reply_language(),
        }

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        from voice_agent.tts_normalize import normalize_tts_text_logged

        reply_lang = self._reply_language()
        text = normalize_tts_text_logged(
            text, call_id=self._call_id, reply_language=reply_lang
        )
        if not (text or "").strip():
            return

        # Hindi mode (default): one continuous hf_alpha/hi utterance — no loanword splits.
        # Script-split only when explicitly enabled AND reply language is English-mixed path.
        use_split = (
            reply_lang == "en"
            and script_split_enabled()
            and len(split_script_segments(text)) > 1
        )
        if not use_split:
            if reply_lang == "en" and re.search(r"[A-Za-z]", text):
                voice, lang = self._en_voice, self._en_lang
            elif reply_lang == "en" and _DEVANAGARI_RE.search(text):
                # Normalized to Devanagari (e.g. roman Hindi) — speak with Hindi voice.
                voice, lang = self._hi_voice, self._hi_lang
            else:
                voice, lang = self._hi_voice, self._hi_lang
            reason = f"reply_{reply_lang}"
            async for frame in self._run_tts_one(
                text, context_id, voice=voice, lang=lang, reason=reason
            ):
                yield frame
            return

        segments = split_script_segments(text)
        if len(segments) <= 1:
            voice, lang, reason = pick_voice_lang(
                text,
                hi_voice=self._hi_voice,
                en_voice=self._en_voice,
                hi_lang=self._hi_lang,
                en_lang=self._en_lang,
            )
            async for frame in self._run_tts_one(
                text, context_id, voice=voice, lang=lang, reason=reason
            ):
                yield frame
            return

        logger.info(
            "tts_script_split call_id={} parts={} preview={}",
            self._call_id,
            [(s, t[:40]) for s, t in segments],
            text[:120],
        )
        self._utt_started = time.monotonic()
        self._last_ttfb_ms = None
        _probe_pcm = bytearray()
        _probe_sr: int | None = None
        _probe_ch = 1
        from voice_agent.debug_poor_hindi_kokoro import (
            matches_fixed_sentence,
            probe_enabled,
            write_stage1,
        )

        _probe_this = probe_enabled() and matches_fixed_sentence(text)
        last_voice, last_lang = self._hi_voice, self._hi_lang
        for script, seg in segments:
            voice = self._hi_voice if script == "hi" else self._en_voice
            lang = self._hi_lang if script == "hi" else self._en_lang
            last_voice, last_lang = voice, lang
            reason = f"split_{script}"
            self._settings.voice = voice
            self._settings.language = lang
            logger.info(
                "tts_start call_id={} backend=kokoro voice={} lang={} reason={} text={!r}",
                self._call_id,
                voice,
                lang,
                reason,
                seg[:160],
            )
            async for frame in super().run_tts(seg, context_id):
                if isinstance(frame, TTSAudioRawFrame) and frame.audio:
                    if self._utt_started is not None and self._last_ttfb_ms is None:
                        self._last_ttfb_ms = (
                            time.monotonic() - self._utt_started
                        ) * 1000.0
                        logger.info(
                            "tts_ttfb call_id={} ttfb_ms={:.0f} voice={} lang={}",
                            self._call_id,
                            self._last_ttfb_ms,
                            voice,
                            lang,
                        )
                    self._audio_bytes += len(frame.audio)
                    if _probe_this:
                        _probe_pcm.extend(frame.audio)
                        _probe_sr = int(
                            getattr(frame, "sample_rate", 0) or _probe_sr or 0
                        )
                        _probe_ch = int(getattr(frame, "num_channels", 1) or 1)
                yield frame
        if _probe_this and _probe_pcm and _probe_sr:
            write_stage1(
                pcm=bytes(_probe_pcm),
                sample_rate=_probe_sr,
                num_channels=_probe_ch,
                voice=last_voice,
                lang=last_lang,
                text=text,
            )
        self._utterances += 1
        logger.info(
            "tts_done call_id={} utterance={} voice={} lang={} audio_bytes={} "
            "ttfb_ms={:.0f} reason=script_split",
            self._call_id,
            self._utterances,
            last_voice,
            last_lang,
            self._audio_bytes,
            self._last_ttfb_ms or 0.0,
        )

    async def _run_tts_one(
        self,
        text: str,
        context_id: str,
        *,
        voice: str,
        lang: str,
        reason: str,
    ) -> AsyncGenerator[Frame, None]:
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
        # #region debug_poor_hindi_kokoro stage1
        _probe_pcm = bytearray()
        _probe_sr: int | None = None
        _probe_ch = 1
        from voice_agent.debug_poor_hindi_kokoro import (  # local import: rare path
            matches_fixed_sentence,
            probe_enabled,
            write_stage1,
        )

        _probe_this = probe_enabled() and matches_fixed_sentence(text)
        # #endregion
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
                # #region debug_poor_hindi_kokoro stage1
                if _probe_this:
                    _probe_pcm.extend(frame.audio)
                    _probe_sr = int(getattr(frame, "sample_rate", 0) or _probe_sr or 0)
                    _probe_ch = int(getattr(frame, "num_channels", 1) or 1)
                # #endregion
            yield frame
        # #region debug_poor_hindi_kokoro stage1
        if _probe_this and _probe_pcm and _probe_sr:
            write_stage1(
                pcm=bytes(_probe_pcm),
                sample_rate=_probe_sr,
                num_channels=_probe_ch,
                voice=voice,
                lang=lang,
                text=text,
            )
        # #endregion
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


def build_kokoro_tts(
    call_id: str,
    *,
    reply_language_ref: dict | None = None,
) -> HinglishKokoroTTSService:
    """Construct Kokoro TTS from env; models auto-download on first use."""
    backend, hi_voice, en_voice, hi_lang, en_lang = require_kokoro_config()
    speed = resolve_tts_speed()
    model_path = os.getenv("KOKORO_MODEL_PATH", "").strip() or None
    voices_path = os.getenv("KOKORO_VOICES_PATH", "").strip() or None
    if model_path and not Path(model_path).exists():
        raise RuntimeError(f"KOKORO_MODEL_PATH does not exist: {model_path}")
    if voices_path and not Path(voices_path).exists():
        raise RuntimeError(f"KOKORO_VOICES_PATH does not exist: {voices_path}")
    logger.info(
        "kokoro_config call_id={} backend={} hi_voice={} en_voice={} "
        "hi_lang={} en_lang={} speed={}",
        call_id,
        backend,
        hi_voice,
        en_voice,
        hi_lang,
        en_lang,
        speed,
    )
    return HinglishKokoroTTSService(
        call_id=call_id,
        hi_voice=hi_voice,
        en_voice=en_voice,
        hi_lang=hi_lang,
        en_lang=en_lang,
        speed=speed,
        model_path=model_path,
        voices_path=voices_path,
        reply_language_ref=reply_language_ref,
    )
