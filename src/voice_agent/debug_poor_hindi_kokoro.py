"""Env-gated probe: Kokoro Stage1 vs Plivo μ-law Stage2 (debug_poor_hindi_kokoro).

Enable with DEBUG_POOR_HINDI_KOKORO=1. Optional DEBUG_POOR_HINDI_KOKORO_DIR.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import threading
import wave
from datetime import datetime, timezone
from pathlib import Path

from loguru import logger

# Scorecard devanagari_faq — must match spikes/.../FIXED_SENTENCE.txt
FIXED_SENTENCE = (
    "पीएम किसान योजना पात्र किसान परिवारों को हर चार महीने में दो हजार रुपये देती है, "
    "यानी साल में छह हजार रुपये।"
)

_PROBE_ROOT = (
    Path(__file__).resolve().parents[2]
    / "spikes"
    / "hindi-tts"
    / "debug_poor_hindi_kokoro"
)
_WS_RE = re.compile(r"\s+")

_lock = threading.Lock()
_run_dir: Path | None = None
_stage1_done = False
_stage2_ulaw = bytearray()
_stage2_finalized = False


def probe_enabled() -> bool:
    return os.getenv("DEBUG_POOR_HINDI_KOKORO", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def reset_probe_state_for_call() -> None:
    """Clear per-call dump state (bot process handles many dials)."""
    global _run_dir, _stage1_done, _stage2_ulaw, _stage2_finalized
    with _lock:
        _run_dir = None
        _stage1_done = False
        _stage2_ulaw = bytearray()
        _stage2_finalized = False


def normalize_probe_text(text: str) -> str:
    return _WS_RE.sub(" ", (text or "").strip())


def matches_fixed_sentence(text: str) -> bool:
    return normalize_probe_text(text) == normalize_probe_text(FIXED_SENTENCE)


def fixed_sentence() -> str:
    path = _PROBE_ROOT / "FIXED_SENTENCE.txt"
    if path.exists():
        return path.read_text(encoding="utf-8").strip()
    return FIXED_SENTENCE


def ensure_run_dir() -> Path | None:
    """Create/return active run directory when probe enabled."""
    global _run_dir
    if not probe_enabled():
        return None
    with _lock:
        if _run_dir is not None:
            return _run_dir
        override = os.getenv("DEBUG_POOR_HINDI_KOKORO_DIR", "").strip()
        if override:
            d = Path(override).expanduser().resolve()
        else:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            d = (_PROBE_ROOT / "runs" / stamp).resolve()
        d.mkdir(parents=True, exist_ok=True)
        template = _PROBE_ROOT / "SUMMARY.template.md"
        summary = d / "SUMMARY.md"
        if template.exists() and not summary.exists():
            shutil.copy2(template, summary)
        _run_dir = d
        logger.info("debug_poor_hindi_kokoro_run_dir path={}", d)
        return _run_dir


def _write_wav_s16le(path: Path, pcm: bytes, sample_rate: int, num_channels: int = 1) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(num_channels)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm)


def write_stage1(
    *,
    pcm: bytes,
    sample_rate: int,
    num_channels: int,
    voice: str,
    lang: str,
    text: str,
) -> Path | None:
    """Write Stage1 raw Kokoro WAV + meta. Returns run dir or None."""
    global _stage1_done
    if not probe_enabled() or _stage1_done:
        return None
    if not matches_fixed_sentence(text):
        return None
    run = ensure_run_dir()
    if run is None:
        return None
    with _lock:
        if _stage1_done:
            return run
        n_samples = len(pcm) // (2 * max(1, num_channels))
        duration_s = n_samples / float(sample_rate) if sample_rate else 0.0
        wav_path = run / "stage1_raw.wav"
        _write_wav_s16le(wav_path, pcm, sample_rate, num_channels)
        meta = {
            "stage": 1,
            "text_id": "devanagari_faq",
            "sample_rate": int(sample_rate),
            "num_channels": int(num_channels),
            "codec": "pcm_s16le",
            "duration_s": round(duration_s, 3),
            "byte_length": len(pcm),
            "voice": voice,
            "lang": lang,
            "text": normalize_probe_text(text),
        }
        (run / "stage1_meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        notes = run / "stage1_notes.md"
        if not notes.exists():
            notes.write_text(
                "# Stage 1 notes (raw Kokoro)\n\n"
                "Listen: `afplay stage1_raw.wav`\n\n"
                "Pronunciation / dialect:\n\n(fill)\n",
                encoding="utf-8",
            )
        _stage1_done = True
        logger.info(
            "debug_poor_hindi_kokoro_stage1 path={} sr={} dur_s={:.2f}",
            wav_path,
            sample_rate,
            duration_s,
        )
        return run


def append_stage2_ulaw(ulaw_bytes: bytes) -> None:
    if not probe_enabled() or not ulaw_bytes:
        return
    ensure_run_dir()
    with _lock:
        _stage2_ulaw.extend(ulaw_bytes)


def finalize_stage2(*, sample_rate: int = 8000) -> Path | None:
    """Decode accumulated μ-law to stage2_8k.wav + meta. Idempotent."""
    global _stage2_finalized
    if not probe_enabled():
        return None
    run = ensure_run_dir()
    if run is None:
        return None
    with _lock:
        if _stage2_finalized:
            return run
        ulaw = bytes(_stage2_ulaw)
        wire_path = run / "stage2_wire.ulaw"
        wire_path.write_bytes(ulaw)
        import audioop

        pcm = audioop.ulaw2lin(ulaw, 2) if ulaw else b""
        wav_path = run / "stage2_8k.wav"
        if pcm:
            _write_wav_s16le(wav_path, pcm, sample_rate, 1)
        duration_s = (len(pcm) // 2) / float(sample_rate) if sample_rate and pcm else 0.0
        meta = {
            "stage": 2,
            "sample_rate": int(sample_rate),
            "num_channels": 1,
            "codec": "mulaw",
            "byte_length_ulaw": len(ulaw),
            "duration_s": round(duration_s, 3),
            "wav": "stage2_8k.wav" if pcm else None,
        }
        (run / "stage2_meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        notes = run / "stage3_notes.md"
        if not notes.exists():
            notes.write_text(
                "# Stage 3 notes (handset)\n\n"
                "Compare live handset to `afplay stage2_8k.wav`.\n\n"
                "Same / different vs Stage 2:\n\n(fill)\n",
                encoding="utf-8",
            )
        _stage2_finalized = True
        logger.info(
            "debug_poor_hindi_kokoro_stage2 path={} ulaw_bytes={} dur_s={:.2f}",
            run,
            len(ulaw),
            duration_s,
        )
        return run
