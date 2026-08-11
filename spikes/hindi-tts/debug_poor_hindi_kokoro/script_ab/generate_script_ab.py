#!/usr/bin/env python3
"""Offline A/B: Devanagari FAQ vs Latin Hinglish (romanised Hindi) for Kokoro.

Writes native + PSTN-fair (8 kHz μ-law round-trip) WAVs under this directory.

  # from repo root
  .venv/bin/python spikes/hindi-tts/debug_poor_hindi_kokoro/script_ab/generate_script_ab.py
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
import wave
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PROBE_DIR = SCRIPT_DIR.parent
SPIKE_DIR = PROBE_DIR.parent
REPO_ROOT = SPIKE_DIR.parents[1]
OUT_NATIVE = SCRIPT_DIR / "native"
OUT_PSTN = SCRIPT_DIR / "pstn_8k"
METRICS = SCRIPT_DIR / "metrics.jsonl"
TARGET_SR = 8000

sys.path.insert(0, str(REPO_ROOT / "src"))

from voice_agent.tts_kokoro import (  # noqa: E402
    DEFAULT_EN_LANG,
    DEFAULT_EN_VOICE,
    DEFAULT_HI_LANG,
    DEFAULT_HI_VOICE,
    ensure_nltk_punkt,
    pick_voice_lang,
)

KOKORO_CACHE = Path.home() / ".cache" / "pipecat" / "kokoro-onnx"
DEFAULT_MODEL = KOKORO_CACHE / "kokoro-v1.0.onnx"
DEFAULT_VOICES = KOKORO_CACHE / "voices-v1.0.bin"


def _write_wav(path: Path, samples: np.ndarray, sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    audio = np.asarray(samples, dtype=np.float32)
    clipped = np.clip(audio, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm.tobytes())


def _read_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        nch = wf.getnchannels()
        sw = wf.getsampwidth()
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    if sw != 2:
        raise SystemExit(f"expected 16-bit PCM: {path}")
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if nch > 1:
        pcm = pcm.reshape(-1, nch).mean(axis=1)
    return pcm, int(sr)


def _resample_linear(x: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr:
        return x.astype(np.float32)
    if len(x) == 0:
        return x.astype(np.float32)
    duration = len(x) / float(src_sr)
    n_out = max(1, int(round(duration * dst_sr)))
    t_src = np.linspace(0.0, duration, num=len(x), endpoint=False)
    t_dst = np.linspace(0.0, duration, num=n_out, endpoint=False)
    return np.interp(t_dst, t_src, x).astype(np.float32)


def _mulaw_encode(x: np.ndarray, mu: float = 255.0) -> np.ndarray:
    x = np.clip(x, -1.0, 1.0)
    return np.sign(x) * np.log1p(mu * np.abs(x)) / math.log1p(mu)


def _mulaw_decode(y: np.ndarray, mu: float = 255.0) -> np.ndarray:
    return np.sign(y) * (1.0 / mu) * (np.expm1(np.abs(y) * math.log1p(mu)))


def _to_pstn(samples: np.ndarray, src_sr: int) -> np.ndarray:
    x8 = _resample_linear(samples, src_sr, TARGET_SR)
    return _mulaw_decode(_mulaw_encode(x8)).astype(np.float32)


def _load_texts() -> tuple[str, str]:
    dev = (PROBE_DIR / "FIXED_SENTENCE.txt").read_text(encoding="utf-8").strip()
    lat = (PROBE_DIR / "FIXED_SENTENCE_LATIN.txt").read_text(encoding="utf-8").strip()
    return dev, lat


def main() -> int:
    ensure_nltk_punkt()
    model_path = Path(os.getenv("KOKORO_MODEL_PATH", "") or DEFAULT_MODEL)
    voices_path = Path(os.getenv("KOKORO_VOICES_PATH", "") or DEFAULT_VOICES)
    if not model_path.exists() or not voices_path.exists():
        raise SystemExit(
            f"Kokoro model files missing.\n  model={model_path}\n  voices={voices_path}"
        )

    from kokoro_onnx import Kokoro

    hi_voice = os.getenv("KOKORO_VOICE_HI", DEFAULT_HI_VOICE).strip() or DEFAULT_HI_VOICE
    en_voice = os.getenv("KOKORO_VOICE_EN", DEFAULT_EN_VOICE).strip() or DEFAULT_EN_VOICE
    hi_lang = os.getenv("KOKORO_LANG_HI", DEFAULT_HI_LANG).strip() or DEFAULT_HI_LANG
    en_lang = os.getenv("KOKORO_LANG_EN", DEFAULT_EN_LANG).strip() or DEFAULT_EN_LANG

    dev_text, lat_text = _load_texts()
    jobs: list[tuple[str, str, str, str, str]] = []

    v, lang, reason = pick_voice_lang(
        dev_text, hi_voice=hi_voice, en_voice=en_voice, hi_lang=hi_lang, en_lang=en_lang
    )
    jobs.append(("devanagari", dev_text, v, lang, reason))

    v, lang, reason = pick_voice_lang(
        lat_text, hi_voice=hi_voice, en_voice=en_voice, hi_lang=hi_lang, en_lang=en_lang
    )
    jobs.append(("latin_hinglish_prod", lat_text, v, lang, reason))
    jobs.append(
        ("latin_hinglish_force_hi", lat_text, hi_voice, hi_lang, "forced_hi_on_latin")
    )

    print(f"script_ab model={model_path}")
    kokoro = Kokoro(str(model_path), str(voices_path))
    OUT_NATIVE.mkdir(parents=True, exist_ok=True)
    OUT_PSTN.mkdir(parents=True, exist_ok=True)
    if METRICS.exists():
        METRICS.unlink()

    for line_id, text, voice, lang, reason in jobs:
        t0 = time.perf_counter()
        samples, sample_rate = kokoro.create(text, voice=voice, lang=lang, speed=1.0)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        audio = np.asarray(samples, dtype=np.float32)
        audio_s = float(len(audio) / sample_rate) if sample_rate else 0.0
        native_path = OUT_NATIVE / f"{line_id}.wav"
        _write_wav(native_path, audio, int(sample_rate))
        pstn = _to_pstn(audio, int(sample_rate))
        pstn_path = OUT_PSTN / f"{line_id}.wav"
        _write_wav(pstn_path, pstn, TARGET_SR)
        row = {
            "id": line_id,
            "voice": voice,
            "lang": lang,
            "reason": reason,
            "wall_ms": round(wall_ms, 1),
            "audio_s": round(audio_s, 3),
            "sample_rate": int(sample_rate),
            "text": text,
            "native": str(native_path.relative_to(SCRIPT_DIR)),
            "pstn_8k": str(pstn_path.relative_to(SCRIPT_DIR)),
        }
        with METRICS.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(
            f"  ok id={line_id} voice={voice} lang={lang} reason={reason} "
            f"wall_ms={row['wall_ms']} audio_s={row['audio_s']}"
        )

    print(f"done metrics={METRICS}")
    print(f"listen: afplay {OUT_PSTN}/devanagari.wav")
    print(f"listen: afplay {OUT_PSTN}/latin_hinglish_prod.wav")
    print(f"listen: afplay {OUT_PSTN}/latin_hinglish_force_hi.wav")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
