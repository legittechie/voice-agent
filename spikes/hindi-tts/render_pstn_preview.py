#!/usr/bin/env python3
"""Render scorecard WAVs at Plivo PSTN rate for fair listening.

Live path ([bot.py](../../src/voice_agent/bot.py)): audio_out_sample_rate=8000,
Plivo Stream contentType audio/x-mulaw;rate=8000. Models may synthesize at
24 kHz; that is not what the caller hears. This script downsamples and applies
a μ-law encode/decode round-trip so A/B matches call bandwidth.

  # after generate_kokoro_baseline.py / generate_indicf5.py
  python render_pstn_preview.py

Listen ONLY to out/pstn_8k/{kokoro,indicf5}/*.wav for SCORECARD decisions.
"""

from __future__ import annotations

import json
import math
import sys
import wave
from pathlib import Path

import numpy as np

SPIKE_DIR = Path(__file__).resolve().parent
SCORECARD = SPIKE_DIR / "scorecard.json"
OUT_ROOT = SPIKE_DIR / "out"
PSTN_DIR = OUT_ROOT / "pstn_8k"
MODELS = ("kokoro", "indicf5", "parler", "xtts_hindi")
TARGET_SR = 8000


def _load_ids() -> list[str]:
    data = json.loads(SCORECARD.read_text(encoding="utf-8"))
    return [line["id"] for line in data["lines"]]


def _read_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        nch = wf.getnchannels()
        sw = wf.getsampwidth()
        sr = wf.getframerate()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)
    if sw != 2:
        raise SystemExit(f"expected 16-bit PCM: {path} sampwidth={sw}")
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if nch > 1:
        pcm = pcm.reshape(-1, nch).mean(axis=1)
    return pcm, int(sr)


def _write_wav(path: Path, samples: np.ndarray, sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(samples.astype(np.float32), -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm.tobytes())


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
    # Match Plivo μ-law path: encode then decode (lossy telephony shape)
    return _mulaw_decode(_mulaw_encode(x8)).astype(np.float32)


def main() -> int:
    ids = _load_ids()
    written = 0
    missing = 0
    for model in MODELS:
        src_dir = OUT_ROOT / model
        dst_dir = PSTN_DIR / model
        for line_id in ids:
            src = src_dir / f"{line_id}.wav"
            if not src.exists():
                print(f"skip missing {src}", file=sys.stderr)
                missing += 1
                continue
            audio, sr = _read_wav(src)
            pstn = _to_pstn(audio, sr)
            dst = dst_dir / f"{line_id}.wav"
            _write_wav(dst, pstn, TARGET_SR)
            written += 1
            print(f"  ok {model}/{line_id}.wav  {sr}Hz → {TARGET_SR}Hz μ-law roundtrip")
    print(f"done written={written} missing={missing} out={PSTN_DIR}")
    print("Listen with: afplay out/pstn_8k/kokoro/<id>.wav && afplay out/pstn_8k/indicf5/<id>.wav")
    return 0 if written else 1


if __name__ == "__main__":
    raise SystemExit(main())
