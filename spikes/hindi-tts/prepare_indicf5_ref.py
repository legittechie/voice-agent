#!/usr/bin/env python3
"""Prepare a clean IndicF5 reference clip (model input @ 24 kHz mono).

IndicF5 zero-shot quality tracks the reference. Do NOT use a noisy/mismatched
sample for rural Hindi scoring.

Usage:
  # After you place a clean Hindi recording (any common rate) at e.g. ref/raw_hi.wav
  # and write matching Devanagari transcript to ref/raw_hi.txt:
  python prepare_indicf5_ref.py --wav ref/raw_hi.wav --text-file ref/raw_hi.txt

  # Or pass text inline:
  python prepare_indicf5_ref.py --wav /path/to/clean_hi.wav \\
      --text "नमस्ते, मैं सरकारी योजनाओं के बारे में बात कर रहा हूँ।"

Writes ref/ref.wav (24 kHz mono PCM) + ref/ref.txt + ref/ref_source.txt.
Then: python generate_indicf5.py && python render_pstn_preview.py
and listen ONLY under out/pstn_8k/.
"""

from __future__ import annotations

import argparse
import sys
import wave
from pathlib import Path

import numpy as np

SPIKE_DIR = Path(__file__).resolve().parent
REF_DIR = SPIKE_DIR / "ref"
TARGET_SR = 24000  # IndicF5 / Vocos native; PSTN preview is a later step


def _read_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        nch = wf.getnchannels()
        sw = wf.getsampwidth()
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    if sw != 2:
        raise SystemExit(f"expected 16-bit PCM WAV: {path}")
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if nch > 1:
        pcm = pcm.reshape(-1, nch).mean(axis=1)
    return pcm, int(sr)


def _write_wav(path: Path, samples: np.ndarray, sample_rate: int) -> None:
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
    duration = len(x) / float(src_sr)
    n_out = max(1, int(round(duration * dst_sr)))
    t_src = np.linspace(0.0, duration, num=len(x), endpoint=False)
    t_dst = np.linspace(0.0, duration, num=n_out, endpoint=False)
    return np.interp(t_dst, t_src, x).astype(np.float32)


def _trim_silence(x: np.ndarray, sr: int, thresh: float = 0.02) -> np.ndarray:
    if len(x) == 0:
        return x
    abs_x = np.abs(x)
    mask = abs_x > thresh
    if not np.any(mask):
        return x
    idx = np.where(mask)[0]
    pad = int(0.05 * sr)
    start = max(0, int(idx[0]) - pad)
    end = min(len(x), int(idx[-1]) + pad)
    return x[start:end]


def _peak_normalize(x: np.ndarray, peak: float = 0.9) -> np.ndarray:
    m = float(np.max(np.abs(x))) if len(x) else 0.0
    if m < 1e-6:
        return x
    return (x * (peak / m)).astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--wav", type=Path, required=True, help="Clean Hindi WAV (16-bit PCM)")
    ap.add_argument("--text", type=str, default="", help="Matching transcript (Devanagari preferred)")
    ap.add_argument("--text-file", type=Path, default=None, help="Transcript file (UTF-8)")
    args = ap.parse_args()

    if not args.wav.exists():
        print(f"ERROR: missing {args.wav}", file=sys.stderr)
        return 2
    text = args.text.strip()
    if args.text_file is not None:
        text = args.text_file.read_text(encoding="utf-8").strip()
    if not text:
        print("ERROR: provide --text or --text-file with matching transcript", file=sys.stderr)
        return 2

    audio, sr = _read_wav(args.wav)
    audio = _resample_linear(audio, sr, TARGET_SR)
    audio = _trim_silence(audio, TARGET_SR)
    audio = _peak_normalize(audio)
    dur = len(audio) / float(TARGET_SR)
    if dur < 2.0 or dur > 12.0:
        print(
            f"WARN: ref duration {dur:.1f}s — IndicF5 prefers ~3–10s clean speech",
            file=sys.stderr,
        )

    REF_DIR.mkdir(parents=True, exist_ok=True)
    out_wav = REF_DIR / "ref.wav"
    out_txt = REF_DIR / "ref.txt"
    _write_wav(out_wav, audio, TARGET_SR)
    out_txt.write_text(text + "\n", encoding="utf-8")
    (REF_DIR / "ref_source.txt").write_text(
        f"source_wav={args.wav.resolve()}\nsource_sr={sr}\n"
        f"prepared_sr={TARGET_SR}\nduration_s={dur:.3f}\n"
        "note=24kHz for IndicF5 model input; listen via render_pstn_preview.py @ 8kHz\n",
        encoding="utf-8",
    )
    print(f"ok wrote {out_wav} ({TARGET_SR} Hz, {dur:.2f}s) and {out_txt}")
    print("Next: python generate_indicf5.py && python render_pstn_preview.py")
    print("Then afplay ONLY out/pstn_8k/... for SCORECARD")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
