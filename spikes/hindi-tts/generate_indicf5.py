#!/usr/bin/env python3
"""Generate IndicF5 WAVs for the frozen Hindi TTS scorecard.

Run inside the **spike** `.venv` only (Python 3.10 recommended):

  cd spikes/hindi-tts && source .venv/bin/activate
  export HF_TOKEN=...
  python fetch_indicf5_ref.py   # once
  python generate_indicf5.py
"""

from __future__ import annotations

import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import soundfile as sf

SPIKE_DIR = Path(__file__).resolve().parent
SCORECARD = SPIKE_DIR / "scorecard.json"
REF_WAV = SPIKE_DIR / "ref" / "ref.wav"
REF_TXT = SPIKE_DIR / "ref" / "ref.txt"
OUT_DIR = SPIKE_DIR / "out" / "indicf5"
METRICS = OUT_DIR / "metrics.jsonl"
REPO_ID = "ai4bharat/IndicF5"


def _load_scorecard() -> list[dict]:
    data = json.loads(SCORECARD.read_text(encoding="utf-8"))
    lines = data.get("lines") or []
    if len(lines) != 4:
        raise SystemExit(f"Expected 4 frozen scorecard lines, got {len(lines)}")
    return lines


def _append_metric(row: dict) -> None:
    with METRICS.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> int:
    token = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if METRICS.exists():
        METRICS.unlink()

    if not REF_WAV.exists() or not REF_TXT.exists():
        print(
            f"ERROR: missing ref files.\n  {REF_WAV}\n  {REF_TXT}\n"
            "Run: python fetch_indicf5_ref.py",
            file=sys.stderr,
        )
        _append_metric(
            {
                "model": "indicf5",
                "id": "_ref",
                "error": "missing_ref",
                "hint": "python fetch_indicf5_ref.py",
            }
        )
        return 2

    offline = os.getenv("HF_HUB_OFFLINE", "").strip() in ("1", "true", "yes") or os.getenv(
        "TRANSFORMERS_OFFLINE", ""
    ).strip() in ("1", "true", "yes")
    if not token and not offline:
        print(
            "ERROR: HF_TOKEN not set. Accept https://huggingface.co/ai4bharat/IndicF5 "
            "then export HF_TOKEN=... (or HF_HUB_OFFLINE=1 with a local cache)",
            file=sys.stderr,
        )
        _append_metric(
            {
                "model": "indicf5",
                "id": "_auth",
                "error": "HF_TOKEN_not_set",
                "hint": "Accept gating + export HF_TOKEN; ref WAV may already be present via GitHub fallback",
            }
        )
        return 2
    if not token and offline:
        print("HF_TOKEN unset — using local_files_only offline cache")

    ref_text = REF_TXT.read_text(encoding="utf-8").strip()
    if not ref_text:
        print("ERROR: ref.txt is empty", file=sys.stderr)
        return 2

    try:
        from transformers import AutoModel
    except ImportError:
        print(
            "ERROR: transformers missing — activate spike .venv and "
            "pip install -r requirements-indicf5.txt",
            file=sys.stderr,
        )
        return 2

    print(f"loading {REPO_ID} (trust_remote_code=True)…")
    t_load = time.perf_counter()
    try:
        load_kw: dict = {"trust_remote_code": True}
        if token:
            load_kw["token"] = token
        if offline:
            load_kw["local_files_only"] = True
        model = AutoModel.from_pretrained(REPO_ID, **load_kw)
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: model load failed: {exc}", file=sys.stderr)
        traceback.print_exc()
        _append_metric(
            {
                "model": "indicf5",
                "id": "_load",
                "error": f"{type(exc).__name__}: {exc}",
                "hint": "HF gating, deps, or Apple Silicon OOM — rented GPU for TTS only if needed",
            }
        )
        return 1
    print(f"model_loaded_ms={(time.perf_counter() - t_load) * 1000:.0f}")

    sample_rate = 24000
    ok = 0
    for line in _load_scorecard():
        line_id = line["id"]
        text = line["text"]
        out_wav = OUT_DIR / f"{line_id}.wav"
        row: dict = {
            "model": "indicf5",
            "id": line_id,
            "ref_wav": str(REF_WAV.relative_to(SPIKE_DIR)),
            "sample_rate": sample_rate,
            "wav": str(out_wav.relative_to(SPIKE_DIR)),
            "error": None,
        }
        t0 = time.perf_counter()
        try:
            audio = model(
                text,
                ref_audio_path=str(REF_WAV),
                ref_text=ref_text,
            )
            wall_ms = (time.perf_counter() - t0) * 1000.0
            arr = np.asarray(audio, dtype=np.float32)
            if arr.ndim > 1:
                arr = arr.squeeze()
            audio_s = float(len(arr) / sample_rate) if sample_rate else 0.0
            rtf = (wall_ms / 1000.0) / audio_s if audio_s > 0 else None
            sf.write(str(out_wav), arr, sample_rate)
            row.update(
                {
                    "wall_ms": round(wall_ms, 1),
                    "audio_s": round(audio_s, 3),
                    "rtf": None if rtf is None else round(rtf, 3),
                }
            )
            ok += 1
            print(
                f"  ok id={line_id} wall_ms={row['wall_ms']} "
                f"audio_s={row['audio_s']} rtf={row['rtf']}"
            )
        except Exception as exc:  # noqa: BLE001
            wall_ms = (time.perf_counter() - t0) * 1000.0
            row["wall_ms"] = round(wall_ms, 1)
            row["error"] = f"{type(exc).__name__}: {exc}"
            print(f"  FAIL id={line_id} err={row['error']}", file=sys.stderr)
            traceback.print_exc()
        _append_metric(row)

    print(f"done ok={ok}/4 metrics={METRICS}")
    if ok == 0:
        print(
            "HINT: If OOM on Apple Silicon, record 'needs rented GPU for TTS only' "
            "in SCORECARD.md — do not start Runpod Whisper for this.",
            file=sys.stderr,
        )
        return 1
    return 0 if ok == 4 else 1


if __name__ == "__main__":
    raise SystemExit(main())
