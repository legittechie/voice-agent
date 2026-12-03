#!/usr/bin/env python3
"""Generate Indic Parler-TTS WAVs for the frozen Hindi TTS scorecard (S2b).

Run inside spikes/hindi-tts/.venv-s2b only (not project .venv, not IndicF5 .venv):

  cd spikes/hindi-tts && source .venv-s2b/bin/activate
  # Accept https://huggingface.co/ai4bharat/indic-parler-tts if gated
  export HF_TOKEN=...   # optional if already cached / ungated for your account
  python generate_parler.py
  # Resume only missing lines (keeps existing WAVs):
  #   PARLER_SKIP_EXISTING=1 python generate_parler.py

Speaker description locked to Hindi female **Divya** (model card named speaker).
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
import torch

SPIKE_DIR = Path(__file__).resolve().parent
SCORECARD = SPIKE_DIR / "scorecard.json"
OUT_DIR = SPIKE_DIR / "out" / "parler"
METRICS = OUT_DIR / "metrics.jsonl"
REPO_ID = "ai4bharat/indic-parler-tts"
# Named Hindi female speaker from Indic Parler model card.
DESCRIPTION = (
    "Divya's voice is monotone yet slightly fast in delivery, with a very close "
    "recording that almost has no background noise."
)


def _load_scorecard() -> list[dict]:
    data = json.loads(SCORECARD.read_text(encoding="utf-8"))
    lines = data.get("lines") or []
    if len(lines) != 4:
        raise SystemExit(f"Expected 4 frozen scorecard lines, got {len(lines)}")
    return lines


def _append_metric(row: dict) -> None:
    with METRICS.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Resume mode: keep existing WAVs + append metrics (do not wipe progress).
    skip_existing = os.getenv("PARLER_SKIP_EXISTING", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )
    if METRICS.exists() and not skip_existing:
        METRICS.unlink()

    token = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN") or None
    offline = os.getenv("HF_HUB_OFFLINE", "").strip().lower() in ("1", "true", "yes")
    device = _device()
    print(
        f"parler_spike repo={REPO_ID} device={device} offline={offline} "
        f"skip_existing={skip_existing}"
    )

    try:
        from parler_tts import ParlerTTSForConditionalGeneration
        from transformers import AutoTokenizer
    except ImportError as exc:
        print(
            f"ERROR: missing parler_tts/transformers ({exc}). "
            "Use .venv-s2b + requirements-s2b.txt",
            file=sys.stderr,
        )
        return 2

    load_kw: dict = {}
    if token:
        load_kw["token"] = token
    if offline:
        load_kw["local_files_only"] = True

    t_load = time.perf_counter()
    try:
        model = ParlerTTSForConditionalGeneration.from_pretrained(REPO_ID, **load_kw).to(
            device
        )
        tokenizer = AutoTokenizer.from_pretrained(REPO_ID, **load_kw)
        description_tokenizer = AutoTokenizer.from_pretrained(
            model.config.text_encoder._name_or_path, **load_kw
        )
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: model load failed: {exc}", file=sys.stderr)
        traceback.print_exc()
        _append_metric(
            {
                "model": "parler",
                "id": "_load",
                "error": f"{type(exc).__name__}: {exc}",
                "hint": "Accept HF gating for ai4bharat/indic-parler-tts + HF_TOKEN",
            }
        )
        return 1
    print(f"model_loaded_ms={(time.perf_counter() - t_load) * 1000:.0f}")

    sample_rate = int(model.config.sampling_rate)
    desc_ids = description_tokenizer(DESCRIPTION, return_tensors="pt").input_ids.to(
        device
    )

    ok = 0
    skipped = 0
    for line in _load_scorecard():
        line_id = line["id"]
        text = line["text"]
        out_wav = OUT_DIR / f"{line_id}.wav"
        row: dict = {
            "model": "parler",
            "id": line_id,
            "description": DESCRIPTION,
            "sample_rate": sample_rate,
            "wav": str(out_wav.relative_to(SPIKE_DIR)),
            "device": device,
            "error": None,
        }
        if skip_existing and out_wav.is_file() and out_wav.stat().st_size > 0:
            skipped += 1
            ok += 1
            row["skipped"] = True
            row["bytes"] = out_wav.stat().st_size
            print(f"  skip id={line_id} (exists bytes={row['bytes']})")
            _append_metric(row)
            continue
        t0 = time.perf_counter()
        try:
            prompt_ids = tokenizer(text, return_tensors="pt").input_ids.to(device)
            with torch.inference_mode():
                generation = model.generate(
                    input_ids=desc_ids, prompt_input_ids=prompt_ids
                )
            audio_arr = generation.cpu().numpy().squeeze().astype(np.float32)
            wall_ms = (time.perf_counter() - t0) * 1000.0
            audio_s = float(len(audio_arr) / sample_rate) if sample_rate else 0.0
            rtf = (wall_ms / 1000.0) / audio_s if audio_s > 0 else None
            sf.write(str(out_wav), audio_arr, sample_rate)
            row.update(
                {
                    "wall_ms": round(wall_ms, 1),
                    "audio_s": round(audio_s, 3),
                    "rtf": None if rtf is None else round(float(rtf), 3),
                }
            )
            ok += 1
            print(
                f"  ok id={line_id} wall_ms={row['wall_ms']} "
                f"audio_s={row['audio_s']} rtf={row['rtf']}"
            )
        except Exception as exc:  # noqa: BLE001
            row["wall_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
            row["error"] = f"{type(exc).__name__}: {exc}"
            print(f"  FAIL id={line_id} err={row['error']}", file=sys.stderr)
            traceback.print_exc()
        _append_metric(row)

    print(f"done ok={ok}/4 skipped={skipped} metrics={METRICS}")
    return 0 if ok == 4 else 1


if __name__ == "__main__":
    raise SystemExit(main())
