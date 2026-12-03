#!/usr/bin/env python3
"""Generate Hindi fine-tuned XTTS WAVs for the frozen scorecard (S2b).

Default checkpoint: Abhinay45/XTTS-Hindi-finetuned (Coqui XTTS v2 Hindi FT).
Speaker reference: spikes/hindi-tts/ref/ref.wav (clean Hindi clip already prepared).

  cd spikes/hindi-tts && source .venv-s2b/bin/activate
  python generate_xtts_hindi.py

Override:
  XTTS_MODEL_DIR=...  # local dir with model.pth + config.json
  XTTS_SPEAKER_WAV=ref/ref.wav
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
OUT_DIR = SPIKE_DIR / "out" / "xtts_hindi"
METRICS = OUT_DIR / "metrics.jsonl"
DEFAULT_HF_REPO = "Abhinay45/XTTS-Hindi-finetuned"
# Prefer a Hindi female speaker clip shipped with the fine-tune; else spike ref.
DEFAULT_SPEAKER = SPIKE_DIR / "ref" / "ref.wav"


def _default_speaker() -> Path:
    override = os.getenv("XTTS_SPEAKER_WAV", "").strip()
    if override:
        return Path(override)
    try:
        from huggingface_hub import snapshot_download

        local = Path(snapshot_download(DEFAULT_HF_REPO, local_files_only=True))
    except Exception:
        try:
            from huggingface_hub import snapshot_download

            local = Path(snapshot_download(DEFAULT_HF_REPO))
        except Exception:
            return DEFAULT_SPEAKER
    for name in (
        "speakers-hi_train_hindifemale_01305.wav",
        "speakers-hi_multiLingual_049.wav",
        "speakers-hi_multiLingual_019.wav",
    ):
        cand = local / name
        if cand.exists():
            return cand
    return DEFAULT_SPEAKER


def _load_scorecard() -> list[dict]:
    data = json.loads(SCORECARD.read_text(encoding="utf-8"))
    lines = data.get("lines") or []
    if len(lines) != 4:
        raise SystemExit(f"Expected 4 frozen scorecard lines, got {len(lines)}")
    return lines


def _append_metric(row: dict) -> None:
    with METRICS.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _resolve_model(tts_api) -> object:
    """Load fine-tuned Hindi XTTS with explicit model.pth + config.json."""
    override = os.getenv("XTTS_MODEL_DIR", "").strip()
    if override:
        root = Path(override)
        print(f"xtts_load local_dir={root}")
        return tts_api(
            model_path=str(root / "model.pth"),
            config_path=str(root / "config.json"),
            gpu=False,
        )

    from huggingface_hub import snapshot_download

    token = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")
    local = Path(snapshot_download(DEFAULT_HF_REPO, token=token))
    model_pth = local / "model.pth"
    config = local / "config.json"
    if not model_pth.exists() or not config.exists():
        raise FileNotFoundError(f"missing model.pth/config.json under {local}")
    print(f"xtts_load hf_repo={DEFAULT_HF_REPO} local={local}")
    # Coqui expects model_path=directory (it joins model.pth internally).
    return tts_api(
        model_path=str(local),
        config_path=str(config),
        gpu=False,
    )


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if METRICS.exists():
        METRICS.unlink()

    speaker = _default_speaker()
    if not speaker.exists():
        print(
            f"ERROR: speaker ref missing: {speaker}\n"
            "Prepare via prepare_indicf5_ref.py or point XTTS_SPEAKER_WAV.",
            file=sys.stderr,
        )
        _append_metric({"model": "xtts_hindi", "id": "_ref", "error": "missing_speaker"})
        return 2

    try:
        from TTS.api import TTS
    except ImportError as exc:
        print(
            f"ERROR: Coqui TTS missing ({exc}). Use .venv-s2b + requirements-s2b.txt",
            file=sys.stderr,
        )
        return 2

    t_load = time.perf_counter()
    try:
        tts = _resolve_model(TTS)
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: xtts load failed: {exc}", file=sys.stderr)
        traceback.print_exc()
        _append_metric(
            {
                "model": "xtts_hindi",
                "id": "_load",
                "error": f"{type(exc).__name__}: {exc}",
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
            "model": "xtts_hindi",
            "id": line_id,
            "speaker_wav": str(speaker),
            "hf_repo": DEFAULT_HF_REPO,
            "sample_rate": sample_rate,
            "wav": str(out_wav.relative_to(SPIKE_DIR)),
            "error": None,
        }
        t0 = time.perf_counter()
        try:
            # language=hi for Hindi / Devanagari; mixed lines still request hi.
            wav = tts.tts(
                text=text,
                speaker_wav=str(speaker),
                language="hi",
            )
            arr = np.asarray(wav, dtype=np.float32).squeeze()
            wall_ms = (time.perf_counter() - t0) * 1000.0
            sr = sample_rate
            synth = getattr(tts, "synthesizer", None)
            if synth is not None and getattr(synth, "output_sample_rate", None):
                sr = int(synth.output_sample_rate)
            audio_s = float(len(arr) / sr) if sr else 0.0
            rtf = (wall_ms / 1000.0) / audio_s if audio_s > 0 else None
            sf.write(str(out_wav), arr, sr)
            row.update(
                {
                    "sample_rate": sr,
                    "wall_ms": round(wall_ms, 1),
                    "audio_s": round(audio_s, 3),
                    "rtf": None if rtf is None else round(float(rtf), 3),
                }
            )
            ok += 1
            print(
                f"  ok id={line_id} wall_ms={row['wall_ms']} "
                f"audio_s={row['audio_s']} rtf={row['rtf']} sr={sr}"
            )
        except Exception as exc:  # noqa: BLE001
            row["wall_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
            row["error"] = f"{type(exc).__name__}: {exc}"
            print(f"  FAIL id={line_id} err={row['error']}", file=sys.stderr)
            traceback.print_exc()
        _append_metric(row)

    print(f"done ok={ok}/4 metrics={METRICS}")
    return 0 if ok == 4 else 1


if __name__ == "__main__":
    raise SystemExit(main())
