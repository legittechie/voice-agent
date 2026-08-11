#!/usr/bin/env python3
"""Generate Kokoro baseline WAVs for the frozen Hindi TTS scorecard.

Use the **project** `.venv` (has kokoro-onnx). Does not touch the IndicF5 spike venv.

  .venv/bin/python spikes/hindi-tts/generate_kokoro_baseline.py
"""

from __future__ import annotations

import json
import os
import sys
import time
import wave
from pathlib import Path

import numpy as np

SPIKE_DIR = Path(__file__).resolve().parent
REPO_ROOT = SPIKE_DIR.parents[1]
SCORECARD = SPIKE_DIR / "scorecard.json"
OUT_DIR = SPIKE_DIR / "out" / "kokoro"
METRICS = OUT_DIR / "metrics.jsonl"

# Ensure project src is importable when run from repo root or elsewhere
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
    audio = np.asarray(samples, dtype=np.float32)
    clipped = np.clip(audio, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm.tobytes())


def _load_scorecard() -> list[dict]:
    data = json.loads(SCORECARD.read_text(encoding="utf-8"))
    lines = data.get("lines") or []
    if len(lines) != 4:
        raise SystemExit(f"Expected 4 frozen scorecard lines, got {len(lines)}")
    return lines


def main() -> int:
    ensure_nltk_punkt()
    model_path = Path(os.getenv("KOKORO_MODEL_PATH", "") or DEFAULT_MODEL)
    voices_path = Path(os.getenv("KOKORO_VOICES_PATH", "") or DEFAULT_VOICES)
    if not model_path.exists() or not voices_path.exists():
        raise SystemExit(
            f"Kokoro model files missing.\n  model={model_path}\n  voices={voices_path}\n"
            "Start the bot once (downloads cache) or set KOKORO_MODEL_PATH / KOKORO_VOICES_PATH."
        )

    from kokoro_onnx import Kokoro

    hi_voice = os.getenv("KOKORO_VOICE_HI", DEFAULT_HI_VOICE).strip() or DEFAULT_HI_VOICE
    en_voice = os.getenv("KOKORO_VOICE_EN", DEFAULT_EN_VOICE).strip() or DEFAULT_EN_VOICE
    hi_lang = os.getenv("KOKORO_LANG_HI", DEFAULT_HI_LANG).strip() or DEFAULT_HI_LANG
    en_lang = os.getenv("KOKORO_LANG_EN", DEFAULT_EN_LANG).strip() or DEFAULT_EN_LANG

    print(f"kokoro_baseline model={model_path} voices={voices_path}")
    kokoro = Kokoro(str(model_path), str(voices_path))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if METRICS.exists():
        METRICS.unlink()

    for line in _load_scorecard():
        line_id = line["id"]
        text = line["text"]
        voice, lang, reason = pick_voice_lang(
            text,
            hi_voice=hi_voice,
            en_voice=en_voice,
            hi_lang=hi_lang,
            en_lang=en_lang,
        )
        t0 = time.perf_counter()
        samples, sample_rate = kokoro.create(text, voice=voice, lang=lang, speed=1.0)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        audio = np.asarray(samples, dtype=np.float32)
        audio_s = float(len(audio) / sample_rate) if sample_rate else 0.0
        rtf = (wall_ms / 1000.0) / audio_s if audio_s > 0 else None
        out_wav = OUT_DIR / f"{line_id}.wav"
        _write_wav(out_wav, audio, int(sample_rate))
        row = {
            "model": "kokoro",
            "id": line_id,
            "voice": voice,
            "lang": lang,
            "reason": reason,
            "wall_ms": round(wall_ms, 1),
            "audio_s": round(audio_s, 3),
            "sample_rate": int(sample_rate),
            "rtf": None if rtf is None else round(rtf, 3),
            "wav": str(out_wav.relative_to(SPIKE_DIR)),
            "error": None,
        }
        with METRICS.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(
            f"  ok id={line_id} voice={voice} lang={lang} "
            f"wall_ms={row['wall_ms']} audio_s={row['audio_s']} rtf={row['rtf']}"
        )

    print(f"done metrics={METRICS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
