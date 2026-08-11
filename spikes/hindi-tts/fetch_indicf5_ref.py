#!/usr/bin/env python3
"""Obtain IndicF5 reference prompt into ref/.

Order:
1. huggingface_hub download from ai4bharat/IndicF5 prompts/ (needs HF_TOKEN if gated)
2. Fallback: clone/copy GitHub AI4Bharat/IndicF5 prompts/PAN_F_HAPPY_00001.wav
   + README example Punjabi ref_text (official demo pairing).

  cd spikes/hindi-tts && source .venv/bin/activate
  python fetch_indicf5_ref.py
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

SPIKE_DIR = Path(__file__).resolve().parent
REF_DIR = SPIKE_DIR / "ref"
REPO_ID = "ai4bharat/IndicF5"
GITHUB_URL = "https://github.com/ai4bharat/IndicF5.git"
GITHUB_WAV = "prompts/PAN_F_HAPPY_00001.wav"
GITHUB_REF_TEXT = (
    "ਭਹੰਪੀ ਵਿੱਚ ਸਮਾਰਕਾਂ ਦੇ ਭਵਨ ਨਿਰਮਾਣ ਕਲਾ ਦੇ ਵੇਰਵੇ ਗੁੰਝਲਦਾਰ ਅਤੇ ਹੈਰਾਨ "
    "ਕਰਨ ਵਾਲੇ ਹਨ, ਜੋ ਮੈਨੂੰ ਖੁਸ਼ ਕਰਦੇ  ਹਨ।"
)

PREFERRED = (
    "prompts/HIN_F_HAPPY_00001.wav",
    "prompts/HIN_F_NEUTRAL_00001.wav",
    "prompts/PAN_F_HAPPY_00001.wav",
)


def _write_ref(wav_src: Path, text: str, source_note: str) -> None:
    REF_DIR.mkdir(parents=True, exist_ok=True)
    dest_wav = REF_DIR / "ref.wav"
    shutil.copy2(wav_src, dest_wav)
    (REF_DIR / "ref.txt").write_text(text.strip() + "\n", encoding="utf-8")
    (REF_DIR / "ref_source.txt").write_text(source_note.strip() + "\n", encoding="utf-8")
    print(f"ok wav={dest_wav} txt={REF_DIR / 'ref.txt'}")


def _try_hf() -> bool:
    token = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")
    try:
        from huggingface_hub import hf_hub_download, list_repo_files
    except ImportError:
        print("huggingface_hub missing — skip HF path")
        return False
    try:
        files = list_repo_files(REPO_ID, token=token)
    except Exception as exc:  # noqa: BLE001
        print(f"HF list_repo_files failed: {exc}")
        return False
    wavs = [f for f in files if f.startswith("prompts/") and f.endswith(".wav")]
    if not wavs:
        print("HF repo has no prompts/*.wav")
        return False
    chosen = next((p for p in PREFERRED if p in wavs), sorted(wavs)[0])
    print(f"fetching HF {REPO_ID}/{chosen}")
    local_wav = Path(hf_hub_download(REPO_ID, chosen, token=token))
    txt_name = chosen.rsplit(".", 1)[0] + ".txt"
    if txt_name in files:
        text = Path(hf_hub_download(REPO_ID, txt_name, token=token)).read_text(
            encoding="utf-8"
        )
    elif chosen.endswith("PAN_F_HAPPY_00001.wav"):
        text = GITHUB_REF_TEXT
    else:
        text = "नमस्ते, यह संदर्भ आवाज़ का उदाहरण है।"
        print(f"WARN: no transcript for {chosen}; using short placeholder")
    _write_ref(
        local_wav,
        text,
        f"repo={REPO_ID}\nfile={chosen}\nsource=huggingface_hub",
    )
    return True


def _try_github() -> bool:
    print(f"fallback: shallow clone {GITHUB_URL}")
    with tempfile.TemporaryDirectory(prefix="indicf5-ref-") as tmp:
        dest = Path(tmp) / "IndicF5"
        try:
            subprocess.run(
                ["git", "clone", "--depth", "1", GITHUB_URL, str(dest)],
                check=True,
                capture_output=True,
                text=True,
            )
        except subprocess.CalledProcessError as exc:
            print(f"git clone failed: {exc.stderr or exc}", file=sys.stderr)
            return False
        wav = dest / GITHUB_WAV
        if not wav.exists():
            print(f"missing {GITHUB_WAV} in clone", file=sys.stderr)
            return False
        _write_ref(
            wav,
            GITHUB_REF_TEXT,
            f"repo=github.com/ai4bharat/IndicF5\nfile={GITHUB_WAV}\nsource=README.md example",
        )
    return True


def main() -> int:
    if _try_hf():
        return 0
    if _try_github():
        return 0
    print(
        "ERROR: could not obtain reference prompt via HF or GitHub.",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
