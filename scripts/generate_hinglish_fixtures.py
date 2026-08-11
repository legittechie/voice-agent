#!/usr/bin/env python3
"""Generate eval/hinglish WAV fixtures via macOS `say` + ffmpeg."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "eval" / "hinglish"
MANIFEST = EVAL / "manifest.json"
WAV_DIR = EVAL / "wav"

# Spoken prompts aligned with manifest references (Latin Hinglish for `say`).
SAY_TEXT = {
    "hinglish_greeting": "Namaste mera naam Rahul hai",
    "hinglish_appointment": "Mujhe kal subah appointment book karna hai",
    "hinglish_callback": "Please callback later main busy hoon",
}

JFK_SRC = Path("/Users/dhananjayarya/Whispr/whisper.cpp/samples/jfk.wav")


def _run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True)


def generate_say_wav(text: str, out_wav: Path) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        aiff = Path(tmp) / "out.aiff"
        _run(["say", "-o", str(aiff), text])
        _run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(aiff),
                "-ar",
                "16000",
                "-ac",
                "1",
                "-c:a",
                "pcm_s16le",
                str(out_wav),
            ]
        )


def main() -> int:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    WAV_DIR.mkdir(parents=True, exist_ok=True)

    for item in manifest["fixtures"]:
        fid = item["id"]
        out = EVAL / item["wav"]
        out.parent.mkdir(parents=True, exist_ok=True)
        if fid == "english_control":
            if not JFK_SRC.is_file():
                print(f"missing JFK sample: {JFK_SRC}", file=sys.stderr)
                return 1
            _run(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(JFK_SRC),
                    "-ar",
                    "16000",
                    "-ac",
                    "1",
                    "-c:a",
                    "pcm_s16le",
                    str(out),
                ]
            )
            print(f"wrote {out} (from jfk.wav)")
            continue
        text = SAY_TEXT.get(fid)
        if not text:
            print(f"no say text for {fid}", file=sys.stderr)
            return 1
        generate_say_wav(text, out)
        print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
