#!/usr/bin/env python3
"""Start local whisper.cpp server for Track A ASR."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env", override=False)

DEFAULT_WHISPER_CPP = Path("/Users/dhananjayarya/Whispr/whisper.cpp")
DEFAULT_MODEL = DEFAULT_WHISPER_CPP / "models" / "ggml-medium.bin"


def main() -> int:
    whisper_root = Path(
        os.getenv("WHISPER_CPP_ROOT", str(DEFAULT_WHISPER_CPP))
    ).expanduser()
    model = Path(
        os.getenv("WHISPER_CPP_MODEL_PATH", str(DEFAULT_MODEL))
    ).expanduser()
    host = os.getenv("WHISPER_CPP_HOST", "127.0.0.1").strip() or "127.0.0.1"
    port = os.getenv("WHISPER_CPP_PORT", "8080").strip() or "8080"
    language = os.getenv("WHISPER_CPP_LANGUAGE", "auto").strip() or "auto"
    binary = whisper_root / "build" / "bin" / "whisper-server"

    if not binary.is_file():
        print(f"whisper-server not found: {binary}", file=sys.stderr)
        return 1
    if not model.is_file():
        print(f"model not found: {model}", file=sys.stderr)
        print(
            "Download multilingual (not *.en): "
            f"cd {whisper_root} && ./models/download-ggml-model.sh medium",
            file=sys.stderr,
        )
        return 1
    if model.name.endswith(".en.bin"):
        print(
            f"Refusing English-only model for Hinglish Track A: {model.name}\n"
            "Use ggml-small.bin / ggml-medium.bin / ggml-large-v3-turbo.bin",
            file=sys.stderr,
        )
        return 1

    cmd = [
        str(binary),
        "-m",
        str(model),
        "-l",
        language,
        "--host",
        host,
        "--port",
        port,
    ]
    print("Starting:", " ".join(cmd))
    print(f"Inference: http://{host}:{port}/inference")
    os.execv(cmd[0], cmd)


if __name__ == "__main__":
    raise SystemExit(main())
