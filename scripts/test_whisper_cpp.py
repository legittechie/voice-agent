#!/usr/bin/env python3
"""Ping whisper.cpp /health and optionally POST a WAV to /inference."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

import aiohttp
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
load_dotenv(ROOT / ".env", override=False)

from voice_agent.stt_whisper_cpp import require_whisper_cpp_config  # noqa: E402


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--wav",
        type=Path,
        default=None,
        help="Optional WAV to send to /inference",
    )
    args = parser.parse_args()

    try:
        base_url, language, timeout_s = require_whisper_cpp_config()
    except RuntimeError as exc:
        print(f"FAIL config: {exc}", file=sys.stderr)
        return 1

    timeout = aiohttp.ClientTimeout(total=timeout_s)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        health = f"{base_url}/health"
        try:
            async with session.get(health) as resp:
                body = await resp.text()
                print(f"health {resp.status}: {body[:200]}")
                if resp.status >= 400:
                    return 1
        except Exception as exc:
            print(f"FAIL health: {exc}", file=sys.stderr)
            print("Start: python3 scripts/start_whisper_server.py", file=sys.stderr)
            return 1

        if not args.wav:
            print("OK (health only). Pass --wav path.wav to test inference.")
            return 0

        if not args.wav.is_file():
            print(f"FAIL missing wav: {args.wav}", file=sys.stderr)
            return 1

        form = aiohttp.FormData()
        form.add_field(
            "file",
            args.wav.read_bytes(),
            filename=args.wav.name,
            content_type="audio/wav",
        )
        form.add_field("response_format", "json")
        form.add_field("language", language)
        async with session.post(f"{base_url}/inference", data=form) as resp:
            text = await resp.text()
            print(f"inference {resp.status}: {text[:1000]}")
            if resp.status >= 400:
                return 1
            payload = json.loads(text)
            print("text:", (payload.get("text") if isinstance(payload, dict) else payload))
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
