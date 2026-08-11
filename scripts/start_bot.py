#!/usr/bin/env python3
"""Start xml_server using the project .venv (avoids system python ModuleNotFoundError)."""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENV_PY = ROOT / ".venv" / "bin" / "python"
SRC = ROOT / "src"


def _load_port() -> int:
    env_path = ROOT / ".env"
    if env_path.is_file():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("PORT="):
                raw = line.split("=", 1)[1].strip().strip("'").strip('"')
                if raw.isdigit():
                    return int(raw)
    return int(os.getenv("PORT", "7860") or "7860")


def _health(port: int) -> dict | None:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
        return None


def _listeners(port: int) -> list[int]:
    try:
        out = subprocess.check_output(
            ["lsof", "-ti", f"TCP:{port}", "-sTCP:LISTEN"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return []
    pids: list[int] = []
    for line in out.splitlines():
        line = line.strip()
        if line.isdigit():
            pids.append(int(line))
    return pids


def _free_port(port: int) -> None:
    for pid in _listeners(port):
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            continue
    deadline = time.time() + 3.0
    while time.time() < deadline and _listeners(port):
        time.sleep(0.1)
    for pid in _listeners(port):
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--restart",
        action="store_true",
        help="Kill whatever is on PORT, then start a fresh bot.",
    )
    args = parser.parse_args()

    if not VENV_PY.is_file():
        print(
            f"error: project venv not found at {VENV_PY}\n"
            f"Create it: cd {ROOT} && python3 -m venv .venv && .venv/bin/pip install -e .",
            file=sys.stderr,
        )
        return 1

    port = _load_port()
    health = _health(port)
    listeners = _listeners(port)

    if health and health.get("status") == "ok" and not args.restart:
        print(
            f"Bot already running on port {port}: {json.dumps(health)}\n"
            f"Reuse it, or restart with: python3 scripts/start_bot.py --restart"
        )
        return 0

    if listeners:
        print(f"Freeing port {port} (pids={listeners}) …")
        _free_port(port)

    env = os.environ.copy()
    env["PYTHONPATH"] = str(SRC) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    # Pipecat imports nltk and calls find/download at import time. Point it at
    # our certifi-fetched pack before the child process starts.
    _nltk_dir = ROOT / "data" / "nltk_data"
    if not env.get("NLTK_DATA"):
        env["NLTK_DATA"] = str(_nltk_dir)

    print(f"Starting bot with: {VENV_PY}")
    print(f"Project root: {ROOT}")
    print(
        "Logs: voice-agent Phase 4a ready … means success "
        "(whisper-server + GROQ_API_KEY + Kokoro required)"
    )
    os.chdir(ROOT)
    return subprocess.call(
        [str(VENV_PY), "-m", "voice_agent.xml_server"],
        cwd=str(ROOT),
        env=env,
    )


if __name__ == "__main__":
    raise SystemExit(main())
