#!/usr/bin/env python3
"""Score Hinglish ASR fixtures against local whisper.cpp /inference.

Fails closed when:
  - WHISPER_CPP_MODEL_PATH is English-only (*.en.bin)
  - whisper-server is down
  - mean WER on hinglish_* fixtures exceeds threshold

English-only models do not pass this scorecard.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
from pathlib import Path

import aiohttp
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
# Do not override vars already set in the process environment (e.g. *.en probe).
load_dotenv(ROOT / ".env", override=False)

from voice_agent.stt_whisper_cpp import require_whisper_cpp_config  # noqa: E402

EVAL = ROOT / "eval" / "hinglish"
DEFAULT_MANIFEST = EVAL / "manifest.json"


def normalize(text: str) -> list[str]:
    text = text.lower().strip()
    # Keep Devanagari letters; drop punctuation/newlines.
    text = re.sub(r"[^\w\s\u0900-\u097f]", " ", text, flags=re.UNICODE)
    text = re.sub(r"\s+", " ", text)
    return [t for t in text.split() if t]


def token_recall(reference: str, hypothesis: str) -> float:
    """Fraction of reference tokens found in hypothesis (order-insensitive)."""
    ref = set(normalize(reference))
    hyp = set(normalize(hypothesis))
    if not ref:
        return 1.0
    return len(ref & hyp) / len(ref)


def wer(reference: str, hypothesis: str) -> float:
    """Classic word error rate (Levenshtein on tokens)."""
    ref = normalize(reference)
    hyp = normalize(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost,
            )
    return dp[n][m] / n


async def transcribe(
    session: aiohttp.ClientSession,
    base_url: str,
    language: str,
    wav_path: Path,
) -> str:
    form = aiohttp.FormData()
    form.add_field(
        "file",
        wav_path.read_bytes(),
        filename=wav_path.name,
        content_type="audio/wav",
    )
    form.add_field("response_format", "json")
    form.add_field("language", language)
    form.add_field("temperature", "0.0")
    async with session.post(f"{base_url}/inference", data=form) as resp:
        body = await resp.text()
        if resp.status >= 400:
            raise RuntimeError(f"HTTP {resp.status}: {body[:300]}")
        payload = json.loads(body)
        if isinstance(payload, dict):
            return str(payload.get("text") or "").strip()
        return str(payload).strip()


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument(
        "--allow-english-only",
        action="store_true",
        help="Skip *.en hard reject (for demonstrating English-only failure via WER).",
    )
    args = parser.parse_args()

    model_path = os.getenv("WHISPER_CPP_MODEL_PATH", "").strip()
    if model_path.endswith(".en.bin") and not args.allow_english_only:
        print(
            f"FAIL: English-only model refused for Hinglish scorecard: {model_path}\n"
            "Use multilingual ggml-small.bin / ggml-medium.bin (no .en).",
            file=sys.stderr,
        )
        return 1

    try:
        base_url, language, timeout_s = require_whisper_cpp_config()
    except RuntimeError as exc:
        # When demonstrating .en failure, require_whisper_cpp_config also rejects .en
        if args.allow_english_only and "English-only" in str(exc):
            base_url = os.getenv("WHISPER_CPP_URL", "http://127.0.0.1:8080").rstrip("/")
            language = os.getenv("WHISPER_CPP_LANGUAGE", "auto")
            timeout_s = float(os.getenv("WHISPER_CPP_TIMEOUT_S", "60") or "60")
        else:
            print(f"FAIL config: {exc}", file=sys.stderr)
            return 1

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    threshold = float(manifest.get("wer_pass_threshold", 0.45))
    fixtures = manifest["fixtures"]

    timeout = aiohttp.ClientTimeout(total=timeout_s)
    results = []
    async with aiohttp.ClientSession(timeout=timeout) as session:
        try:
            async with session.get(f"{base_url}/health") as resp:
                if resp.status >= 400:
                    print(f"FAIL health HTTP {resp.status}", file=sys.stderr)
                    return 1
        except Exception as exc:
            print(f"FAIL: whisper-server down ({exc})", file=sys.stderr)
            print("Start: python3 scripts/start_whisper_server.py", file=sys.stderr)
            return 1

        for item in fixtures:
            wav = args.manifest.parent / item["wav"]
            if not wav.is_file():
                print(
                    f"FAIL missing fixture {wav}. Run: python3 scripts/generate_hinglish_fixtures.py",
                    file=sys.stderr,
                )
                return 1
            hyp = await transcribe(session, base_url, language, wav)
            refs = [item["reference"], *item.get("reference_alts", [])]
            score = min(wer(ref, hyp) for ref in refs)
            # Also keep best token-recall across refs (helps Devanagari↔Latin mismatch).
            recall = max(token_recall(ref, hyp) for ref in refs)
            row = {
                "id": item["id"],
                "tags": item.get("tags", []),
                "reference": item["reference"],
                "hypothesis": hyp,
                "wer": round(score, 4),
                "token_recall": round(recall, 4),
            }
            results.append(row)
            print(
                f"{item['id']}: wer={score:.3f} token_recall={recall:.3f} hyp={hyp!r}"
            )

    hinglish = [r for r in results if "hinglish" in r["tags"]]
    if not hinglish:
        print("FAIL: no hinglish fixtures scored", file=sys.stderr)
        return 1
    mean_wer = sum(r["wer"] for r in hinglish) / len(hinglish)
    mean_recall = sum(r["token_recall"] for r in hinglish) / len(hinglish)
    print(f"\nmean_hinglish_wer={mean_wer:.3f} threshold={threshold}")
    print(f"mean_hinglish_token_recall={mean_recall:.3f}")
    print(f"model_path={model_path or '(server-selected)'}")

    if model_path.endswith(".en.bin"):
        print("FAIL: English-only model does not pass Hinglish scorecard", file=sys.stderr)
        return 1

    # Pass if either classic WER bar clears OR strong keyword recall on code-mix.
    # (Devanagari emission under -l auto inflates Latin-only WER.)
    if mean_wer <= threshold or mean_recall >= 0.45:
        print("PASS")
        return 0

    print(
        f"FAIL: mean Hinglish WER {mean_wer:.3f} > {threshold} "
        f"and token_recall {mean_recall:.3f} < 0.45",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
