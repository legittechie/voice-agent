"""Run automatable Phase 2a Verification Concierge checks (Track A ASR).

Live PSTN Hinglish transcripts remain MANUAL — dial after whisper-server + bot + tunnel.
"""

from __future__ import annotations

import json
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

from voice_agent.settings import ENV_PATH, load_settings

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class CheckResult:
    id: str
    title: str
    status: str  # pass | fail | manual | skip
    detail: str


def _http_get(url: str, timeout: float = 5.0) -> tuple[int, str]:
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, resp.read().decode("utf-8", errors="replace")


def check_credentials_fail_closed() -> CheckResult:
    from voice_agent.bot import require_plivo_credentials

    old_id, old_token = os.environ.get("PLIVO_AUTH_ID"), os.environ.get("PLIVO_AUTH_TOKEN")
    try:
        os.environ["PLIVO_AUTH_ID"] = ""
        os.environ["PLIVO_AUTH_TOKEN"] = ""
        try:
            require_plivo_credentials()
            ok = False
            detail = "require_plivo_credentials() did not raise"
        except RuntimeError as exc:
            detail = str(exc)
            ok = "PLIVO_AUTH_ID and PLIVO_AUTH_TOKEN must be set" in detail
    finally:
        if old_id is not None:
            os.environ["PLIVO_AUTH_ID"] = old_id
        else:
            os.environ.pop("PLIVO_AUTH_ID", None)
        if old_token is not None:
            os.environ["PLIVO_AUTH_TOKEN"] = old_token
        else:
            os.environ.pop("PLIVO_AUTH_TOKEN", None)

    return CheckResult(
        id="credentials",
        title="Server refuses to start without Plivo credentials",
        status="pass" if ok else "fail",
        detail=detail.strip()[:500],
    )


def check_settings_present() -> CheckResult:
    s = load_settings()
    missing = s.missing()
    if missing:
        return CheckResult(
            id="settings",
            title="Required settings present in .env",
            status="fail",
            detail=f"Missing: {', '.join(missing)}. Open http://127.0.0.1:7861/setup",
        )
    return CheckResult(
        id="settings",
        title="Required settings present in .env",
        status="pass",
        detail=f"Phone={s.plivo_phone_number} host={s.public_ws_host}",
    )


def check_asr_backend() -> CheckResult:
    backend = os.getenv("ASR_BACKEND", "whisper_cpp").strip().lower() or "whisper_cpp"
    model = os.getenv("WHISPER_CPP_MODEL_PATH", "").strip()
    url = os.getenv("WHISPER_CPP_URL", "http://127.0.0.1:8080").strip()
    if backend != "whisper_cpp":
        return CheckResult(
            id="asr-backend",
            title="ASR_BACKEND=whisper_cpp (Track A)",
            status="fail",
            detail=f"Got ASR_BACKEND={backend!r}; Track A requires whisper_cpp",
        )
    if model.endswith(".en.bin"):
        return CheckResult(
            id="asr-backend",
            title="ASR_BACKEND=whisper_cpp (Track A)",
            status="fail",
            detail=f"English-only model refused: {model}",
        )
    if not model:
        return CheckResult(
            id="asr-backend",
            title="ASR_BACKEND=whisper_cpp (Track A)",
            status="fail",
            detail="WHISPER_CPP_MODEL_PATH empty — set multilingual ggml path",
        )
    if not Path(model).is_file():
        return CheckResult(
            id="asr-backend",
            title="ASR_BACKEND=whisper_cpp (Track A)",
            status="fail",
            detail=f"Model file missing: {model}",
        )
    return CheckResult(
        id="asr-backend",
        title="ASR_BACKEND=whisper_cpp (Track A)",
        status="pass",
        detail=f"url={url} model={Path(model).name}",
    )


def check_whisper_cpp_health() -> CheckResult:
    base = os.getenv("WHISPER_CPP_URL", "http://127.0.0.1:8080").strip().rstrip("/")
    try:
        status, body = _http_get(f"{base}/health")
        ok = status == 200 and "ok" in body.lower()
        return CheckResult(
            id="whisper-health",
            title="whisper.cpp /health",
            status="pass" if ok else "fail",
            detail=body.strip()[:300] or f"HTTP {status}",
        )
    except Exception as exc:  # noqa: BLE001
        return CheckResult(
            id="whisper-health",
            title="whisper.cpp /health",
            status="fail",
            detail=(
                f"Not reachable at {base} ({exc}). "
                "Start: python3 scripts/start_whisper_server.py"
            ),
        )


def check_bot_health(base: str) -> CheckResult:
    try:
        status, body = _http_get(f"{base}/health")
        data = json.loads(body)
        ok = (
            status == 200
            and data.get("status") == "ok"
            and int(data.get("phase") or 0) >= 2
            and data.get("asr_backend") == "whisper_cpp"
        )
        return CheckResult(
            id="bot-health",
            title="Bot /health (phase 2 + whisper_cpp)",
            status="pass" if ok else "fail",
            detail=body.strip()[:300],
        )
    except Exception as exc:  # noqa: BLE001
        return CheckResult(
            id="bot-health",
            title="Bot /health (phase 2 + whisper_cpp)",
            status="fail",
            detail=(
                f"Bot not reachable at {base} ({exc}). "
                "Start: python3 scripts/start_bot.py"
            ),
        )


def check_answer_xml(base: str) -> CheckResult:
    url = f"{base}/?CallUUID=verify2a&From=%2B910000000000&To=%2B910000000001"
    try:
        status, body = _http_get(url)
        ok = (
            status == 200
            and "<Stream" in body
            and "bidirectional" in body
            and "audio/x-mulaw;rate=8000" in body
            and "/ws" in body
        )
        return CheckResult(
            id="answer",
            title="Answer URL returns Stream XML",
            status="pass" if ok else "fail",
            detail=body.strip()[:400],
        )
    except Exception as exc:  # noqa: BLE001
        return CheckResult(
            id="answer",
            title="Answer URL returns Stream XML",
            status="fail",
            detail=str(exc),
        )


def check_english_only_refused() -> CheckResult:
    """Config gate: *.en models must not pass Hinglish Track A."""
    from voice_agent.stt_whisper_cpp import require_whisper_cpp_config

    old = os.environ.get("WHISPER_CPP_MODEL_PATH")
    probe = "/Users/dhananjayarya/Whispr/whisper.cpp/models/ggml-medium.en.bin"
    try:
        os.environ["WHISPER_CPP_MODEL_PATH"] = probe
        try:
            require_whisper_cpp_config()
            return CheckResult(
                id="en-reject",
                title="English-only *.en model refused",
                status="fail",
                detail="require_whisper_cpp_config() accepted *.en model",
            )
        except RuntimeError as exc:
            ok = "English-only" in str(exc) or ".en" in str(exc)
            return CheckResult(
                id="en-reject",
                title="English-only *.en model refused",
                status="pass" if ok else "fail",
                detail=str(exc)[:400],
            )
    finally:
        if old is not None:
            os.environ["WHISPER_CPP_MODEL_PATH"] = old
        else:
            os.environ.pop("WHISPER_CPP_MODEL_PATH", None)


def check_hinglish_fixtures() -> CheckResult:
    manifest = PROJECT_ROOT / "eval" / "hinglish" / "manifest.json"
    if not manifest.is_file():
        return CheckResult(
            id="fixtures",
            title="Hinglish eval fixtures present",
            status="fail",
            detail=f"Missing {manifest}",
        )
    data = json.loads(manifest.read_text(encoding="utf-8"))
    missing = []
    for item in data.get("fixtures", []):
        wav = manifest.parent / item["wav"]
        if not wav.is_file() or wav.stat().st_size < 1000:
            missing.append(item["id"])
    if missing:
        return CheckResult(
            id="fixtures",
            title="Hinglish eval fixtures present",
            status="fail",
            detail=(
                f"Missing/empty WAVs: {', '.join(missing)}. "
                "Run: python3 scripts/generate_hinglish_fixtures.py"
            ),
        )
    return CheckResult(
        id="fixtures",
        title="Hinglish eval fixtures present",
        status="pass",
        detail=f"{len(data.get('fixtures', []))} fixtures under eval/hinglish/wav",
    )


def check_scorecard_hint() -> CheckResult:
    """Do not re-run full WER here (slow); point at script when whisper is up."""
    whisper = check_whisper_cpp_health()
    if whisper.status != "pass":
        return CheckResult(
            id="scorecard",
            title="Hinglish scorecard runnable",
            status="fail",
            detail="whisper.cpp down — scorecard needs server. " + whisper.detail,
        )
    return CheckResult(
        id="scorecard",
        title="Hinglish scorecard runnable",
        status="pass",
        detail=(
            "Run: .venv/bin/python scripts/score_asr_hinglish.py "
            "(must PASS; *.en must FAIL)"
        ),
    )


def manual_pstn_checks() -> list[CheckResult]:
    return [
        CheckResult(
            id="stream",
            title="Live Plivo stream + VAD on Indian PSTN",
            status="manual",
            detail="Dial after whisper-server + bot + tunnel. inbound_call → plivo_stream_start → vad_*",
        ),
        CheckResult(
            id="asr-live",
            title="Hinglish transcripts from whisper.cpp on live dial",
            status="manual",
            detail="Speak Hinglish; expect asr_done backend=whisper_cpp and transcript call_id=… (no echo).",
        ),
        CheckResult(
            id="metrics-asr",
            title="call_summary includes ASR_BACKEND + asr_segments",
            status="manual",
            detail="Hang up; call_summary … ASR_BACKEND=whisper_cpp asr_segments=… asr_latency_ms=…",
        ),
    ]


def run_all() -> list[CheckResult]:
    load_dotenv(ENV_PATH, override=True)
    s = load_settings()
    port = s.port or "7860"
    base = f"http://127.0.0.1:{port}"

    return [
        check_credentials_fail_closed(),
        check_settings_present(),
        check_asr_backend(),
        check_english_only_refused(),
        check_whisper_cpp_health(),
        check_bot_health(base),
        check_answer_xml(base),
        check_hinglish_fixtures(),
        check_scorecard_hint(),
        *manual_pstn_checks(),
    ]


def main() -> None:
    results = run_all()
    width = max(len(r.title) for r in results)
    print("Phase 2a Verification Concierge — automated run")
    print("=" * 60)
    failed = 0
    manual = 0
    for r in results:
        mark = {"pass": "PASS", "fail": "FAIL", "manual": "MANUAL", "skip": "SKIP"}[r.status]
        print(f"[{mark:6}] {r.title.ljust(width)}  {r.detail}")
        if r.status == "fail":
            failed += 1
        if r.status == "manual":
            manual += 1
    print("=" * 60)
    print(f"automated_failures={failed} manual_remaining={manual}")
    print("Scorecard: .venv/bin/python scripts/score_asr_hinglish.py")
    print("Open the Phase 2a Verification Concierge canvas for live dial checklist.")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
