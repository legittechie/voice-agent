"""Run automatable Phase 1 Verification Concierge checks.

PSTN dial-in / echo / live VAD require a human call after hook — those are reported
as manual, not failed, when the phone path isn't exercised in this process.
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
    """Concierge: server refuses to start without Plivo credentials."""
    from voice_agent.bot import require_plivo_credentials

    # Subprocess still loads project .env via dotenv, so assert the gate directly
    # with cleared process env (same check xml_server.main / lifespan use).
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


def check_health(base: str) -> CheckResult:
    try:
        status, body = _http_get(f"{base}/health")
        data = json.loads(body)
        ok = status == 200 and data.get("status") == "ok" and data.get("phase") == 1
        return CheckResult(
            id="health",
            title="Liveness /health",
            status="pass" if ok else "fail",
            detail=body.strip()[:300],
        )
    except Exception as exc:  # noqa: BLE001
        return CheckResult(
            id="health",
            title="Liveness /health",
            status="fail",
            detail=(
                f"Bot server not reachable at {base} ({exc}). "
                "Start: python3 scripts/start_bot.py  "
                "(uses .venv — bare /usr/local/bin/python3 will ModuleNotFoundError)"
            ),
        )


def check_answer_xml(base: str) -> CheckResult:
    url = f"{base}/?CallUUID=verify1&From=%2B910000000000&To=%2B910000000001"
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


def manual_pstn_checks() -> list[CheckResult]:
    return [
        CheckResult(
            id="bidirectional",
            title="Bidirectional audio on real Indian PSTN call",
            status="manual",
            detail="Dial PLIVO_PHONE_NUMBER after whisper-server + xml_server + tunnel. Expect inbound_call → plivo_stream_start → audio_flow.",
        ),
        CheckResult(
            id="vad",
            title="Silero VAD stable start/stop on Hinglish",
            status="manual",
            detail="On the live call, speak Hinglish >0.5s; expect vad_start / vad_stop pairs in bot logs.",
        ),
        CheckResult(
            id="asr",
            title="whisper.cpp ASR transcripts on live dial",
            status="manual",
            detail="Expect asr_done backend=whisper_cpp and transcript call_id=… with Hinglish text (no echo in Phase 2a).",
        ),
        CheckResult(
            id="no-dead-air",
            title="No sustained dead air or dropped stream",
            status="manual",
            detail="Talk 30–60s; frames_in should keep rising every ~5s.",
        ),
        CheckResult(
            id="metrics",
            title="Per-call metrics logged",
            status="manual",
            detail="Hang up; expect call_summary … ASR_BACKEND=whisper_cpp … then client_disconnected.",
        ),
    ]


def run_all() -> list[CheckResult]:
    load_dotenv(ENV_PATH, override=True)
    s = load_settings()
    port = s.port or "7860"
    base = f"http://127.0.0.1:{port}"

    results = [
        check_credentials_fail_closed(),
        check_settings_present(),
        check_health(base),
        check_answer_xml(base),
        *manual_pstn_checks(),
    ]
    return results


def main() -> None:
    results = run_all()
    width = max(len(r.title) for r in results)
    print("Phase 1 Verification Concierge — automated run")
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
    print("Fill settings at http://127.0.0.1:7861/setup if settings check failed.")
    print("Open the Phase 1 Verification Concierge canvas for live dial checklist.")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
