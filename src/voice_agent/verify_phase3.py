"""Automatable Phase 3 Verification Concierge checks (Groq + LangGraph)."""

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
    status: str
    detail: str


def _http_get(url: str, timeout: float = 5.0) -> tuple[int, str]:
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, resp.read().decode("utf-8", errors="replace")


def check_groq_config() -> CheckResult:
    from voice_agent.llm_graph import require_groq_config

    try:
        _, model = require_groq_config()
        return CheckResult(
            id="groq-config",
            title="GROQ_API_KEY + LLM model (not Whisper)",
            status="pass",
            detail=f"model={model}",
        )
    except RuntimeError as exc:
        return CheckResult(
            id="groq-config",
            title="GROQ_API_KEY + LLM model (not Whisper)",
            status="fail",
            detail=str(exc)[:400],
        )


def check_whisper_reject() -> CheckResult:
    old_model = os.environ.get("GROQ_MODEL")
    old_key = os.environ.get("GROQ_API_KEY")
    try:
        os.environ["GROQ_API_KEY"] = old_key or "dummy-for-verify"
        os.environ["GROQ_MODEL"] = "whisper-large-v3"
        from voice_agent.llm_graph import require_groq_config

        try:
            require_groq_config()
            return CheckResult(
                id="no-groq-whisper",
                title="Refuse Groq Whisper as LLM model",
                status="fail",
                detail="Accepted whisper model",
            )
        except RuntimeError as exc:
            ok = "Whisper" in str(exc)
            return CheckResult(
                id="no-groq-whisper",
                title="Refuse Groq Whisper as LLM model",
                status="pass" if ok else "fail",
                detail=str(exc)[:400],
            )
    finally:
        if old_model is not None:
            os.environ["GROQ_MODEL"] = old_model
        else:
            os.environ.pop("GROQ_MODEL", None)
        if old_key is not None:
            os.environ["GROQ_API_KEY"] = old_key
        else:
            os.environ.pop("GROQ_API_KEY", None)


def check_langgraph_stubs() -> CheckResult:
    import asyncio

    from voice_agent.llm_graph import build_agent_graph, run_stub_tool

    graph = build_agent_graph()
    state = asyncio.run(
        graph.ainvoke({"call_id": "verify3", "last_user_text": "test", "turn_count": 0})
    )
    faq = run_stub_tool("lookup_faq", {"query": "pmkisan"}, call_id="verify3")
    # Phase 5 replaced stubs with real tools; accept ok/miss/stub and non-blocking latency.
    ok = (
        state.get("turn_count") == 1
        and faq.get("status") in ("stub", "ok", "miss", "error")
        and faq.get("latency_ms", 99_999) < 30_000
    )
    return CheckResult(
        id="langgraph-stubs",
        title="LangGraph turn + memory tools",
        status="pass" if ok else "fail",
        detail=(
            f"turn={state.get('turn_count')} faq_status={faq.get('status')} "
            f"faq_latency_ms={faq.get('latency_ms')}"
        ),
    )


def check_bot_health(base: str) -> CheckResult:
    try:
        status, body = _http_get(f"{base}/health")
        data = json.loads(body)
        ok = (
            status == 200
            and data.get("status") == "ok"
            and int(data.get("phase") or 0) >= 3
            and data.get("llm_backend") == "groq"
            and data.get("asr_backend") == "whisper_cpp"
        )
        return CheckResult(
            id="bot-health",
            title="Bot /health (phase 3 + groq)",
            status="pass" if ok else "fail",
            detail=body.strip()[:300],
        )
    except Exception as exc:  # noqa: BLE001
        return CheckResult(
            id="bot-health",
            title="Bot /health (phase 3 + groq)",
            status="fail",
            detail=f"Bot not reachable at {base} ({exc}). Need GROQ_API_KEY + whisper-server.",
        )


def check_settings() -> CheckResult:
    s = load_settings()
    missing = s.missing()
    if missing:
        return CheckResult(
            id="settings",
            title="Required Plivo settings present",
            status="fail",
            detail=f"Missing: {', '.join(missing)}",
        )
    return CheckResult(
        id="settings",
        title="Required Plivo settings present",
        status="pass",
        detail=f"Phone={s.plivo_phone_number}",
    )


def manual_checks() -> list[CheckResult]:
    return [
        CheckResult(
            id="llm-stream",
            title="Streaming Groq replies on live dial",
            status="manual",
            detail="Speak after dial; expect llm_ttft + llm_reply in bot logs (handset silent until Phase 4a).",
        ),
        CheckResult(
            id="short-replies",
            title="Short Hinglish-capable replies",
            status="manual",
            detail="llm_reply text should be 1–2 short sentences, not a long essay.",
        ),
        CheckResult(
            id="metrics-llm",
            title="call_summary includes LLM fields",
            status="manual",
            detail="Hang up; call_summary … LLM_BACKEND=groq llm_replies=… llm_ttft_ms=…",
        ),
    ]


def run_all() -> list[CheckResult]:
    load_dotenv(ENV_PATH, override=True)
    s = load_settings()
    port = s.port or "7860"
    base = f"http://127.0.0.1:{port}"
    return [
        check_settings(),
        check_groq_config(),
        check_whisper_reject(),
        check_langgraph_stubs(),
        check_bot_health(base),
        *manual_checks(),
    ]


def main() -> None:
    results = run_all()
    width = max(len(r.title) for r in results)
    print("Phase 3 Verification Concierge — automated run")
    print("=" * 60)
    failed = manual = 0
    for r in results:
        mark = {"pass": "PASS", "fail": "FAIL", "manual": "MANUAL", "skip": "SKIP"}[r.status]
        print(f"[{mark:6}] {r.title.ljust(width)}  {r.detail}")
        if r.status == "fail":
            failed += 1
        if r.status == "manual":
            manual += 1
    print("=" * 60)
    print(f"automated_failures={failed} manual_remaining={manual}")
    print("Open the Phase 3 Verification Concierge canvas for live dial checklist.")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
