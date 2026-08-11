"""Automatable Phase 4a Verification Concierge checks (Kokoro TTS)."""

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


def check_kokoro_config() -> CheckResult:
    from voice_agent.tts_kokoro import require_kokoro_config

    try:
        backend, hi_voice, en_voice, hi_lang, en_lang = require_kokoro_config()
        return CheckResult(
            id="kokoro-config",
            title="TTS_BACKEND=kokoro + voices",
            status="pass",
            detail=f"backend={backend} hi={hi_voice}/{hi_lang} en={en_voice}/{en_lang}",
        )
    except RuntimeError as exc:
        return CheckResult(
            id="kokoro-config",
            title="TTS_BACKEND=kokoro + voices",
            status="fail",
            detail=str(exc)[:400],
        )


def check_kokoro_import() -> CheckResult:
    try:
        from pipecat.services.kokoro.tts import KokoroTTSService  # noqa: F401
        import kokoro_onnx  # noqa: F401

        return CheckResult(
            id="kokoro-import",
            title="kokoro-onnx + Pipecat KokoroTTSService importable",
            status="pass",
            detail="pipecat.services.kokoro.tts + kokoro_onnx",
        )
    except Exception as exc:  # noqa: BLE001
        return CheckResult(
            id="kokoro-import",
            title="kokoro-onnx + Pipecat KokoroTTSService importable",
            status="fail",
            detail=f"{exc}. pip install 'pipecat-ai[kokoro]'",
        )


def check_voice_picker() -> CheckResult:
    from voice_agent.tts_kokoro import pick_voice_lang, split_script_segments

    hi_v, hi_l, r1 = pick_voice_lang(
        "नमस्ते भाई",
        hi_voice="hf_alpha",
        en_voice="af_heart",
        hi_lang="hi",
        en_lang="en-us",
    )
    en_v, en_l, r2 = pick_voice_lang(
        "Hello there",
        hi_voice="hf_alpha",
        en_voice="af_heart",
        hi_lang="hi",
        en_lang="en-us",
    )
    mix_v, mix_l, r3 = pick_voice_lang(
        "Hello भाई",
        hi_voice="hf_alpha",
        en_voice="af_heart",
        hi_lang="hi",
        en_lang="en-us",
    )
    parts = split_script_segments(
        "पात्र परिवार PM-Kisan पोर्टल पर OTP चेक करें।"
    )
    scripts = [p[0] for p in parts]
    ok = (
        hi_v == "hf_alpha"
        and hi_l == "hi"
        and en_v == "af_heart"
        and en_l == "en-us"
        and mix_v == "hf_alpha"
        and mix_l == "hi"
        and r3 == "mixed_hinglish"
        and scripts == ["hi", "en", "hi", "en", "hi"]
        and any("PM-Kisan" in t for s, t in parts if s == "en")
        and any("OTP" in t for s, t in parts if s == "en")
    )
    return CheckResult(
        id="voice-picker",
        title="Hinglish voice/lang picker + script split",
        status="pass" if ok else "fail",
        detail=f"hi={r1} en={r2} mix={r3} parts={parts!r}",
    )


def check_tts_normalize() -> CheckResult:
    from voice_agent.tts_kokoro import pick_voice_lang
    from voice_agent.tts_normalize import leftover_latin_tokens, normalize_tts_text

    latin = (
        "PM Kisan yojana patra kisaan parivaron ko har char mahine mein "
        "do hazar rupaye deti hai"
    )
    out, reason = normalize_tts_text(latin, reply_language="hi")
    voice, lang, _ = pick_voice_lang(
        out,
        hi_voice="hf_alpha",
        en_voice="af_heart",
        hi_lang="hi",
        en_lang="en-us",
    )
    en_out, en_reason = normalize_tts_text(
        "Please hold the line.", reply_language="en"
    )
    hi_nums, _ = normalize_tts_text(
        "साल में 6000 रुपये, किश्त 2000।", reply_language="hi"
    )
    loans, _ = normalize_tts_text(
        "Income limit check time for PM scheme", reply_language="hi"
    )
    tool_only, tool_reason = normalize_tts_text(
        '<function=lookup_faq>{"query": "pm kisan"}',
        reply_language="hi",
    )
    tool_mixed, tool_mixed_reason = normalize_tts_text(
        'ठीक है। <function=lookup_faq>{"query": "x"}',
        reply_language="hi",
    )
    ok = (
        reason == "to_devanagari"
        and "योजना" in out
        and "किसान" in out
        and voice == "hf_alpha"
        and lang == "hi"
        and en_reason == "passthrough_latin_english"
        and "Please" in en_out
        and "६०००" in hi_nums
        and "२०००" in hi_nums
        and "इनकम" in loans
        and "टाइम" in loans
        and "पीएम" in loans
        and "स्कीम" in loans
        and not leftover_latin_tokens(loans)
        and tool_reason == "stripped_tool_call"
        and tool_only == ""
        and "ठीक है" in tool_mixed
        and "<function" not in tool_mixed
        and tool_mixed_reason == "passthrough_devanagari"
    )
    return CheckResult(
        id="tts-normalize",
        title="Roman Hindi + loanword → Devanagari TTS normalize",
        status="pass" if ok else "fail",
        detail=(
            f"reason={reason} voice={voice} out={out[:50]!r} en={en_reason} "
            f"loans={loans!r} tool={tool_reason!r}/{tool_mixed!r}"
        ),
    )


def _lang_stability_checks() -> list[CheckResult]:
    from voice_agent.verify_language_stability import (
        check_devanagari_loans,
        check_language_manager,
    )

    return [check_language_manager(), check_devanagari_loans()]


def check_refuse_xtts() -> CheckResult:
    old = os.environ.get("TTS_BACKEND")
    try:
        os.environ["TTS_BACKEND"] = "xtts"
        from voice_agent.tts_kokoro import require_kokoro_config

        try:
            require_kokoro_config()
            return CheckResult(
                id="refuse-xtts",
                title="Refuse XTTS in Track A Phase 4a",
                status="fail",
                detail="Accepted TTS_BACKEND=xtts",
            )
        except RuntimeError as exc:
            ok = "Track A" in str(exc) or "kokoro" in str(exc).lower()
            return CheckResult(
                id="refuse-xtts",
                title="Refuse XTTS in Track A Phase 4a",
                status="pass" if ok else "fail",
                detail=str(exc)[:400],
            )
    finally:
        if old is not None:
            os.environ["TTS_BACKEND"] = old
        else:
            os.environ.pop("TTS_BACKEND", None)


def check_bot_health(base: str) -> CheckResult:
    try:
        status, body = _http_get(f"{base}/health")
        data = json.loads(body)
        ok = (
            status == 200
            and data.get("status") == "ok"
            and int(data.get("phase") or 0) >= 4
            and data.get("tts_backend") == "kokoro"
            and data.get("llm_backend") == "groq"
            and data.get("asr_backend") == "whisper_cpp"
        )
        return CheckResult(
            id="bot-health",
            title="Bot /health (phase 4 + kokoro)",
            status="pass" if ok else "fail",
            detail=body.strip()[:300],
        )
    except Exception as exc:  # noqa: BLE001
        return CheckResult(
            id="bot-health",
            title="Bot /health (phase 4 + kokoro)",
            status="fail",
            detail=f"Bot not reachable at {base} ({exc}). Restart after Kokoro install.",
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


def check_groq_still() -> CheckResult:
    from voice_agent.llm_graph import require_groq_config

    try:
        _, model = require_groq_config()
        return CheckResult(
            id="groq-config",
            title="GROQ_API_KEY still set",
            status="pass",
            detail=f"model={model}",
        )
    except RuntimeError as exc:
        return CheckResult(
            id="groq-config",
            title="GROQ_API_KEY still set",
            status="fail",
            detail=str(exc)[:400],
        )


def manual_checks() -> list[CheckResult]:
    return [
        CheckResult(
            id="spoken-e2e",
            title="Spoken e2e on live PSTN dial",
            status="manual",
            detail="Dial DID; speak; hear Kokoro reply (not silence). Logs: tts_start / tts_ttfb / tts_done.",
        ),
        CheckResult(
            id="barge-in",
            title="Barge-in flushes TTS",
            status="manual",
            detail="Speak over the bot; playback should stop (InterruptionFrame).",
        ),
        CheckResult(
            id="metrics-tts",
            title="call_summary includes TTS fields",
            status="manual",
            detail="Hang up; call_summary … TTS_BACKEND=kokoro tts_utterances=… tts_ttfb_ms=…",
        ),
    ]


def run_all() -> list[CheckResult]:
    load_dotenv(ENV_PATH, override=True)
    s = load_settings()
    port = s.port or "7860"
    base = f"http://127.0.0.1:{port}"
    return [
        check_settings(),
        check_groq_still(),
        check_kokoro_config(),
        check_kokoro_import(),
        check_voice_picker(),
        check_tts_normalize(),
        *(_lang_stability_checks()),
        check_refuse_xtts(),
        check_bot_health(base),
        *manual_checks(),
    ]


def main() -> None:
    results = run_all()
    width = max(len(r.title) for r in results)
    print("Phase 4a Verification Concierge — automated run")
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
    print("Open the Phase 4a Verification Concierge canvas for live dial checklist.")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
