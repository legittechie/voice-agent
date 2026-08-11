"""Offline checks for LanguageManager + Devanagari loanword normalize."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from voice_agent.language_manager import LanguageManager
from voice_agent.tts_normalize import leftover_latin_tokens, normalize_tts_text

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FIXTURES = PROJECT_ROOT / "eval" / "language_stability" / "fixtures.json"


@dataclass
class CheckResult:
    id: str
    title: str
    status: str
    detail: str


def _load() -> dict:
    return json.loads(FIXTURES.read_text(encoding="utf-8"))


def check_language_manager() -> CheckResult:
    data = _load()
    failures: list[str] = []
    for case in data.get("manager_cases") or []:
        mgr = LanguageManager(call_id=f"eval-{case['id']}")
        if case.get("setup_lang") == "en":
            mgr.current_language = "en"
        langs: list[str] = []
        actions: list[str] = []
        for turn in case["turns"]:
            d = mgr.observe_user_text(turn)
            langs.append(d.current_language)
            actions.append(d.action)
        if langs != case["expect_languages"]:
            failures.append(
                f"{case['id']}: langs={langs} expected={case['expect_languages']}"
            )
        if actions != case["expect_actions"]:
            failures.append(
                f"{case['id']}: actions={actions} expected={case['expect_actions']}"
            )
    ok = not failures
    return CheckResult(
        id="lang-manager",
        title="LanguageManager hysteresis fixtures",
        status="pass" if ok else "fail",
        detail="; ".join(failures) if failures else f"ok cases={len(data['manager_cases'])}",
    )


def check_devanagari_loans() -> CheckResult:
    data = _load()
    failures: list[str] = []
    for case in data.get("normalize_cases") or []:
        out, _reason = normalize_tts_text(
            case["in"], reply_language=case.get("reply_language", "hi")
        )
        for needle in case.get("must_contain") or []:
            if needle not in out:
                failures.append(f"{case['id']}: missing {needle!r} in {out!r}")
        if case.get("forbid_latin") and leftover_latin_tokens(out):
            failures.append(
                f"{case['id']}: leftover_latin={leftover_latin_tokens(out)} out={out!r}"
            )
        if case.get("reply_language") == "en" and not re.search(r"[A-Za-z]", out):
            failures.append(f"{case['id']}: expected Latin English, got {out!r}")
    ok = not failures
    return CheckResult(
        id="devanagari-loans",
        title="Hindi-mode loanword → Devanagari normalize",
        status="pass" if ok else "fail",
        detail="; ".join(failures) if failures else f"ok cases={len(data['normalize_cases'])}",
    )


def main() -> int:
    results = [check_language_manager(), check_devanagari_loans()]
    for r in results:
        print(f"[{r.status}] {r.id}: {r.title} — {r.detail}")
    return 0 if all(r.status == "pass" for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
