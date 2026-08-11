"""Form field catalog for Stage B (generic) and Stage C (pilot scheme).

Stage B uses a small non-PII demo set to prove LLM fill + batch confirm.
Stage C replaces/extends HIGH_STAKES via env or data/fields/{scheme}.json
after pilot scheme selection. Pattern overlays stay empty until then.

Pattern overlays are optional and only ever augment the LLM fill result — never
replace it. Callers merge overlay hits into pending_facts before batch confirm.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from voice_agent.settings import PROJECT_ROOT

# Generic Stage B fields (mechanism proof — not a scheme-specific form).
DEFAULT_FIELDS: list[dict[str, Any]] = [
    {
        "key": "display_name",
        "label": "Caller name",
        "high_stakes": False,
        "description": "How the caller wants to be addressed",
    },
    {
        "key": "active_scheme",
        "label": "Scheme of interest",
        "high_stakes": True,
        "description": "Which welfare/scheme topic they are asking about",
    },
    {
        "key": "registration_status",
        "label": "Registration status",
        "high_stakes": True,
        "description": "Whether they say they are already registered (yes/no/unknown)",
    },
    {
        "key": "preferred_language",
        "label": "Preferred language",
        "high_stakes": False,
        "description": "hindi / english / hinglish",
    },
]

# Stage C: optional alias patterns — empty until pilot scheme finalized.
DEFAULT_PATTERNS: dict[str, list[str]] = {}


def catalog_path() -> Path:
    scheme = os.getenv("PILOT_SCHEME", "").strip()
    if scheme:
        return PROJECT_ROOT / "data" / "fields" / f"{scheme}.json"
    return PROJECT_ROOT / "data" / "fields" / "generic.json"


def _batch_size_from_env(default: int) -> int:
    raw = os.getenv("MEMORY_CONFIRM_BATCH_SIZE", "").strip()
    if not raw:
        return default
    try:
        return max(1, int(raw))
    except ValueError:
        return default


def load_field_catalog() -> dict[str, Any]:
    path = catalog_path()
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        return {
            "fields": data.get("fields") or DEFAULT_FIELDS,
            "patterns": data.get("patterns") or DEFAULT_PATTERNS,
            "confirm_batch_size": _batch_size_from_env(int(data.get("confirm_batch_size") or 3)),
            "source": str(path),
        }
    return {
        "fields": DEFAULT_FIELDS,
        "patterns": DEFAULT_PATTERNS,
        "confirm_batch_size": _batch_size_from_env(3),
        "source": "builtin_generic",
    }


def high_stakes_keys(catalog: dict[str, Any] | None = None) -> list[str]:
    cat = catalog or load_field_catalog()
    return [str(f["key"]) for f in cat["fields"] if f.get("high_stakes")]


def all_field_keys(catalog: dict[str, Any] | None = None) -> list[str]:
    cat = catalog or load_field_catalog()
    return [str(f["key"]) for f in cat["fields"]]


def pilot_scheme() -> str:
    return os.getenv("PILOT_SCHEME", "").strip()


def apply_pattern_overlay(
    text: str,
    catalog: dict[str, Any] | None = None,
) -> dict[str, str]:
    """Return {field_key: value} matches from catalog['patterns'] (may be empty).

    Overlay format: {"<field_key>": ["regex1", "regex2", ...]}. Each regex is
    searched case-insensitively; the first non-empty match group (or match
    string) becomes the value. Overlays never replace LLM fill; caller merges.
    Empty patterns → no work, no cost.
    """
    if not text:
        return {}
    cat = catalog or load_field_catalog()
    patterns: dict[str, list[str]] = cat.get("patterns") or {}
    if not patterns:
        return {}
    field_keys = set(all_field_keys(cat))
    out: dict[str, str] = {}
    for key, pats in patterns.items():
        if key not in field_keys or not pats:
            continue
        for pat in pats:
            try:
                m = re.search(pat, text, re.I)
            except re.error:
                continue
            if not m:
                continue
            value = ""
            if m.groups():
                for g in m.groups():
                    if g and g.strip():
                        value = g.strip()
                        break
            if not value:
                value = m.group(0).strip()
            if value:
                out[key] = value[:120]
                break
    return out


def multi_name_prompt(names: list[str]) -> str:
    """Return a language-agnostic identity ask for shared-phone disambiguation.

    Empty / single-name lists return "" so the caller can skip the ask.
    The spoken line must match the caller's language (LLM), not a fixed script.
    """
    clean = [str(n).strip() for n in (names or []) if str(n).strip()]
    if len(clean) < 2:
        return ""
    joined = ", ".join(clean[:-1]) + f", or {clean[-1]}"
    return (
        "Ask in REPLY_LANGUAGE which of these people is speaking: "
        f"{joined}."
    )