"""Shared-phone identity registry (Stage B): phone → one or more person names.

Mem0 keys use caller:{phone}:{person_slug}. Never overwrite an existing name;
append and set shared=true when a different person answers.
"""

from __future__ import annotations

import json
import re
from typing import Any

from loguru import logger

from voice_agent.memory_session import normalize_phone, require_redis, session_ttl_s


def person_slug(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", (name or "").strip().lower()).strip("_")
    return slug or "unknown"


def user_id_for_person(phone: str | None, name: str) -> str:
    return f"caller:{normalize_phone(phone)}:{person_slug(name)}"


def _idents_key(phone: str | None) -> str:
    return f"va:idents:{normalize_phone(phone)}"


def list_identities(phone: str | None) -> list[dict[str, Any]]:
    client = require_redis()
    raw = client.get(_idents_key(phone))
    if not raw:
        return []
    try:
        data = json.loads(raw)
        return list(data) if isinstance(data, list) else []
    except json.JSONDecodeError:
        return []


def is_shared(phone: str | None) -> bool:
    idents = list_identities(phone)
    if any(i.get("shared") for i in idents):
        return True
    return len(idents) > 1


def primary_name(phone: str | None) -> str | None:
    idents = list_identities(phone)
    if not idents:
        return None
    return str(idents[0].get("name") or "") or None


def register_or_confirm_name(
    phone: str | None,
    name: str,
    *,
    confirmed_existing: bool = False,
) -> dict[str, Any]:
    """Register a name for this phone.

    - New phone / new name: append identity.
    - confirmed_existing: mark that identity active; do not add duplicate.
    - Different name on known phone: append + flag shared (never overwrite).
    """
    name = (name or "").strip()
    if not name:
        return {"status": "error", "error": "empty_name"}

    client = require_redis()
    idents = list_identities(phone)
    slug = person_slug(name)
    existing = next((i for i in idents if person_slug(str(i.get("name") or "")) == slug), None)

    if existing:
        result = {
            "status": "confirmed",
            "name": existing.get("name") or name,
            "user_id": user_id_for_person(phone, str(existing.get("name") or name)),
            "shared": is_shared(phone),
            "identities": [str(i.get("name")) for i in idents],
        }
        logger.info(
            "identity_confirmed phone={} name={} shared={}",
            normalize_phone(phone),
            result["name"],
            result["shared"],
        )
        return result

    shared = bool(idents) or confirmed_existing is False and bool(idents)
    if idents:
        shared = True
        for i in idents:
            i["shared"] = True

    entry = {"name": name, "slug": slug, "shared": shared}
    idents.append(entry)
    client.set(_idents_key(phone), json.dumps(idents, ensure_ascii=False), ex=session_ttl_s())
    # Extend TTL on identity registry separately with a longer default if needed
    client.expire(_idents_key(phone), max(session_ttl_s(), 30 * 86400))

    result = {
        "status": "appended" if len(idents) > 1 else "registered",
        "name": name,
        "user_id": user_id_for_person(phone, name),
        "shared": shared or len(idents) > 1,
        "identities": [str(i.get("name")) for i in idents],
    }
    logger.info(
        "identity_registered phone={} name={} status={} shared={}",
        normalize_phone(phone),
        name,
        result["status"],
        result["shared"],
    )
    return result
