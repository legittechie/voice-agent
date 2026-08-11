"""Redis session state for Track A Phase 5 (phone → user_id, turn snippets).

Keys are namespaced by normalized phone so concurrent calls do not share buffers.
TTL defaults to MEMORY_SESSION_TTL_S (24h).
"""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any

import redis
from loguru import logger

DEFAULT_REDIS_URL = "redis://127.0.0.1:6379/0"
DEFAULT_SESSION_TTL_S = 86400
MAX_TURN_SNIPPETS = 12


def normalize_phone(phone: str | None) -> str:
    digits = re.sub(r"\D", "", phone or "")
    return digits or "anonymous"


def user_id_for_phone(phone: str | None) -> str:
    return f"caller:{normalize_phone(phone)}"


def redis_url() -> str:
    return os.getenv("REDIS_URL", DEFAULT_REDIS_URL).strip() or DEFAULT_REDIS_URL


def session_ttl_s() -> int:
    try:
        return max(60, int(os.getenv("MEMORY_SESSION_TTL_S", str(DEFAULT_SESSION_TTL_S))))
    except ValueError:
        return DEFAULT_SESSION_TTL_S


def get_redis() -> redis.Redis:
    return redis.Redis.from_url(redis_url(), decode_responses=True)


def require_redis() -> redis.Redis:
    """Fail closed if Redis is unreachable."""
    client = get_redis()
    try:
        client.ping()
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            f"Redis not reachable at {redis_url()} ({exc}). "
            "Start: docker compose up -d"
        ) from exc
    return client


def _key(phone: str | None, suffix: str) -> str:
    return f"va:session:{normalize_phone(phone)}:{suffix}"


def bind_call(phone: str | None, call_id: str) -> str:
    """Map phone → user_id and record active call_id. Returns user_id."""
    client = require_redis()
    uid = user_id_for_phone(phone)
    ttl = session_ttl_s()
    pipe = client.pipeline()
    pipe.set(_key(phone, "user_id"), uid, ex=ttl)
    pipe.set(_key(phone, "call_id"), call_id, ex=ttl)
    pipe.execute()
    return uid


def append_turn(phone: str | None, role: str, text: str) -> None:
    """Append a short turn snippet for this phone's session."""
    text = (text or "").strip()
    if not text:
        return
    client = require_redis()
    key = _key(phone, "turns")
    ttl = session_ttl_s()
    item = json.dumps(
        {"role": role, "text": text[:400], "ts": time.time()},
        ensure_ascii=False,
    )
    pipe = client.pipeline()
    pipe.rpush(key, item)
    pipe.ltrim(key, -MAX_TURN_SNIPPETS, -1)
    pipe.expire(key, ttl)
    pipe.execute()


def get_turns(phone: str | None) -> list[dict[str, Any]]:
    client = require_redis()
    raw = client.lrange(_key(phone, "turns"), 0, -1)
    out: list[dict[str, Any]] = []
    for item in raw:
        try:
            out.append(json.loads(item))
        except json.JSONDecodeError:
            continue
    return out


def clear_session(phone: str | None) -> None:
    client = require_redis()
    phone_n = normalize_phone(phone)
    keys = [
        f"va:session:{phone_n}:user_id",
        f"va:session:{phone_n}:call_id",
        f"va:session:{phone_n}:turns",
    ]
    client.delete(*keys)
    logger.info("memory_session_cleared phone={}", phone_n)
