"""Mem0 caller memory for Track A Phase 5.

Embedder: HuggingFace MiniLM only (deliberate). FAQ collection uses FastEmbed —
do not unify without migration + re-index of both stores.

Hangup writes are best-effort; Mem0 may call Groq for extraction and share the
same GROQ_API_KEY quota as the conversational LLM. Failures must log
memory_mem0_write_failed (distinct from llm_*) and never drop the call.
"""

from __future__ import annotations

import os
import re
import time
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlparse

from loguru import logger

from voice_agent.memory_faq import faq_collection, qdrant_url, require_qdrant
from voice_agent.memory_session import require_redis
from voice_agent.retention import (
    retention_days_churned,
    retention_days_default,
    retention_days_never_onboarded,
)

DEFAULT_MEM0_COLLECTION = "voice_mem0"
DEFAULT_TOP_K = 5
DEFAULT_MAX_CHARS = 800
DEFAULT_RETENTION_DAYS = 30
HF_EMBEDDER_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Rough patterns for welfare-call PII we refuse to persist.
_PII_PATTERNS = [
    re.compile(r"\b\d{4}\s?\d{4}\s?\d{4}\b"),  # Aadhaar-like 12 digits
    re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b", re.I),  # PAN
    re.compile(r"\b\d{9,18}\b"),  # long account / ID numbers
    re.compile(r"\b(otp|pin|password|cvv)\b", re.I),
]

_memory = None
_write_errors = 0
_pii_skipped = 0


def mem0_collection() -> str:
    return (
        os.getenv("MEMORY_MEM0_COLLECTION", DEFAULT_MEM0_COLLECTION).strip()
        or DEFAULT_MEM0_COLLECTION
    )


def context_top_k() -> int:
    try:
        return max(1, int(os.getenv("MEMORY_CONTEXT_TOP_K", str(DEFAULT_TOP_K))))
    except ValueError:
        return DEFAULT_TOP_K


def context_max_chars() -> int:
    try:
        return max(100, int(os.getenv("MEMORY_CONTEXT_MAX_CHARS", str(DEFAULT_MAX_CHARS))))
    except ValueError:
        return DEFAULT_MAX_CHARS


def retention_days() -> int:
    try:
        return max(1, int(os.getenv("MEMORY_RETENTION_DAYS", str(DEFAULT_RETENTION_DAYS))))
    except ValueError:
        return DEFAULT_RETENTION_DAYS


def write_error_count() -> int:
    return _write_errors


def pii_skipped_count() -> int:
    return _pii_skipped


def reset_counters() -> None:
    global _write_errors, _pii_skipped
    _write_errors = 0
    _pii_skipped = 0


def contains_pii(text: str) -> bool:
    return any(p.search(text or "") for p in _PII_PATTERNS)


def _parse_qdrant_host_port() -> tuple[str, int]:
    parsed = urlparse(qdrant_url())
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 6333
    return host, port


def build_mem0_config() -> dict[str, Any]:
    host, port = _parse_qdrant_host_port()
    groq_model = (
        os.getenv("GROQ_MODEL", "llama-3.1-8b-instant").strip()
        or "llama-3.1-8b-instant"
    )
    return {
        "vector_store": {
            "provider": "qdrant",
            "config": {
                "host": host,
                "port": port,
                "collection_name": mem0_collection(),
                "embedding_model_dims": 384,
            },
        },
        "llm": {
            "provider": "groq",
            "config": {
                "model": groq_model,
                "temperature": 0.1,
                "max_tokens": 512,
            },
        },
        "embedder": {
            "provider": "huggingface",
            "config": {
                "model": HF_EMBEDDER_MODEL,
            },
        },
        "version": "v1.1",
    }


def get_memory():
    global _memory
    if _memory is None:
        from mem0 import Memory

        _memory = Memory.from_config(build_mem0_config())
    return _memory


def require_memory_stack() -> None:
    """Fail closed: Redis + Qdrant + Mem0 init."""
    require_redis()
    require_qdrant()
    # Ensure FAQ collection name is not accidentally reused
    if mem0_collection() == faq_collection():
        raise RuntimeError(
            "MEMORY_MEM0_COLLECTION must differ from MEMORY_FAQ_COLLECTION "
            f"(both are {mem0_collection()!r})"
        )
    get_memory()
    logger.info(
        "memory_mem0_ready collection={} embedder=huggingface model={} "
        "faq_embedder=fastembed (collections never cross-queried)",
        mem0_collection(),
        HF_EMBEDDER_MODEL,
    )


def get_caller_context(user_id: str, *, query: str = "caller preferences and prior context") -> dict[str, Any]:
    """Return capped Mem0 memories for the LLM tool."""
    started = time.perf_counter()
    top_k = context_top_k()
    max_chars = context_max_chars()
    try:
        mem = get_memory()
        # mem0ai>=2: entity scope via filters=; top_k not limit=
        results = mem.search(
            query,
            top_k=top_k,
            filters={"user_id": user_id},
        )
        if isinstance(results, dict):
            items = results.get("results") or results.get("memories") or []
        else:
            items = list(results or [])
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "memory_mem0_search_failed user_id={} err={}",
            user_id,
            exc,
        )
        return {
            "status": "error",
            "user_id": user_id,
            "memory": "",
            "memories": [],
            "truncated": False,
            "latency_ms": round((time.perf_counter() - started) * 1000, 2),
            "error": str(exc)[:200],
        }

    memories: list[str] = []
    for item in items[:top_k]:
        if isinstance(item, dict):
            text = item.get("memory") or item.get("text") or item.get("data") or ""
        else:
            text = str(item)
        text = str(text).strip()
        if text:
            memories.append(text)

    joined = " | ".join(memories)
    truncated = False
    if len(joined) > max_chars:
        joined = joined[: max_chars - 1].rstrip() + "…"
        truncated = True

    status = "ok" if memories else "miss"
    return {
        "status": status,
        "user_id": user_id,
        "memory": joined,
        "memories": memories[:top_k],
        "truncated": truncated,
        "top_k": top_k,
        "max_chars": max_chars,
        "latency_ms": round((time.perf_counter() - started) * 1000, 2),
    }


def _classify_write_error(exc: BaseException) -> str:
    msg = str(exc).lower()
    if "429" in msg or "rate" in msg or "quota" in msg or "too many" in msg:
        return "rate_limit"
    return "error"


def add_locked_facts_memory(
    user_id: str,
    locked_facts: dict[str, str],
    *,
    call_id: str = "",
    person_name: str = "",
    retention_tier: str = "active",
) -> dict[str, Any]:
    """Persist only confirmed locked facts (+ identity) — never pending ASR guesses."""
    facts = {k: v for k, v in (locked_facts or {}).items() if v}
    if not facts and not person_name:
        return {"status": "skip", "reason": "no_locked_facts"}
    lines = []
    if person_name:
        lines.append(f"Caller name: {person_name}")
    for k, v in facts.items():
        lines.append(f"{k}: {v}")
    content = "Confirmed facts: " + "; ".join(lines)
    return add_turn_memory(
        user_id,
        [{"role": "user", "content": content}],
        call_id=call_id,
        retention_tier=retention_tier,
    )


def add_turn_memory(
    user_id: str,
    messages: list[dict[str, str]],
    *,
    call_id: str = "",
    retention_tier: str = "active",
) -> dict[str, Any]:
    """Best-effort Mem0 add. Never raises to caller; increments write_errors on failure."""
    global _write_errors, _pii_skipped
    started = time.perf_counter()
    blob = " ".join(m.get("content", "") for m in messages)
    if contains_pii(blob):
        _pii_skipped += 1
        logger.info(
            "memory_pii_skipped call_id={} user_id={}",
            call_id or "-",
            user_id,
        )
        return {
            "status": "skipped_pii",
            "latency_ms": round((time.perf_counter() - started) * 1000, 2),
        }
    try:
        mem = get_memory()
        tier = str(retention_tier or "active").lower()
        if tier not in ("active", "churned", "never_onboarded"):
            tier = "active"
        meta = {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "call_id": call_id,
            "retention_tier": tier,
        }
        # Default infer=False: store raw snippets without Groq extraction
        # (Mem0's infer prompts exceed free-tier TPM). Set MEMORY_MEM0_INFER=1
        # to enable LLM fact extraction when quota allows.
        infer = os.getenv("MEMORY_MEM0_INFER", "0").strip().lower() in (
            "1",
            "true",
            "yes",
        )
        mem.add(messages, user_id=user_id, metadata=meta, infer=infer)
        return {
            "status": "ok",
            "infer": infer,
            "latency_ms": round((time.perf_counter() - started) * 1000, 2),
        }
    except Exception as exc:  # noqa: BLE001
        _write_errors += 1
        reason = _classify_write_error(exc)
        logger.warning(
            "memory_mem0_write_failed call_id={} user_id={} reason={} err={}",
            call_id or "-",
            user_id,
            reason,
            str(exc)[:300],
        )
        return {
            "status": "error",
            "reason": reason,
            "latency_ms": round((time.perf_counter() - started) * 1000, 2),
            "error": str(exc)[:200],
        }


def _tier_cutoff_seconds() -> dict[str, float]:
    """Return {tier: cutoff_epoch_seconds}. Points older than the cutoff are purged."""
    now = time.time()
    return {
        "active": now - retention_days_default() * 86400,
        "churned": now - retention_days_churned() * 86400,
        "never_onboarded": now - retention_days_never_onboarded() * 86400,
    }


def purge_expired_memories() -> int:
    """Delete Mem0/Qdrant points older than the configured retention tier.

    Tier is read from ``payload["retention_tier"]`` when present; otherwise
    falls back to the active-default window (MEMORY_RETENTION_DAYS). Points
    without ``created_at`` are left untouched (best-effort).
    """
    from qdrant_client.http import models as qm

    cutoffs = _tier_cutoff_seconds()
    default_cutoff = cutoffs["active"]
    client_mod = __import__("voice_agent.memory_faq", fromlist=["get_qdrant_client"])
    client = client_mod.get_qdrant_client()
    name = mem0_collection()
    try:
        existing = {c.name for c in client.get_collections().collections}
        if name not in existing:
            return 0
    except Exception as exc:  # noqa: BLE001
        logger.warning("memory_purge_list_failed err={}", exc)
        return 0

    deleted = 0
    offset = None
    deleted_by_tier: dict[str, int] = {"active": 0, "churned": 0, "never_onboarded": 0}
    try:
        while True:
            points, offset = client.scroll(
                collection_name=name,
                limit=64,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            stale_ids = []
            for p in points:
                payload = p.payload or {}
                meta = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}
                created = payload.get("created_at") or meta.get("created_at")
                if not created:
                    continue
                try:
                    if isinstance(created, (int, float)):
                        ts = float(created)
                    else:
                        ts = datetime.fromisoformat(str(created).replace("Z", "+00:00")).timestamp()
                except ValueError:
                    continue
                tier = str(payload.get("retention_tier") or meta.get("retention_tier") or "active").lower()
                cutoff = cutoffs.get(tier, default_cutoff)
                if ts < cutoff:
                    stale_ids.append(p.id)
                    deleted_by_tier[tier] = deleted_by_tier.get(tier, 0) + 1
            if stale_ids:
                client.delete(
                    collection_name=name,
                    points_selector=qm.PointIdsList(points=stale_ids),
                )
                deleted += len(stale_ids)
            if offset is None:
                break
    except Exception as exc:  # noqa: BLE001
        logger.warning("memory_purge_failed err={}", exc)
        return deleted
    if deleted:
        logger.info(
            "memory_purge_expired collection={} deleted={} by_tier={} tiers_days={}",
            name,
            deleted,
            deleted_by_tier,
            {
                "active": retention_days_default(),
                "churned": retention_days_churned(),
                "never_onboarded": retention_days_never_onboarded(),
            },
        )
    return deleted


def purge_user_memories(user_id: str) -> None:
    """Operator wipe for a single caller user_id."""
    mem = get_memory()
    try:
        mem.delete_all(user_id=user_id)
        logger.info("memory_user_purged user_id={}", user_id)
    except Exception as exc:  # noqa: BLE001
        # Fallback: some versions use delete_all differently
        logger.warning("memory_user_purge_failed user_id={} err={}", user_id, exc)
        raise
