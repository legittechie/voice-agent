"""Knowledge Base Manager v1 — ingest, chunk, index, version by kb_id.

One shared hybrid index (BM25 + Qdrant) tagged with ``kb_id``. Agent instances
point at a kb_id via config; same retrieval code for every domain.

v1 non-goals: OCR, crawl, per-KB embedders, separate Qdrant collections.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from loguru import logger

from voice_agent.settings import PROJECT_ROOT

DEFAULT_KB_ROOT = PROJECT_ROOT / "data" / "kb"
DEFAULT_KB_ID = "schemes_v1"


def default_kb_id() -> str:
    return (
        os.getenv("DEFAULT_KB_ID", DEFAULT_KB_ID).strip() or DEFAULT_KB_ID
    )


def kb_root() -> Path:
    raw = os.getenv("KB_ROOT", "").strip()
    if raw:
        return Path(raw).expanduser()
    return DEFAULT_KB_ROOT


def kb_dir(kb_id: str) -> Path:
    safe = (kb_id or "").strip()
    if not safe or "/" in safe or "\\" in safe or ".." in safe:
        raise ValueError(f"invalid kb_id: {kb_id!r}")
    return kb_root() / safe


def load_manifest(kb_id: str) -> dict[str, Any]:
    path = kb_dir(kb_id) / "manifest.json"
    if not path.is_file():
        raise RuntimeError(f"KB manifest missing: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise RuntimeError(f"KB manifest invalid: {path}")
    if str(data.get("kb_id") or "").strip() != kb_id:
        raise RuntimeError(
            f"KB manifest kb_id mismatch: file={data.get('kb_id')!r} expected={kb_id!r}"
        )
    return data


def _resolve_source(raw: str, *, kb_id: str) -> Path:
    p = Path(raw)
    if not p.is_absolute():
        candidate = PROJECT_ROOT / p
        if candidate.is_file():
            return candidate
        candidate = kb_dir(kb_id) / p
        if candidate.is_file():
            return candidate
    if p.is_file():
        return p
    raise RuntimeError(f"KB source missing for {kb_id}: {raw}")


def load_kb_docs(kb_id: str) -> list[dict[str, Any]]:
    """Load FAQ-style rows for a kb_id from its manifest sources."""
    from voice_agent.memory_faq import load_faq_docs_for_kb

    manifest = load_manifest(kb_id)
    sources = list(manifest.get("sources") or [])
    if not sources:
        raise RuntimeError(f"KB {kb_id} has no sources in manifest")
    paths = [_resolve_source(str(s), kb_id=kb_id) for s in sources]
    version = str(manifest.get("kb_version") or "1").strip() or "1"
    return load_faq_docs_for_kb(kb_id, paths, kb_version=version)


def list_kb_ids() -> list[str]:
    root = kb_root()
    if not root.is_dir():
        return []
    out: list[str] = []
    for child in sorted(root.iterdir()):
        if child.is_dir() and (child / "manifest.json").is_file():
            out.append(child.name)
    return out


def ingest_kb(
    kb_id: str,
    *,
    rebuild: bool | None = None,
    replace: bool = False,
) -> dict[str, Any]:
    """Index one KB into shared Qdrant + in-process BM25. Returns summary."""
    from voice_agent.memory_faq import index_kb_docs

    docs = load_kb_docs(kb_id)
    manifest = load_manifest(kb_id)
    version = str(manifest.get("kb_version") or "1")
    count = index_kb_docs(
        kb_id, docs, kb_version=version, rebuild=rebuild, replace=replace
    )
    summary = {
        "kb_id": kb_id,
        "kb_version": version,
        "count": count,
        "status": "ok",
        "replaced": bool(replace),
    }
    logger.info(
        "kb_indexed kb_id={} version={} count={} replace={}",
        kb_id,
        version,
        count,
        replace,
    )
    return summary


def ingest_default_kbs(*, rebuild: bool | None = None) -> dict[str, Any]:
    """Seed schemes_v1 (+ optional EXTRA_KB_IDS). Used at bot startup."""
    ids = [default_kb_id()]
    extra = os.getenv("EXTRA_KB_IDS", "").strip()
    if extra:
        for part in extra.split(","):
            kid = part.strip()
            if kid and kid not in ids:
                ids.append(kid)
    if rebuild is None:
        rebuild = os.getenv("MEMORY_FAQ_REBUILD", "0").strip() in ("1", "true", "yes")
    results = []
    total = 0
    for i, kid in enumerate(ids):
        # Only the first KB may recreate the shared collection.
        summary = ingest_kb(kid, rebuild=(rebuild if i == 0 else False))
        results.append(summary)
        total += int(summary.get("count") or 0)
    return {"kbs": results, "total": total}


def search_kb(
    kb_id: str,
    query: str,
    *,
    preferred_lang: str | None = None,
    top_k: int = 10,
) -> dict[str, Any]:
    """Hybrid search scoped to one kb_id."""
    from voice_agent.memory_faq import search_faq

    return search_faq(
        query,
        kb_id=kb_id,
        preferred_lang=preferred_lang,
        top_k=top_k,
    )
