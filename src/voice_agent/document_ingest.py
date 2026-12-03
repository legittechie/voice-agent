"""Document extract → chunk → FAQ-style index for a tenant kb_id."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from loguru import logger

from voice_agent.kb_manager import ingest_kb, kb_dir
from voice_agent.object_store import get_bytes
from voice_agent.tenant_db import Document, get_tenant, session_scope, write_audit

# Seed packs that must leave the tenant KB once any admin upload is present.
_DEFAULT_SEED_SOURCE_MARKERS = (
    "data/faq/schemes.en.json",
    "data/faq/schemes.hi.json",
    "schemes.en.json",
    "schemes.hi.json",
    "empty.en.json",
)


def _chunk_text(text: str, *, max_chars: int = 1200) -> list[str]:
    text = (text or "").strip()
    if not text:
        return []
    # Prefer paragraph splits, then hard-wrap.
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    buf = ""
    for para in paras:
        if len(para) > max_chars:
            if buf:
                chunks.append(buf.strip())
                buf = ""
            for i in range(0, len(para), max_chars):
                chunks.append(para[i : i + max_chars].strip())
            continue
        if len(buf) + len(para) + 2 > max_chars:
            if buf:
                chunks.append(buf.strip())
            buf = para
        else:
            buf = f"{buf}\n\n{para}" if buf else para
    if buf.strip():
        chunks.append(buf.strip())
    return chunks


def extract_text(filename: str, data: bytes, content_type: str = "") -> str:
    name = (filename or "").lower()
    ctype = (content_type or "").lower()
    if name.endswith(".json") or "json" in ctype:
        # FAQ pack or raw JSON — stringify answers if FAQ-shaped.
        parsed = json.loads(data.decode("utf-8"))
        if isinstance(parsed, list):
            lines: list[str] = []
            for row in parsed:
                if not isinstance(row, dict):
                    continue
                q = str(row.get("question") or "").strip()
                a = str(row.get("answer") or "").strip()
                if q or a:
                    lines.append(f"Q: {q}\nA: {a}")
            if lines:
                return "\n\n".join(lines)
        return json.dumps(parsed, ensure_ascii=False, indent=2)
    if name.endswith(".pdf") or "pdf" in ctype:
        try:
            from pypdf import PdfReader
            import io

            reader = PdfReader(io.BytesIO(data))
            parts = []
            for page in reader.pages:
                parts.append(page.extract_text() or "")
            return "\n\n".join(parts)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"PDF extract failed: {exc}") from exc
    # Markdown / plain text / unknown → utf-8
    return data.decode("utf-8", errors="replace")


def _is_default_seed_source(raw: str) -> bool:
    s = (raw or "").strip().replace("\\", "/")
    if not s:
        return False
    name = Path(s).name.lower()
    if name in ("schemes.en.json", "schemes.hi.json", "empty.en.json"):
        return True
    lowered = s.lower()
    return any(marker in lowered for marker in _DEFAULT_SEED_SOURCE_MARKERS)


def _is_upload_source(raw: str) -> bool:
    name = Path((raw or "").strip()).name.lower()
    return name.startswith("upload_") and name.endswith(".json")


def strip_default_seed_sources(sources: list[str]) -> list[str]:
    """Drop schemes/empty seed packs when tenant uploads exist."""
    cleaned = [str(s).strip() for s in sources if str(s).strip()]
    has_upload = any(_is_upload_source(s) for s in cleaned)
    if not has_upload:
        return cleaned
    return [s for s in cleaned if not _is_default_seed_source(s)]


def upload_pack_name(document_id: str) -> str:
    return f"upload_{document_id[:12]}.en.json"


def _faq_rows_from_chunks(
    *,
    tenant_id: str,
    doc_id: str,
    filename: str,
    chunks: list[str],
) -> list[dict[str, Any]]:
    """Index chunks so lexical/semantic search matches document content, not just titles."""
    rows: list[dict[str, Any]] = []
    stem = Path(filename).stem[:80] or "doc"
    stem_tokens = [t for t in re.split(r"[_\-\s.]+", stem) if len(t) > 2][:12]
    for i, chunk in enumerate(chunks):
        base = f"{doc_id[:12]}_{i}"
        # Put real content in question so BM25/dense retrieve on user queries.
        q = chunk[:400].replace("\n", " ").strip()
        rows.append(
            {
                "base_id": base,
                "lang": "en",
                "title": f"{stem} · part {i + 1}",
                "question": q or f"{stem} section {i + 1}",
                "answer": chunk,
                "keywords": [stem, tenant_id, "document", "upload", *stem_tokens],
            }
        )
    return rows


def _write_manifest(kb_id: str, sources: list[str], *, description: str = "") -> dict[str, Any]:
    kb_path = kb_dir(kb_id)
    kb_path.mkdir(parents=True, exist_ok=True)
    manifest_path = kb_path / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            manifest = {}
    else:
        manifest = {}
    version = str(manifest.get("kb_version") or "1").strip() or "1"
    try:
        version = str(int(version) + 1)
    except ValueError:
        version = "2"
    manifest["kb_id"] = kb_id
    manifest["kb_version"] = version
    manifest["sources"] = sources
    if description:
        manifest["description"] = description
    elif "description" not in manifest:
        manifest["description"] = f"Tenant KB {kb_id}"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def reindex_tenant_kb(kb_id: str) -> dict[str, Any]:
    """Replace Qdrant/BM25 for kb_id from current manifest (uploads only after strip)."""
    kb_path = kb_dir(kb_id)
    manifest_path = kb_path / "manifest.json"
    if not manifest_path.is_file():
        return {"kb_id": kb_id, "count": 0, "status": "missing_manifest"}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sources = strip_default_seed_sources(list(manifest.get("sources") or []))
    # Ensure empty KB still has a valid empty pack so ingest doesn't fail.
    if not sources:
        empty = kb_path / "empty.en.json"
        empty.write_text("[]\n", encoding="utf-8")
        sources = ["empty.en.json"]
    _write_manifest(kb_id, sources, description=str(manifest.get("description") or ""))
    return ingest_kb(kb_id, replace=True)


def process_document(
    *,
    tenant_id: str,
    document_id: str,
    user_id: str = "system",
) -> dict[str, Any]:
    """Load object → extract → write FAQ pack under kb dir → replace-index."""
    with session_scope() as session:
        tenant = get_tenant(session, tenant_id)
        if tenant is None:
            raise KeyError(f"unknown tenant: {tenant_id}")
        doc = session.get(Document, document_id)
        if doc is None or doc.tenant_id != tenant_id:
            raise KeyError(f"unknown document: {document_id}")
        kb_id = tenant.kb_id
        object_key = doc.object_key
        filename = doc.filename
        content_type = doc.content_type
        doc.status = "processing"
        doc.error = ""

    data = get_bytes(object_key)
    text = extract_text(filename, data, content_type)
    chunks = _chunk_text(text)
    if not chunks:
        with session_scope() as session:
            doc = session.get(Document, document_id)
            if doc:
                doc.status = "failed"
                doc.error = "no extractable text"
                write_audit(
                    session,
                    tenant_id=tenant_id,
                    user_id=user_id,
                    action="document_process_failed",
                    detail={"document_id": document_id, "error": "empty"},
                )
        return {"document_id": document_id, "status": "failed", "chunk_count": 0}

    rows = _faq_rows_from_chunks(
        tenant_id=tenant_id, doc_id=document_id, filename=filename, chunks=chunks
    )
    pack_name = upload_pack_name(document_id)
    kb_path = kb_dir(kb_id)
    kb_path.mkdir(parents=True, exist_ok=True)
    pack_path = kb_path / pack_name
    pack_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    manifest_path = kb_path / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        sources = list(manifest.get("sources") or [])
    else:
        sources = []
    if pack_name not in sources and str(pack_path) not in sources:
        sources.append(pack_name)
    # Drop default schemes/empty packs once tenant has uploaded documents.
    sources = strip_default_seed_sources(sources)
    _write_manifest(
        kb_id,
        sources,
        description=f"Tenant documents for {tenant_id}",
    )

    summary = ingest_kb(kb_id, replace=True)
    with session_scope() as session:
        doc = session.get(Document, document_id)
        if doc:
            doc.status = "indexed"
            doc.chunk_count = len(chunks)
            doc.error = ""
        write_audit(
            session,
            tenant_id=tenant_id,
            user_id=user_id,
            action="document_indexed",
            detail={
                "document_id": document_id,
                "chunk_count": len(chunks),
                "pack": pack_name,
                "stripped_default_seeds": True,
                "ingest": summary,
            },
        )
    logger.info(
        "document_indexed tenant_id={} doc_id={} chunks={} kb_id={} sources={}",
        tenant_id,
        document_id,
        len(chunks),
        kb_id,
        sources,
    )
    return {
        "document_id": document_id,
        "status": "indexed",
        "chunk_count": len(chunks),
        "kb_id": kb_id,
        "sources": sources,
        "ingest": summary,
    }


def remove_document_from_kb(*, tenant_id: str, document_id: str, kb_id: str) -> dict[str, Any]:
    """Remove upload pack for document_id and replace-index remaining sources."""
    pack_name = upload_pack_name(document_id)
    kb_path = kb_dir(kb_id)
    pack_path = kb_path / pack_name
    if pack_path.is_file():
        pack_path.unlink()
    manifest_path = kb_path / "manifest.json"
    sources: list[str] = []
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        sources = [
            s
            for s in list(manifest.get("sources") or [])
            if Path(str(s)).name != pack_name and str(s) != str(pack_path)
        ]
    sources = strip_default_seed_sources(sources)
    if not sources:
        empty = kb_path / "empty.en.json"
        empty.write_text("[]\n", encoding="utf-8")
        sources = ["empty.en.json"]
    _write_manifest(kb_id, sources, description=f"Tenant documents for {tenant_id}")
    return ingest_kb(kb_id, replace=True)


def create_tenant_kb_skeleton(tenant_id: str, kb_id: str, name: str) -> None:
    """Create empty KB manifest for a new tenant (no schemes seed)."""
    path = kb_dir(kb_id)
    path.mkdir(parents=True, exist_ok=True)
    manifest_path = path / "manifest.json"
    if not manifest_path.is_file():
        empty = path / "empty.en.json"
        empty.write_text("[]\n", encoding="utf-8")
        manifest_path.write_text(
            json.dumps(
                {
                    "kb_id": kb_id,
                    "kb_version": "1",
                    "sources": ["empty.en.json"],
                    "description": f"KB for tenant {name} ({tenant_id})",
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
