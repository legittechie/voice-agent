"""Track D — auth + admin API routes."""

from __future__ import annotations

import re
from typing import Any
from uuid import uuid4

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field
from sqlalchemy import select

from voice_agent.auth import (
    AuthPrincipal,
    auth_mode,
    mint_dev_token,
    require_principal,
)
from voice_agent.document_ingest import create_tenant_kb_skeleton, process_document
from voice_agent.object_store import delete_object, put_bytes
from voice_agent.tenant_context import TenantContext, require_tenant_role
from voice_agent.tenant_db import (
    AgentConfig,
    Document,
    Tenant,
    TenantMember,
    agent_config_to_dict,
    get_membership,
    get_tenant,
    init_db,
    list_memberships,
    session_scope,
    write_audit,
)

auth_router = APIRouter(tags=["auth"])
admin_router = APIRouter(prefix="/admin/api", tags=["admin"])


class DevLoginBody(BaseModel):
    user_id: str = Field(min_length=1, max_length=128)
    ttl_s: int = Field(default=3600, ge=60, le=86400)
    email: str = ""


class CreateTenantBody(BaseModel):
    tenant_id: str = Field(min_length=2, max_length=64)
    name: str = Field(min_length=1, max_length=256)
    kb_id: str | None = None
    admin_user_id: str | None = None


class UpdateAgentBody(BaseModel):
    agent_name: str | None = None
    agent_name_hi: str | None = None
    system_instructions: str | None = None
    lang_default: str | None = None
    tts_voice_hi: str | None = None
    tts_voice_en: str | None = None
    flow_id: str | None = None


class AddMemberBody(BaseModel):
    user_id: str = Field(min_length=1, max_length=128)
    role: str = Field(default="tenant_user")


def _safe_id(raw: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9_-]+", "_", (raw or "").strip()).strip("_").lower()
    if not s or ".." in s:
        raise ValueError("invalid id")
    return s[:64]


@auth_router.post("/auth/dev-login")
async def dev_login(body: DevLoginBody) -> dict[str, Any]:
    if auth_mode() != "dev":
        raise HTTPException(status_code=404, detail="AUTH_MODE is not dev")
    init_db()
    try:
        return mint_dev_token(user_id=body.user_id.strip(), ttl_s=body.ttl_s, email=body.email)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@auth_router.get("/auth/me")
async def auth_me(principal: AuthPrincipal = Depends(require_principal)) -> dict[str, Any]:
    # Refresh memberships from DB
    with session_scope() as session:
        rows = list_memberships(session, principal.user_id)
        memberships = []
        for row in rows:
            t = get_tenant(session, row.tenant_id)
            if not t:
                continue
            memberships.append(
                {
                    "tenant_id": t.id,
                    "role": row.role,
                    "kb_id": t.kb_id,
                    "agent_id": t.agent_config.agent_id if t.agent_config else t.id,
                    "name": t.name,
                }
            )
    return {
        "user_id": principal.user_id,
        "email": principal.email,
        "auth_mode": auth_mode(),
        "memberships": memberships,
    }


@admin_router.get("/tenants")
async def list_my_tenants(
    principal: AuthPrincipal = Depends(require_principal),
) -> dict[str, Any]:
    with session_scope() as session:
        rows = list_memberships(session, principal.user_id)
        items = []
        for row in rows:
            t = get_tenant(session, row.tenant_id)
            if t:
                items.append(
                    {
                        "tenant_id": t.id,
                        "name": t.name,
                        "kb_id": t.kb_id,
                        "role": row.role,
                    }
                )
    return {"tenants": items}


@admin_router.post("/tenants")
async def create_tenant(
    body: CreateTenantBody,
    principal: AuthPrincipal = Depends(require_principal),
) -> dict[str, Any]:
    """Create a new logical tenant space (any authenticated user may bootstrap one in V1)."""
    try:
        tid = _safe_id(body.tenant_id)
        kb_id = _safe_id(body.kb_id or f"{tid}_kb")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    admin_uid = (body.admin_user_id or principal.user_id).strip()
    with session_scope() as session:
        if session.get(Tenant, tid):
            raise HTTPException(status_code=409, detail="tenant already exists")
        existing_kb = session.scalar(select(Tenant).where(Tenant.kb_id == kb_id))
        if existing_kb:
            raise HTTPException(status_code=409, detail="kb_id already in use")
        session.add(Tenant(id=tid, name=body.name.strip(), kb_id=kb_id))
        session.add(
            AgentConfig(
                tenant_id=tid,
                agent_id=tid,
                agent_name=body.name.strip(),
                agent_name_hi=body.name.strip(),
                flow_id="patika_schemes_v1",
                lang_default="hi",
            )
        )
        session.add(
            TenantMember(tenant_id=tid, user_id=admin_uid, role="tenant_admin")
        )
        write_audit(
            session,
            tenant_id=tid,
            user_id=principal.user_id,
            action="tenant_created",
            detail={"kb_id": kb_id, "admin_user_id": admin_uid},
        )
    create_tenant_kb_skeleton(tid, kb_id, body.name.strip())
    return {"tenant_id": tid, "kb_id": kb_id, "admin_user_id": admin_uid}


@admin_router.get("/agent")
async def get_agent(
    ctx: TenantContext = Depends(require_tenant_role("tenant_admin", "tenant_user")),
) -> dict[str, Any]:
    with session_scope() as session:
        tenant = get_tenant(session, ctx.tenant_id)
        if not tenant or not tenant.agent_config:
            raise HTTPException(status_code=404, detail="agent config missing")
        return agent_config_to_dict(tenant.agent_config, tenant)


@admin_router.patch("/agent")
async def patch_agent(
    body: UpdateAgentBody,
    ctx: TenantContext = Depends(require_tenant_role("tenant_admin")),
) -> dict[str, Any]:
    with session_scope() as session:
        cfg = session.get(AgentConfig, ctx.tenant_id)
        tenant = get_tenant(session, ctx.tenant_id)
        if not cfg or not tenant:
            raise HTTPException(status_code=404, detail="agent config missing")
        for field, value in body.model_dump(exclude_none=True).items():
            setattr(cfg, field, value)
        write_audit(
            session,
            tenant_id=ctx.tenant_id,
            user_id=ctx.user_id,
            action="agent_config_updated",
            detail=body.model_dump(exclude_none=True),
        )
        return agent_config_to_dict(cfg, tenant)


@admin_router.get("/documents")
async def list_documents(
    ctx: TenantContext = Depends(require_tenant_role("tenant_admin", "tenant_user")),
) -> dict[str, Any]:
    with session_scope() as session:
        rows = session.scalars(
            select(Document)
            .where(Document.tenant_id == ctx.tenant_id)
            .order_by(Document.created_at.desc())
        ).all()
        items = [
            {
                "id": d.id,
                "filename": d.filename,
                "content_type": d.content_type,
                "status": d.status,
                "chunk_count": d.chunk_count,
                "error": d.error,
                "created_at": d.created_at.isoformat() if d.created_at else None,
            }
            for d in rows
        ]
    return {"documents": items, "tenant_id": ctx.tenant_id}


@admin_router.post("/documents")
async def upload_document(
    ctx: TenantContext = Depends(require_tenant_role("tenant_admin")),
    file: UploadFile = File(...),
    process_now: bool = Form(default=True),
) -> dict[str, Any]:
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="empty file")
    if len(data) > 20 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="file too large (20MB max)")
    doc_id = uuid4().hex
    filename = file.filename or "upload.bin"
    object_key = f"{ctx.tenant_id}/{doc_id}/{filename}"
    put_bytes(object_key, data, content_type=file.content_type or "")
    with session_scope() as session:
        session.add(
            Document(
                id=doc_id,
                tenant_id=ctx.tenant_id,
                filename=filename,
                content_type=file.content_type or "",
                object_key=object_key,
                status="uploaded",
            )
        )
        write_audit(
            session,
            tenant_id=ctx.tenant_id,
            user_id=ctx.user_id,
            action="document_uploaded",
            detail={"document_id": doc_id, "filename": filename, "bytes": len(data)},
        )
    result: dict[str, Any] = {"document_id": doc_id, "status": "uploaded"}
    if process_now:
        try:
            result = process_document(
                tenant_id=ctx.tenant_id, document_id=doc_id, user_id=ctx.user_id
            )
        except Exception as exc:  # noqa: BLE001
            with session_scope() as session:
                doc = session.get(Document, doc_id)
                if doc:
                    doc.status = "failed"
                    doc.error = str(exc)[:500]
            raise HTTPException(status_code=500, detail=f"ingest failed: {exc}") from exc
    return result


@admin_router.post("/documents/{document_id}/reindex")
async def reindex_document(
    document_id: str,
    ctx: TenantContext = Depends(require_tenant_role("tenant_admin")),
) -> dict[str, Any]:
    try:
        return process_document(
            tenant_id=ctx.tenant_id, document_id=document_id, user_id=ctx.user_id
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc)[:300]) from exc


@admin_router.delete("/documents/{document_id}")
async def delete_document(
    document_id: str,
    ctx: TenantContext = Depends(require_tenant_role("tenant_admin")),
) -> dict[str, Any]:
    with session_scope() as session:
        doc = session.get(Document, document_id)
        if doc is None or doc.tenant_id != ctx.tenant_id:
            raise HTTPException(status_code=404, detail="document not found")
        key = doc.object_key
        tenant = get_tenant(session, ctx.tenant_id)
        kb_id = tenant.kb_id if tenant else ""
        session.delete(doc)
        write_audit(
            session,
            tenant_id=ctx.tenant_id,
            user_id=ctx.user_id,
            action="document_deleted",
            detail={"document_id": document_id},
        )
    delete_object(key)
    ingest_summary: dict[str, Any] = {}
    if kb_id:
        from voice_agent.document_ingest import remove_document_from_kb

        try:
            ingest_summary = remove_document_from_kb(
                tenant_id=ctx.tenant_id, document_id=document_id, kb_id=kb_id
            )
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(
                status_code=500, detail=f"deleted file but reindex failed: {exc}"
            ) from exc
    return {
        "status": "deleted",
        "document_id": document_id,
        "ingest": ingest_summary,
    }


@admin_router.post("/members")
async def add_member(
    body: AddMemberBody,
    ctx: TenantContext = Depends(require_tenant_role("tenant_admin")),
) -> dict[str, Any]:
    role = body.role.strip()
    if role not in ("tenant_admin", "tenant_user"):
        raise HTTPException(status_code=400, detail="role must be tenant_admin|tenant_user")
    with session_scope() as session:
        existing = get_membership(session, ctx.tenant_id, body.user_id.strip())
        if existing:
            existing.role = role
        else:
            session.add(
                TenantMember(
                    tenant_id=ctx.tenant_id,
                    user_id=body.user_id.strip(),
                    role=role,
                )
            )
        write_audit(
            session,
            tenant_id=ctx.tenant_id,
            user_id=ctx.user_id,
            action="member_upserted",
            detail={"member_user_id": body.user_id.strip(), "role": role},
        )
    return {"tenant_id": ctx.tenant_id, "user_id": body.user_id.strip(), "role": role}


@admin_router.get("/members")
async def list_members(
    ctx: TenantContext = Depends(require_tenant_role("tenant_admin")),
) -> dict[str, Any]:
    with session_scope() as session:
        rows = session.scalars(
            select(TenantMember).where(TenantMember.tenant_id == ctx.tenant_id)
        ).all()
        items = [{"user_id": r.user_id, "role": r.role} for r in rows]
    return {"members": items, "tenant_id": ctx.tenant_id}
