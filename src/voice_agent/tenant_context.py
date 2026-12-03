"""Request-scoped tenant context (Track D). Never trust client-only tenant_id."""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass

from fastapi import Depends, Header, HTTPException, Query

from voice_agent.auth import AuthPrincipal, require_principal
from voice_agent.tenant_db import get_membership, session_scope

_tenant_ctx: ContextVar[TenantContext | None] = ContextVar("tenant_ctx", default=None)


@dataclass(frozen=True)
class TenantContext:
    tenant_id: str
    user_id: str
    role: str
    kb_id: str
    agent_id: str


def get_tenant_context() -> TenantContext | None:
    return _tenant_ctx.get()


def set_tenant_context(ctx: TenantContext | None):
    return _tenant_ctx.set(ctx)


def reset_tenant_context(token) -> None:
    _tenant_ctx.reset(token)


def require_tenant_role(*roles: str):
    """FastAPI dependency: principal must belong to tenant with one of roles."""

    async def _dep(
        principal: AuthPrincipal = Depends(require_principal),
        x_tenant_id: str | None = Header(default=None, alias="X-Tenant-Id"),
        tenant_id: str | None = Query(default=None),
    ) -> TenantContext:
        tid = (x_tenant_id or tenant_id or "").strip()
        if not tid:
            # Single-membership convenience: auto-select if exactly one.
            if len(principal.memberships) == 1:
                tid = principal.memberships[0]["tenant_id"]
            else:
                raise HTTPException(
                    status_code=400,
                    detail="tenant_id required (X-Tenant-Id or ?tenant_id=)",
                )
        match = next((m for m in principal.memberships if m["tenant_id"] == tid), None)
        if match is None:
            # Re-check DB (memberships on principal may be stale in long-lived tokens).
            with session_scope() as session:
                row = get_membership(session, tid, principal.user_id)
                if row is None:
                    raise HTTPException(status_code=403, detail="not a member of tenant")
                role = row.role
                kb_id = row.tenant.kb_id
                agent_id = (
                    row.tenant.agent_config.agent_id
                    if row.tenant.agent_config
                    else tid
                )
        else:
            role = match["role"]
            kb_id = match["kb_id"]
            agent_id = match["agent_id"]

        if roles and role not in roles:
            raise HTTPException(status_code=403, detail=f"requires role in {roles}")
        ctx = TenantContext(
            tenant_id=tid,
            user_id=principal.user_id,
            role=role,
            kb_id=kb_id,
            agent_id=agent_id,
        )
        set_tenant_context(ctx)
        return ctx

    return _dep
