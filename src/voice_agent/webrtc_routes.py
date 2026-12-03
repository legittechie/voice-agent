"""Track C — SmallWebRTC FastAPI routes + Track D authenticated join token."""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, Header, HTTPException, Query
from loguru import logger
from pydantic import BaseModel, Field

from voice_agent.auth import decode_bearer_token, extract_bearer
from voice_agent.bot import run_bot_from_webrtc
from voice_agent.session_transcript import get_transcripts
from voice_agent.tenant_db import get_membership, get_tenant, session_scope
from voice_agent.webrtc_auth import (
    mint_webrtc_token,
    require_webrtc_join_secret,
    verify_webrtc_token,
    webrtc_join_secret,
)

router = APIRouter(tags=["webrtc"])

_handler = None


def get_webrtc_handler():
    global _handler
    if _handler is None:
        from pipecat.transports.smallwebrtc.request_handler import (
            ConnectionMode,
            SmallWebRTCRequestHandler,
        )

        _handler = SmallWebRTCRequestHandler(connection_mode=ConnectionMode.MULTIPLE)
    return _handler


async def close_webrtc_handler() -> None:
    global _handler
    if _handler is not None:
        await _handler.close()
        _handler = None


class TokenRequest(BaseModel):
    secret: str | None = None
    ttl_s: int = Field(default=300, ge=60, le=3600)
    tenant_id: str | None = None


class OfferBody(BaseModel):
    sdp: str
    type: str
    pc_id: str | None = None
    restart_pc: bool | None = None
    request_data: dict[str, Any] | None = None
    token: str | None = None


class IceCandidateBody(BaseModel):
    candidate: str
    sdp_mid: str | None = None
    sdp_mline_index: int | None = None


class PatchBody(BaseModel):
    pc_id: str
    candidates: list[IceCandidateBody]
    token: str | None = None


def _extract_token(
    body_token: str | None,
    authorization: str | None,
    x_webrtc_token: str | None,
) -> str:
    if body_token:
        return body_token.strip()
    if x_webrtc_token:
        return x_webrtc_token.strip()
    if authorization and authorization.lower().startswith("bearer "):
        return authorization[7:].strip()
    return ""


def _resolve_tenant_bind(tenant_id: str, user_id: str) -> dict[str, str]:
    with session_scope() as session:
        membership = get_membership(session, tenant_id, user_id)
        if membership is None:
            raise PermissionError("not a member of tenant")
        tenant = get_tenant(session, tenant_id)
        if tenant is None or tenant.agent_config is None:
            raise PermissionError("tenant or agent config missing")
        return {
            "tenant_id": tenant.id,
            "kb_id": tenant.kb_id,
            "agent_id": tenant.agent_config.agent_id,
            "role": membership.role,
        }


@router.post("/webrtc/token")
async def webrtc_token(
    body: TokenRequest,
    authorization: str | None = Header(default=None),
    x_access_token: str | None = Header(default=None, alias="X-Access-Token"),
    x_webrtc_secret: str | None = Header(default=None, alias="X-WebRTC-Secret"),
    x_tenant_id: str | None = Header(default=None, alias="X-Tenant-Id"),
) -> dict[str, Any]:
    """Mint join token.

    Product path: Bearer access token + tenant membership (server binds kb/agent).
    Break-glass: WEBRTC_JOIN_SECRET (process AGENT_INSTANCE) when no access token.
    """
    access = extract_bearer(authorization, x_access_token)
    if access:
        try:
            principal = decode_bearer_token(access)
        except PermissionError as exc:
            raise HTTPException(status_code=401, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        tid = (body.tenant_id or x_tenant_id or "").strip()
        if not tid:
            if len(principal.memberships) == 1:
                tid = str(principal.memberships[0]["tenant_id"])
            else:
                raise HTTPException(
                    status_code=400,
                    detail="tenant_id required when user has multiple tenants",
                )
        try:
            bind = _resolve_tenant_bind(tid, principal.user_id)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        return mint_webrtc_token(
            ttl_s=body.ttl_s,
            tenant_id=bind["tenant_id"],
            kb_id=bind["kb_id"],
            agent_id=bind["agent_id"],
            user_id=principal.user_id,
        )

    # Break-glass shared secret (local demos / CI).
    expected = webrtc_join_secret()
    if not expected:
        raise HTTPException(
            status_code=401,
            detail="Bearer access token required (or set WEBRTC_JOIN_SECRET for break-glass)",
        )
    provided = (body.secret or x_webrtc_secret or "").strip()
    if provided != expected:
        raise HTTPException(status_code=401, detail="invalid WEBRTC_JOIN_SECRET")
    _ = require_webrtc_join_secret()
    return mint_webrtc_token(ttl_s=body.ttl_s)


@router.get("/webrtc/transcript")
async def webrtc_transcript(
    session_id: str = Query(...),
    after: int = Query(0, ge=0),
    authorization: str | None = Header(default=None),
    x_webrtc_token: str | None = Header(default=None, alias="X-WebRTC-Token"),
    token: str | None = Query(default=None),
) -> dict[str, Any]:
    """Poll live ASR/assistant lines for the minimal browser client."""
    raw = _extract_token(token, authorization, x_webrtc_token)
    try:
        claims = verify_webrtc_token(raw)
    except PermissionError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc
    if claims.get("session_id") != session_id:
        raise HTTPException(status_code=403, detail="session_id mismatch")
    lines = get_transcripts(session_id, after_seq=after)
    next_seq = lines[-1]["seq"] if lines else after
    return {"session_id": session_id, "lines": lines, "next_after": next_seq}


@router.post("/webrtc/offer")
async def webrtc_offer(
    body: OfferBody,
    authorization: str | None = Header(default=None),
    x_webrtc_token: str | None = Header(default=None, alias="X-WebRTC-Token"),
) -> dict[str, Any]:
    token = _extract_token(body.token, authorization, x_webrtc_token)
    try:
        claims = verify_webrtc_token(token)
    except PermissionError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc

    from pipecat.transports.smallwebrtc.request_handler import SmallWebRTCRequest

    # Security: overwrite client-supplied scope from validated claims (never setdefault).
    request_data = dict(body.request_data or {})
    request_data["session_id"] = claims["session_id"]
    request_data["kb_id"] = claims["kb_id"]
    request_data["agent_id"] = claims["agent_id"]
    request_data["tenant_id"] = claims.get("tenant_id") or claims["kb_id"]
    request_data["user_id"] = claims.get("user_id") or ""

    req = SmallWebRTCRequest(
        sdp=body.sdp,
        type=body.type,
        pc_id=body.pc_id,
        restart_pc=body.restart_pc,
        request_data=request_data,
    )

    async def _on_connection(connection) -> None:
        asyncio.create_task(run_bot_from_webrtc(connection, request_data))

    try:
        answer = await get_webrtc_handler().handle_web_request(
            request=req,
            webrtc_connection_callback=_on_connection,
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("webrtc_offer_failed")
        raise HTTPException(status_code=500, detail=str(exc)[:300]) from exc
    if not answer:
        raise HTTPException(status_code=500, detail="no SDP answer")
    return answer


@router.patch("/webrtc/offer")
async def webrtc_ice(
    body: PatchBody,
    authorization: str | None = Header(default=None),
    x_webrtc_token: str | None = Header(default=None, alias="X-WebRTC-Token"),
) -> dict[str, str]:
    token = _extract_token(body.token, authorization, x_webrtc_token)
    try:
        verify_webrtc_token(token)
    except PermissionError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc

    from pipecat.transports.smallwebrtc.request_handler import (
        IceCandidate,
        SmallWebRTCPatchRequest,
    )

    patch = SmallWebRTCPatchRequest(
        pc_id=body.pc_id,
        candidates=[
            IceCandidate(
                candidate=c.candidate,
                sdp_mid=c.sdp_mid or "",
                sdp_mline_index=int(c.sdp_mline_index or 0),
            )
            for c in body.candidates
        ],
    )
    await get_webrtc_handler().handle_patch_request(patch)
    return {"status": "ok"}
