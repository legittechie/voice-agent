"""Track D auth — Keycloak JWT or AUTH_MODE=dev local HS256 tokens."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any

import jwt
from fastapi import Header, HTTPException
from jwt import PyJWKClient
from loguru import logger

from voice_agent.tenant_db import (
    agent_config_to_dict,
    get_tenant,
    list_memberships,
    session_scope,
)


@dataclass
class AuthPrincipal:
    user_id: str
    email: str = ""
    raw_claims: dict[str, Any] = field(default_factory=dict)
    memberships: list[dict[str, Any]] = field(default_factory=list)


def auth_mode() -> str:
    raw = (os.getenv("AUTH_MODE") or "dev").strip().lower()
    if raw in ("keycloak", "oidc"):
        return "keycloak"
    return "dev"


def dev_auth_secret() -> str:
    return (os.getenv("DEV_AUTH_SECRET") or "").strip()


def require_dev_auth_secret() -> str:
    secret = dev_auth_secret()
    if not secret:
        raise RuntimeError(
            "DEV_AUTH_SECRET must be set when AUTH_MODE=dev (Track D break-glass)."
        )
    return secret


def keycloak_issuer() -> str:
    return (os.getenv("KEYCLOAK_ISSUER") or "").strip().rstrip("/")


def keycloak_audience() -> str:
    return (os.getenv("KEYCLOAK_AUDIENCE") or "voice-agent").strip()


_jwks_client: PyJWKClient | None = None


def _get_jwks_client() -> PyJWKClient:
    global _jwks_client
    if _jwks_client is None:
        issuer = keycloak_issuer()
        if not issuer:
            raise RuntimeError("KEYCLOAK_ISSUER must be set when AUTH_MODE=keycloak")
        url = f"{issuer}/protocol/openid-connect/certs"
        _jwks_client = PyJWKClient(url, cache_keys=True)
    return _jwks_client


def _membership_payloads(user_id: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    with session_scope() as session:
        for row in list_memberships(session, user_id):
            tenant = get_tenant(session, row.tenant_id)
            if tenant is None:
                continue
            agent_id = tenant.agent_config.agent_id if tenant.agent_config else tenant.id
            out.append(
                {
                    "tenant_id": tenant.id,
                    "role": row.role,
                    "kb_id": tenant.kb_id,
                    "agent_id": agent_id,
                    "name": tenant.name,
                }
            )
    return out


def mint_dev_token(
    *,
    user_id: str,
    ttl_s: int = 3600,
    email: str = "",
) -> dict[str, Any]:
    """Mint HS256 access token for local/CI (AUTH_MODE=dev)."""
    secret = require_dev_auth_secret()
    now = int(time.time())
    memberships = _membership_payloads(user_id)
    claims = {
        "sub": user_id,
        "email": email or f"{user_id}@local.dev",
        "iat": now,
        "exp": now + max(60, ttl_s),
        "iss": "voice-agent-dev",
        "aud": "voice-agent",
        "memberships": memberships,
    }
    token = jwt.encode(claims, secret, algorithm="HS256")
    return {
        "access_token": token,
        "token_type": "Bearer",
        "expires_in": max(60, ttl_s),
        "user_id": user_id,
        "memberships": memberships,
    }


def decode_bearer_token(token: str) -> AuthPrincipal:
    raw = (token or "").strip()
    if not raw:
        raise PermissionError("missing bearer token")
    mode = auth_mode()
    if mode == "dev":
        secret = require_dev_auth_secret()
        try:
            claims = jwt.decode(
                raw,
                secret,
                algorithms=["HS256"],
                audience="voice-agent",
                options={"require": ["exp", "sub"]},
            )
        except jwt.PyJWTError as exc:
            raise PermissionError(f"invalid token: {exc}") from exc
        user_id = str(claims.get("sub") or "").strip()
        memberships = claims.get("memberships")
        if not isinstance(memberships, list):
            memberships = _membership_payloads(user_id)
        return AuthPrincipal(
            user_id=user_id,
            email=str(claims.get("email") or ""),
            raw_claims=dict(claims),
            memberships=list(memberships),
        )

    # Keycloak
    try:
        signing_key = _get_jwks_client().get_signing_key_from_jwt(raw)
        claims = jwt.decode(
            raw,
            signing_key.key,
            algorithms=["RS256"],
            audience=keycloak_audience(),
            issuer=keycloak_issuer(),
            options={"require": ["exp", "sub"]},
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("keycloak_jwt_invalid err={}", exc)
        raise PermissionError(f"invalid Keycloak token: {exc}") from exc
    user_id = str(claims.get("preferred_username") or claims.get("sub") or "").strip()
    return AuthPrincipal(
        user_id=user_id,
        email=str(claims.get("email") or ""),
        raw_claims=dict(claims),
        memberships=_membership_payloads(user_id),
    )


def extract_bearer(
    authorization: str | None = None,
    x_access_token: str | None = None,
) -> str:
    if x_access_token and x_access_token.strip():
        return x_access_token.strip()
    if authorization and authorization.lower().startswith("bearer "):
        return authorization[7:].strip()
    return ""


async def require_principal(
    authorization: str | None = Header(default=None),
    x_access_token: str | None = Header(default=None, alias="X-Access-Token"),
) -> AuthPrincipal:
    raw = extract_bearer(authorization, x_access_token)
    try:
        return decode_bearer_token(raw)
    except PermissionError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


def load_tenant_bind(tenant_id: str) -> dict[str, Any]:
    """Load tenant + agent config for session mint (server-side only)."""
    with session_scope() as session:
        tenant = get_tenant(session, tenant_id)
        if tenant is None or tenant.agent_config is None:
            raise KeyError(f"unknown tenant: {tenant_id}")
        return agent_config_to_dict(tenant.agent_config, tenant)
