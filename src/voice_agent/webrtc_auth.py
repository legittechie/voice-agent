"""WebRTC join tokens + per-stage latency baseline (Track C + Track D bind)."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from pathlib import Path
from typing import Any

from loguru import logger

from voice_agent.agent_instance import apply_agent_instance_env, load_agent_instance

SPIKE_DIR = Path(__file__).resolve().parents[2] / "spikes" / "webrtc-latency"
BASELINE_PATH = SPIKE_DIR / "baseline.jsonl"

_TOKEN_STORE: dict[str, dict[str, Any]] = {}


def webrtc_join_secret() -> str:
    return (os.getenv("WEBRTC_JOIN_SECRET") or "").strip()


def require_webrtc_join_secret() -> str:
    secret = webrtc_join_secret()
    if not secret:
        raise RuntimeError(
            "WEBRTC_JOIN_SECRET must be set when TRANSPORT=webrtc (break-glass). "
            "Prefer authenticated mint via AUTH_MODE=dev|keycloak."
        )
    return secret


def _token_signing_key() -> str:
    """Stable HMAC key — join secret, else DEV_AUTH_SECRET (Track D)."""
    return (
        webrtc_join_secret()
        or (os.getenv("DEV_AUTH_SECRET") or "").strip()
        or "dev-no-secret"
    )


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _b64url_decode(raw: str) -> bytes:
    pad = "=" * (-len(raw) % 4)
    return base64.urlsafe_b64decode(raw + pad)


def mint_webrtc_token(
    *,
    ttl_s: int = 300,
    tenant_id: str | None = None,
    kb_id: str | None = None,
    agent_id: str | None = None,
    user_id: str = "",
) -> dict[str, Any]:
    """Mint a short-lived join token bound to tenant / kb / agent (server-side)."""
    # Prefer explicit tenant bind; fall back to process agent for break-glass.
    if tenant_id and kb_id and agent_id:
        bind_tenant = tenant_id
        bind_kb = kb_id
        bind_agent = agent_id
    else:
        agent = apply_agent_instance_env(load_agent_instance())
        bind_tenant = tenant_id or agent.id
        bind_kb = kb_id or agent.kb_id
        bind_agent = agent_id or agent.id

    session_id = secrets.token_urlsafe(12)
    expires_at = int(time.time()) + max(60, int(ttl_s))
    payload = {
        "session_id": session_id,
        "tenant_id": bind_tenant,
        "agent_id": bind_agent,
        "kb_id": bind_kb,
        "user_id": user_id or "",
        "exp": expires_at,
    }
    # Self-contained HMAC token (survives process restart / multi-worker).
    body = json.dumps(payload, separators=(",", ":"), sort_keys=True)
    key = _token_signing_key()
    sig = hmac.new(key.encode("utf-8"), body.encode("utf-8"), hashlib.sha256).hexdigest()
    token = f"{_b64url_encode(body.encode('utf-8'))}.{sig}"
    _TOKEN_STORE[token] = payload  # optional hot cache
    return {
        "token": token,
        "session_id": session_id,
        "tenant_id": bind_tenant,
        "agent_id": bind_agent,
        "kb_id": bind_kb,
        "user_id": user_id or "",
        "expires_in": max(60, int(ttl_s)),
        "expires_at": expires_at,
        "ice_servers": [{"urls": ["stun:stun.l.google.com:19302"]}],
    }


def verify_webrtc_token(token: str) -> dict[str, Any]:
    raw = (token or "").strip()
    if not raw:
        raise PermissionError("missing WebRTC token")

    payload: dict[str, Any] | None = _TOKEN_STORE.get(raw)
    if payload is None:
        # Self-contained HMAC path (works when in-memory store is empty after restart).
        try:
            body_b64, sig = raw.rsplit(".", 1)
            body = _b64url_decode(body_b64).decode("utf-8")
            expect = hmac.new(
                _token_signing_key().encode("utf-8"),
                body.encode("utf-8"),
                hashlib.sha256,
            ).hexdigest()
            if not hmac.compare_digest(expect, sig):
                raise PermissionError("bad sig")
            parsed = json.loads(body)
            if not isinstance(parsed, dict):
                raise PermissionError("bad payload")
            payload = parsed
        except Exception:
            raise PermissionError("invalid or expired WebRTC token") from None

    if int(payload.get("exp") or 0) < int(time.time()):
        _TOKEN_STORE.pop(raw, None)
        raise PermissionError("WebRTC token expired")
    return dict(payload)


def clear_token_store() -> None:
    _TOKEN_STORE.clear()


def latency_baseline_enabled() -> bool:
    return (os.getenv("LATENCY_BASELINE") or "").strip().lower() in ("1", "true", "yes")


def maybe_append_baseline(
    *,
    call_id: str,
    transport: str,
    in_sample_rate: int,
    out_sample_rate: int,
    call_stats: Any,
    narrowband: bool = False,
) -> Path | None:
    """Append per-stage latency snapshot when LATENCY_BASELINE=1 or TRANSPORT=webrtc."""
    from voice_agent.transport_config import transport_mode

    if not (latency_baseline_enabled() or transport_mode() == "webrtc"):
        return None
    SPIKE_DIR.mkdir(parents=True, exist_ok=True)
    row = {
        "ts": time.time(),
        "session_id": call_id,
        "transport": transport,
        "in_sample_rate": in_sample_rate,
        "out_sample_rate": out_sample_rate,
        "narrowband": narrowband,
        "stages": {
            "vad_segments": getattr(call_stats, "speech_segments", 0),
            "total_speech_ms": round(float(getattr(call_stats, "total_speech_ms", 0.0)), 1),
            "asr_latency_avg_ms": round(float(getattr(call_stats, "asr_latency_avg_ms", 0.0)), 1),
            "retrieval_ms": round(float(getattr(call_stats, "retrieval_last_ms", 0.0)), 1),
            "llm_ttft_ms": round(float(getattr(call_stats, "llm_last_ttft_ms", 0.0)), 1),
            "tts_ttfb_ms": round(float(getattr(call_stats, "tts_last_ttfb_ms", 0.0)), 1),
            "asr_segments": getattr(call_stats, "asr_segments", 0),
            "llm_replies": getattr(call_stats, "llm_replies", 0),
            "tts_utterances": getattr(call_stats, "tts_utterances", 0),
        },
    }
    with BASELINE_PATH.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    logger.info(
        "latency_baseline_appended path={} session_id={} transport={} narrowband={}",
        BASELINE_PATH,
        call_id,
        transport,
        narrowband,
    )
    return BASELINE_PATH
