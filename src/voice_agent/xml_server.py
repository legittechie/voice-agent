"""Voice agent HTTP server — Plivo Answer URL + WebRTC (Track C)."""

from __future__ import annotations

import base64
import json
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

# Pipecat imports nltk and may call find/download at import time. Point at our
# local pack (data/nltk_data) before any pipecat import.
_repo_nltk = Path(__file__).resolve().parents[2] / "data" / "nltk_data"
if not os.getenv("NLTK_DATA"):
    os.environ["NLTK_DATA"] = str(_repo_nltk)
try:
    import nltk

    if str(_repo_nltk) not in nltk.data.path:
        nltk.data.path.insert(0, str(_repo_nltk))
except Exception:
    pass

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query, Request, WebSocket
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from loguru import logger
from starlette.responses import Response

from voice_agent.bot import (
    ensure_whisper_cpp_healthy,
    require_plivo_credentials,
    run_bot_from_websocket,
)
from voice_agent.llm_graph import require_groq_config
from voice_agent.memory_faq import seed_faq, warm_reranker
from voice_agent.memory_mem0 import purge_expired_memories, require_memory_stack
from voice_agent.settings import ENV_PATH
from voice_agent.transport_config import plivo_enabled, transport_mode
from voice_agent.tts_kokoro import build_kokoro_tts, require_kokoro_config
from voice_agent.admin_routes import admin_router, auth_router
from voice_agent.webrtc_routes import close_webrtc_handler, router as webrtc_router

load_dotenv(ENV_PATH if ENV_PATH.exists() else None, override=True)
load_dotenv(override=True)  # also allow process/env overlays

_STATIC_WEBRTC = Path(__file__).resolve().parent / "static" / "webrtc"
_STATIC_ADMIN = Path(__file__).resolve().parent / "static" / "admin"


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        mode = transport_mode()
        if plivo_enabled():
            require_plivo_credentials()
        elif mode == "webrtc":
            from voice_agent.auth import auth_mode, require_dev_auth_secret
            from voice_agent.webrtc_auth import webrtc_join_secret

            # Product path: AUTH_MODE=dev|keycloak. Break-glass: WEBRTC_JOIN_SECRET.
            if auth_mode() == "dev":
                require_dev_auth_secret()
            elif not webrtc_join_secret():
                # Keycloak mode still allows secret-less if IdP is configured.
                from voice_agent.auth import keycloak_issuer

                if not keycloak_issuer():
                    raise RuntimeError(
                        "Set AUTH_MODE=dev + DEV_AUTH_SECRET, or KEYCLOAK_ISSUER, "
                        "or WEBRTC_JOIN_SECRET break-glass."
                    )
        require_groq_config()
        require_kokoro_config()
        await ensure_whisper_cpp_healthy()
        # Warm-load ONNX + voices so first dial is not a cold download.
        build_kokoro_tts(call_id="startup")
        require_memory_stack()
        from voice_agent.agent_instance import apply_agent_instance_env, load_agent_instance
        from voice_agent.tenant_seed import seed_default_tenant

        agent = apply_agent_instance_env(load_agent_instance())
        seeded_tenant = seed_default_tenant()
        seeded = seed_faq()
        warm_reranker()
        purged = purge_expired_memories()
        # Warm Stage B policy graph + sqlite checkpointer
        from voice_agent.policy_graph import get_policy_graph

        get_policy_graph()
        logger.info(
            "memory_startup_ok faq_seeded={} purged_expired={} agent={} kb_id={} "
            "flow_id={} transport={} tenant={}",
            seeded,
            purged,
            agent.id,
            agent.kb_id,
            agent.flow_id,
            mode,
            seeded_tenant.get("tenant_id"),
        )
    except RuntimeError as exc:
        logger.error("startup_failed: {}", exc)
        raise SystemExit(1) from exc
    logger.info(
        "voice-agent ready ENV={} PORT={} TRANSPORT={} ASR_BACKEND={} "
        "LLM_BACKEND=groq TTS_BACKEND={} MEMORY_BACKEND={} AUTH_MODE={}",
        os.getenv("ENV", "local"),
        os.getenv("PORT", "7860"),
        transport_mode(),
        os.getenv("ASR_BACKEND", "whisper_cpp"),
        os.getenv("TTS_BACKEND", "kokoro"),
        os.getenv("MEMORY_BACKEND", "qdrant+mem0"),
        os.getenv("AUTH_MODE", "dev"),
    )
    yield
    await close_webrtc_handler()


app = FastAPI(
    title="Voice Agent",
    description=(
        "Multi-tenant WebRTC + optional Plivo · VAD · whisper.cpp · Groq · Kokoro · "
        "Qdrant/Mem0/Redis · PostgreSQL tenants"
    ),
    lifespan=lifespan,
)
app.include_router(webrtc_router)
app.include_router(auth_router)
app.include_router(admin_router)

if _STATIC_WEBRTC.is_dir():
    app.mount(
        "/webrtc/assets",
        StaticFiles(directory=str(_STATIC_WEBRTC)),
        name="webrtc_assets",
    )
if _STATIC_ADMIN.is_dir():
    app.mount(
        "/admin/assets",
        StaticFiles(directory=str(_STATIC_ADMIN)),
        name="admin_assets",
    )


def _public_ws_base(host: str) -> str:
    """Build wss URL. Prefer PUBLIC_WS_HOST (ngrok) when set."""
    env = os.getenv("ENV", "local").lower()
    if env == "production":
        agent_name = os.getenv("AGENT_NAME", "").strip()
        org_name = os.getenv("ORGANIZATION_NAME", "").strip()
        if not agent_name or not org_name:
            raise HTTPException(
                status_code=500,
                detail="AGENT_NAME and ORGANIZATION_NAME must be set when ENV=production",
            )
        region = os.getenv("PIPECAT_CLOUD_REGION", "ap-south").strip()
        if region and region != "us-west":
            return (
                f"wss://{region}.api.pipecat.daily.co/ws/plivo"
                f"?serviceHost={agent_name}.{org_name}"
            )
        return f"wss://api.pipecat.daily.co/ws/plivo?serviceHost={agent_name}.{org_name}"

    public_host = os.getenv("PUBLIC_WS_HOST", "").strip() or host
    for prefix in ("https://", "http://", "wss://", "ws://"):
        if public_host.startswith(prefix):
            public_host = public_host[len(prefix) :]
    public_host = public_host.rstrip("/")
    return f"wss://{public_host}/ws"


def build_stream_xml(host: str, body_data: dict | None = None) -> str:
    base = _public_ws_base(host)
    if body_data:
        encoded = base64.b64encode(json.dumps(body_data).encode("utf-8")).decode("utf-8")
        sep = "&" if "?" in base else "?"
        ws_url = f"{base}{sep}body={encoded}".replace("&", "&amp;")
    else:
        ws_url = base

    return f"""<?xml version="1.0" encoding="UTF-8"?>
<Response>
  <Stream bidirectional="true" keepCallAlive="true" contentType="audio/x-mulaw;rate=8000">
    {ws_url}
  </Stream>
</Response>"""


@app.get("/health")
async def health() -> dict:
    from voice_agent.transport_config import resolve_audio_config

    audio = resolve_audio_config()
    return {
        "status": "ok",
        "phase": 5,
        "transport": transport_mode(),
        "mode": "vad+whisper_cpp+groq+kokoro+qdrant+mem0+redis",
        "asr_backend": os.getenv("ASR_BACKEND", "whisper_cpp"),
        "llm_backend": "groq",
        "llm_model": os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"),
        "tts_backend": os.getenv("TTS_BACKEND", "kokoro"),
        "tts_voice_hi": os.getenv("KOKORO_VOICE_HI", "hf_alpha"),
        "tts_voice_en": os.getenv("KOKORO_VOICE_EN", "af_heart"),
        "tts_speed": os.getenv("TTS_SPEED") or os.getenv("KOKORO_SPEED") or "1.25",
        "audio_in_sample_rate": audio.in_sample_rate,
        "audio_out_sample_rate": audio.out_sample_rate,
        "memory_backend": os.getenv("MEMORY_BACKEND", "qdrant+mem0"),
        "qdrant_url": os.getenv("QDRANT_URL", "http://127.0.0.1:6333"),
        "redis_url": os.getenv("REDIS_URL", "redis://127.0.0.1:6379/0"),
        "policy_graph": "stage_b",
        "helpline_configured": bool(os.getenv("HELPLINE_TRANSFER_NUMBER", "").strip()),
        "webrtc_client": "/webrtc/",
        "admin_client": "/admin/",
        "auth_mode": os.getenv("AUTH_MODE", "dev"),
    }


@app.get("/webrtc/")
@app.get("/webrtc")
async def webrtc_client_page() -> FileResponse:
    index = _STATIC_WEBRTC / "index.html"
    if not index.is_file():
        raise HTTPException(status_code=404, detail="WebRTC client missing")
    return FileResponse(index)


@app.get("/admin/")
@app.get("/admin")
async def admin_client_page() -> FileResponse:
    index = _STATIC_ADMIN / "index.html"
    if not index.is_file():
        raise HTTPException(status_code=404, detail="Admin client missing")
    return FileResponse(index)


@app.api_route("/", methods=["GET", "POST"])
async def answer_url(
    request: Request,
    CallUUID: str | None = Query(None),
    From: str | None = Query(None),
    To: str | None = Query(None),
):
    """Plivo Answer URL — returns Stream XML pointing at this server's /ws."""
    if not plivo_enabled():
        # Browser testing default: point humans at the WebRTC client.
        if request.method == "GET":
            return Response(
                content=(
                    "<!doctype html><html><body>"
                    "<p>TRANSPORT=webrtc — use <a href='/webrtc/'>/webrtc/</a>.</p>"
                    "<p>Set TRANSPORT=plivo to re-enable Plivo Answer XML.</p>"
                    "</body></html>"
                ),
                media_type="text/html",
            )
        raise HTTPException(
            status_code=503,
            detail="Plivo Answer URL disabled (TRANSPORT!=plivo). Use /webrtc/.",
        )

    if request.method == "POST":
        form = await request.form()
        CallUUID = CallUUID or form.get("CallUUID")
        From = From or form.get("From")
        To = To or form.get("To")

    body_data: dict = {}
    if From:
        body_data["from"] = From
    if To:
        body_data["to"] = To
    if CallUUID:
        body_data["call_id"] = CallUUID
        logger.info("inbound_call call_id={} from={} to={}", CallUUID, From, To)

    host = request.headers.get("host")
    if not host and not os.getenv("PUBLIC_WS_HOST"):
        raise HTTPException(status_code=400, detail="Unable to determine server host")

    xml = build_stream_xml(host or "", body_data or None)
    logger.debug("answer_xml={}", xml)
    return Response(content=xml, media_type="application/xml")


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket, body: str | None = Query(None)):
    if not plivo_enabled():
        await websocket.close(code=1008)
        return
    await websocket.accept()
    body_data: dict = {}
    if body:
        try:
            body_data = json.loads(base64.b64decode(body).decode("utf-8"))
        except Exception as exc:  # noqa: BLE001 — log and continue without body
            logger.warning("failed to decode body query param: {}", exc)

    try:
        await run_bot_from_websocket(websocket, body_data=body_data)
    except Exception:
        logger.exception("websocket bot failed")
        try:
            await websocket.close()
        except Exception:  # noqa: BLE001
            pass


def main() -> None:
    mode = transport_mode()
    if plivo_enabled():
        try:
            require_plivo_credentials()
        except RuntimeError as exc:
            print(exc, file=sys.stderr)
            raise SystemExit(1) from exc
    else:
        try:
            from voice_agent.webrtc_auth import require_webrtc_join_secret

            require_webrtc_join_secret()
        except RuntimeError as exc:
            print(exc, file=sys.stderr)
            raise SystemExit(1) from exc
        print(f"TRANSPORT={mode} — WebRTC client at http://127.0.0.1:{os.getenv('PORT', '7860')}/webrtc/")

    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "7860"))
    uvicorn.run(
        "voice_agent.xml_server:app",
        host=host,
        port=port,
        reload=False,
    )


if __name__ == "__main__":
    main()
