"""Plivo Answer URL (XML) + WebSocket media stream server (Phase 5 memory)."""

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
from voice_agent.tts_kokoro import build_kokoro_tts, require_kokoro_config

load_dotenv(ENV_PATH if ENV_PATH.exists() else None, override=True)
load_dotenv(override=True)  # also allow process/env overlays


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        require_plivo_credentials()
        require_groq_config()
        require_kokoro_config()
        await ensure_whisper_cpp_healthy()
        # Warm-load ONNX + voices so first dial is not a cold download.
        build_kokoro_tts(call_id="startup")
        require_memory_stack()
        from voice_agent.agent_instance import apply_agent_instance_env, load_agent_instance

        agent = apply_agent_instance_env(load_agent_instance())
        seeded = seed_faq()
        warm_reranker()
        purged = purge_expired_memories()
        # Warm Stage B policy graph + sqlite checkpointer
        from voice_agent.policy_graph import get_policy_graph

        get_policy_graph()
        logger.info(
            "memory_startup_ok faq_seeded={} purged_expired={} agent={} kb_id={} flow_id={}",
            seeded,
            purged,
            agent.id,
            agent.kb_id,
            agent.flow_id,
        )
    except RuntimeError as exc:
        logger.error("startup_failed: {}", exc)
        raise SystemExit(1) from exc
    logger.info(
        "voice-agent Phase 5 ready ENV={} PORT={} ASR_BACKEND={} "
        "LLM_BACKEND=groq TTS_BACKEND={} MEMORY_BACKEND={}",
        os.getenv("ENV", "local"),
        os.getenv("PORT", "7860"),
        os.getenv("ASR_BACKEND", "whisper_cpp"),
        os.getenv("TTS_BACKEND", "kokoro"),
        os.getenv("MEMORY_BACKEND", "qdrant+mem0"),
    )
    yield


app = FastAPI(
    title="Voice Agent Phase 5",
    description="Plivo + VAD + whisper.cpp + Groq + Kokoro + Qdrant/Mem0/Redis",
    lifespan=lifespan,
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
    return {
        "status": "ok",
        "phase": 5,
        "mode": "vad+whisper_cpp+groq+kokoro+qdrant+mem0+redis",
        "asr_backend": os.getenv("ASR_BACKEND", "whisper_cpp"),
        "llm_backend": "groq",
        "llm_model": os.getenv("GROQ_MODEL", "llama-3.1-8b-instant"),
        "tts_backend": os.getenv("TTS_BACKEND", "kokoro"),
        "tts_voice_hi": os.getenv("KOKORO_VOICE_HI", "hf_alpha"),
        "tts_voice_en": os.getenv("KOKORO_VOICE_EN", "af_heart"),
        "tts_speed": os.getenv("TTS_SPEED") or os.getenv("KOKORO_SPEED") or "1.25",
        "memory_backend": os.getenv("MEMORY_BACKEND", "qdrant+mem0"),
        "qdrant_url": os.getenv("QDRANT_URL", "http://127.0.0.1:6333"),
        "redis_url": os.getenv("REDIS_URL", "redis://127.0.0.1:6379/0"),
        "policy_graph": "stage_b",
        "helpline_configured": bool(os.getenv("HELPLINE_TRANSFER_NUMBER", "").strip()),
    }


@app.api_route("/", methods=["GET", "POST"])
async def answer_url(
    request: Request,
    CallUUID: str | None = Query(None),
    From: str | None = Query(None),
    To: str | None = Query(None),
):
    """Plivo Answer URL — returns Stream XML pointing at this server's /ws."""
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
    try:
        require_plivo_credentials()
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        raise SystemExit(1) from exc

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
