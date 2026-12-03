"""Phase 5+ Pipecat bot: whisper.cpp + Groq + Kokoro + memory + Stage B policy."""

from __future__ import annotations

import asyncio
import os

import aiohttp
from dotenv import load_dotenv
from loguru import logger

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import TTSSpeakFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.processors.audio.vad_processor import VADProcessor
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport, parse_telephony_websocket
from pipecat.services.groq.llm import GroqLLMService
from pipecat.transports.base_transport import BaseTransport
from pipecat.transports.websocket.fastapi import FastAPIWebsocketParams
from pipecat.turns.user_start import (
    TranscriptionUserTurnStartStrategy,
    VADUserTurnStartStrategy,
)
from pipecat.turns.user_turn_strategies import UserTurnStrategies
from pipecat.workers.runner import WorkerRunner

from voice_agent.barge_in import AgentActivityProbe, AgentActivityState, BargeInGateProcessor
from voice_agent.agent_instance import (
    apply_agent_instance_env,
    flow_engine_enabled,
    load_agent_instance,
)
from voice_agent.escalate import try_live_transfer
from voice_agent.flow_runtime import FlowRuntime
from voice_agent.identity import list_identities, primary_name
from voice_agent.language_manager import connect_greeting_phrase
from voice_agent.latency_baseline import log_stage_latencies, maybe_append_baseline
from voice_agent.llm_graph import (
    ToolStats,
    build_system_prompt,
    groq_model_extra,
    groq_reply_settings,
    is_groq_reasoning_model,
    make_tools_schema,
    require_groq_config,
)
from voice_agent.llm_sink import LLMTextSink
from voice_agent.llm_turn import LangGraphTurnProcessor
from voice_agent.memory_mem0 import (
    add_locked_facts_memory,
    pii_skipped_count,
    write_error_count,
)
from voice_agent.memory_session import append_turn, bind_call, get_turns, user_id_for_phone
from voice_agent.metrics import VADMetricsProcessor
from voice_agent.session_capture import SessionTurnCapture
from voice_agent.session_transcript import append_transcript, clear_transcript
from voice_agent.stt_whisper_cpp import WhisperCppSTTService, require_whisper_cpp_config
from voice_agent.transcript_log import TranscriptLogger
from voice_agent.transport_config import SessionMetadata, plivo_enabled, resolve_audio_config
from voice_agent.tts_kokoro import build_kokoro_tts, require_kokoro_config
from voice_agent.debug_poor_hindi_kokoro import (
    ensure_run_dir,
    finalize_stage2,
    probe_enabled,
    reset_probe_state_for_call,
)
load_dotenv(override=True)


def require_plivo_credentials() -> tuple[str, str]:
    auth_id = os.getenv("PLIVO_AUTH_ID", "").strip()
    auth_token = os.getenv("PLIVO_AUTH_TOKEN", "").strip()
    if not auth_id or not auth_token:
        raise RuntimeError(
            "PLIVO_AUTH_ID and PLIVO_AUTH_TOKEN must be set. "
            "Copy .env.example to .env and fill in Plivo console credentials."
        )
    return auth_id, auth_token


async def ensure_whisper_cpp_healthy() -> str:
    base_url, language, timeout_s = require_whisper_cpp_config()
    health_url = f"{base_url}/health"
    timeout = aiohttp.ClientTimeout(total=min(timeout_s, 10.0))
    try:
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.get(health_url) as resp:
                if resp.status >= 400:
                    body = await resp.text()
                    raise RuntimeError(
                        f"whisper.cpp unhealthy at {health_url}: HTTP {resp.status} {body[:200]}"
                    )
    except RuntimeError:
        raise
    except Exception as exc:
        raise RuntimeError(
            f"whisper.cpp not reachable at {base_url} ({exc}). "
            "Start it: python3 scripts/start_whisper_server.py "
            "(see deploy/whisper_cpp/README.md)."
        ) from exc
    logger.info("whisper_cpp_ready url={} language={}", base_url, language)
    return base_url


async def start_session(
    transport: BaseTransport,
    meta: SessionMetadata,
    *,
    handle_sigint: bool = False,
) -> None:
    """Transport-agnostic agent session (Track C). Adapters build ``transport`` + ``meta``."""
    await run_voice_bot(
        transport,
        call_id=meta.session_id,
        handle_sigint=handle_sigint,
        caller_from=meta.caller_from,
        session_meta=meta,
    )


async def run_voice_bot(
    transport: BaseTransport,
    call_id: str,
    handle_sigint: bool,
    *,
    caller_from: str = "",
    session_meta: SessionMetadata | None = None,
) -> None:
    await ensure_whisper_cpp_healthy()
    groq_key, groq_model = require_groq_config()
    max_tokens, temperature = groq_reply_settings()
    require_kokoro_config()

    audio = (session_meta.resolved_audio() if session_meta else resolve_audio_config())
    transport_name = audio.transport
    in_sr = audio.in_sample_rate
    out_sr = audio.out_sample_rate
    logger.info(
        "session_audio call_id={} transport={} in_sr={} out_sr={}",
        call_id,
        transport_name,
        in_sr,
        out_sr,
    )

    user_id = (
        (session_meta.user_id if session_meta and session_meta.user_id else "")
        or user_id_for_phone(caller_from)
    )
    if caller_from:
        bind_call(caller_from, call_id)

    vad = VADProcessor(
        vad_analyzer=SileroVADAnalyzer(
            sample_rate=in_sr,
            params=VADParams(
                confidence=0.7,
                start_secs=0.2,
                stop_secs=0.4,
                min_volume=0.5,
            ),
        )
    )
    vad_logger = VADMetricsProcessor(call_id=call_id)
    stt = WhisperCppSTTService(call_id=call_id)
    transcripts = TranscriptLogger(call_id=call_id)
    activity = AgentActivityState()
    barge_gate = BargeInGateProcessor(call_id=call_id, activity=activity)
    activity_probe = AgentActivityProbe(activity)
    session_cap = SessionTurnCapture(call_id=call_id, caller_from=caller_from)

    tool_stats = ToolStats()
    user_id_ref: dict = {"uid": user_id}
    reply_language_ref: dict = {"lang": "hi"}
    speak_frame_ref: dict = {}
    agent = apply_agent_instance_env(load_agent_instance())
    # Session-bound kb_id (Track D token) wins over process agent default.
    session_kb = (session_meta.kb_id if session_meta and session_meta.kb_id else "") or agent.kb_id
    session_agent_id = (
        (session_meta.agent_id if session_meta and session_meta.agent_id else "") or agent.id
    )
    tool_stats.kb_id = session_kb
    # Prefer tenant agent config from DB when present.
    flow_id = agent.flow_id
    if session_meta and session_meta.tenant_id:
        try:
            from voice_agent.auth import load_tenant_bind

            bind = load_tenant_bind(session_meta.tenant_id)
            flow_id = str(bind.get("flow_id") or flow_id)
            session_kb = str(bind.get("kb_id") or session_kb)
            tool_stats.kb_id = session_kb
            if bind.get("agent_name"):
                os.environ["AGENT_NAME"] = str(bind["agent_name"])
            if bind.get("agent_name_hi"):
                os.environ["AGENT_NAME_HI"] = str(bind["agent_name_hi"])
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "tenant_bind_fallback tenant_id={} err={}",
                session_meta.tenant_id,
                exc,
            )
    flow_rt: FlowRuntime | None = None
    if flow_engine_enabled() and flow_id:
        try:
            flow_rt = FlowRuntime.from_flow_id(
                flow_id, kb_id=session_kb, call_id=call_id
            )
        except Exception as exc:  # noqa: BLE001
            logger.error(
                "flow_load_failed call_id={} flow_id={} err={}",
                call_id,
                flow_id,
                exc,
            )
            raise
    tools = make_tools_schema(
        call_id=call_id,
        caller_from=caller_from,
        user_id=user_id,
        stats=tool_stats,
        user_id_ref=user_id_ref,
        speak_frame_ref=speak_frame_ref,
        kb_id=session_kb,
    )
    context = LLMContext(
        messages=[{"role": "system", "content": build_system_prompt()}],
        tools=tools,
    )
    # Soften early VAD/transcription interrupts — barge-in gate decides hard-stops.
    context_agg = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            user_turn_strategies=UserTurnStrategies(
                start=[
                    VADUserTurnStartStrategy(enable_interruptions=False),
                    TranscriptionUserTurnStartStrategy(enable_interruptions=False),
                ],
            ),
        ),
    )
    from voice_agent.language_manager import LanguageManager

    language_manager = LanguageManager(call_id=call_id)
    reply_language_ref["lang"] = language_manager.current_language
    tool_stats.reply_language = language_manager.current_language
    graph_turn = LangGraphTurnProcessor(
        call_id=call_id,
        caller_from=caller_from,
        llm_context=context,
        user_id_ref=user_id_ref,
        tool_stats=tool_stats,
        language_manager=language_manager,
        reply_language_ref=reply_language_ref,
        flow_runtime=flow_rt,
    )

    groq_extra = groq_model_extra(groq_model)
    reasoning = is_groq_reasoning_model(groq_model)
    llm_settings_kwargs: dict = {
        "model": groq_model,
        "temperature": temperature,
        "extra": groq_extra,
    }
    # Reasoning models need max_completion_tokens (budget includes hidden reasoning).
    if reasoning:
        llm_settings_kwargs["max_completion_tokens"] = max_tokens
    else:
        llm_settings_kwargs["max_tokens"] = max_tokens
    llm = GroqLLMService(
        api_key=groq_key,
        settings=GroqLLMService.Settings(**llm_settings_kwargs),
    )
    logger.info(
        "groq_reply_limits call_id={} model={} max_tokens={} temperature={} "
        "reasoning={} extra={} user_id={}",
        call_id,
        groq_model,
        max_tokens,
        temperature,
        reasoning,
        groq_extra,
        user_id,
    )

    def on_assistant_reply(text: str) -> None:
        if text:
            append_transcript(call_id, "assistant", text)
        if caller_from and text:
            append_turn(caller_from, "assistant", text)

    text_sink = LLMTextSink(
        call_id=call_id,
        on_reply=on_assistant_reply,
        tool_stats=tool_stats,
    )
    tts = build_kokoro_tts(call_id=call_id, reply_language_ref=reply_language_ref)

    pipeline = Pipeline(
        [
            transport.input(),
            vad,
            vad_logger,
            stt,
            transcripts,
            barge_gate,
            session_cap,
            graph_turn,
            context_agg.user(),
            llm,
            text_sink,
            activity_probe,
            tts,
            transport.output(),
            context_agg.assistant(),
        ]
    )

    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(
            audio_in_sample_rate=in_sr,
            audio_out_sample_rate=out_sr,
            enable_metrics=True,
        ),
    )

    async def _speak_frame(text: str) -> None:
        """Queue immediate TTS (FAQ filler, etc.) without appending to LLM context."""
        if text:
            await worker.queue_frame(
                TTSSpeakFrame(text=text, append_to_context=False)
            )

    speak_frame_ref["speak"] = _speak_frame

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        logger.info(
            "client_connected call_id={} transport={} llm_backend=groq model={} "
            "tts_backend=kokoro memory_backend=qdrant+mem0 from={} agent={} "
            "flow_id={} kb_id={} tenant_id={} flow_engine={} in_sr={} out_sr={}",
            call_id,
            transport_name,
            groq_model,
            caller_from or "-",
            session_agent_id,
            flow_id,
            session_kb,
            (session_meta.tenant_id if session_meta else "") or "-",
            bool(flow_rt),
            in_sr,
            out_sr,
        )
        if probe_enabled():
            # Dumps only — do not force a PM-Kisan (or any) test utterance.
            ensure_run_dir()

        lang = str(reply_language_ref.get("lang") or language_manager.current_language or "hi")
        known: str | None = None
        shared_names: list[str] = []
        try:
            if caller_from:
                known = primary_name(caller_from)
                shared_names = [
                    str(i.get("name") or "")
                    for i in list_identities(caller_from)
                    if i.get("name")
                ]
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "greeting_identity_lookup_failed call_id={} err={}",
                call_id,
                str(exc)[:200],
            )

        phrase = connect_greeting_phrase(
            lang, known_name=known, shared_names=shared_names
        )
        shared = len(shared_names) > 1
        graph_turn.seed_connect_identity(known_name=known, shared=shared)
        if flow_rt is not None:
            graph_turn.seed_flow_on_connect()
        else:
            # Opening line already spoken — do not re-greet / re-ask on first LLM turn.
            graph_turn._inject_summary(  # noqa: SLF001
                "Opening greeting already spoken asking for identity. "
                "Do not greet or re-ask name until the caller answers. "
                "Then confirm or continue per identity rules.",
                reply_language=lang,
            )

        async def _speak_greeting() -> None:
            # Let the telephony stream settle (same pattern as barge-in check-in).
            await asyncio.sleep(0.25)
            await worker.queue_frame(
                TTSSpeakFrame(text=phrase, append_to_context=True)
            )
            logger.info(
                "greeting_spoken call_id={} lang={} text={!r}",
                call_id,
                lang,
                phrase[:120],
            )

        worker.create_task(_speak_greeting())

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        logger.info("client_disconnected call_id={}", call_id)
        if probe_enabled():
            finalize_stage2(sample_rate=out_sr)
        await stt.cleanup()

        hangup_write_errors = 0
        hangup_pii_skipped = 0
        state = graph_turn.graph_state
        effective_uid = str(state.get("user_id") or user_id)
        try:
            if state.get("escalate_requested"):
                try_live_transfer(call_id)

            # Stage B: Mem0 gets locked facts only (not pending, not full raw turns dump as facts)
            locked = dict(state.get("locked_facts") or {})
            person = str(state.get("person_name") or "")
            if locked or person:
                write_result = add_locked_facts_memory(
                    effective_uid,
                    locked,
                    call_id=call_id,
                    person_name=person,
                )
                if write_result.get("status") == "error":
                    hangup_write_errors = 1
                elif write_result.get("status") == "skipped_pii":
                    hangup_pii_skipped = 1

            # Keep Redis turns for session TTL (already appended per-turn)
            _ = get_turns(caller_from) if caller_from else []
        except Exception as exc:  # noqa: BLE001
            hangup_write_errors = 1
            logger.warning(
                "memory_mem0_write_failed call_id={} user_id={} reason=error err={}",
                call_id,
                effective_uid,
                str(exc)[:300],
            )

        vad_logger.call_stats.merge_asr(stt.asr_stats)
        vad_logger.call_stats.merge_llm(
            {
                "llm_backend": "groq",
                "llm_model": groq_model,
                **text_sink.llm_stats,
                "langgraph_turns": state.get("turn_count", 0),
            }
        )
        vad_logger.call_stats.merge_tts(tts.tts_stats)
        vad_logger.call_stats.merge_memory(
            {
                **tool_stats.as_dict(),
                "memory_mem0_write_errors": hangup_write_errors + write_error_count(),
                "memory_pii_skipped": hangup_pii_skipped + pii_skipped_count(),
            }
        )
        vad_logger.call_stats.merge_barge_in(barge_gate.stats.as_dict())
        # Extra policy fields on summary line via logger
        logger.info(
            "langgraph_call_end call_id={} intent={} person={} identity={} "
            "locked_keys={} pending_keys={} fallback={} escalate={} checkpoint=sqlite",
            call_id,
            state.get("intent"),
            state.get("person_name"),
            state.get("identity_status"),
            list((state.get("locked_facts") or {}).keys()),
            list((state.get("pending_facts") or {}).keys()),
            state.get("fallback_count"),
            state.get("escalate_requested"),
        )
        vad_logger.call_stats.summary()
        log_stage_latencies(
            call_id=call_id,
            call_stats=vad_logger.call_stats,
            retrieval_ms=float(getattr(vad_logger.call_stats, "retrieval_last_ms", 0.0) or 0.0),
        )
        maybe_append_baseline(
            call_id=call_id,
            transport=transport_name,
            in_sample_rate=in_sr,
            out_sample_rate=out_sr,
            call_stats=vad_logger.call_stats,
            narrowband=(in_sr <= 8000),
        )
        clear_transcript(call_id)
        await worker.cancel()

    runner = WorkerRunner(handle_sigint=handle_sigint)
    await runner.add_workers(worker)
    await runner.run()


async def bot(runner_args: RunnerArguments) -> None:
    if plivo_enabled():
        require_plivo_credentials()
    require_groq_config()
    require_kokoro_config()
    await ensure_whisper_cpp_healthy()

    transport_params = {
        "plivo": lambda: FastAPIWebsocketParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            audio_in_passthrough=True,
        ),
    }
    transport = await create_transport(runner_args, transport_params)

    body = getattr(runner_args, "body", None) or {}
    call_id = "unknown"
    caller_from = ""
    if isinstance(body, dict):
        call_id = body.get("call_id") or body.get("CallUUID") or call_id
        caller_from = str(body.get("from") or body.get("From") or "")

    meta = SessionMetadata(
        session_id=str(call_id),
        transport="plivo",
        caller_from=caller_from,
        audio=resolve_audio_config(transport="plivo"),
    )
    await start_session(transport, meta, handle_sigint=runner_args.handle_sigint)


async def run_bot_from_websocket(websocket, body_data: dict | None = None) -> None:
    """Plivo Media Streaming adapter → ``start_session``."""
    require_plivo_credentials()
    require_groq_config()
    require_kokoro_config()

    from pipecat.frames.frames import AudioRawFrame
    from pipecat.serializers.plivo import PlivoFrameSerializer
    from pipecat.transports.websocket.fastapi import (
        FastAPIWebsocketParams,
        FastAPIWebsocketTransport,
    )

    from voice_agent.debug_poor_hindi_kokoro import append_stage2_ulaw

    if probe_enabled():
        reset_probe_state_for_call()

    transport_type, call_data = await parse_telephony_websocket(websocket)
    if transport_type != "plivo":
        raise RuntimeError(f"Expected Plivo WebSocket, got transport_type={transport_type!r}")

    stream_id = call_data["stream_id"]
    call_id = call_data["call_id"]
    auth_id, auth_token = require_plivo_credentials()
    caller_from = str((body_data or {}).get("from") or "")

    logger.info(
        "plivo_stream_start call_id={} stream_id={} from={} to={}",
        call_id,
        stream_id,
        caller_from or (body_data or {}).get("from"),
        (body_data or {}).get("to"),
    )

    serializer_kwargs = dict(
        stream_id=stream_id,
        call_id=call_id,
        auth_id=auth_id,
        auth_token=auth_token,
    )
    if probe_enabled():

        class ProbePlivoFrameSerializer(PlivoFrameSerializer):
            """Capture exact outbound μ-law payloads (DEBUG_POOR_HINDI_KOKORO=1)."""

            async def serialize(self, frame):  # noqa: ANN001
                result = await super().serialize(frame)
                if result and isinstance(frame, AudioRawFrame) and frame.audio:
                    try:
                        import base64
                        import json as _json

                        msg = _json.loads(result)
                        if msg.get("event") == "playAudio":
                            media = msg.get("media") or {}
                            payload_b64 = media.get("payload") or ""
                            if payload_b64:
                                append_stage2_ulaw(base64.b64decode(payload_b64))
                    except Exception as exc:  # noqa: BLE001
                        logger.warning(
                            "debug_poor_hindi_kokoro_stage2_capture_failed err={}",
                            str(exc)[:200],
                        )
                return result

        serializer = ProbePlivoFrameSerializer(**serializer_kwargs)
    else:
        serializer = PlivoFrameSerializer(**serializer_kwargs)

    transport = FastAPIWebsocketTransport(
        websocket=websocket,
        params=FastAPIWebsocketParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            add_wav_header=False,
            audio_in_passthrough=True,
            serializer=serializer,
        ),
    )

    agent = apply_agent_instance_env(load_agent_instance())
    meta = SessionMetadata(
        session_id=str(call_id),
        transport="plivo",
        kb_id=agent.kb_id,
        agent_id=agent.id,
        caller_from=caller_from,
        audio=resolve_audio_config(transport="plivo"),
    )
    await start_session(transport, meta, handle_sigint=False)


async def run_bot_from_webrtc(webrtc_connection, body_data: dict | None = None) -> None:
    """SmallWebRTC adapter → ``start_session``."""
    require_groq_config()
    require_kokoro_config()

    from pipecat.transports.base_transport import TransportParams
    from pipecat.transports.smallwebrtc.transport import SmallWebRTCTransport

    body = body_data or {}
    session_id = str(
        body.get("session_id") or body.get("call_id") or webrtc_connection.pc_id or "webrtc"
    )
    agent = apply_agent_instance_env(load_agent_instance())
    # Prefer token-bound scope (Track D); never invent another tenant mid-session.
    kb_id = str(body.get("kb_id") or agent.kb_id or "")
    tenant_id = str(body.get("tenant_id") or "") or agent.id
    audio = resolve_audio_config(transport="webrtc")
    meta = SessionMetadata(
        session_id=session_id,
        transport="webrtc",
        kb_id=kb_id,
        agent_id=str(body.get("agent_id") or agent.id),
        tenant_id=tenant_id,
        user_id=str(body.get("user_id") or ""),
        caller_from=str(body.get("from") or body.get("user_id") or ""),
        audio=audio,
    )
    logger.info(
        "webrtc_session_start session_id={} tenant_id={} kb_id={} agent_id={} in_sr={} out_sr={}",
        meta.session_id,
        meta.tenant_id,
        meta.kb_id,
        meta.agent_id,
        audio.in_sample_rate,
        audio.out_sample_rate,
    )
    transport = SmallWebRTCTransport(
        webrtc_connection=webrtc_connection,
        params=TransportParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            audio_in_sample_rate=audio.in_sample_rate,
            audio_out_sample_rate=audio.out_sample_rate,
        ),
    )
    await start_session(transport, meta, handle_sigint=False)