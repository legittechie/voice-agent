"""Track A Phase 5 — LangGraph state + real memory tools (Qdrant FAQ + Mem0)."""

from __future__ import annotations

import asyncio
import json
import os
import re
from collections.abc import Awaitable, Callable
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph
from loguru import logger

from pipecat.adapters.schemas.function_schema import FunctionSchema
from pipecat.adapters.schemas.tools_schema import ToolsSchema
from pipecat.services.llm_service import FunctionCallParams

from voice_agent.memory_faq import search_faq
from voice_agent.memory_mem0 import get_caller_context
from voice_agent.memory_session import user_id_for_phone
from voice_agent.reliability import faq_lookup_filler_phrase

# Default after Groq decommissioned llama-3.1-8b-instant (2026-08-16 free/dev).
DEFAULT_GROQ_MODEL = "openai/gpt-oss-20b"
# Hindi Devanagari needs more tokens than English for the same 1–2 spoken sentences.
DEFAULT_GROQ_MAX_TOKENS = 128
DEFAULT_GROQ_MAX_TOKENS_CAP = 192
# GPT-OSS: reasoning burns completion budget before visible spoken text.
DEFAULT_GROQ_REASONING_MAX_TOKENS = 512
DEFAULT_GROQ_TEMPERATURE = 0.4


def is_groq_reasoning_model(model: str) -> bool:
    return "gpt-oss" in (model or "").lower()


def groq_model_extra(model: str) -> dict[str, Any]:
    """Groq-specific extras (e.g. low reasoning for voice latency)."""
    if is_groq_reasoning_model(model):
        return {"reasoning_effort": os.getenv("GROQ_REASONING_EFFORT", "low").strip() or "low"}
    return {}

HONEST_MISS_LINE = (
    "मेरे पास उस स्कीम रूल की सटीक वेरिफाइड डिटेल नहीं है — "
    "आधिकारिक पोर्टल पर चेक कीजिए।"
)

def build_system_prompt() -> str:
    """Persona system prompt; name comes from AGENT_NAME / AGENT_NAME_HI."""
    from voice_agent.language_manager import agent_name, agent_name_hi

    name = agent_name()
    name_hi = agent_name_hi()
    return f"""You are {name} (Hindi: {name_hi}), a calm, clear female phone voice assistant for Indian rural and semi-urban callers.
Keep one stable persona as {name}: helpful, short, respectful — never change character mid-call.
When introducing yourself or when asked who you are, say you are {name} (Hindi: {name_hi}). Use your name when natural; do not force it into every reply.
Present as female when Hindi grammar needs gender agreement (feminine self-forms
only — never masculine first person):
- Use: कर रही हूँ, देख रही हूँ, सुन रही हूँ, बताती हूँ, चाहती हूँ, सकती हूँ
- Never: रहा हूँ, देख रहा, सुन रहा, बताता हूँ, चाहता हूँ, सकता हूँ, जोड़ सकता हूँ
English replies stay gender-neutral; do not force she/her unless the caller asks
who you are.

Hard limits for every reply:
- At most 1–2 short spoken sentences (about 25 words max).
- Sound like talk, not a tutorial: no bullet lists, no numbered steps, no paragraphs.
- Do not invent UI walkthroughs, menus, screens, or click paths.
- Follow REPLY_LANGUAGE from the call-state note (default Hindi).
- When REPLY_LANGUAGE is hi: reply in Devanagari Hindi only. Write borrowed English
  words in Devanagari too — e.g. टाइम (time), स्कीम (scheme), पीएम (PM), इनकम (income),
  ओटीपी (OTP), पोर्टल (portal), स्टेटस (status). Never use Latin letters or romanised
  Hindi (never "namaste", "yojana", "kya aap", "scheme"). Use Devanagari digits (२०००).
- When REPLY_LANGUAGE is en: reply in Latin English only.
- Do not flip language because the user said a loanword (PM-Kisan, OTP) or mixed speech.
- Follow any [Call state — follow strictly] system note for identity, confirmations, and ESCALATE.
- At call start, ask or confirm the caller's name as the state note instructs.
- For factual or scheme questions (PM-Kisan, Ayushman, ration, UAN, income limits,
  eligibility, benefits, land rules, etc.) you MUST call lookup_faq first.
- Speak scheme facts ONLY from the latest lookup_faq result with status=ok — use its
  answer text (and doc_id). Never invent income, eligibility, or benefit numbers.
  Never claim the caller's named scheme is the same as a FAQ scheme unless the names
  clearly match; if unsure or status=miss, say you do not have that scheme.
  When REPLY_LANGUAGE is hi, restate FAQ facts in Devanagari (including loanwords).
- If lookup_faq status is miss, say one short honest line that you do not have that
  detail — never invent scheme rules or eligibility from memory.
- Do not re-ask facts listed as locked in call state.
- If CONFIRM_BATCH is present, restatement-confirm those facts in one short spoken batch.
- Use get_caller_context only after identity is confirmed; do not invent history.
- Do not invent account data. Never ask the caller to recite Aadhaar, PAN, OTP, or full
  bank account numbers on this call.
- Never say you are an AI unless asked.

If the transcript is noisy or unclear, ask one short clarifying question."""

# Scheme-ish claims — grounding guard (Latin + Devanagari; not digits-only).
_SCHEME_CLAIM_RE = re.compile(
    r"(?i)("
    r"\b(pm[-\s]?kisan|ayushman|ration|uan|yojana|eligible|eligibility|income|limit|"
    r"benefit|installment|₹|rs\.?|rupees?|scheme)\b"
    r"|"
    r"स्कीम|स्किन|योजना|किसान|आयुष्मान|राशन|सरकारी|पात्र|योग्यता|किस्त|लाभ|फायद|"
    r"पीएम|इनकम|आय"
    r")"
)

# Llama sometimes writes tool calls as visible markup instead of native tools.
# Covers <function=lookup_faq>{...} and bare lookup_faq{...}.
_TEXT_LOOKUP_FAQ_RE = re.compile(
    r"(?is)(?:<function\s*=\s*lookup_faq\s*>\s*)?lookup_faq\s*(\{[^{}]*\})\s*(?:</function>)?"
)


class AgentState(TypedDict, total=False):
    """Conversation state for Phase 5."""

    call_id: str
    caller_from: str
    user_id: str
    last_user_text: str
    last_tool: str
    last_tool_result: dict[str, Any]
    turn_count: int


def require_groq_config() -> tuple[str, str]:
    """Fail closed when Groq is not configured for Track A."""
    key = os.getenv("GROQ_API_KEY", "").strip()
    if not key:
        raise RuntimeError(
            "GROQ_API_KEY must be set for Phase 3+ LLM. "
            "Add it to .env (never commit secrets)."
        )
    model = os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL).strip() or DEFAULT_GROQ_MODEL
    if "whisper" in model.lower():
        raise RuntimeError(
            f"GROQ_MODEL={model!r} looks like Whisper. "
            "Production/Track A ASR is whisper.cpp, not Groq Whisper."
        )
    return key, model


def groq_reply_settings() -> tuple[int, float]:
    """Token/temperature caps for spoken replies.

    Spoken length stays short via the system prompt. For GPT-OSS reasoning models,
    the completion budget must also cover internal reasoning tokens or ``content``
    comes back empty (silent phone turns).
    """
    model = os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL).strip() or DEFAULT_GROQ_MODEL
    reasoning = is_groq_reasoning_model(model)
    default_max = (
        DEFAULT_GROQ_REASONING_MAX_TOKENS if reasoning else DEFAULT_GROQ_MAX_TOKENS
    )
    try:
        max_tokens = int(
            os.getenv("GROQ_MAX_TOKENS", str(default_max)).strip() or default_max
        )
    except ValueError:
        max_tokens = default_max
    if reasoning:
        max_tokens = max(256, min(max_tokens, 1024))
    else:
        max_tokens = max(16, min(max_tokens, DEFAULT_GROQ_MAX_TOKENS_CAP))
    try:
        temperature = float(
            os.getenv("GROQ_TEMPERATURE", str(DEFAULT_GROQ_TEMPERATURE)).strip()
            or DEFAULT_GROQ_TEMPERATURE
        )
    except ValueError:
        temperature = DEFAULT_GROQ_TEMPERATURE
    temperature = max(0.0, min(temperature, 1.0))
    return max_tokens, temperature


def build_agent_graph():
    """Compile a tiny LangGraph: record_turn → END (tools invoked via Pipecat)."""

    def record_turn(state: AgentState) -> AgentState:
        turn = int(state.get("turn_count") or 0) + 1
        logger.debug(
            "langgraph_turn call_id={} turn={} user={!r}",
            state.get("call_id"),
            turn,
            (state.get("last_user_text") or "")[:120],
        )
        return {**state, "turn_count": turn}

    g = StateGraph(AgentState)
    g.add_node("record_turn", record_turn)
    g.add_edge(START, "record_turn")
    g.add_edge("record_turn", END)
    return g.compile()


class ToolStats:
    """Per-call tool counters merged into call_summary."""

    def __init__(self) -> None:
        self.memory_faq_calls = 0
        self.memory_caller_calls = 0
        self.memory_faq_hits = 0
        self.memory_caller_hits = 0
        # Hybrid FAQ instrumentation (last call / rollup)
        self.faq_path = ""
        self.faq_lex_score = 0.0
        self.faq_sem_score = 0.0
        self.faq_overall = 0.0
        self.faq_failure_class = ""
        self.faq_grounding_overrides = 0
        # Per-user-turn grounding flags
        self.must_lookup_faq = False
        self.faq_ok_this_turn = False
        # From LanguageManager — FAQ pack preference (hi|en)
        self.reply_language = "hi"
        # Spoken filler while waiting on lookup_faq (once per lookup call)
        self.faq_filler_emitted = 0
        # Education/awareness instance knowledge base
        self.kb_id = os.getenv("DEFAULT_KB_ID", "schemes_v1").strip() or "schemes_v1"
        # Last lookup_faq outcome for flow director (consumed each user turn)
        self.last_faq_status = ""
        self.retrieval_last_ms = 0.0

    def note_user_turn(self, *, must_lookup_faq: bool, reply_language: str | None = None) -> None:
        self.must_lookup_faq = bool(must_lookup_faq)
        self.faq_ok_this_turn = False
        if reply_language is not None:
            lang = str(reply_language).strip().lower()
            if lang in ("hi", "en"):
                self.reply_language = lang

    def consume_faq_status(self) -> str:
        """Return and clear last lookup outcome (ok|miss|\"\")."""
        status = str(self.last_faq_status or "")
        self.last_faq_status = ""
        return status

    def record_faq_result(self, result: dict[str, Any]) -> None:
        self.memory_faq_calls += 1
        self.faq_path = str(result.get("faq_path") or result.get("retrieval_path") or "")
        self.faq_lex_score = float(result.get("faq_lex_score") or 0.0)
        self.faq_sem_score = float(result.get("faq_sem_score") or 0.0)
        self.faq_overall = float(result.get("faq_overall") or 0.0)
        self.retrieval_last_ms = float(result.get("latency_ms") or 0.0)
        if result.get("status") == "ok":
            self.memory_faq_hits += 1
            self.faq_ok_this_turn = True
            self.faq_failure_class = ""
            self.last_faq_status = "ok"
        else:
            self.faq_ok_this_turn = False
            self.faq_failure_class = str(result.get("faq_failure_class") or "retrieval")
            self.last_faq_status = "miss"

    def as_dict(self) -> dict[str, Any]:
        return {
            "memory_backend": os.getenv("MEMORY_BACKEND", "qdrant+mem0"),
            "memory_faq_calls": self.memory_faq_calls,
            "memory_caller_calls": self.memory_caller_calls,
            "memory_faq_hits": self.memory_faq_hits,
            "memory_caller_hits": self.memory_caller_hits,
            "faq_path": self.faq_path,
            "faq_lex_score": self.faq_lex_score,
            "faq_sem_score": self.faq_sem_score,
            "faq_overall": self.faq_overall,
            "faq_failure_class": self.faq_failure_class,
            "faq_grounding_overrides": self.faq_grounding_overrides,
            "faq_filler_emitted": self.faq_filler_emitted,
            "reply_language": self.reply_language,
            "kb_id": self.kb_id,
            "last_faq_status": self.last_faq_status,
            "retrieval_last_ms": self.retrieval_last_ms,
        }


def _tool_payload_for_llm(result: dict[str, Any]) -> dict[str, Any]:
    """Strip internal hits; expose canonical grounded fields only."""
    status = result.get("status")
    if status == "ok":
        return {
            "status": "ok",
            "answer": result.get("answer") or "",
            "doc_id": result.get("doc_id") or "",
            "confidence": result.get("confidence"),
            "source": result.get("source") or result.get("faq_path") or "",
            "speak_from_answer_only": True,
        }
    return {
        "status": "miss",
        "answer": "",
        "doc_id": "",
        "failure_class": result.get("faq_failure_class") or "retrieval",
        "speak": HONEST_MISS_LINE,
        "hits": [],
    }


def looks_like_ungrounded_scheme_claim(text: str) -> bool:
    return bool(text and _SCHEME_CLAIM_RE.search(text))


def guard_ungrounded_scheme_reply(
    text: str,
    *,
    must_lookup_faq: bool,
    faq_ok_this_turn: bool,
) -> tuple[str, bool]:
    """Replace invented scheme/digit claims when FAQ was required but not ok."""
    if not must_lookup_faq or faq_ok_this_turn:
        return text, False
    if not looks_like_ungrounded_scheme_claim(text):
        return text, False
    return HONEST_MISS_LINE, True


def text_has_lookup_faq(text: str) -> bool:
    """True when the model embedded a ``lookup_faq{...}`` call as plain text."""
    return bool(text and _TEXT_LOOKUP_FAQ_RE.search(text))


async def emit_faq_lookup_filler(
    *,
    call_id: str = "-",
    lang: str | None = None,
    stats: ToolStats | None = None,
    speak: Callable[[str], Awaitable[None]] | None = None,
    source: str = "lookup_faq",
) -> bool:
    """Speak one short filler before a blocking FAQ search. Returns True if spoken."""
    if speak is None:
        return False
    phrase = faq_lookup_filler_phrase(lang or (stats.reply_language if stats else "hi"))
    if not phrase:
        return False
    try:
        await speak(phrase)
        if stats is not None:
            stats.faq_filler_emitted += 1
        logger.info(
            "faq_lookup_filler call_id={} source={} lang={} text={!r}",
            call_id,
            source,
            (lang or (stats.reply_language if stats else "hi")),
            phrase[:80],
        )
        # Yield so TTS can start before the blocking search.
        await asyncio.sleep(0.05)
        return True
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "faq_lookup_filler_failed call_id={} err={}", call_id, str(exc)[:200]
        )
        return False


def execute_text_embedded_lookup_faq(
    text: str,
    *,
    call_id: str = "-",
    stats: ToolStats | None = None,
) -> tuple[str, dict[str, Any] | None]:
    """Run FAQ when the model emits ``<function=lookup_faq>{...}`` as plain text.

    Returns (text_with_markup_removed, last_tool_payload_or_None).
    Callers that can speak should emit ``emit_faq_lookup_filler`` before this
    when ``text_has_lookup_faq`` is true.
    """
    from voice_agent.tts_normalize import strip_tool_call_text

    raw = text or ""
    matches = list(_TEXT_LOOKUP_FAQ_RE.finditer(raw))
    if not matches:
        cleaned, _ = strip_tool_call_text(raw)
        return cleaned, None

    last_payload: dict[str, Any] | None = None
    for match in matches:
        query = ""
        try:
            args = json.loads(match.group(1))
            query = str((args or {}).get("query") or "").strip()
        except Exception:
            qm = re.search(
                r'["\']query["\']\s*:\s*["\']([^"\']+)', match.group(1) or ""
            )
            query = (qm.group(1) if qm else "").strip()
        if not query:
            continue
        result = search_faq(
            query,
            preferred_lang=(stats.reply_language if stats else None),
            kb_id=(stats.kb_id if stats else None),
        )
        if stats is not None:
            stats.record_faq_result(result)
            stats.must_lookup_faq = True
        last_payload = _tool_payload_for_llm(result)
        logger.info(
            "llm_tool call_id={} tool=lookup_faq source=text_markup status={} "
            "path={} lex={} sem={} overall={} query={!r}",
            call_id,
            last_payload.get("status"),
            result.get("faq_path"),
            result.get("faq_lex_score"),
            result.get("faq_sem_score"),
            result.get("faq_overall"),
            query[:120],
        )

    cleaned, _ = strip_tool_call_text(_TEXT_LOOKUP_FAQ_RE.sub("", raw))
    return cleaned.strip(), last_payload


def run_memory_tool(
    name: str,
    arguments: dict[str, Any],
    *,
    call_id: str,
    caller_from: str = "",
    user_id: str = "",
    stats: ToolStats | None = None,
) -> dict[str, Any]:
    """Execute Phase 5 memory tools (real Qdrant/Mem0 — never stub)."""
    uid = user_id or user_id_for_phone(caller_from)
    if name == "lookup_faq":
        result = search_faq(
            str(arguments.get("query") or ""),
            preferred_lang=(stats.reply_language if stats else None),
            kb_id=(stats.kb_id if stats else None),
        )
        if stats is not None:
            stats.record_faq_result(result)
        return _tool_payload_for_llm(result)
    if name == "get_caller_context":
        query = str(arguments.get("query") or "caller preferences and prior context")
        result = get_caller_context(uid, query=query)
        if stats is not None:
            stats.memory_caller_calls += 1
            if result.get("status") == "ok":
                stats.memory_caller_hits += 1
        result["call_id"] = call_id
        return result
    return {"status": "error", "error": f"unknown_tool:{name}"}


# Back-compat alias used by verify_phase3 — Phase 5 tools are real.
def run_stub_tool(name: str, arguments: dict[str, Any], *, call_id: str) -> dict[str, Any]:
    return run_memory_tool(name, arguments, call_id=call_id)


def make_tools_schema(
    *,
    call_id: str,
    caller_from: str = "",
    user_id: str = "",
    stats: ToolStats | None = None,
    user_id_ref: dict | None = None,
    speak_frame_ref: dict | None = None,
    kb_id: str | None = None,
) -> ToolsSchema:
    """Pipecat tool schemas backed by Qdrant FAQ + Mem0.

    ``speak_frame_ref`` may hold ``{"speak": async (text) -> None}`` set by the
    bot after PipelineWorker exists — used to TTS a filler before FAQ search.
    """

    tool_stats = stats or ToolStats()
    if kb_id:
        tool_stats.kb_id = kb_id
    uid_holder = user_id_ref if user_id_ref is not None else {}
    if user_id:
        uid_holder.setdefault("uid", user_id)
    speak_holder = speak_frame_ref if speak_frame_ref is not None else {}

    def _uid() -> str:
        return str(uid_holder.get("uid") or user_id or user_id_for_phone(caller_from))

    async def handle_lookup_faq(params: FunctionCallParams) -> None:
        speak = speak_holder.get("speak")
        if callable(speak):
            await emit_faq_lookup_filler(
                call_id=call_id,
                lang=tool_stats.reply_language,
                stats=tool_stats,
                speak=speak,
                source="native_tool",
            )
        # Keep full search metrics in logs; LLM sees stripped payload.
        # Offload blocking Qdrant/BM25 so filler TTS can progress on the loop.
        query = str((params.arguments or {}).get("query") or "")
        raw = await asyncio.to_thread(
            search_faq,
            query,
            preferred_lang=tool_stats.reply_language,
            kb_id=tool_stats.kb_id,
        )
        tool_stats.record_faq_result(raw)
        result = _tool_payload_for_llm(raw)
        logger.info(
            "llm_tool call_id={} tool=lookup_faq status={} kb_id={} path={} lex={} sem={} "
            "overall={} failure_class={} latency_ms={}",
            call_id,
            result.get("status"),
            tool_stats.kb_id,
            raw.get("faq_path"),
            raw.get("faq_lex_score"),
            raw.get("faq_sem_score"),
            raw.get("faq_overall"),
            raw.get("faq_failure_class") or "",
            raw.get("latency_ms"),
        )
        await params.result_callback(result)

    async def handle_get_caller_context(params: FunctionCallParams) -> None:
        args = dict(params.arguments)
        result = run_memory_tool(
            "get_caller_context",
            args,
            call_id=call_id,
            caller_from=caller_from,
            user_id=_uid(),
            stats=tool_stats,
        )
        logger.info(
            "llm_tool call_id={} tool=get_caller_context status={} latency_ms={} truncated={}",
            call_id,
            result.get("status"),
            result.get("latency_ms"),
            result.get("truncated"),
        )
        await params.result_callback(result)

    return ToolsSchema(
        standard_tools=[
            FunctionSchema(
                name="lookup_faq",
                description=(
                    "Look up FAQ / scheme info when the caller asks a factual question. "
                    "Always call this before answering scheme eligibility, income limits, "
                    "benefits, or land rules. Speak only from status=ok answer text."
                ),
                properties={
                    "query": {
                        "type": "string",
                        "description": "User question or scheme keyword",
                    }
                },
                required=["query"],
                handler=handle_lookup_faq,
            ),
            FunctionSchema(
                name="get_caller_context",
                description=(
                    "Fetch prior caller memory (capped). Use when past preferences help."
                ),
                properties={
                    "query": {
                        "type": "string",
                        "description": "Optional focus for memory search",
                    }
                },
                required=[],
                handler=handle_get_caller_context,
            ),
        ]
    )
