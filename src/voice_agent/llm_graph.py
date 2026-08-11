"""Track A Phase 5 — LangGraph state + real memory tools (Qdrant FAQ + Mem0)."""

from __future__ import annotations

import os
import re
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph
from loguru import logger

from pipecat.adapters.schemas.function_schema import FunctionSchema
from pipecat.adapters.schemas.tools_schema import ToolsSchema
from pipecat.services.llm_service import FunctionCallParams

from voice_agent.memory_faq import search_faq
from voice_agent.memory_mem0 import get_caller_context
from voice_agent.memory_session import user_id_for_phone

# Track A default (stable). GPT-OSS / Llama 4 Scout A/B deferred — master plan §2.1.
DEFAULT_GROQ_MODEL = "llama-3.1-8b-instant"
DEFAULT_GROQ_MAX_TOKENS = 64
# When revisiting GPT-OSS later: reasoning burns completion budget before visible text.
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
    "Mere paas us scheme rule ki exact verified detail nahi hai — "
    "official portal par check kijiye."
)

SYSTEM_PROMPT = """You are a phone voice assistant for Indian callers.

Hard limits for every reply:
- At most 1–2 short spoken sentences (about 25 words max).
- Sound like talk, not a tutorial: no bullet lists, no numbered steps, no paragraphs.
- Do not invent UI walkthroughs, menus, screens, or click paths.
- Prefer Hinglish when the caller mixes Hindi and English; else match their language.
- Follow any [Call state — follow strictly] system note for identity, confirmations, and ESCALATE.
- At call start, ask or confirm the caller's name as the state note instructs.
- For factual or scheme questions (PM-Kisan, Ayushman, ration, UAN, income limits,
  eligibility, benefits, land rules, etc.) you MUST call lookup_faq first.
- Speak scheme facts ONLY from the latest lookup_faq result with status=ok — use its
  answer text (and doc_id). Never invent income, eligibility, or benefit numbers.
- If lookup_faq status is miss, say one short honest line that you do not have that
  detail — never invent scheme rules or eligibility from memory.
- Do not re-ask facts listed as locked in call state.
- If CONFIRM_BATCH is present, restatement-confirm those facts in one short spoken batch.
- Use get_caller_context only after identity is confirmed; do not invent history.
- Do not invent account data. Never ask the caller to recite Aadhaar, PAN, OTP, or full
  bank account numbers on this call.
- Never say you are an AI unless asked.

If the transcript is noisy or unclear, ask one short clarifying question."""

# Scheme-ish claims with digits / currency — used by lightweight grounding guard.
_SCHEME_CLAIM_RE = re.compile(
    r"(?i)("
    r"\b(pm[-\s]?kisan|ayushman|ration|uan|yojana|eligible|eligibility|income|limit|"
    r"benefit|installment|₹|rs\.?|rupees?)\b"
    r".{0,40}\d"
    r"|"
    r"\d.{0,40}\b(eligible|eligibility|income|limit|benefit|installment|₹|rs\.?)\b"
    r")"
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
        max_tokens = max(16, min(max_tokens, 128))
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

    def note_user_turn(self, *, must_lookup_faq: bool) -> None:
        self.must_lookup_faq = bool(must_lookup_faq)
        self.faq_ok_this_turn = False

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
        result = search_faq(str(arguments.get("query") or ""))
        if stats is not None:
            stats.memory_faq_calls += 1
            stats.faq_path = str(result.get("faq_path") or result.get("retrieval_path") or "")
            stats.faq_lex_score = float(result.get("faq_lex_score") or 0.0)
            stats.faq_sem_score = float(result.get("faq_sem_score") or 0.0)
            stats.faq_overall = float(result.get("faq_overall") or 0.0)
            if result.get("status") == "ok":
                stats.memory_faq_hits += 1
                stats.faq_ok_this_turn = True
                stats.faq_failure_class = ""
            else:
                stats.faq_failure_class = str(result.get("faq_failure_class") or "retrieval")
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
) -> ToolsSchema:
    """Pipecat tool schemas backed by Qdrant FAQ + Mem0."""

    tool_stats = stats or ToolStats()
    uid_holder = user_id_ref if user_id_ref is not None else {}
    if user_id:
        uid_holder.setdefault("uid", user_id)

    def _uid() -> str:
        return str(uid_holder.get("uid") or user_id or user_id_for_phone(caller_from))

    async def handle_lookup_faq(params: FunctionCallParams) -> None:
        # Keep full search metrics in logs; LLM sees stripped payload.
        raw = search_faq(str((params.arguments or {}).get("query") or ""))
        tool_stats.memory_faq_calls += 1
        tool_stats.faq_path = str(raw.get("faq_path") or raw.get("retrieval_path") or "")
        tool_stats.faq_lex_score = float(raw.get("faq_lex_score") or 0.0)
        tool_stats.faq_sem_score = float(raw.get("faq_sem_score") or 0.0)
        tool_stats.faq_overall = float(raw.get("faq_overall") or 0.0)
        if raw.get("status") == "ok":
            tool_stats.memory_faq_hits += 1
            tool_stats.faq_ok_this_turn = True
            tool_stats.faq_failure_class = ""
        else:
            tool_stats.faq_failure_class = str(raw.get("faq_failure_class") or "retrieval")
        result = _tool_payload_for_llm(raw)
        logger.info(
            "llm_tool call_id={} tool=lookup_faq status={} path={} lex={} sem={} "
            "overall={} failure_class={} latency_ms={}",
            call_id,
            result.get("status"),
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
