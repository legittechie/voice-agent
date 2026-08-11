"""Stage B pre-turn LangGraph policy: identity, LLM slot fill, batch confirm, escalate.

Spoken LLM stays in Pipecat. This graph updates AgentState and emits state_summary.
Slot extraction is LLM-driven against the field catalog (not keyword-core).
"""

from __future__ import annotations

import json
import operator
import os
import re
from pathlib import Path
from typing import Annotated, Any, Literal, TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from loguru import logger

from voice_agent.field_catalog import (
    all_field_keys,
    apply_pattern_overlay,
    high_stakes_keys,
    load_field_catalog,
    multi_name_prompt,
)
from voice_agent.identity import (
    list_identities,
    primary_name,
    register_or_confirm_name,
    user_id_for_person,
)
from voice_agent.settings import PROJECT_ROOT

Intent = Literal[
    "identify",
    "faq",
    "collect",
    "confirm_batch",
    "clarify",
    "off_topic",
    "escalate",
    "unknown",
]


def _merge_dict(left: dict[str, str] | None, right: dict[str, str] | None) -> dict[str, str]:
    out = dict(left or {})
    out.update(right or {})
    return out


def _unique_append(left: list[str] | None, right: list[str] | None) -> list[str]:
    out = list(left or [])
    for item in right or []:
        if item and item not in out:
            out.append(item)
    return out


class AgentState(TypedDict, total=False):
    call_id: str
    caller_from: str
    person_name: str
    user_id: str
    identity_status: str
    shared_phone: bool
    last_user_text: str
    intent: str
    active_scheme: str
    pending_facts: Annotated[dict[str, str], _merge_dict]
    locked_facts: Annotated[dict[str, str], _merge_dict]
    asked_keys: Annotated[list[str], _unique_append]
    confirm_due: bool
    confirm_round: int
    last_tool: str
    last_tool_status: str
    last_tool_result_summary: str
    fallback_count: int
    turn_count: int
    escalate_requested: bool
    node_path: Annotated[list[str], operator.add]
    state_summary: str
    skip_reask: list[str]
    must_lookup_faq: bool
    confirm_script_facts: dict[str, str]


def checkpoint_db_path() -> Path:
    path = Path(
        os.getenv(
            "MEMORY_CHECKPOINT_PATH",
            str(PROJECT_ROOT / "data" / "checkpoints" / "calls.sqlite"),
        )
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def fallback_threshold() -> int:
    try:
        return max(1, int(os.getenv("MEMORY_FALLBACK_THRESHOLD", "3")))
    except ValueError:
        return 3


def _looks_like_name(text: str) -> str | None:
    t = (text or "").strip()
    # Short replies that are likely names (Hinglish/English), not questions.
    if not t or "?" in t or len(t.split()) > 5:
        return None
    lower = t.lower()
    if any(
        w in lower
        for w in (
            "pm",
            "kisan",
            "ayushman",
            "scheme",
            "hello",
            "namaste",
            "haan",
            "nahi",
            "yes",
            "no",
        )
    ):
        return None
    # "my name is X" / "main X bol raha"
    m = re.search(
        r"(?:my name is|i am|i'm|main|mera naam)\s+([A-Za-z\u0900-\u097F .]{2,40})",
        t,
        re.I,
    )
    if m:
        return m.group(1).strip(" .")
    if re.match(r"^[A-Za-z\u0900-\u097F][A-Za-z\u0900-\u097F .]{1,39}$", t):
        return t.strip(" .")
    return None


def _yes_no(text: str) -> str | None:
    t = (text or "").strip().lower()
    if t in ("yes", "yeah", "yep", "haan", "han", "ha", "ji", "correct", "sahi"):
        return "yes"
    if t in ("no", "nah", "nahi", "na", "galat", "wrong", "nope"):
        return "no"
    if t.startswith("yes ") or t.startswith("haan"):
        return "yes"
    if t.startswith("no ") or t.startswith("nahi"):
        return "no"
    return None


def _extract_slots_llm(text: str, field_keys: list[str], api_key: str, model: str) -> dict[str, str]:
    """Map ASR text → field dict via Groq JSON. Falls back to empty on failure."""
    if not text.strip() or not api_key:
        return {}
    try:
        from groq import Groq

        client = Groq(api_key=api_key)
        prompt = (
            "Extract structured fields from the caller utterance for an Indian phone agent. "
            f"Allowed keys: {field_keys}. "
            "Return ONLY a JSON object with keys you can fill; omit unknowns. "
            "No Aadhaar/PAN/OTP/account numbers. Utterance:\n"
            f"{text[:500]}"
        )
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=200,
        )
        raw = (resp.choices[0].message.content or "").strip()
        if raw.startswith("```"):
            raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.I | re.M)
        data = json.loads(raw)
        if not isinstance(data, dict):
            return {}
        out: dict[str, str] = {}
        for k, v in data.items():
            if k in field_keys and v is not None and str(v).strip():
                out[str(k)] = str(v).strip()[:120]
        return out
    except Exception as exc:  # noqa: BLE001
        logger.warning("slot_extract_llm_failed err={}", exc)
        return {}


def build_policy_graph(*, checkpointer: Any | None = None):
    catalog = load_field_catalog()
    field_keys = all_field_keys(catalog)
    hs_keys = high_stakes_keys(catalog)
    batch_size = int(catalog.get("confirm_batch_size") or 3)
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    groq_model = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant").strip()

    def ingest_turn(state: AgentState) -> AgentState:
        turn = int(state.get("turn_count") or 0) + 1
        return {
            "turn_count": turn,
            "node_path": ["ingest_turn"],
            "escalate_requested": bool(state.get("escalate_requested")),
        }

    def identify(state: AgentState) -> AgentState:
        phone = state.get("caller_from") or ""
        text = state.get("last_user_text") or ""
        status = state.get("identity_status") or "unknown"
        updates: AgentState = {"node_path": ["identify"]}

        if status in ("confirmed", "switched") and state.get("person_name"):
            updates["intent"] = state.get("intent") or "unknown"
            return updates

        known = primary_name(phone)
        idents = list_identities(phone)

        if status == "unknown":
            if known:
                updates["identity_status"] = "asked"
                updates["intent"] = "identify"
                updates["person_name"] = known
                shared = len(idents) > 1
                updates["shared_phone"] = shared
                # Stage C multi-name: if phone is known-shared, ask "who of these?"
                # instead of assuming primary.
                if shared:
                    names = [str(i.get("name") or "") for i in idents if i.get("name")]
                    prompt = multi_name_prompt(names)
                    if prompt:
                        updates["state_summary"] = prompt
                    else:
                        updates["state_summary"] = (
                            f"Ask in REPLY_LANGUAGE whether you are speaking "
                            f"with {known} again."
                        )
                else:
                    updates["state_summary"] = (
                        f"Ask in REPLY_LANGUAGE whether you are speaking "
                        f"with {known} again."
                    )
            else:
                updates["identity_status"] = "asked"
                updates["intent"] = "identify"
                updates["state_summary"] = (
                    "Ask in REPLY_LANGUAGE who you are speaking with."
                )
            return updates

        # status == asked: interpret reply
        yn = _yes_no(text)
        if known and yn == "yes":
            reg = register_or_confirm_name(phone, known, confirmed_existing=True)
            updates.update(
                {
                    "identity_status": "confirmed",
                    "person_name": str(reg["name"]),
                    "user_id": str(reg["user_id"]),
                    "shared_phone": bool(reg.get("shared")),
                    "intent": "faq",
                    "locked_facts": {"display_name": str(reg["name"])},
                }
            )
            return updates

        name = _looks_like_name(text)
        if known and yn == "no":
            updates["identity_status"] = "asked"
            updates["intent"] = "identify"
            updates["state_summary"] = (
                "Caller said no — ask their name in REPLY_LANGUAGE."
            )
            return updates

        if name:
            reg = register_or_confirm_name(phone, name)
            switched = reg.get("status") == "appended"
            updates.update(
                {
                    "identity_status": "switched" if switched else "confirmed",
                    "person_name": str(reg["name"]),
                    "user_id": str(reg["user_id"]),
                    "shared_phone": bool(reg.get("shared")),
                    "intent": "faq",
                    "locked_facts": {"display_name": str(reg["name"])},
                    "pending_facts": {"display_name": str(reg["name"])},
                }
            )
            return updates

        updates["identity_status"] = "asked"
        updates["intent"] = "identify"
        updates["fallback_count"] = int(state.get("fallback_count") or 0) + 1
        updates["state_summary"] = (
            "Could not parse name — ask again briefly in REPLY_LANGUAGE."
        )
        return updates

    def update_slots(state: AgentState) -> AgentState:
        if state.get("identity_status") not in ("confirmed", "switched"):
            return {"node_path": ["update_slots_skip"]}
        if state.get("intent") == "identify":
            return {"node_path": ["update_slots_skip"]}
        text = state.get("last_user_text") or ""
        extracted = _extract_slots_llm(text, field_keys, groq_key, groq_model)
        # Stage C: optional pattern overlay augments LLM fill (never replaces).
        overlay = apply_pattern_overlay(text, catalog)
        for k, v in overlay.items():
            extracted.setdefault(k, v)
        # Never put high-stakes directly into locked
        pending = {k: v for k, v in extracted.items() if k not in (state.get("locked_facts") or {})}
        low = {k: v for k, v in pending.items() if k not in hs_keys}
        high = {k: v for k, v in pending.items() if k in hs_keys}
        updates: AgentState = {
            "node_path": ["update_slots"],
            "pending_facts": high,
            "asked_keys": list(pending.keys()),
        }
        if low:
            # Low-stakes can lock immediately
            updates["locked_facts"] = low
        if pending.get("active_scheme"):
            updates["active_scheme"] = pending["active_scheme"]
        return updates

    def route_intent(state: AgentState) -> AgentState:
        if state.get("identity_status") not in ("confirmed", "switched"):
            return {"node_path": ["route_intent"], "intent": "identify"}
        if state.get("intent") == "confirm_batch":
            return {"node_path": ["route_intent"]}

        text = state.get("last_user_text") or ""
        text_l = text.lower()
        faq_hints_latin = (
            "scheme",
            "kisan",
            "ayushman",
            "ration",
            "uan",
            "pm",
            "yojana",
            "card",
            "eligible",
            "eligibility",
            "income",
            "benefit",
            "installment",
        )
        # Devanagari + common ASR mangling (स्कीव/स्कीन/इसकीन/अच्टीम for स्कीम).
        faq_hi_re = re.compile(
            r"स्की|कीन|अच्टीम|अस्की|योजना|किसान|आयुष्मान|राशन|"
            r"सरकार|सर्कार|पात्रता|योग्यता|किस्त|लाभ"
        )
        off = ("weather", "cricket", "movie", "song", "joke")
        intent: Intent = "collect"
        must_faq = False
        fb = int(state.get("fallback_count") or 0)
        if any(h in text_l for h in faq_hints_latin) or bool(faq_hi_re.search(text)):
            intent = "faq"
            must_faq = True
            fb = 0
        elif any(h in text_l for h in off):
            intent = "off_topic"
            fb += 1
        elif len(text.strip()) < 2:
            intent = "clarify"
            fb += 1
        else:
            fb = max(0, fb - 0)  # keep
        return {
            "node_path": ["route_intent"],
            "intent": intent,
            "must_lookup_faq": must_faq,
            "fallback_count": fb,
        }

    def maybe_confirm(state: AgentState) -> AgentState:
        pending = state.get("pending_facts") or {}
        high_pending = {k: v for k, v in pending.items() if k in hs_keys}
        if len(high_pending) >= batch_size:
            return {
                "node_path": ["maybe_confirm"],
                "intent": "confirm_batch",
                "confirm_due": True,
                "confirm_script_facts": high_pending,
                "confirm_round": int(state.get("confirm_round") or 0) + 1,
            }
        return {"node_path": ["maybe_confirm"], "confirm_due": False}

    def apply_confirm_result(state: AgentState) -> AgentState:
        if state.get("intent") != "confirm_batch" and not state.get("confirm_due"):
            return {"node_path": ["apply_confirm_skip"]}
        # If we just set confirm_due this turn, wait for next user reply
        if state.get("confirm_due") and state.get("intent") == "confirm_batch":
            # Check if this utterance is a confirm reply (yes/no / correction)
            text = state.get("last_user_text") or ""
            yn = _yes_no(text)
            script = dict(state.get("confirm_script_facts") or state.get("pending_facts") or {})
            high_pending = {k: v for k, v in script.items() if k in hs_keys}
            if not high_pending:
                return {"node_path": ["apply_confirm_skip"]}

            # First time entering confirm: emit script, don't consume as answer
            # Heuristic: if previous intent wasn't confirm_batch, this turn triggered it
            # We use confirm_round==1 and no yes/no → just ask
            if yn is None and state.get("confirm_round", 0) <= 1:
                return {
                    "node_path": ["apply_confirm_ask"],
                    "intent": "confirm_batch",
                    "confirm_due": True,
                    "confirm_script_facts": high_pending,
                    "state_summary": (
                        "Confirm these facts with the caller in one short spoken batch: "
                        + json.dumps(high_pending, ensure_ascii=False)
                    ),
                }

            if yn == "yes":
                return {
                    "node_path": ["apply_confirm_lock"],
                    "locked_facts": high_pending,
                    "confirm_due": False,
                    "intent": "faq",
                    "skip_reask": list(high_pending.keys()),
                    # pending cleared in run_policy_turn after merge
                }

            # Correction path: re-extract and keep pending
            corr = _extract_slots_llm(text, list(high_pending.keys()), groq_key, groq_model)
            if corr:
                return {
                    "node_path": ["apply_confirm_correct"],
                    "pending_facts": corr,
                    "confirm_due": True,
                    "intent": "confirm_batch",
                    "confirm_script_facts": {**high_pending, **corr},
                    "state_summary": (
                        "Caller corrected some facts — restate updated batch and confirm again: "
                        + json.dumps({**high_pending, **corr}, ensure_ascii=False)
                    ),
                }
            return {
                "node_path": ["apply_confirm_retry"],
                "intent": "confirm_batch",
                "confirm_due": True,
                "state_summary": "Could not parse confirmation — ask yes/no on the batch again.",
            }
        return {"node_path": ["apply_confirm_skip"]}

    def maybe_escalate(state: AgentState) -> AgentState:
        fb = int(state.get("fallback_count") or 0)
        if fb >= fallback_threshold():
            return {
                "node_path": ["maybe_escalate"],
                "intent": "escalate",
                "escalate_requested": True,
                "state_summary": (
                    "Escalate: tell the caller you are connecting them to a person. "
                    "Do not keep clarifying."
                ),
            }
        return {"node_path": ["maybe_escalate"]}

    def policy_emit(state: AgentState) -> AgentState:
        locked = {k: v for k, v in (state.get("locked_facts") or {}).items() if v}
        pending = {k: v for k, v in (state.get("pending_facts") or {}).items() if v}
        intent = state.get("intent") or "unknown"
        parts = [
            f"intent={intent}",
            f"person={state.get('person_name') or '-'}",
            f"identity={state.get('identity_status') or '-'}",
            f"scheme={state.get('active_scheme') or '-'}",
            f"locked={json.dumps(locked, ensure_ascii=False)}",
            f"pending={json.dumps(pending, ensure_ascii=False)}",
        ]
        if state.get("escalate_requested"):
            parts.append("ESCALATE")
        if intent == "off_topic":
            parts.append("Off-topic: briefly steer back to scheme FAQs.")
        if bool(state.get("must_lookup_faq") or intent == "faq"):
            parts.append(
                "MUST_LOOKUP_FAQ: call lookup_faq; speak only from ok answer; "
                "never invent income/eligibility numbers"
            )
        if intent == "confirm_batch" and state.get("confirm_script_facts"):
            parts.append(
                "CONFIRM_BATCH="
                + json.dumps(state.get("confirm_script_facts"), ensure_ascii=False)
            )
        summary = state.get("state_summary") or "; ".join(parts)
        skip = list(locked.keys())
        logger.info(
            "langgraph_policy call_id={} intent={} person={} nodes={} "
            "pending_keys={} locked_keys={} fallback={} escalate={}",
            state.get("call_id"),
            intent,
            state.get("person_name"),
            state.get("node_path"),
            list(pending.keys()),
            list(locked.keys()),
            state.get("fallback_count"),
            state.get("escalate_requested"),
        )
        return {
            "node_path": ["policy_emit"],
            "state_summary": summary,
            "skip_reask": skip,
            "must_lookup_faq": bool(state.get("must_lookup_faq") or intent == "faq"),
        }

    g = StateGraph(AgentState)
    g.add_node("ingest_turn", ingest_turn)
    g.add_node("identify", identify)
    g.add_node("update_slots", update_slots)
    g.add_node("route_intent", route_intent)
    g.add_node("maybe_confirm", maybe_confirm)
    g.add_node("apply_confirm_result", apply_confirm_result)
    g.add_node("maybe_escalate", maybe_escalate)
    g.add_node("policy_emit", policy_emit)

    g.add_edge(START, "ingest_turn")
    g.add_edge("ingest_turn", "identify")
    g.add_edge("identify", "update_slots")
    g.add_edge("update_slots", "route_intent")
    g.add_edge("route_intent", "maybe_confirm")
    g.add_edge("maybe_confirm", "apply_confirm_result")
    g.add_edge("apply_confirm_result", "maybe_escalate")
    g.add_edge("maybe_escalate", "policy_emit")
    g.add_edge("policy_emit", END)

    if checkpointer is None:
        # From context manager pattern — caller may pass open saver
        return g.compile()
    return g.compile(checkpointer=checkpointer)


def open_checkpointer() -> SqliteSaver:
    """Open SQLite checkpointer (caller should keep process-lifetime)."""
    # langgraph SqliteSaver.from_conn_string is a context manager in newer versions
    import sqlite3

    conn = sqlite3.connect(str(checkpoint_db_path()), check_same_thread=False)
    return SqliteSaver(conn)


_CHECKPOINTER: SqliteSaver | None = None
_GRAPH = None


def get_policy_graph():
    global _CHECKPOINTER, _GRAPH
    if _GRAPH is None:
        _CHECKPOINTER = open_checkpointer()
        _GRAPH = build_policy_graph(checkpointer=_CHECKPOINTER)
        logger.info(
            "policy_graph_ready checkpoint={} catalog_fields={}",
            checkpoint_db_path(),
            all_field_keys(),
        )
    return _GRAPH


def run_policy_turn(
    *,
    call_id: str,
    caller_from: str,
    user_text: str,
    prior: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Invoke policy graph for one user transcript; returns updated state."""
    graph = get_policy_graph()
    base = dict(prior or {})
    base.update(
        {
            "call_id": call_id,
            "caller_from": caller_from,
            "last_user_text": user_text,
            "node_path": [],
        }
    )
    # Clear empty pending clears — filter empties after
    config = {"configurable": {"thread_id": call_id}}
    result = graph.invoke(base, config=config)
    pending = {k: v for k, v in (result.get("pending_facts") or {}).items() if v}
    locked = {k: v for k, v in (result.get("locked_facts") or {}).items() if v}
    # Once locked, drop from pending (merge reducer cannot delete keys)
    for k in locked:
        pending.pop(k, None)
    result["pending_facts"] = pending
    result["locked_facts"] = locked
    if not result.get("user_id") and result.get("person_name"):
        result["user_id"] = user_id_for_person(caller_from, str(result["person_name"]))
    return result
