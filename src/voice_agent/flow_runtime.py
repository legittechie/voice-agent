"""JSON workflow engine — director over LLM for grounded education/awareness.

Node types: conversation | function | logic_split | end.
Edges: always | condition | llm_intent.
LLM wording stays inside the current node instruction; transitions follow edges only.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from loguru import logger

from voice_agent.flow_schema import load_flow

_DONE_RE = re.compile(
    r"(?i)\b(bye|goodbye|thanks|thank you|bas|बस|धन्यवाद|अलविदा|bye bye)\b"
)
_HELP_RE = re.compile(
    r"(?i)(scheme|योजना|pm.?kisan|पीएम|आयुष्मान|राशन|eligibility|लाभ|benefit|faq|जानकारी)"
)
_MORE_Q_RE = re.compile(
    r"(?i)(another|aur|और|एक और|also|what about|क्या|tell me|बताओ|बताइए)"
)


@dataclass
class FlowAction:
    node_id: str
    node_type: str
    instruction: str = ""
    must_lookup_faq: bool = False
    function: str = ""
    ended: bool = False
    escalate: bool = False
    transition_from: str = ""
    transition_to: str = ""
    speak_hint: str = ""


@dataclass
class FlowRuntime:
    flow: dict[str, Any]
    kb_id: str
    call_id: str = "-"
    node_id: str = ""
    miss_count: int = 0
    vars: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.node_id:
            self.node_id = str(self.flow.get("start") or "")

    @classmethod
    def from_flow_id(
        cls,
        flow_id: str,
        *,
        kb_id: str,
        call_id: str = "-",
    ) -> FlowRuntime:
        flow = load_flow(flow_id)
        return cls(flow=flow, kb_id=kb_id, call_id=call_id)

    @property
    def flow_id(self) -> str:
        return str(self.flow.get("id") or "")

    def current_node(self) -> dict[str, Any]:
        nodes = self.flow.get("nodes") or {}
        node = nodes.get(self.node_id)
        if not isinstance(node, dict):
            raise RuntimeError(f"Unknown flow node {self.node_id!r} in {self.flow_id}")
        return node

    def _log_transition(self, frm: str, to: str, *, reason: str) -> None:
        logger.info(
            "flow_transition call_id={} flow_id={} from={} to={} reason={} kb_id={}",
            self.call_id,
            self.flow_id,
            frm,
            to,
            reason,
            self.kb_id,
        )

    def _eval_condition(self, expr: str, ctx: dict[str, Any]) -> bool:
        e = (expr or "").strip()
        if e == "always":
            return True
        if e == "identity_confirmed":
            return bool(ctx.get("identity_confirmed"))
        if e == "identity_asked":
            return str(ctx.get("identity_status") or "") in (
                "asked",
                "confirmed",
                "known",
            )
        if e == "faq_ok":
            return str(ctx.get("faq_status") or "") == "ok"
        if e == "faq_miss":
            return str(ctx.get("faq_status") or "") == "miss"
        if e == "escalate":
            return bool(ctx.get("escalate_requested")) or int(ctx.get("miss_count") or 0) >= int(
                ctx.get("miss_threshold") or 3
            )
        if e == "caller_done":
            return bool(ctx.get("caller_done"))
        if e == "domain_question":
            return bool(ctx.get("domain_question"))
        if e == "more_questions":
            return bool(ctx.get("more_questions"))
        if e == "true":
            return True
        if e == "false":
            return False
        return False

    def _match_intent(self, intent: str, ctx: dict[str, Any]) -> bool:
        observed = str(ctx.get("intent") or "").strip().lower()
        want = (intent or "").strip().lower()
        if not want:
            return False
        if want == observed:
            return True
        if want == "faq" and (
            observed == "faq" or ctx.get("domain_question") or ctx.get("must_lookup_faq")
        ):
            return True
        if want == "done" and ctx.get("caller_done"):
            return True
        if want == "identify" and observed in ("identify", "identity", ""):
            status = str(ctx.get("identity_status") or "")
            return status in ("unknown", "asked")
        return False

    def _pick_edge(self, node: dict[str, Any], ctx: dict[str, Any]) -> tuple[str, str] | None:
        edges = list(node.get("edges") or [])
        # Prefer specific matches before always.
        ordered = sorted(
            enumerate(edges),
            key=lambda pair: 0
            if str((pair[1] or {}).get("when") or "") in ("condition", "llm_intent")
            else 1,
        )
        for _, edge in ordered:
            if not isinstance(edge, dict):
                continue
            to = str(edge.get("to") or "").strip()
            when = str(edge.get("when") or "always").strip()
            if when == "always":
                return to, "always"
            if when == "condition":
                expr = str(edge.get("expr") or "")
                if self._eval_condition(expr, ctx):
                    return to, f"condition:{expr}"
            if when == "llm_intent":
                intent = str(edge.get("intent") or "")
                if self._match_intent(intent, ctx):
                    return to, f"intent:{intent}"
        return None

    def _build_ctx(
        self,
        *,
        user_text: str = "",
        policy_state: dict[str, Any] | None = None,
        faq_status: str = "",
    ) -> dict[str, Any]:
        state = policy_state or {}
        identity = str(state.get("identity_status") or "")
        confirmed = identity in ("confirmed", "known") or bool(state.get("person_name"))
        text = user_text or ""
        domain_q = bool(state.get("must_lookup_faq")) or bool(_HELP_RE.search(text))
        caller_done = bool(_DONE_RE.search(text))
        more_q = bool(_MORE_Q_RE.search(text)) and not caller_done
        miss_threshold = 3
        return {
            "identity_status": identity,
            "identity_confirmed": confirmed,
            "intent": state.get("intent") or "",
            "must_lookup_faq": bool(state.get("must_lookup_faq")),
            "escalate_requested": bool(state.get("escalate_requested")),
            "faq_status": faq_status or str(self.vars.get("last_faq_status") or ""),
            "miss_count": self.miss_count,
            "miss_threshold": miss_threshold,
            "domain_question": domain_q,
            "caller_done": caller_done,
            "more_questions": more_q,
            "fallback_count": int(state.get("fallback_count") or 0),
        }

    def _action_for_node(self, node_id: str, *, transition_from: str = "", reason: str = "") -> FlowAction:
        nodes = self.flow.get("nodes") or {}
        node = nodes[node_id]
        ntype = str(node.get("type") or "conversation")
        instruction = str(node.get("instruction") or "").strip()
        # Always remind grounding + kb scope.
        grounding = (
            f" Grounded education only for kb_id={self.kb_id}. "
            "Speak scheme/education facts ONLY from lookup_faq status=ok. "
            "On miss, say you lack that detail — do not invent. "
            "Stay on the current workflow step; do not invent next steps."
        )
        if instruction:
            instruction = instruction + grounding
        else:
            instruction = grounding.strip()
        fn = str(node.get("function") or "").strip()
        must = ntype == "function" and fn in ("lookup_faq", "lookup_kb")
        speak = ""
        speak_cfg = node.get("speak") or {}
        if isinstance(speak_cfg, dict):
            speak = str(speak_cfg.get("hi") or speak_cfg.get("en") or "")
        elif isinstance(speak_cfg, str):
            speak = speak_cfg
        action = FlowAction(
            node_id=node_id,
            node_type=ntype,
            instruction=instruction,
            must_lookup_faq=must,
            function=fn,
            ended=(ntype == "end"),
            escalate=bool(node.get("escalate")),
            transition_from=transition_from,
            transition_to=node_id if transition_from else "",
            speak_hint=speak,
        )
        logger.info(
            "flow_node call_id={} flow_id={} node={} type={} must_lookup={} kb_id={} reason={}",
            self.call_id,
            self.flow_id,
            node_id,
            ntype,
            must,
            self.kb_id,
            reason or "enter",
        )
        return action

    def on_connect(self) -> FlowAction:
        """Enter start node (greeting usually spoken by bot; flow seeds ask_name next)."""
        start = str(self.flow.get("start") or "")
        self.node_id = start
        return self._action_for_node(start, reason="connect")

    def advance_after_connect_greeting(self) -> FlowAction:
        """Move start_greet → next via always edge after opening TTS."""
        node = self.current_node()
        if str(node.get("type") or "") != "conversation":
            return self._action_for_node(self.node_id, reason="connect_stay")
        picked = self._pick_edge(node, self._build_ctx())
        if not picked:
            return self._action_for_node(self.node_id, reason="connect_no_edge")
        to, reason = picked
        frm = self.node_id
        self._log_transition(frm, to, reason=reason)
        self.node_id = to
        return self._action_for_node(to, transition_from=frm, reason=reason)

    def on_user_turn(
        self,
        user_text: str,
        *,
        policy_state: dict[str, Any] | None = None,
        faq_status: str = "",
    ) -> FlowAction:
        """Evaluate edges from current node; return action for the active node."""
        if faq_status:
            self.vars["last_faq_status"] = faq_status
            if faq_status == "miss":
                self.miss_count += 1
            elif faq_status == "ok":
                self.miss_count = max(0, self.miss_count - 1)

        ctx = self._build_ctx(
            user_text=user_text,
            policy_state=policy_state,
            faq_status=faq_status or str(self.vars.get("last_faq_status") or ""),
        )
        # Auto-advance through logic_split / function result edges.
        guard = 0
        while guard < 8:
            guard += 1
            node = self.current_node()
            ntype = str(node.get("type") or "")
            if ntype == "end":
                return self._action_for_node(self.node_id, reason="end")
            if ntype == "logic_split":
                picked = self._pick_edge(node, ctx)
                if not picked:
                    break
                to, reason = picked
                frm = self.node_id
                self._log_transition(frm, to, reason=reason)
                self.node_id = to
                continue
            if ntype == "function":
                # Stay on function until faq_status known, then edge out once.
                if ctx.get("faq_status") in ("ok", "miss"):
                    picked = self._pick_edge(node, ctx)
                    if picked:
                        to, reason = picked
                        frm = self.node_id
                        self._log_transition(frm, to, reason=reason)
                        self.node_id = to
                        self.vars["last_faq_status"] = ""
                        # Land on speak/clarify for this turn — do not chain further.
                        return self._action_for_node(
                            to, transition_from=frm, reason=reason
                        )
                return self._action_for_node(self.node_id, reason="function_wait")
            # conversation — try transition based on this turn
            picked = self._pick_edge(node, ctx)
            if picked:
                to, reason = picked
                # Skip self-loops that would re-enter same node without progress
                if to != self.node_id:
                    frm = self.node_id
                    self._log_transition(frm, to, reason=reason)
                    self.node_id = to
                    # If we landed on function/logic, loop again
                    continue
            break
        return self._action_for_node(self.node_id, reason="turn")
