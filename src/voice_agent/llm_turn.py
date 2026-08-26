"""Run Stage B policy graph on each finalized user transcript."""

from __future__ import annotations

from typing import Any

from loguru import logger

from pipecat.frames.frames import Frame, TranscriptionFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from voice_agent.language_manager import LanguageManager, reply_language_policy_blurb
from voice_agent.policy_graph import run_policy_turn


class LangGraphTurnProcessor(FrameProcessor):
    """Pass-through: on TranscriptionFrame, run policy graph and inject state_summary."""

    def __init__(
        self,
        call_id: str,
        *,
        caller_from: str = "",
        llm_context: LLMContext | None = None,
        user_id_ref: dict | None = None,
        tool_stats: Any | None = None,
        language_manager: LanguageManager | None = None,
        reply_language_ref: dict | None = None,
    ):
        super().__init__()
        self._call_id = call_id
        self._caller_from = caller_from
        self._llm_context = llm_context
        self._user_id_ref = user_id_ref if user_id_ref is not None else {}
        self._tool_stats = tool_stats
        self._lang = language_manager or LanguageManager(call_id=call_id)
        self._reply_language_ref = reply_language_ref if reply_language_ref is not None else {}
        self._reply_language_ref["lang"] = self._lang.current_language
        self._state: dict[str, Any] = {
            "call_id": call_id,
            "caller_from": caller_from,
            "turn_count": 0,
            "identity_status": "unknown",
            "pending_facts": {},
            "locked_facts": {},
            "fallback_count": 0,
            "reply_language": self._lang.current_language,
        }

    @property
    def graph_state(self) -> dict[str, Any]:
        return dict(self._state)

    @property
    def language_manager(self) -> LanguageManager:
        return self._lang

    def seed_connect_identity(
        self,
        *,
        known_name: str | None = None,
        shared: bool = False,
    ) -> None:
        """Mark identity as already asked so policy won't re-greet on first turn."""
        self._state["identity_status"] = "asked"
        self._state["intent"] = "identify"
        if known_name:
            self._state["person_name"] = known_name
        if shared:
            self._state["shared_phone"] = True

    def _inject_summary(
        self,
        summary: str,
        *,
        must_lookup_faq: bool = False,
        reply_language: str = "hi",
    ) -> None:
        if not self._llm_context:
            return
        try:
            msgs = list(self._llm_context.get_messages())
            faq_note = (
                " MUST_LOOKUP_FAQ: call lookup_faq before any scheme/eligibility/income "
                "numbers; speak only from status=ok answer; on miss say you lack that detail."
                if must_lookup_faq
                else " For scheme facts call lookup_faq."
            )
            lang_note = " " + reply_language_policy_blurb(
                "en" if reply_language == "en" else "hi"
            )
            body = summary.strip() if summary else "Continue the call helpfully."
            policy_msg = {
                "role": "system",
                "content": (
                    "[Call state — follow strictly] " + body
                    + " Do not re-ask keys listed as locked."
                    + faq_note
                    + " If ESCALATE, say you are connecting them to a person."
                    + " Speak asks and replies in REPLY_LANGUAGE "
                    "(Devanagari+loanwords if hi)."
                    + lang_note
                ),
            }
            if len(msgs) >= 2 and isinstance(msgs[1], dict) and str(
                msgs[1].get("content", "")
            ).startswith("[Call state"):
                msgs[1] = policy_msg
            else:
                msgs.insert(1, policy_msg)
            self._llm_context.set_messages(msgs)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "policy_inject_failed call_id={} err={}",
                self._call_id,
                exc,
            )

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, TranscriptionFrame) and frame.text:
            try:
                decision = self._lang.observe_user_text(frame.text)
                self._reply_language_ref["lang"] = decision.current_language
                self._state = run_policy_turn(
                    call_id=self._call_id,
                    caller_from=self._caller_from,
                    user_text=frame.text,
                    prior=self._state,
                )
                self._state["reply_language"] = decision.current_language
                self._state["lang_observed"] = decision.observed
                self._state["lang_action"] = decision.action
                if self._state.get("user_id"):
                    self._user_id_ref["uid"] = self._state["user_id"]
                must_faq = bool(self._state.get("must_lookup_faq"))
                if self._tool_stats is not None:
                    self._tool_stats.note_user_turn(
                        must_lookup_faq=must_faq,
                        reply_language=decision.current_language,
                    )
                self._inject_summary(
                    str(self._state.get("state_summary") or ""),
                    must_lookup_faq=must_faq,
                    reply_language=decision.current_language,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "langgraph_turn_failed call_id={} err={}",
                    self._call_id,
                    exc,
                )
        await self.push_frame(frame, direction)
