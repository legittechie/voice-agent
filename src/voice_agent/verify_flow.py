"""Verify JSON flow schema + runtime transitions for Education/Awareness Copilot."""

from __future__ import annotations

from dataclasses import dataclass

from voice_agent.flow_runtime import FlowRuntime
from voice_agent.flow_schema import load_flow, validate_flow


@dataclass
class CheckResult:
    id: str
    title: str
    status: str
    detail: str


def check_flow_schema() -> CheckResult:
    flow = load_flow("patika_schemes_v1")
    errs = validate_flow(flow)
    ok = not errs and flow.get("start") == "start_greet"
    return CheckResult(
        id="flow-schema",
        title="patika_schemes_v1 JSON validates",
        status="pass" if ok else "fail",
        detail="ok" if ok else "; ".join(errs),
    )


def check_flow_path_ok() -> CheckResult:
    rt = FlowRuntime.from_flow_id(
        "patika_schemes_v1", kb_id="schemes_v1", call_id="verify-flow"
    )
    rt.on_connect()
    a0 = rt.advance_after_connect_greeting()
    if a0.node_id != "ask_or_confirm_name":
        return CheckResult(
            id="flow-path-ok",
            title="Simulated greet→name→help→kb ok",
            status="fail",
            detail=f"after greet expected ask_or_confirm_name got {a0.node_id}",
        )
    a1 = rt.on_user_turn(
        "मेरा नाम राहुल है",
        policy_state={
            "identity_status": "confirmed",
            "person_name": "राहुल",
            "intent": "identify",
        },
    )
    if a1.node_id != "offer_help":
        return CheckResult(
            id="flow-path-ok",
            title="Simulated greet→name→help→kb ok",
            status="fail",
            detail=f"after name expected offer_help got {a1.node_id}",
        )
    a2 = rt.on_user_turn(
        "पीएम किसान क्या है?",
        policy_state={
            "identity_status": "confirmed",
            "person_name": "राहुल",
            "intent": "faq",
            "must_lookup_faq": True,
        },
    )
    if a2.node_id != "kb_lookup" or not a2.must_lookup_faq:
        return CheckResult(
            id="flow-path-ok",
            title="Simulated greet→name→help→kb ok",
            status="fail",
            detail=f"expected kb_lookup must_lookup got {a2.node_id} must={a2.must_lookup_faq}",
        )
    a3 = rt.on_user_turn(
        "ठीक है",
        policy_state={
            "identity_status": "confirmed",
            "intent": "faq",
        },
        faq_status="ok",
    )
    if a3.node_id not in ("speak_grounded_answer", "offer_help"):
        return CheckResult(
            id="flow-path-ok",
            title="Simulated greet→name→help→kb ok",
            status="fail",
            detail=f"after faq_ok expected speak/offer got {a3.node_id}",
        )
    return CheckResult(
        id="flow-path-ok",
        title="Simulated greet→name→help→kb ok",
        status="pass",
        detail=f"landed={a3.node_id}",
    )


def check_flow_path_miss() -> CheckResult:
    rt = FlowRuntime.from_flow_id(
        "patika_schemes_v1", kb_id="schemes_v1", call_id="verify-flow-miss"
    )
    rt.node_id = "kb_lookup"
    action = rt.on_user_turn(
        "quantum flux xyz",
        policy_state={"intent": "faq", "must_lookup_faq": True},
        faq_status="miss",
    )
    ok = action.node_id == "clarify_or_miss"
    return CheckResult(
        id="flow-path-miss",
        title="FAQ miss → clarify node",
        status="pass" if ok else "fail",
        detail=f"node={action.node_id}",
    )


def check_agent_instance() -> CheckResult:
    from voice_agent.agent_instance import load_agent_instance

    inst = load_agent_instance(refresh=True)
    ok = (
        inst.id == "patika_schemes"
        and inst.kb_id == "schemes_v1"
        and inst.flow_id == "patika_schemes_v1"
    )
    return CheckResult(
        id="agent-instance",
        title="patika_schemes instance config",
        status="pass" if ok else "fail",
        detail=str(inst.as_dict()),
    )


def run_all() -> list[CheckResult]:
    return [
        check_flow_schema(),
        check_flow_path_ok(),
        check_flow_path_miss(),
        check_agent_instance(),
    ]


def main() -> None:
    results = run_all()
    failed = 0
    for r in results:
        print(f"[{r.status}] {r.id}: {r.title} — {r.detail}")
        if r.status == "fail":
            failed += 1
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
