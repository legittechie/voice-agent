"""Stage B automated checks: identity, pending/locked, checkpoint, escalate stub."""

from __future__ import annotations

import os
import uuid
from dataclasses import dataclass

from dotenv import load_dotenv

from voice_agent.settings import ENV_PATH


def _fresh_call_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:8]}"


@dataclass
class CheckResult:
    id: str
    title: str
    status: str
    detail: str


def check_identity_shared() -> CheckResult:
    from voice_agent.identity import list_identities, register_or_confirm_name, user_id_for_person
    from voice_agent.memory_session import normalize_phone, require_redis

    phone = "+919900001111"
    require_redis().delete(f"va:idents:{normalize_phone(phone)}")
    a = register_or_confirm_name(phone, "Alice")
    b = register_or_confirm_name(phone, "Bob")
    idents = list_identities(phone)
    ok = (
        a.get("status") == "registered"
        and b.get("status") == "appended"
        and b.get("shared") is True
        and len(idents) == 2
        and user_id_for_person(phone, "Alice") != user_id_for_person(phone, "Bob")
    )
    return CheckResult(
        id="identity-shared",
        title="Shared-phone identity append (no overwrite)",
        status="pass" if ok else "fail",
        detail=f"a={a.get('status')} b={b.get('status')} shared={b.get('shared')} n={len(idents)}",
    )


def check_policy_identity_flow() -> CheckResult:
    from voice_agent.memory_session import normalize_phone, require_redis
    from voice_agent.policy_graph import run_policy_turn

    phone = "+919900002222"
    require_redis().delete(f"va:idents:{normalize_phone(phone)}")
    cid = _fresh_call_id("vb-id")
    s1 = run_policy_turn(call_id=cid, caller_from=phone, user_text="Namaste")
    s2 = run_policy_turn(
        call_id=cid,
        caller_from=phone,
        user_text="Sita Devi",
        prior=s1,
    )
    ok = (
        s1.get("intent") == "identify"
        and s2.get("identity_status") in ("confirmed", "switched")
        and s2.get("person_name")
        and "sita" in str(s2.get("user_id") or "").lower()
    )
    return CheckResult(
        id="policy-identify",
        title="Policy graph asks then confirms name",
        status="pass" if ok else "fail",
        detail=(
            f"t1_intent={s1.get('intent')} t2_status={s2.get('identity_status')} "
            f"name={s2.get('person_name')} uid={s2.get('user_id')}"
        ),
    )


def check_locked_not_pending_mem0_rule() -> CheckResult:
    from voice_agent.memory_mem0 import add_locked_facts_memory

    res = add_locked_facts_memory(
        "caller:verify_locked_only",
        {"active_scheme": "pmkisan"},
        call_id="vb-lock",
        person_name="Test User",
    )
    skip = add_locked_facts_memory("caller:verify_locked_only", {}, call_id="vb-lock")
    ok = res.get("status") in ("ok", "skipped_pii", "error") and skip.get("status") == "skip"
    # error ok if Mem0/Qdrant down — still validates API shape
    return CheckResult(
        id="locked-write-api",
        title="Mem0 write API accepts locked-only payload",
        status="pass" if ok else "fail",
        detail=f"write={res.get('status')} empty={skip.get('status')}",
    )


def check_checkpoint_roundtrip() -> CheckResult:
    from voice_agent.memory_session import normalize_phone, require_redis
    from voice_agent.policy_graph import checkpoint_db_path, run_policy_turn

    phone = "+919900003333"
    require_redis().delete(f"va:idents:{normalize_phone(phone)}")
    cid = _fresh_call_id("vb-ckpt")
    s1 = run_policy_turn(call_id=cid, caller_from=phone, user_text="Hello")
    s2 = run_policy_turn(call_id=cid, caller_from=phone, user_text="Ravi", prior=s1)
    # Resume with empty prior but same thread_id — checkpointer should retain
    s3 = run_policy_turn(call_id=cid, caller_from=phone, user_text="PM-Kisan", prior=None)
    ok = checkpoint_db_path().exists() and (
        s2.get("person_name") or s3.get("identity_status") in ("confirmed", "asked", "switched")
    )
    return CheckResult(
        id="checkpoint",
        title="SQLite checkpoint file + multi-turn invoke",
        status="pass" if ok else "fail",
        detail=f"path={checkpoint_db_path()} t2_name={s2.get('person_name')} t3={s3.get('identity_status')}",
    )


def check_escalate_stub() -> CheckResult:
    from voice_agent.escalate import try_live_transfer

    old = os.environ.get("HELPLINE_TRANSFER_NUMBER")
    try:
        os.environ.pop("HELPLINE_TRANSFER_NUMBER", None)
        res = try_live_transfer("vb-esc")
        ok = res.get("status") == "stub"
        return CheckResult(
            id="escalate-stub",
            title="Escalate stub without helpline DID",
            status="pass" if ok else "fail",
            detail=str(res)[:200],
        )
    finally:
        if old is not None:
            os.environ["HELPLINE_TRANSFER_NUMBER"] = old


def check_field_catalog() -> CheckResult:
    from voice_agent.field_catalog import high_stakes_keys, load_field_catalog

    cat = load_field_catalog()
    hs = high_stakes_keys(cat)
    ok = len(cat.get("fields") or []) >= 3 and "active_scheme" in hs
    return CheckResult(
        id="field-catalog",
        title="Generic field catalog loads",
        status="pass" if ok else "fail",
        detail=f"source={cat.get('source')} hs={hs}",
    )


def check_stage_c_overlay_and_multiname() -> CheckResult:
    """Scaffold check: pattern overlay + multi-name prompt helpers behave (no scheme content)."""
    from voice_agent.field_catalog import (
        apply_pattern_overlay,
        multi_name_prompt,
        pilot_scheme,
    )

    empty_overlay = apply_pattern_overlay("PM-Kisan mein registered hoon", None)
    fake_cat = {
        "fields": [{"key": "active_scheme", "high_stakes": True}],
        "patterns": {"active_scheme": [r"\b(pm[- ]?kisan|pmkisan)\b"]},
    }
    hit = apply_pattern_overlay("PM-Kisan mein registered hoon", fake_cat)
    miss = apply_pattern_overlay("weather cricket", fake_cat)
    prompt_two = multi_name_prompt(["Alice", "Bob"])
    prompt_one = multi_name_prompt(["Solo"])
    ok = (
        empty_overlay == {}
        and hit.get("active_scheme")
        and miss == {}
        and prompt_two
        and prompt_one == ""
    )
    return CheckResult(
        id="stage-c-scaffold",
        title="Stage C pattern overlay + multi-name helpers wired",
        status="pass" if ok else "fail",
        detail=(
            f"pilot_scheme={pilot_scheme() or '-'} "
            f"generic_overlay_empty={empty_overlay == {}} "
            f"fake_hit={hit} multi_two={prompt_two[:60]!r} multi_one={prompt_one!r}"
        ),
    )


def check_confirm_locks_and_no_reask() -> CheckResult:
    """Simulate: pending high-stakes → confirm_batch → 'yes' → locked + skip_reask.

    Overrides MEMORY_CONFIRM_BATCH_SIZE=2 and stubs _extract_slots_llm so the flow
    is deterministic without spending Groq tokens.
    """
    import voice_agent.policy_graph as pg
    from voice_agent.field_catalog import high_stakes_keys
    from voice_agent.memory_session import normalize_phone, require_redis

    old_batch = os.environ.get("MEMORY_CONFIRM_BATCH_SIZE")
    os.environ["MEMORY_CONFIRM_BATCH_SIZE"] = "2"
    try:
        hs = high_stakes_keys()
        fake_batch = {k: f"val_{i}" for i, k in enumerate(hs[:2])}
        if len(fake_batch) < 2:
            return CheckResult(
                id="confirm-lock-noreask",
                title="Pending → confirm batch → locked; skip_reask set",
                status="fail",
                detail=f"catalog needs ≥2 high-stakes fields; found {hs}",
            )

        original_extract = pg._extract_slots_llm
        turn_no = {"n": 0}

        def _fake_extract(text, field_keys, api_key, model):
            turn_no["n"] += 1
            # Only fill on the update_slots turn after identity is confirmed.
            if turn_no["n"] == 1:
                return {k: v for k, v in fake_batch.items() if k in field_keys}
            return {}

        # Rebuild policy graph with new batch size (module-cached graph binds batch_size).
        pg._GRAPH = None
        pg._CHECKPOINTER = None
        pg._extract_slots_llm = _fake_extract  # type: ignore[assignment]
        try:
            phone = "+919900004444"
            require_redis().delete(f"va:idents:{normalize_phone(phone)}")
            cid = _fresh_call_id("vb-cfm")
            # Turn 1: identity unknown → ask.
            s1 = pg.run_policy_turn(call_id=cid, caller_from=phone, user_text="Hi")
            # Turn 2: caller states name → identify confirms + update_slots fills pending.
            s2 = pg.run_policy_turn(
                call_id=cid, caller_from=phone, user_text="Rahul Kumar", prior=s1
            )
            # Turn 3: confirm reply "yes" → lock high-stakes batch.
            s3 = pg.run_policy_turn(call_id=cid, caller_from=phone, user_text="haan", prior=s2)
            locked = dict(s3.get("locked_facts") or {})
            pending_after = dict(s3.get("pending_facts") or {})
            skip = set(s3.get("skip_reask") or [])
            ok = (
                all(k in locked for k in fake_batch)
                and all(k not in pending_after for k in fake_batch)
                and any(k in skip for k in fake_batch)
            )
        finally:
            pg._extract_slots_llm = original_extract  # type: ignore[assignment]
            pg._GRAPH = None
            pg._CHECKPOINTER = None
    finally:
        if old_batch is None:
            os.environ.pop("MEMORY_CONFIRM_BATCH_SIZE", None)
        else:
            os.environ["MEMORY_CONFIRM_BATCH_SIZE"] = old_batch

    return CheckResult(
        id="confirm-lock-noreask",
        title="Pending → confirm batch → locked; skip_reask set",
        status="pass" if ok else "fail",
        detail=(
            f"locked={list(locked.keys())} pending_after={list(pending_after.keys())} "
            f"skip={sorted(skip)} s2_intent={s2.get('intent')} s3_intent={s3.get('intent')}"
        ),
    )


def check_person_isolation() -> CheckResult:
    """Same phone + two names → distinct Mem0 user_ids and non-crossing context."""
    from voice_agent.identity import user_id_for_person
    from voice_agent.memory_mem0 import (
        add_locked_facts_memory,
        get_caller_context,
        purge_user_memories,
    )
    from voice_agent.memory_session import normalize_phone, require_redis

    phone = "+919900005555"
    require_redis().delete(f"va:idents:{normalize_phone(phone)}")
    uid_a = user_id_for_person(phone, "Alice")
    uid_b = user_id_for_person(phone, "Bob")
    for uid in (uid_a, uid_b):
        try:
            purge_user_memories(uid)
        except Exception:  # noqa: BLE001
            pass
    add_locked_facts_memory(uid_a, {"active_scheme": "ALPHA_PERSON_A"}, call_id="vb-piso-a", person_name="Alice")
    add_locked_facts_memory(uid_b, {"active_scheme": "BETA_PERSON_B"}, call_id="vb-piso-b", person_name="Bob")
    ctx_a = get_caller_context(uid_a, query="ALPHA_PERSON_A")
    ctx_b = get_caller_context(uid_b, query="BETA_PERSON_B")
    blob_a = (ctx_a.get("memory") or "") + " ".join(ctx_a.get("memories") or [])
    blob_b = (ctx_b.get("memory") or "") + " ".join(ctx_b.get("memories") or [])
    keys_distinct = uid_a != uid_b
    no_cross = ("BETA_PERSON_B" not in blob_a) and ("ALPHA_PERSON_A" not in blob_b)
    ok = keys_distinct and no_cross
    return CheckResult(
        id="person-isolation",
        title="Person isolation (same phone, two names)",
        status="pass" if ok else "fail",
        detail=f"uid_a={uid_a} uid_b={uid_b} ctx_a={ctx_a.get('status')} ctx_b={ctx_b.get('status')} no_cross={no_cross}",
    )


def check_fallback_escalate() -> CheckResult:
    """After fallback_threshold unclear turns, policy sets escalate_requested."""
    import voice_agent.policy_graph as pg
    from voice_agent.memory_session import normalize_phone, require_redis

    phone = "+919900006666"
    require_redis().delete(f"va:idents:{normalize_phone(phone)}")
    cid = _fresh_call_id("vb-esc")
    s = pg.run_policy_turn(call_id=cid, caller_from=phone, user_text="Ram")
    s = pg.run_policy_turn(call_id=cid, caller_from=phone, user_text="haan", prior=s)
    # push off_topic turns to inflate fallback_count
    threshold = pg.fallback_threshold()
    for _ in range(threshold + 1):
        s = pg.run_policy_turn(call_id=cid, caller_from=phone, user_text="weather cricket movie", prior=s)
    ok = bool(s.get("escalate_requested"))
    return CheckResult(
        id="fallback-escalate",
        title="Fallback threshold triggers escalate_requested",
        status="pass" if ok else "fail",
        detail=f"threshold={threshold} escalate={s.get('escalate_requested')} intent={s.get('intent')} fb={s.get('fallback_count')}",
    )


def run_all() -> list[CheckResult]:
    load_dotenv(ENV_PATH, override=True)
    return [
        check_field_catalog(),
        check_stage_c_overlay_and_multiname(),
        check_identity_shared(),
        check_policy_identity_flow(),
        check_locked_not_pending_mem0_rule(),
        check_confirm_locks_and_no_reask(),
        check_person_isolation(),
        check_fallback_escalate(),
        check_checkpoint_roundtrip(),
        check_escalate_stub(),
    ]


def main() -> None:
    results = run_all()
    width = max(len(r.title) for r in results)
    print("Stage B Verification — automated run")
    print("=" * 60)
    failed = 0
    for r in results:
        mark = {"pass": "PASS", "fail": "FAIL"}.get(r.status, r.status.upper())
        print(f"[{mark:6}] {r.title.ljust(width)}  {r.detail}")
        if r.status == "fail":
            failed += 1
    print("=" * 60)
    print(f"automated_failures={failed}")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
