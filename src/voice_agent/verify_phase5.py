"""Automatable Phase 5 Verification Concierge checks (Qdrant + Mem0 + Redis)."""

from __future__ import annotations

import json
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

from voice_agent.settings import ENV_PATH, load_settings

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class CheckResult:
    id: str
    title: str
    status: str
    detail: str


def _http_get(url: str, timeout: float = 5.0) -> tuple[int, str]:
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, resp.read().decode("utf-8", errors="replace")


def check_settings() -> CheckResult:
    s = load_settings()
    missing = s.missing()
    if missing:
        return CheckResult(
            id="settings",
            title="Required Plivo settings present",
            status="fail",
            detail=f"Missing: {', '.join(missing)}",
        )
    return CheckResult(
        id="settings",
        title="Required Plivo settings present",
        status="pass",
        detail=f"Phone={s.plivo_phone_number}",
    )


def check_redis() -> CheckResult:
    try:
        from voice_agent.memory_session import require_redis, redis_url

        require_redis()
        return CheckResult(
            id="redis",
            title="Redis reachable",
            status="pass",
            detail=redis_url(),
        )
    except Exception as exc:  # noqa: BLE001
        return CheckResult(
            id="redis",
            title="Redis reachable",
            status="fail",
            detail=f"{exc}. docker compose up -d",
        )


def check_qdrant() -> CheckResult:
    try:
        from voice_agent.memory_faq import qdrant_url, require_qdrant

        require_qdrant()
        return CheckResult(
            id="qdrant",
            title="Qdrant reachable",
            status="pass",
            detail=qdrant_url(),
        )
    except Exception as exc:  # noqa: BLE001
        return CheckResult(
            id="qdrant",
            title="Qdrant reachable",
            status="fail",
            detail=f"{exc}. docker compose up -d",
        )


def check_faq_seed_and_search() -> CheckResult:
    try:
        from voice_agent.memory_faq import seed_faq, search_faq

        n = seed_faq()
        hit = search_faq("What is PM-Kisan?", preferred_lang="en")
        hi = search_faq("पीएम किसान क्या है?", preferred_lang="hi")
        miss = search_faq("quantum flux capacitor subsidy xyzzy")
        ok = (
            n >= 16
            and hit.get("status") == "ok"
            and hit.get("answer")
            and hit.get("lang") == "en"
            and hi.get("status") == "ok"
            and hi.get("lang") == "hi"
            and hit.get("status") != "stub"
            and miss.get("status") == "miss"
            and miss.get("hits") == []
            and not miss.get("answer")
        )
        return CheckResult(
            id="faq-search",
            title="FAQ upsert + search (ok + honest miss)",
            status="pass" if ok else "fail",
            detail=(
                f"seeded={n} en={hit.get('status')}/{hit.get('lang')}/{hit.get('doc_id')} "
                f"hi={hi.get('status')}/{hi.get('lang')}/{hi.get('doc_id')} "
                f"miss_status={miss.get('status')} failure={miss.get('faq_failure_class')} "
                f"answer_en={str(hit.get('answer') or '')[:60]!r} "
                f"answer_hi={str(hi.get('answer') or '')[:60]!r}"
            ),
        )
    except Exception as exc:  # noqa: BLE001
        return CheckResult(
            id="faq-search",
            title="FAQ upsert + search (ok + honest miss)",
            status="fail",
            detail=str(exc)[:400],
        )


def check_faq_hybrid() -> CheckResult:
    """Keyword hit, paraphrase hit, nonsense miss, cache path, grounding strip."""
    try:
        from voice_agent.llm_graph import (
            guard_ungrounded_scheme_reply,
            run_memory_tool,
        )
        from voice_agent.memory_faq import (
            invalidate_faq_cache,
            seed_faq,
            search_faq,
            warm_reranker,
        )

        seed_faq()
        warm_reranker()
        invalidate_faq_cache()

        keyword = search_faq("pmkisan 6000 farmer installment", preferred_lang="en")
        paraphrase = search_faq(
            "Tell me about the farmer scheme that pays six thousand a year",
            preferred_lang="en",
        )
        income = search_faq("Is there an income limit for PM-Kisan?", preferred_lang="en")
        hindi = search_faq("पीएम किसान योजना क्या है?", preferred_lang="hi")
        nonsense = search_faq("quantum flux capacitor subsidy xyzzy")

        # Second identical query should prefer cache after first ok.
        again = search_faq("What is PM-Kisan?", preferred_lang="en")
        cached = search_faq("What is PM-Kisan?", preferred_lang="en")

        tool = run_memory_tool(
            "lookup_faq",
            {"query": "What is PM-Kisan?"},
            call_id="verify5-hybrid",
        )
        tool_miss = run_memory_tool(
            "lookup_faq",
            {"query": "quantum flux capacitor subsidy xyzzy"},
            call_id="verify5-hybrid",
        )

        grounded, overridden = guard_ungrounded_scheme_reply(
            "PM-Kisan income limit is 6000 rupees per year.",
            must_lookup_faq=True,
            faq_ok_this_turn=False,
        )

        paths_ok = keyword.get("status") == "ok" and paraphrase.get("status") == "ok"
        income_ok = income.get("status") == "ok" and "income" in str(income.get("answer") or "").lower()
        hindi_ok = (
            hindi.get("status") == "ok"
            and hindi.get("lang") == "hi"
            and str(hindi.get("doc_id") or "").endswith("__hi")
        )
        miss_ok = (
            nonsense.get("status") == "miss"
            and nonsense.get("hits") == []
            and tool_miss.get("hits") == []
            and not tool_miss.get("answer")
        )
        cache_ok = again.get("status") == "ok" and cached.get("faq_path") == "cache"
        tool_ok = tool.get("status") == "ok" and tool.get("doc_id") and "hits" not in tool
        guard_ok = overridden and "6000" not in grounded

        # Gray-zone / rerank: may or may not fire depending on scores; just ensure fields exist.
        fields_ok = all(
            k in keyword for k in ("faq_lex_score", "faq_sem_score", "faq_overall", "faq_path")
        )

        ok = (
            paths_ok
            and income_ok
            and hindi_ok
            and miss_ok
            and cache_ok
            and tool_ok
            and guard_ok
            and fields_ok
        )
        return CheckResult(
            id="faq-hybrid",
            title="FAQ hybrid (lex/sem/cache/grounding)",
            status="pass" if ok else "fail",
            detail=(
                f"kw={keyword.get('status')}/{keyword.get('faq_path')} "
                f"para={paraphrase.get('status')}/{paraphrase.get('faq_path')} "
                f"hi={hindi.get('status')}/{hindi.get('lang')}/{hindi.get('doc_id')} "
                f"income={income.get('doc_id')} nonsense={nonsense.get('status')} "
                f"cache={cached.get('faq_path')} guard={overridden} "
                f"lex={keyword.get('faq_lex_score')} sem={keyword.get('faq_sem_score')}"
            ),
        )
    except Exception as exc:  # noqa: BLE001
        return CheckResult(
            id="faq-hybrid",
            title="FAQ hybrid (lex/sem/cache/grounding)",
            status="fail",
            detail=str(exc)[:400],
        )


def check_faq_lex_preprocess() -> CheckResult:
    """Connector-only Hindi garbage must not BM25-accept PM-Kisan; real HI/EN hits stay ok."""
    try:
        from voice_agent.memory_faq import (
            _bm25_search,
            _lexical_tokens,
            build_bm25_index,
            invalidate_faq_cache,
            passes_high_accept,
            seed_faq,
            search_faq,
        )

        seed_faq()
        build_bm25_index()
        invalidate_faq_cache()

        garbage_q = "नाज़वानों को चूट लाओगुव"
        tokens = _lexical_tokens(garbage_q)
        if "को" in tokens:
            return CheckResult(
                id="faq-lex-preprocess",
                title="FAQ lex preprocess (stop को + HI/EN hits)",
                status="fail",
                detail=f"को not stripped from tokens={tokens!r}",
            )

        lex_hits = _bm25_search(garbage_q, top_k=5)
        top_lex = float(lex_hits[0]["score"]) if lex_hits else 0.0
        # Lex-alone accept is the bug we fixed; gray-zone rerank is out of scope.
        lex_alone_ok = top_lex < 0.55 and not passes_high_accept(top_lex, 0.0)

        en = search_faq("What is PM-Kisan?", preferred_lang="en")
        hi = search_faq("पीएम-किसान क्या है?", preferred_lang="hi")
        hits_ok = (
            en.get("status") == "ok"
            and en.get("lang") == "en"
            and str(en.get("doc_id") or "").startswith("pmkisan-what")
            and hi.get("status") == "ok"
            and hi.get("lang") == "hi"
            and str(hi.get("doc_id") or "").endswith("__hi")
        )

        ok = lex_alone_ok and hits_ok
        return CheckResult(
            id="faq-lex-preprocess",
            title="FAQ lex preprocess (stop को + HI/EN hits)",
            status="pass" if ok else "fail",
            detail=(
                f"tokens={tokens!r} top_lex={top_lex:.3f} lex_alone_block={lex_alone_ok} "
                f"en={en.get('doc_id')} hi={hi.get('doc_id')}"
            ),
        )
    except Exception as exc:  # noqa: BLE001
        return CheckResult(
            id="faq-lex-preprocess",
            title="FAQ lex preprocess (stop को + HI/EN hits)",
            status="fail",
            detail=str(exc)[:400],
        )


def check_mem0_roundtrip() -> CheckResult:
    try:
        from voice_agent.memory_mem0 import (
            add_turn_memory,
            get_caller_context,
            purge_user_memories,
            require_memory_stack,
        )

        require_memory_stack()
        uid = "caller:verify_phase5_roundtrip"
        try:
            purge_user_memories(uid)
        except Exception:  # noqa: BLE001
            pass
        add_res = add_turn_memory(
            uid,
            [
                {
                    "role": "user",
                    "content": "I prefer short Hinglish answers about farming schemes VERIFY5_MARKER.",
                }
            ],
            call_id="verify5",
        )
        ctx = get_caller_context(uid, query="VERIFY5_MARKER farming schemes")
        mem_blob = (ctx.get("memory") or "") + " ".join(ctx.get("memories") or [])
        ok = add_res.get("status") == "ok" and (
            ctx.get("status") == "ok" or "VERIFY5_MARKER" in mem_blob or "farming" in mem_blob.lower()
        )
        return CheckResult(
            id="mem0-roundtrip",
            title="Mem0 add/search roundtrip",
            status="pass" if ok else "fail",
            detail=f"add={add_res.get('status')} ctx={ctx.get('status')} mem={str(ctx.get('memory') or '')[:80]!r}",
        )
    except Exception as exc:  # noqa: BLE001
        return CheckResult(
            id="mem0-roundtrip",
            title="Mem0 add/search roundtrip",
            status="fail",
            detail=str(exc)[:400],
        )


def check_session_isolation() -> CheckResult:
    try:
        from voice_agent.memory_mem0 import (
            add_turn_memory,
            get_caller_context,
            purge_user_memories,
        )
        from voice_agent.memory_session import append_turn, bind_call, clear_session, get_turns

        phone_a = "+919800000001"
        phone_b = "+919800000002"
        uid_a = "caller:919800000001"
        uid_b = "caller:919800000002"
        for p, u in ((phone_a, uid_a), (phone_b, uid_b)):
            clear_session(p)
            try:
                purge_user_memories(u)
            except Exception:  # noqa: BLE001
                pass

        bind_call(phone_a, "call-a")
        bind_call(phone_b, "call-b")
        append_turn(phone_a, "user", "Alice likes PM-Kisan alpha-token-AAA")
        append_turn(phone_b, "user", "Bob likes Ayushman beta-token-BBB")
        turns_a = get_turns(phone_a)
        turns_b = get_turns(phone_b)
        session_ok = (
            any("AAA" in (t.get("text") or "") for t in turns_a)
            and any("BBB" in (t.get("text") or "") for t in turns_b)
            and not any("BBB" in (t.get("text") or "") for t in turns_a)
            and not any("AAA" in (t.get("text") or "") for t in turns_b)
        )

        add_turn_memory(
            uid_a,
            [{"role": "user", "content": "Remember unique marker ALPHA_ISO_AAA for Alice"}],
            call_id="iso-a",
        )
        add_turn_memory(
            uid_b,
            [{"role": "user", "content": "Remember unique marker BETA_ISO_BBB for Bob"}],
            call_id="iso-b",
        )
        ctx_a = get_caller_context(uid_a, query="ALPHA_ISO_AAA")
        ctx_b = get_caller_context(uid_b, query="BETA_ISO_BBB")
        mem_a = (ctx_a.get("memory") or "") + " ".join(ctx_a.get("memories") or [])
        mem_b = (ctx_b.get("memory") or "") + " ".join(ctx_b.get("memories") or [])
        # Soft: session isolation is hard requirement; Mem0 cross-talk checked when both ok
        mem_ok = True
        if ctx_a.get("status") == "ok" and ctx_b.get("status") == "ok":
            mem_ok = ("BETA_ISO_BBB" not in mem_a) and ("ALPHA_ISO_AAA" not in mem_b)

        ok = session_ok and mem_ok
        return CheckResult(
            id="session-isolation",
            title="Concurrent session isolation (two phones)",
            status="pass" if ok else "fail",
            detail=(
                f"session_ok={session_ok} mem_ok={mem_ok} "
                f"ctx_a={ctx_a.get('status')} ctx_b={ctx_b.get('status')}"
            ),
        )
    except Exception as exc:  # noqa: BLE001
        return CheckResult(
            id="session-isolation",
            title="Concurrent session isolation (two phones)",
            status="fail",
            detail=str(exc)[:400],
        )


def check_context_growth_bound() -> CheckResult:
    try:
        from voice_agent.memory_mem0 import (
            add_turn_memory,
            context_max_chars,
            context_top_k,
            get_caller_context,
            purge_user_memories,
        )

        uid = "caller:verify_phase5_growth"
        try:
            purge_user_memories(uid)
        except Exception:  # noqa: BLE001
            pass
        for i in range(8):
            add_turn_memory(
                uid,
                [
                    {
                        "role": "user",
                        "content": (
                            f"Fact number {i}: I care about scheme detail padding "
                            f"{'x' * 40} marker GROWTH_{i}"
                        ),
                    }
                ],
                call_id=f"growth-{i}",
            )
        ctx = get_caller_context(uid, query="scheme detail")
        max_chars = context_max_chars()
        top_k = context_top_k()
        mem_len = len(ctx.get("memory") or "")
        n_mem = len(ctx.get("memories") or [])
        ok = mem_len <= max_chars and n_mem <= top_k
        return CheckResult(
            id="context-bound",
            title="get_caller_context top_k / max_chars bound",
            status="pass" if ok else "fail",
            detail=(
                f"len={mem_len} max={max_chars} n={n_mem} top_k={top_k} "
                f"truncated={ctx.get('truncated')}"
            ),
        )
    except Exception as exc:  # noqa: BLE001
        return CheckResult(
            id="context-bound",
            title="get_caller_context top_k / max_chars bound",
            status="fail",
            detail=str(exc)[:400],
        )


def check_hangup_write_resilience() -> CheckResult:
    """Simulate Mem0 add failure; path must return error status without raising."""
    try:
        import voice_agent.memory_mem0 as mm

        original = mm.get_memory

        class Boom:
            def add(self, *args, **kwargs):
                raise RuntimeError("429 rate limit exceeded (simulated)")

        mm.get_memory = lambda: Boom()  # type: ignore[assignment]
        before = mm.write_error_count()
        try:
            res = mm.add_turn_memory(
                "caller:verify_fail",
                [{"role": "user", "content": "hello"}],
                call_id="verify-fail",
            )
        finally:
            mm.get_memory = original  # type: ignore[assignment]

        ok = (
            res.get("status") == "error"
            and res.get("reason") == "rate_limit"
            and mm.write_error_count() >= before + 1
        )
        return CheckResult(
            id="write-resilience",
            title="Mem0 write failure logged (call continues)",
            status="pass" if ok else "fail",
            detail=f"status={res.get('status')} reason={res.get('reason')} errors={mm.write_error_count()}",
        )
    except Exception as exc:  # noqa: BLE001
        return CheckResult(
            id="write-resilience",
            title="Mem0 write failure logged (call continues)",
            status="fail",
            detail=str(exc)[:400],
        )


def check_bot_health(base: str) -> CheckResult:
    try:
        status, body = _http_get(f"{base}/health")
        data = json.loads(body)
        ok = (
            status == 200
            and data.get("status") == "ok"
            and int(data.get("phase") or 0) >= 5
            and "qdrant" in str(data.get("mode") or "")
            and data.get("tts_backend") == "kokoro"
            and data.get("llm_backend") == "groq"
        )
        return CheckResult(
            id="bot-health",
            title="Bot /health (phase 5 + memory)",
            status="pass" if ok else "fail",
            detail=body.strip()[:300],
        )
    except Exception as exc:  # noqa: BLE001
        return CheckResult(
            id="bot-health",
            title="Bot /health (phase 5 + memory)",
            status="fail",
            detail=f"Bot not reachable at {base} ({exc}). Restart after memory deps.",
        )


def check_groq_still() -> CheckResult:
    from voice_agent.llm_graph import require_groq_config

    try:
        _, model = require_groq_config()
        return CheckResult(
            id="groq-config",
            title="GROQ_API_KEY still set",
            status="pass",
            detail=f"model={model}",
        )
    except RuntimeError as exc:
        return CheckResult(
            id="groq-config",
            title="GROQ_API_KEY still set",
            status="fail",
            detail=str(exc)[:400],
        )


def manual_checks() -> list[CheckResult]:
    return [
        CheckResult(
            id="live-faq-dial",
            title="Live PSTN FAQ grounded in tool",
            status="manual",
            detail="Dial DID; ask PM-Kisan; hear short answer; logs llm_tool lookup_faq status=ok.",
        ),
        CheckResult(
            id="live-negative",
            title="Unknown scheme honest miss",
            status="manual",
            detail="Ask a nonsense scheme; short miss, not invented rules.",
        ),
        CheckResult(
            id="metrics-memory",
            title="call_summary MEMORY_BACKEND fields",
            status="manual",
            detail="Hang up; call_summary … MEMORY_BACKEND=qdrant+mem0 memory_faq_calls=…",
        ),
    ]


def run_all() -> list[CheckResult]:
    load_dotenv(ENV_PATH, override=True)
    # Apply memory defaults if missing from env
    for key, value in {
        "QDRANT_URL": "http://127.0.0.1:6333",
        "REDIS_URL": "redis://127.0.0.1:6379/0",
        "MEMORY_FAQ_COLLECTION": "voice_faq",
        "MEMORY_MEM0_COLLECTION": "voice_mem0",
        "MEMORY_CONTEXT_TOP_K": "5",
        "MEMORY_CONTEXT_MAX_CHARS": "800",
    }.items():
        os.environ.setdefault(key, value)

    s = load_settings()
    port = s.port or "7860"
    base = f"http://127.0.0.1:{port}"
    return [
        check_settings(),
        check_groq_still(),
        check_redis(),
        check_qdrant(),
        check_faq_seed_and_search(),
        check_faq_hybrid(),
        check_faq_lex_preprocess(),
        check_mem0_roundtrip(),
        check_session_isolation(),
        check_context_growth_bound(),
        check_hangup_write_resilience(),
        check_bot_health(base),
        *manual_checks(),
    ]


def main() -> None:
    results = run_all()
    width = max(len(r.title) for r in results)
    print("Phase 5 Verification Concierge — automated run")
    print("=" * 60)
    failed = manual = 0
    for r in results:
        mark = {"pass": "PASS", "fail": "FAIL", "manual": "MANUAL", "skip": "SKIP"}[r.status]
        print(f"[{mark:6}] {r.title.ljust(width)}  {r.detail}")
        if r.status == "fail":
            failed += 1
        if r.status == "manual":
            manual += 1
    print("=" * 60)
    print(f"automated_failures={failed} manual_remaining={manual}")
    print("Open the Phase 5 Verification Concierge canvas for live dial checklist.")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
