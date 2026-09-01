"""Verify KB Manager ingest + kb_id isolation for hybrid retrieval."""

from __future__ import annotations

import os
from dataclasses import dataclass

from voice_agent.kb_manager import ingest_kb, load_manifest, search_kb
from voice_agent.memory_faq import seed_faq


@dataclass
class CheckResult:
    id: str
    title: str
    status: str
    detail: str


def check_schemes_manifest() -> CheckResult:
    try:
        m = load_manifest("schemes_v1")
        ok = str(m.get("kb_id")) == "schemes_v1" and bool(m.get("sources"))
        return CheckResult(
            id="kb-manifest",
            title="schemes_v1 manifest present",
            status="pass" if ok else "fail",
            detail=str(m),
        )
    except Exception as exc:  # noqa: BLE001
        return CheckResult(
            id="kb-manifest",
            title="schemes_v1 manifest present",
            status="fail",
            detail=str(exc),
        )


def check_kb_isolation() -> CheckResult:
    """schemes_v1 must not return probe-only docs; probe KB must not return PM-Kisan."""
    try:
        from voice_agent.memory_faq import require_qdrant

        require_qdrant()
    except Exception as exc:  # noqa: BLE001
        return CheckResult(
            id="kb-isolation",
            title="Query kb_id=A never returns docs from kb_id=B",
            status="skip",
            detail=f"Qdrant unavailable: {exc}",
        )
    try:
        # Ensure both KBs indexed (do not wipe shared collection mid-check).
        os.environ["MEMORY_FAQ_REBUILD"] = "0"
        seed_faq()
        ingest_kb("_isolation_probe", rebuild=False)

        probe_q = "What is probe alpha unique phrase zxqwv?"
        from_schemes = search_kb("schemes_v1", probe_q, preferred_lang="en")
        from_probe = search_kb("_isolation_probe", probe_q, preferred_lang="en")

        pmk_q = "What is PM-Kisan?"
        schemes_pmk = search_kb("schemes_v1", pmk_q, preferred_lang="en")
        probe_pmk = search_kb("_isolation_probe", pmk_q, preferred_lang="en")

        failures: list[str] = []
        if from_probe.get("status") != "ok":
            failures.append(f"probe KB missed its own doc: {from_probe.get('status')}")
        if str(from_probe.get("kb_id") or "") != "_isolation_probe":
            failures.append(f"probe hit bad kb_id={from_probe.get('kb_id')}")
        if from_schemes.get("status") == "ok" and "probe alpha" in str(
            from_schemes.get("answer") or ""
        ).lower():
            failures.append("schemes_v1 leaked probe alpha answer")
        if schemes_pmk.get("status") != "ok":
            failures.append(f"schemes PM-Kisan miss: {schemes_pmk.get('status')}")
        if str(schemes_pmk.get("kb_id") or "") not in ("", "schemes_v1"):
            failures.append(f"schemes hit bad kb_id={schemes_pmk.get('kb_id')}")
        if probe_pmk.get("status") == "ok" and "pm-kisan" in str(
            probe_pmk.get("answer") or ""
        ).lower():
            failures.append("isolation probe leaked PM-Kisan answer")

        ok = not failures
        return CheckResult(
            id="kb-isolation",
            title="Query kb_id=A never returns docs from kb_id=B",
            status="pass" if ok else "fail",
            detail="; ".join(failures)
            if failures
            else (
                f"probe={from_probe.get('doc_id')} schemes_pmk={schemes_pmk.get('doc_id')}"
            ),
        )
    except Exception as exc:  # noqa: BLE001
        return CheckResult(
            id="kb-isolation",
            title="Query kb_id=A never returns docs from kb_id=B",
            status="fail",
            detail=str(exc)[:300],
        )


def check_bm25_kb_scope() -> CheckResult:
    """In-process BM25 must not cross kb_id boundaries (no Qdrant needed)."""
    try:
        from voice_agent.memory_faq import (
            _bm25_search,
            build_bm25_index,
            load_faq_docs_for_kb,
        )
        from voice_agent.settings import PROJECT_ROOT

        schemes = load_faq_docs_for_kb(
            "schemes_v1",
            [
                PROJECT_ROOT / "data" / "faq" / "schemes.en.json",
                PROJECT_ROOT / "data" / "faq" / "schemes.hi.json",
            ],
        )
        probe = load_faq_docs_for_kb(
            "_isolation_probe",
            [PROJECT_ROOT / "data" / "kb" / "_isolation_probe" / "docs.json"],
        )
        build_bm25_index(schemes, kb_id="schemes_v1")
        build_bm25_index(probe, kb_id="_isolation_probe")

        probe_hits = _bm25_search(
            "probe alpha unique phrase zxqwv", top_k=5, kb_id="schemes_v1"
        )
        leak = [
            h
            for h in probe_hits
            if "probe" in str(h.get("doc_id") or "").lower()
            or "probe alpha" in str(h.get("answer") or "").lower()
        ]
        own = _bm25_search(
            "probe alpha unique phrase zxqwv", top_k=5, kb_id="_isolation_probe"
        )
        ok = not leak and bool(own) and all(
            str(h.get("kb_id")) == "_isolation_probe" for h in own
        )
        return CheckResult(
            id="kb-bm25-scope",
            title="BM25 search scoped by kb_id",
            status="pass" if ok else "fail",
            detail=(
                f"schemes_probe_leak={len(leak)} probe_hits={len(own)}"
                if ok
                else f"leak={leak!r} own={own!r}"
            ),
        )
    except Exception as exc:  # noqa: BLE001
        return CheckResult(
            id="kb-bm25-scope",
            title="BM25 search scoped by kb_id",
            status="fail",
            detail=str(exc)[:300],
        )


def run_all() -> list[CheckResult]:
    return [check_schemes_manifest(), check_bm25_kb_scope(), check_kb_isolation()]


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
