# DEFERRED — Track B Phase 8a (Runpod faster-whisper)

**Master (full planning truth):** [`../../voice-agent-stitching-plan.md`](../../voice-agent-stitching-plan.md) — **§4 Track B**.

**Status:** Track A exited 2026-08-11. **8a intentionally deferred as long as possible.** Keep `ASR_BACKEND=whisper_cpp`. This note is a **subset checklist**, not a second plan.

**Do not start Runpod Whisper** until local ASR is the critical latency/scale bottleneck, concurrent load is required, or Phase 6 colo is imminent.

## Why defer (policy)

Local whisper.cpp already proves ASR for iteration. Rural near-term work is **Hindi TTS** + **latency polish on the local stack**. Runpod Whisper is a later cutover, not a prerequisite.

## When you *do* need Runpod

| Need | Runpod? |
|---|---|
| Hindi dialect spike / wire chosen TTS | **No** if model runs locally; rent GPU **only** if IndicF5/XTTS-class won’t fit/run on local |
| Latency polish (context, fillers, chunks, Groq A/B) | **No** |
| FAQ / memory / Plivo / barge-in | **No** (Groq + local) |
| Production ASR cutover / warm &lt;400ms ASR / multi-caller | **Yes — 8a** |
| India colo + load SLOs (Phase 6) | **Yes** (speech usually on Runpod by then) |

## Sequence (from master — updated)

`… Track A exit → **Hindi TTS spike** → wire chosen TTS → latency polish (local) → **8a Runpod Whisper (deferred)** → 6 colo → 7b`
