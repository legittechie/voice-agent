# Latency & barge-in — subset of master plan

**Master (full planning truth):** [`../voice-agent-stitching-plan.md`](../voice-agent-stitching-plan.md) — **§3** (latency diagnosis) and **§7** (three-way barge-in gate).

This file is a **focused excerpt only**. Locked design lives in the master: noise / genuine / uncertain; rejected finish-sentence and Groq-vs-Kokoro split paths; single-word revisit deferred.

## Excerpt — three-way outcomes (while agent busy)

| Decision | Behavior |
|---|---|
| noise | Keep speaking; drop turn |
| genuine | Hard interrupt; process new input |
| uncertain | Hard interrupt + bilingual check-in TTS; no LLM on fragment |

Check-in phrase and env knobs: see master §7.
