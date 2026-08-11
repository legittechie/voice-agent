# Voice Agent — Tier-2 BYOM (Plivo ↔ Pipecat)

Hindi+English code-mix voice agent. **Phase 5 (Track A):** Plivo + Silero VAD + **whisper.cpp** ASR + **Groq** LLM + **Kokoro** TTS + **Qdrant/Mem0/Redis** memory.

**Delivery tracks** (see stitching plan):
1. **Track A:** ✅ exited 2026-08-11 — local whisper.cpp + Groq + Kokoro + memory  
2. **Track B:** Hindi TTS spike next (keep local ASR); **Runpod Whisper deferred** ([note](deploy/runpod/PHASE8a_DEFERRED.md))

Note: local ASR is **whisper.cpp** (Whispr), not Ollama. Use a **multilingual** ggml model (no `*.en`) for Hinglish — see [`deploy/whisper_cpp/README.md`](deploy/whisper_cpp/README.md).

**Master planning document (single source of truth):** [`voice-agent-stitching-plan.md`](voice-agent-stitching-plan.md).  
Other plan/addenda files are subsets of that master — if they conflict, the master wins.

```
Caller → Plivo → Answer XML → wss:///ws → Pipecat
                              (PCMU 8 kHz)
         Pipecat: input → VAD → whisper.cpp → LangGraph tools → Groq → Kokoro → Plivo
                                    ↘ Qdrant FAQ / Mem0 / Redis
```

## Prerequisites

- Python 3.11+
- Docker (Qdrant + Redis for Phase 5)
- Plivo account with a voice-capable number
- `PLIVO_AUTH_ID` + `PLIVO_AUTH_TOKEN` from the [Plivo console](https://console.plivo.com)
- [ngrok](https://ngrok.com/) (or another HTTPS tunnel) for local dial-in

## Setup

```bash
cd /Users/dhananjayarya/Research/voice-agent
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
docker compose up -d   # Qdrant :6333 + Redis :6379 (localhost only)
```

### Settings intake (required values)

Do **not** paste secrets into chat. Use the local setup UI:

```bash
source .venv/bin/activate
python -m voice_agent.setup_app
# open http://127.0.0.1:7861/setup
```

Enter:
- `PLIVO_AUTH_ID` / `PLIVO_AUTH_TOKEN`
- `PLIVO_PHONE_NUMBER` (your existing number)
- `PUBLIC_WS_HOST` (ngrok host after tunnel is up)

Save → **Hook Plivo number** → **Run automatable checks**.

Values are written to `.env` (gitignored). The bot process (`xml_server`) still **exits on startup** if Auth ID/Token are missing (fail closed). Phase 5 also fail-closes if Qdrant or Redis is down.

## Hook your existing Plivo number

Auth ID/Token alone does **not** route calls here. After settings + tunnel:

```bash
# tunnel to bot port
ngrok http 7860
# paste host into /setup as PUBLIC_WS_HOST, Save, then Hook
# or CLI:
python -m voice_agent.hook_plivo
```

What the hook does via Plivo API:
1. Creates (or reuses) XML app `PLIVO_APP_NAME` (default `voice-agent-phase1`)
2. Sets Answer URL to `https://<PUBLIC_WS_HOST>/` (POST)
3. Assigns that app to `PLIVO_PHONE_NUMBER`

Re-run the hook whenever your ngrok host changes.

## Run (local + ngrok) — Phase 5

Terminal 1 — multilingual whisper.cpp (required; fail-closed if down):

```bash
python3 scripts/start_whisper_server.py
```

Terminal 2 — memory backends:

```bash
docker compose up -d
```

Terminal 3 — bot + XML server (default port `7860`):

```bash
python3 scripts/start_bot.py
# Or: source .venv/bin/activate && python -m voice_agent.xml_server
```

Terminal 4 — public tunnel (if not already running):

```bash
ngrok http 7860
```

Ensure `.env` has `ASR_BACKEND=whisper_cpp`, `GROQ_API_KEY=…`, `TTS_BACKEND=kokoro`, `QDRANT_URL` / `REDIS_URL`, and `PUBLIC_WS_HOST=<ngrok-host>`. Restart the bot after env changes.

Kokoro needs NLTK `punkt_tab` for sentence splitting; bot startup auto-downloads it into `data/nltk_data/` (certifi SSL) if missing.

Then dial `PLIVO_PHONE_NUMBER` from an Indian mobile and ask a seeded FAQ (e.g. PM-Kisan).

### What success looks like

| Check | Expected |
|---|---|
| Answer URL hit | Log: `inbound_call call_id=… from=… to=…` |
| WebSocket up | Log: `plivo_stream_start call_id=…` |
| ASR | `asr_done … backend=whisper_cpp … text=…` |
| FAQ tool | `llm_tool … tool=lookup_faq status=ok` |
| LLM + TTS | `llm_reply` then `tts_ttfb` / spoken reply |
| Hangup | `call_summary … MEMORY_BACKEND=qdrant+mem0 …` |

### Memory notes (Phase 5)

- **FAQ hybrid retrieval (Track A):** parallel in-process BM25 + Qdrant dense (`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`), two-level gates (`MEMORY_FAQ_GATE_HIGH` / `LOW`), gray-zone cross-encoder re-rank (cap `MEMORY_FAQ_RERANK_CAP`), Redis semantic cache `va:faq:cache:` (`MEMORY_FAQ_CACHE_SIM` / `TTL`). Elasticsearch / ColBERT deferred (Track B). After changing embedder/corpus, restart once with `MEMORY_FAQ_REBUILD=1`.
- **FAQ lexical preprocess:** hybrid before `rank_bm25` — Latin uses NLTK English stopwords + Snowball stem; Devanagari uses `indic-nlp-library` `trivial_tokenize` + [`data/faq/hindi_stopwords.txt`](data/faq/hindi_stopwords.txt) (strips connectors like `को` that caused false lex accepts). Not iNLTK. Restart the bot to rebuild the in-memory BM25 index after preprocess changes — **no** `MEMORY_FAQ_REBUILD` needed for lexical-only changes.
- **FAQ corpus:** paired policy packs [`data/faq/schemes.en.json`](data/faq/schemes.en.json) + [`data/faq/schemes.hi.json`](data/faq/schemes.hi.json) (`base_id` + `lang`). `LanguageManager` selects which pack’s answer to speak.
- **Score mapping:** dense = cosine; lexical = `BM25/(BM25+K)` (`MEMORY_FAQ_BM25_NORM_K`); re-rank = sigmoid(CE logit). `MEMORY_FAQ_SCORE_THRESHOLD` aliases the high gate.
- **Grounding:** tool returns ok `{answer,doc_id,confidence,source}` or miss with empty hits; prompt + MUST_LOOKUP_FAQ state note; sink guard replaces ungrounded scheme digits when FAQ was required but not ok (`faq_failure_class=grounding`).
- **Caller memory:** Mem0 + HF MiniLM; collections are **never cross-queried**
- **Default `MEMORY_MEM0_INFER=0`:** store raw snippets (avoids Mem0’s large Groq extraction prompts / TPM)
- **Retention tiers:** `active` (`MEMORY_RETENTION_DAYS`), `churned` (`MEMORY_RETENTION_DAYS_CHURNED`), `never_onboarded` (`MEMORY_RETENTION_DAYS_NEVER_ONBOARDED`). Writes tag `payload.retention_tier`; `scripts/purge_caller_memory.py --all-expired` honors tier cutoffs.
- **PII:** skip writes that look like Aadhaar/PAN/OTP/long account numbers (`memory_pii_skipped`)
- **Compose:** binds `127.0.0.1` only — enable auth before any non-localhost deploy (TODO in `docker-compose.yml`)
- **Track A exit:** ✅ declared 2026-08-11 (dial `e85a96c8`); hybrid FAQ supports the hallucination gate; Phase 6 ES colo remains Track B.

### Stage B / C / D behavior

- **Stage B:** LangGraph policy graph (`policy_graph.py`) runs per-turn: `ingest → identify → update_slots (LLM+overlay) → route_intent → maybe_confirm → apply_confirm_result → maybe_escalate → policy_emit`. Pending high-stakes fields batch-confirm at `MEMORY_CONFIRM_BATCH_SIZE=3`; only **locked** facts persist to Mem0 (`add_locked_facts_memory`).
- **Stage C scaffold:** field catalog loads from `data/fields/generic.json` or `data/fields/{PILOT_SCHEME}.json`. Optional `patterns` map (regex per key) augments LLM fill via `apply_pattern_overlay`. Optional `multi_name_prompt(names)` is emitted from the identify node when a phone is shared.
- **Stage D:** live transfer escalates to `HELPLINE_TRANSFER_NUMBER` when set (returns `transfer_ready`) or `stub` otherwise (`ESCALATION_SPEAK_LINE`). Tiered purge runs via `scripts/purge_caller_memory.py --all-expired`.

## Useful endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Liveness (`phase:5`, `…+qdrant+mem0+redis`) |
| GET/POST | `/` | Plivo Answer URL → Stream XML |
| WS | `/ws` | Plivo Media Streaming (μ-law 8 kHz) |

## Project layout

```
src/voice_agent/
  setup_app.py         # http://127.0.0.1:7861/setup
  settings.py          # .env load/save (all optional keys)
  verify_phase5.py     # Phase 5 memory checks
  xml_server.py        # FastAPI Answer URL + WebSocket
  bot.py               # Pipecat pipeline
  memory_faq.py        # Qdrant FAQ (FastEmbed)
  memory_mem0.py       # Mem0 caller memory (HF)
  memory_session.py    # Redis session (phone → user_id)
  llm_graph.py         # LangGraph + real tools
  tts_kokoro.py        # Kokoro ONNX
data/faq/schemes.en.json  # English policy pack
data/faq/schemes.hi.json  # Hindi policy pack
data/faq/README.md        # Pack format notes
docker-compose.yml     # Qdrant + Redis (localhost)
scripts/purge_caller_memory.py
```

## Verify (concierge)

```bash
docker compose up -d
python3 scripts/start_bot.py &   # for /health check
python -m voice_agent.verify_phase5
python -m voice_agent.verify_stage_b
python -m voice_agent.verify_phase7a
```

Automated in `verify_phase5`: Redis/Qdrant, FAQ hit+miss (honest miss), Mem0 roundtrip, session isolation, context caps, write-failure path, `/health` phase≥5.
Automated in `verify_stage_b`: field catalog, Stage C overlay + multi-name, shared-phone identity append, policy identify flow, locked-only Mem0 API, pending→confirm→locked, person isolation, fallback→escalate, SQLite checkpoint, escalate stub.
Automated in `verify_phase7a`: reliability config, tiered retention config, tiered purge shape, transfer_ready when DID set, filler wired into whisper.cpp STT.

**Manual (PSTN — cannot automate):** dial `PLIVO_PHONE_NUMBER`, ask a seeded FAQ (PM-Kisan) and a nonsense scheme, hang up, then confirm log line: `call_summary … MEMORY_BACKEND=qdrant+mem0 memory_faq_calls=… memory_caller_calls=…`. See [Phase 5 Verification Concierge](/Users/dhananjayarya/.cursor/projects/Users-dhananjayarya-Research-voice-agent/canvases/phase-5-verification-concierge.canvas.tsx).

## Next phases

**Track A exited 2026-08-11** (stack: whisper.cpp + `llama-3.1-8b-instant` + Kokoro + Qdrant/Mem0).  
GPT-OSS / Scout A/B remains deferred (master plan §2.1).  
**Next (Track B):** **Hindi TTS spike** first (keep local whisper.cpp). **Defer Runpod Whisper (8a)** as long as possible. See master §4 / [`tts-hindi-language-strategy-addendum.md`](tts-hindi-language-strategy-addendum.md) / [`deploy/runpod/PHASE8a_DEFERRED.md`](deploy/runpod/PHASE8a_DEFERRED.md).

## Troubleshooting

| Symptom | Fix |
|---|---|
| Process exits immediately | Fill `.env` Plivo credentials; start `docker compose up -d` |
| `Qdrant/Redis not reachable` | `docker compose up -d`; URLs must be localhost |
| Mem0 write errors / TPM | Keep `MEMORY_MEM0_INFER=0`; watch `memory_mem0_write_failed` |
| No `vad_*` logs | Speak continuously >0.5s; check `audio_flow` frames first |
| FAQ always miss | Re-seed: `MEMORY_FAQ_REBUILD=1` once, restart bot, then set back to `0` |
| ngrok interstitial page | Use a free-tier bypass header or paid ngrok |
