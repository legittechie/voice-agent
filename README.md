# Voice Agent — Tier-2 BYOM (Pipecat · WebRTC + optional Plivo)

Hindi+English code-mix voice agent. **Phase 5 (Track A) + Track C:** **SmallWebRTC** browser path (default) or Plivo telephony + Silero VAD + **whisper.cpp** ASR + **Groq** LLM + **Kokoro** TTS + **Qdrant/Mem0/Redis** memory.

**Delivery tracks** (see stitching plan):
1. **Track A:** ✅ exited 2026-08-11 — local whisper.cpp + Groq + Kokoro + memory  
2. **Track B:** Hindi TTS spike closed keep Kokoro; **Runpod Whisper deferred** ([note](deploy/runpod/PHASE8a_DEFERRED.md))
3. **Track C:** WebRTC transport swap — primary test entry; Plivo re-attachable (`TRANSPORT=plivo`)
4. **Track D:** Multi-tenant platform — admin docs + logical tenants ([`addendum-multi-tenant-architecture.md`](addendum-multi-tenant-architecture.md), master §12)

Note: local ASR is **whisper.cpp** (Whispr), not Ollama. Use a **multilingual** ggml model (no `*.en`) for Hinglish — see [`deploy/whisper_cpp/README.md`](deploy/whisper_cpp/README.md).

**Master planning document (single source of truth):** [`voice-agent-stitching-plan.md`](voice-agent-stitching-plan.md).  
Other plan/addenda files are subsets of that master — if they conflict, the master wins.

```
Browser → login → POST /webrtc/token (tenant-bound) → SmallWebRTC → start_session
Admin   → /admin/ → upload docs → tenant kb_id → Qdrant filter
Phone   → Plivo Answer XML → /ws (PCMU 8 kHz) → start_session → same pipeline
         Pipecat: input → VAD → whisper.cpp → LangGraph tools → Groq → Kokoro
                                    ↘ Qdrant FAQ / Mem0 / Redis
```

## Rebuild from the archive

This checkout was archived from Python 3.11.6. `.python-version` records that. `requirements.lock` is `pip freeze` of the environment that was on the development Mac. `pyproject.toml` only has minimum ranges, so install the lockfile when you need those versions.

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.lock
```

Public assets, not stored in git:

- Kokoro voices `hf_alpha` and `af_heart` come from the `pipecat-ai` Kokoro extra. Optional files are `KOKORO_MODEL_PATH` and `KOKORO_VOICES_PATH`.
- whisper.cpp model `ggml-medium.bin` (multilingual, not `*.en`). The example path on the old Mac was `/Users/dhananjayarya/Whispr/whisper.cpp/models/ggml-medium.bin`. Download the pinned ggml medium model from the whisper.cpp releases and set `WHISPER_CPP_MODEL_PATH`.
- FAQ embeddings use `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` from Hugging Face.
- `docker-compose.yml` pins Qdrant `v1.14.0`, Redis `7-alpine`, Postgres `16-alpine`, MinIO `RELEASE.2025-04-22T22-12-26Z`, and Keycloak `26.0`.

`.env` is not in git. Copy `.env.example` and fill Plivo, Groq, and auth secrets locally. `WEBRTC_JOIN_SECRET` and `DEV_AUTH_SECRET` in the example are placeholders.

`spikes/hindi-tts/.venv` and `.venv-s2b` are local virtualenvs and are not archived.

Live Plivo, Groq, and Qdrant are required to place a call. A lockfile install does not prove a live call.

## Prerequisites

- Python 3.11+
- Docker (Qdrant + Redis; Track D also Postgres / MinIO / Keycloak)
- For **WebRTC** (default): `AUTH_MODE=dev` + `DEV_AUTH_SECRET` (or Keycloak). `WEBRTC_JOIN_SECRET` is break-glass only
- For **Plivo**: account with a voice-capable number, `PLIVO_AUTH_ID` + `PLIVO_AUTH_TOKEN`, [ngrok](https://ngrok.com/)

## Setup

```bash
cd /Users/dhananjayarya/Research/voice-agent
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
docker compose up -d   # Qdrant, Redis, Postgres, MinIO, Keycloak (localhost only)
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

Values are written to `.env` (gitignored). With `TRANSPORT=webrtc` (default), the bot fail-closes only if auth (`DEV_AUTH_SECRET` / Keycloak / break-glass `WEBRTC_JOIN_SECRET`) / Groq / Kokoro / whisper / Qdrant / Redis are missing — **not** Plivo. Phase 5 still fail-closes if Qdrant or Redis is down.

## Run WebRTC (browser — default)

Terminal 1 — multilingual whisper.cpp:

```bash
python3 scripts/start_whisper_server.py
```

Terminal 2 — memory + Track D backends:

```bash
docker compose up -d
```

Terminal 3 — bot (`TRANSPORT=webrtc`):

```bash
# .env: TRANSPORT=webrtc AUTH_MODE=dev DEV_AUTH_SECRET=… GROQ_API_KEY=…
# optional break-glass: WEBRTC_JOIN_SECRET=…
python3 scripts/start_bot.py
# Admin: http://127.0.0.1:7860/admin/  — login as patika_admin → upload docs
# Voice: http://127.0.0.1:7860/webrtc/ — login as patika_user → Join
```

### Multi-tenant (Track D)

- Logical tenants on one shared bot process (not one server per customer).
- Seed: tenant `patika_schemes` / kb `schemes_v1`, users `patika_admin` + `patika_user`.
- Isolation check: `voice-agent-verify-tenants`
- Docs: [`addendum-multi-tenant-architecture.md`](addendum-multi-tenant-architecture.md) · master §12

Latency rows land in [`spikes/webrtc-latency/`](spikes/webrtc-latency/README.md). Narrowband A/B: `AUDIO_IN_SAMPLE_RATE=8000 AUDIO_OUT_SAMPLE_RATE=8000`.

## Re-attach Plivo (telephony)

```bash
# .env: TRANSPORT=plivo  (+ PLIVO_* + PUBLIC_WS_HOST)
ngrok http 7860
PYTHONPATH=src python -m voice_agent.hook_plivo
python3 scripts/start_bot.py
```

## Hook your existing Plivo number

Auth ID/Token alone does **not** route calls here. After settings + tunnel (`TRANSPORT=plivo`):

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
| GET | `/health` | Liveness (`transport`, `auth_mode`, sample rates) |
| GET | `/admin/` | Tenant admin: docs, members, agent config |
| POST | `/auth/dev-login` | Mint access token (`AUTH_MODE=dev`) |
| GET | `/auth/me` | Current user + memberships |
| GET | `/webrtc/` | User Join / Mute / Transcript client |
| POST | `/webrtc/token` | Mint join token (Bearer membership or break-glass secret) |
| POST/PATCH | `/webrtc/offer` | SmallWebRTC SDP / ICE (claims overwrite client scope) |
| GET | `/webrtc/transcript` | Poll live transcript lines |
| GET/POST | `/` | Plivo Answer URL → Stream XML (`TRANSPORT=plivo` only) |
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
docker-compose.yml     # Qdrant + Redis + Postgres + MinIO + Keycloak
scripts/purge_caller_memory.py
```

## Verify (concierge)

```bash
source .venv/bin/activate
voice-agent-verify-tenants   # Track D isolation
voice-agent-verify-kb
voice-agent-verify-flow
```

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

**Track A exited.** Hindi TTS spike **closed keep Kokoro**. Track C WebRTC is the primary test entry.  
**Next (Track D):** multi-tenant admin docs + Keycloak cutover — see master §12 / [`addendum-multi-tenant-architecture.md`](addendum-multi-tenant-architecture.md). Latency polish remains living debt.

## Troubleshooting

| Symptom | Fix |
|---|---|
| Process exits immediately | Set `AUTH_MODE=dev` + `DEV_AUTH_SECRET` (or Keycloak / `WEBRTC_JOIN_SECRET`); start `docker compose up -d` |
| `Qdrant/Redis not reachable` | `docker compose up -d`; URLs must be localhost |
| Mem0 write errors / TPM | Keep `MEMORY_MEM0_INFER=0`; watch `memory_mem0_write_failed` |
| No `vad_*` logs | Speak continuously >0.5s; check `audio_flow` frames first |
| FAQ always miss | Re-seed: `MEMORY_FAQ_REBUILD=1` once, restart bot, then set back to `0` |
| Cross-tenant answers | Confirm session token `kb_id`; run `voice-agent-verify-tenants` |
| ngrok interstitial page | Use a free-tier bypass header or paid ngrok |
