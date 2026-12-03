# Voice Agent Build Plan — Master Planning Document

**This file is the single source of truth for voice-agent planning.**  
All other plan notes, addenda, Cursor phase plans, and README “next phases” bullets are **subsets** of this document. If anything conflicts, **this file wins** — update the satellite to match, or fold the new decision here first.

Project root: this repository (`/Users/dhananjayarya/Research/voice-agent`).

---

## 0. Document policy

| Kind | Role |
|---|---|
| **This master plan** | Full planning: locked decisions, architecture, sequence, gates, cross-cutting design, later spikes |
| **Satellite docs** (addenda, Cursor `.plan.md`, deploy notes) | Focused excerpts / execution checklists — **must not invent policy** not already here (or must be promoted here in the same change) |
| **README / concierges** | Ops status and how-to — link here for planning truth |

**Satellite index (all are subsets of sections below):**

| Satellite | Master sections |
|---|---|
| [`tts-upgrade-path-kokoro-to-xtts.md`](./tts-upgrade-path-kokoro-to-xtts.md) | §2 TTS stages, §5, §10 |
| [`tts-hindi-language-strategy-addendum.md`](./tts-hindi-language-strategy-addendum.md) | §2 Hindi TTS exploration |
| [`latency-interruption-handling-addendum.md`](./latency-interruption-handling-addendum.md) | §7 Barge-in / latency |
| [`deploy/runpod/PHASE8a_DEFERRED.md`](./deploy/runpod/PHASE8a_DEFERRED.md) | §4 Track B |
| [`spikes/hindi-tts/`](./spikes/hindi-tts/) | §2 Hindi TTS spike (offline scorecard) |
| [`addendum-webrtc-transport-swap.md`](./addendum-webrtc-transport-swap.md) | §1 dual entry, §6 telephony + **§11 Track C WebRTC** |
| [`addendum-multi-tenant-architecture.md`](./addendum-multi-tenant-architecture.md) | **§12 Track D Multi-tenant** (provenance: `Voice_AI_Agent_Multi_Tenant_Architecture_Addendum.docx`) |
| Cursor plans (`phase_*`, `barge-in_*`, `hybrid_faq_*`, …) | Matching §4 phase + topic sections |

---

## Locked decisions (summary)

**Delivery tracks**
1. **Track A — Local prototyping:** **EXITED 2026-08-11** — complete voice pipeline on local speech (`ASR_BACKEND=whisper_cpp`, `TTS_BACKEND=kokoro`) + Groq LLM (`llama-3.1-8b-instant`). Evidence dial `e85a96c8` (FAQ×7, spoken Kokoro, genuine barge×2, live cough continue). Identity/slots polish remains debt, not an exit blocker.
2. **Track B — rural quality + eventual production speech:** **unblocked**. Hindi TTS exploration (§2) on local ASR (`whisper_cpp`) as long as possible. **Defer Runpod Whisper (8a)** until ASR latency/scale on local is the critical blocker (or pre-colo).
3. **Track C — WebRTC transport (testing / copilot):** **primary test entry** for Education & Awareness Copilot — browser SmallWebRTC, no Plivo credits. Telephony remains **re-attachable** (`TRANSPORT=plivo`), not deleted (§11).
4. **Track D — Multi-tenant platform:** **NEXT product platform track** — logical tenants on shared infra; admin documents + scoped RAG + authenticated WebRTC join (§12). Latency polish remains living debt alongside Track D.

| Topic | Lock |
|---|---|
| Orchestration | **Pipecat** (not LiveKit) |
| Primary test transport | **Pipecat SmallWebRTC** (browser) — `TRANSPORT=webrtc` default for this phase |
| Telephony | **Plivo Media Streaming** (Answer URL → XML → WSS), feature-flagged; not DIY SIP |
| Tenancy | **Logical** tenants on shared platform; not one physical deploy per customer in V1 (§12) |
| Auth | **Keycloak** (product) + `AUTH_MODE=dev` break-glass; `WEBRTC_JOIN_SECRET` break-glass only |
| Metadata / objects | **PostgreSQL** + **MinIO** (or local object dir); Qdrant shared collection filtered by `tenant_id`/`kb_id` |
| Language | **Hindi + English code-mix (Hinglish)** first |
| ASR Track A | Local **whisper.cpp** at `/Users/dhananjayarya/Whispr` — multilingual ggml (not `*.en`) |
| ASR Track B | **Runpod faster-whisper only** when ASR is cut over — no Groq Whisper; not Ollama-as-STT. **Until then keep `whisper_cpp`.** |
| TTS Track A | **Kokoro** local (pipeline validation; Hindi dialect not final) |
| TTS Track B | **TBD** after §2 exploration (IndicF5 / fine-tuned XTTS / hybrid); Kokoro not Hindi quality target |
| LLM | **Groq** both tracks — Track A default `llama-3.1-8b-instant`; GPT-OSS / Scout A/B **deferred** (§2.1) |
| Memory | Qdrant + Mem0 + Redis wired in Track A Phase 5; kept through Track B. **Copilot:** shared indexes tagged by `kb_id` / `tenant_id`; JSON flow director (`FLOW_ENGINE`) |

Switches (same code path): `ASR_BACKEND=whisper_cpp|runpod`, `TTS_BACKEND=kokoro|<chosen>`, `GROQ_MODEL=<id>`.

---

## 1. Architecture Overview

```
     Browser (mic)                         Caller (Phone / PSTN)
           │                                         │
           ▼                                         ▼
 ┌─────────────────────┐              ┌───────────────────────────┐
 │ SmallWebRTC          │              │ Plivo Media Stream         │
 │ token + SDP offer    │              │ Answer URL → XML → WSS     │
 │ PCM @ 16 kHz (cfg)   │              │ PCMU μ-law @ 8 kHz         │
 └──────────┬──────────┘              └──────────────┬────────────┘
            │   TRANSPORT=webrtc                      │ TRANSPORT=plivo
            └──────────────────┬──────────────────────┘
                               ▼
                  ┌───────────────────────────┐
                  │  start_session (agnostic)   │
                  │  Pipecat + Silero VAD       │
                  │  LangGraph + barge-in gate  │
                  └──────┬─────────┬────────┬───┘
                         │         │        │
                         ▼         ▼        ▼
              ┌──────────────┐ ┌────────┐ ┌──────────────┐
              │ ASR           │ │ LLM     │ │ TTS           │
              │ whisper.cpp / │ │ Groq    │ │ Kokoro / TBD  │
              │ Runpod later  │ │         │ │               │
              └──────────────┘ └────────┘ └──────────────┘
                         │                        │
                         └──────────┬─────────────┘
                                    ▼
                    ┌───────────────────────────┐
                    │  Memory / State (CPU-only)  │
                    │  Qdrant / Mem0 / Redis       │
                    │  kb_id scoped at session     │
                    └───────────────────────────┘
```

**Audio contract:** configurable via `AUDIO_IN_SAMPLE_RATE` / `AUDIO_OUT_SAMPLE_RATE`. **WebRTC default 16000 Hz.** Plivo adapter forces **8000 Hz mono μ-law (PCMU)**.

---

## 2. Hindi + English Code-Mix + TTS dialect

Hinglish is the go/no-go language — not “English first, Hindi later.”

| Layer | Risk | Mitigation |
|---|---|---|
| ASR Track A | `*.en` models fail Hinglish | Multilingual ggml (`medium` / larger); WER on code-mix |
| ASR Track B | Cold starts; RTT | Warm workers; India-adjacent; no Groq Whisper |
| TTS Track A (Kokoro) | One lang per utterance; Hindi can sound English-accented | Language-aware voice IDs (`hf_*`/`hm_*`); Devanagari/Hinglish routing; accept Kokoro ceiling for prototype |
| TTS Track B Hindi | Native dialect not locked | **Exploration spike** before Phase 8b (shortlist below) |
| VAD / turns | Mobile noise + code-switch pauses | Tune on real India PSTN |

**Gates:** Track A ASR/TTS pipeline → Track A exit → Hindi TTS spike → Track B production TTS naturalness.

### Track A TTS (Kokoro) — why it stays

- ~82M params, RTF ~0.03, &lt;1GB VRAM, Apache-2.0, already wired  
- Role: free/fast full-pipeline validation — **not** final Hindi voice quality  
- Prefer correct Hindi voice packs + language routing before blaming the model

### Later-stage exploration — native Hindi TTS (after Track A exit; before locking 8b)

| Priority | Candidate | Notes |
|---|---|---|
| **1 — strongest bet** | **AI4Bharat IndicF5** (+ **Indic Parler-TTS**, 16 Indian languages) | IIT Madras / AI4Bharat; near-human Indian pronunciation claim — primary trial |
| **2** | **Fine-tuned XTTS-v2** (HF: e.g. Viraj, Abhinay; Common Voice Hindi + IndicTTS) | Stock XTTS Hindi is weak; fine-tunes may keep XTTS-shaped cutover |
| **3 — light baseline** | **Kokoro 82M** | Fast commercial-free baseline; Hindi secondary — not the quality target |

**Spike method:** offline scorecard first (not hot-path) → Kokoro baseline clips → **IndicF5 primary** → Parler / fine-tuned XTTS only if needed → lock `TTS_BACKEND` or hybrid En-Kokoro+Hi-Indic → then Pipecat wire. Checklist: [`tts-hindi-language-strategy-addendum.md`](./tts-hindi-language-strategy-addendum.md) · spike tree: [`spikes/hindi-tts/`](./spikes/hindi-tts/).

**Spike status (2026-08-11):** Kokoro baselines done. IndicF5 generates but **current ref failed listen** (loud noise). **Listen policy locked:** go/no-go on **8 kHz μ-law previews** (`spikes/hindi-tts/render_pstn_preview.py` → `out/pstn_8k/`), matching Plivo — not native 24 kHz. Next: clean Hindi ref + PSTN re-listen. Live agent remains Kokoro.

**Historical note:** An earlier “Kokoro → stock XTTS on Runpod” split remains valid as *cost rationale* (light local → heavier on rented GPU), but **stock XTTS is not locked** until the Hindi spike completes.

### 2.1 Groq LLM exploration (deferred — later stage)

**Track A stays on** `GROQ_MODEL=llama-3.1-8b-instant` until exit polish is stable.  
An early switch to GPT-OSS 20B caused **silent turns** (reasoning model + small completion budget → empty `content`). Do not re-enable on the hot path until the spike below is done offline / after Track A exit.

| Priority for voice | Model | Groq model ID | Published strength (reference) |
|---|---|---|---|
| Throughput / overall generation | **GPT-OSS 20B** | `openai/gpt-oss-20b` | ~893 tok/s |
| Fast start (TTFT) | **Llama 4 Scout** | `meta-llama/llama-4-scout-17b-16e-instruct` | ~0.67 s TTFT; ~446 tok/s |

**When revisiting:** A/B both on live Hinglish; for GPT-OSS use `max_completion_tokens` ≥ ~512 and `reasoning_effort=low` (`GROQ_MAX_TOKENS`, `GROQ_REASONING_EFFORT`) or content stays empty. Score `llm_ttft_ms`, silence, FAQ/tools, short-reply quality. Lock one default; keep the other as alternate. Scout may be deprecated on some Groq tiers — record failures and continue.

---

## 3. Latency Budget + SLOs (India-first)

**Track A:** prove flow; local ASR/TTS may miss production p50.

**Track B (after cutover):** on `ASR_BACKEND=runpod` + chosen TTS:
- **p50 &lt; 1.5 s** — user speech end → agent audio start  
- **p95 &lt; 2.5 s**

| Stage | Budget (p50) — Track B |
|---|---|
| VAD end-of-speech | &lt; 200 ms |
| ASR | &lt; 400 ms warm Runpod Whisper |
| LLM TTFT | &lt; 300 ms |
| TTS TTFB | &lt; 400 ms warm (chosen backend) |
| Network / Plivo | &lt; 300 ms |

**Colocation:** orchestration + Runpod speech in **India-adjacent** region. Log `ASR_BACKEND` / `TTS_BACKEND` from Track A onward.

### Latency diagnosis (observed during Track A)

- ASR medium: ~1–2 s predictable cost.  
- Groq TTFT: normally ~0.3 s; intermittent spikes to many seconds.  
- TTFT grows somewhat with conversation context (prefill) — normal.  
- **Extreme multi-second silences** are primarily from **cancel/restart thrashing** (false barge-in), not raw model speed — each false interrupt repays Groq prefill. Fix anti-thrash first (§7); then revisit context budget / fillers / ASR tiering / TTS chunking.

**Still open (not barged-in scope):** context/turn budget, LLM-wait filler for genuine delays, ASR segment merge / tier escalate, shorter TTS chunks. Confirm context↔spike correlation with measured data before heavy context work.  
**Living plan:** Track B aims for **acceptable rural latency**, but approaches above are a starting set — fold new proposals into this section as they prove out (see Track B rural blockers table in §4).

---

## 4. Build Sequence

### Runtime order (authoritative)

| Order | Phase | Track | ASR | LLM | TTS | Runpod? | Exit gate |
|---|---|---|---|---|---|---|---|
| 0 | **1** (done) | — | — | — | echo | No | Transport + VAD |
| 1 | **2a** | A | whisper.cpp | — | — | No | Transcripts on dial |
| 2 | **3** | A | whisper.cpp | Groq | text sink | No | Streaming LLM |
| 3 | **4a** | A | whisper.cpp | Groq | **Kokoro** | No | Spoken e2e PSTN |
| 4 | **5** | A | whisper.cpp | Groq | Kokoro | No | Memory/RAG (+ hybrid FAQ) |
| 5 | **7a** | A | whisper.cpp | Groq | Kokoro | No | Prototype fillers + barge-in gate |
| — | **Track A complete** ✅ 2026-08-11 | A | whisper.cpp | Groq 8B | kokoro | No | Exit dial `e85a96c8` + live cough continue |
| 6 | **Hindi TTS spike** ← **NEXT** | B | **whisper.cpp (keep)** | Groq | explore §2 | Prefer **no** (local GPU) | Lock production TTS candidate |
| 7 | **8b** (or local TTS wire) | B | whisper.cpp | Groq | **chosen** | Only if model needs rented GPU | Dialect + TTFB on PSTN |
| 8 | **Latency polish** (living) | B | whisper.cpp | Groq | chosen | No | Acceptable rural turn delay on local stack |
| 9 | **8a** — **deferred as long as possible** | B | **Runpod Whisper** | Groq | chosen | Yes | ASR cutover when local ASR is the critical bottleneck |
| 10 | **6** | B | Runpod Whisper | Groq | chosen | Yes | Colo + load + prod SLOs |
| 11 | **7b** | B | Runpod Whisper | Groq | chosen | Yes | Prod timeouts/fillers/obs |

**Rule (satisfied):** Track A exit required live Hinglish **Plivo → VAD → whisper.cpp → Groq/LangGraph → Kokoro → Plivo** (+ memory). **Met 2026-08-11.**  

**Runpod policy (2026-08-11):** Defer **Runpod Whisper (8a)** as long as local whisper.cpp remains adequate for iteration. Do **not** block Hindi dialect or most latency work on Runpod. Revisit 8a when measured ASR is the critical path, concurrent load is needed, or Phase 6 colo starts.

### TRACK A — detail

#### Phase 1 — Skeleton (done)
Plivo ↔ Pipecat echo + Silero VAD on Indian PSTN.

#### Phase 2a — Local ASR (whisper.cpp / Whispr)
- Server: `POST http://127.0.0.1:8080/inference`  
- Multilingual ggml only (e.g. `ggml-medium.bin`); reject `*.en` for Hinglish.  
- Pipecat segmented STT → `/inference` per VAD segment.

**P2a go/no-go:** stable Hinglish transcripts on live dial.

#### Phase 3 — LLM (Groq + LangGraph)
Short streaming prompts; TTS-agnostic sink until 4a. No Groq Whisper / Ollama-as-STT.

**P3 go/no-go:** streaming LLM; tools do not block TTFT.

#### Phase 4a — Local TTS (Kokoro)
In-process Kokoro; clause chunking + Hinglish voice/lang switch; stream to Plivo; barge-in flushes TTS.

**P4a go/no-go:** spoken e2e on local speech stack (pipeline scorecard, not final Hindi dialect).

**Speaking rate (done 2026-08-12) — Track A→B living:** `TTS_SPEED` (alias `KOKORO_SPEED`) applied in `HinglishKokoroTTSService` for both HI and English voices (Pipecat Kokoro hardcodes `speed=1.0`; we wrap `create`/`create_stream`). Default **1.25** — user-confirmed, **locked for now**, still env-tunable. Clamped roughly `[0.5, 2.0]`. Restart bot to pick up; logged as `kokoro_config … speed=`.

#### Phase 5 — Memory + hybrid FAQ
Qdrant FAQ + Mem0 + Redis session; LangGraph tools; hybrid retrieval (BM25 + dense + gates + CE re-rank + Redis cache) as implemented in Track A.

**P5 go/no-go:** FAQ hit/miss + memory on Track A stack.

**Lexical hygiene (done 2026-08-12, `cba0aa4`) — Track A→B living:** keep `rank_bm25` **BM25Okapi** for scoring; hybrid preprocess *before* BM25 (`memory_faq._lexical_tokens`):

| Script | Preprocess |
|---|---|
| Latin / English | NLTK English stopwords + Snowball English stemmer |
| Devanagari / Hindi | `indic-nlp-library` `trivial_tokenize(lang="hi")` + vendored stop list [`data/faq/hindi_stopwords.txt`](./data/faq/hindi_stopwords.txt) (connectors/postpositions incl. `को`) |

**Explicitly not iNLTK** (torch/darwin clash; no stopword API). Restart bot to rebuild in-memory BM25 after preprocess changes (`MEMORY_FAQ_REBUILD` not required for lexical-only).

**Why:** live dial showed `को`-only overlap inflated lex≈0.595 and falsely accepted `pmkisan-what__hi` (DF=1/32 + soft BM25 norm + `lex >= GATE_HIGH`).

Same commit (FAQ corpus, not stopwords): bilingual packs `schemes.en.json` / `schemes.hi.json` + multilingual dense embedder (`paraphrase-multilingual-MiniLM-L12-v2`).

#### Phase 7a — Prototype reliability + barge-in gate
Timeouts; ASR soft-timeout filler; three-way barge-in gate (§7); logging backends + `barge_in_*` counters.

**Track A exit gate:** full local spoken pipeline + memory on PSTN; anti-thrash acceptable on live dial; **no Runpod required**.  
**Status: PASSED / DECLARED 2026-08-11** — dial `e85a96c8` (`llm_model=llama-3.1-8b-instant`): FAQ hit+honest miss, Kokoro spoken e2e, `call_summary` faq_* + barge_in_*, genuine barge redirects, live cough did not cut speech. Remaining debt: `slot_extract_llm_failed` polish (not blocking Track B).

### TRACK B — detail

**Product objective:** a workable voice agent for **rural Indian callers** (Hinglish PSTN) — not just a local prototype that “completes the pipeline.”

**Known Track A blockers to improve in Track B (living — not final):**

| Blocker | Severity today | How planned Track B touches it | Notes |
|---|---|---|---|
| **Latency** — turn delay unacceptable for rural UX | Critical | Prefer **local** levers first (context budget, fillers, TTS chunking, Groq A/B, ASR tiering on whisper.cpp). Warm Runpod ASR (8a) + colo (6) later. §3 SLOs remain the target | **Partial / living.** Do **not** start 8a just to “do Track B.” Extreme mute storms were partly barge-in thrash (fixed). **Add new latency approaches here as we learn.** |
| **Hindi dialect** — Kokoro Hindi poor / anglicized | Critical | Dedicated **Hindi TTS spike** → wire chosen backend (IndicF5 / Indic Parler / fine-tuned XTTS; §2) on **current local ASR** | **Primary near-term Track B goal.** No Runpod Whisper required. Rent GPU for TTS only if the model won’t run acceptably locally. |

If Track B sequence + §3 open items still miss acceptable latency or dialect, **explore further options and update this master** before locking production speech.

#### Hindi TTS exploration ← **NEXT** (before locking 8b; **before** Runpod Whisper)
Score IndicF5 / Indic Parler-TTS, Hindi fine-tuned XTTS, Kokoro baseline (§2) on `ASR_BACKEND=whisper_cpp`. Lock backend. Main attack on the Hindi-dialect blocker.

**In progress (2026-08-11):** runbook + scripts under [`spikes/hindi-tts/`](./spikes/hindi-tts/). Kokoro scorecard WAVs generated. IndicF5 generate **blocked** until Hugging Face gating + `HF_TOKEN`. See [`SCORECARD.md`](./spikes/hindi-tts/SCORECARD.md).

#### Phase 8b / wire chosen TTS
Deploy chosen model into Pipecat; prefer local or existing GPU; **Runpod for TTS only if needed**. Naturalness + TTFB + cellular.

#### Latency polish (living; parallel OK)
Context/turn budget, LLM-wait fillers, shorter TTS chunks, optional Groq A/B (§2.1), ASR segment merge on local whisper.cpp. Re-measure speech-end → audio-start on PSTN.

#### Phase 8a — Runpod Whisper (**deferred as long as possible**)
Hub faster-whisper 16GB; `ASR_BACKEND=runpod`; warm workers; re-score Hinglish WER. Start only when local ASR is the critical bottleneck, concurrency is required, or colo (6) is imminent. No alternate STT host once cut over.

#### Phase 6 — Colo / load
India-adjacent colo; concurrent load; usually implies Runpod speech by then.

#### Phase 7b — Production reliability
Cold-start fillers; Groq LLM fallback OK; never swap ASR off Runpod Whisper **after** 8a cutover; full observability.

---

## 5. Component-to-Provider Map

| Layer | Component | Track A | Track B |
|---|---|---|---|
| Telephony | Plivo Media Streaming | Managed | Managed |
| Orchestration | Pipecat + serializer | Local/dev | Same code; India-near deploy |
| VAD | Silero | Local CPU | Local/server CPU |
| ASR | Whisper family | whisper.cpp multilingual | Runpod faster-whisper only |
| LLM | Llama / Qwen | Groq | Groq |
| TTS | Kokoro → explore → prod | Kokoro local | TBD (§2 shortlist) |
| Memory | Qdrant / Mem0 / Redis | Wired | Unchanged |
| Events | Kafka | Deferred | Deferred |

### TTS stage economics (subset rationale)

| Stage | Model role | RTF (approx) | VRAM | Cost |
|---|---|---|---|---|
| Track A | Kokoro | ~0.03 | &lt;1GB | Free local |
| Track B explore | IndicF5 / fine-tuned XTTS / Kokoro | measure | measure | GPU time |
| Track B prod | Chosen | target real-time | typically 6GB+ if XTTS-class | GPU rental |

---

## 6. Telephony Notes

Plivo cost vs Twilio — re-verify $/min at build time.  
**Plivo path locked when `TRANSPORT=plivo`:** Answer URL → XML `<Stream>` → Pipecat WebSocket. No DIY SIP unless Media Streaming fails.  
**Testing default:** `TRANSPORT=webrtc` — do not require Plivo credits or ngrok for copilot demos. Re-attach: set `TRANSPORT=plivo`, ngrok, `PYTHONPATH=src python -m voice_agent.hook_plivo`, ensure account credits.  
Runpod speech spend: **TTS rental only if spike/prod model needs it**; **Whisper (8a) deferred** until local ASR is the critical bottleneck or colo starts.

---

## 7. Cross-Cutting — Barge-in / interruption (Track A design)

### Problem
Default Pipecat VAD-start interruptions broadcast `InterruptionFrame` before ASR text exists. Noise/coughs cancel Groq/Kokoro and restart (repay prefill) → multi-second silence.

### Locked design — three-way confidence gate
While agent is **busy** (LLM generating or TTS speaking), do **not** auto-interrupt on VAD/transcription start. After transcript:

1. Evaluate **duration/clarity** + **semantic** content (no second LLM).  
2. Outcomes:  
   - **noise** — keep speaking; drop turn  
   - **genuine** — hard interrupt immediately; process new input (no finish-sentence yield)  
   - **uncertain** — hard interrupt + short bilingual check-in TTS (no LLM on that fragment)

**Uncertain check-in (locked phrase):**  
`Excuse me, are you trying to speak something? Kya aap kuch kehna chahte the?`

**Rejected (do not revisit without new evidence):**  
- Finish-current-sentence before yielding  
- Separate Groq-vs-Kokoro interrupt paths  

**Env knobs (initial):** `BARGE_IN_MIN_DURATION_MS=450`, `BARGE_IN_MIN_WORDS=2`, `BARGE_IN_NOISE_LEXICON`, `BARGE_IN_CHECK_IN_PHRASE`.  
**Metrics:** `barge_in_noise|genuine|uncertain` on `call_summary`.

### Later revisit — single-word barge-ins
Live dial: one-word user fragments are effectively ignored. **Keep that for now** (protects anti-thrash). Later: decide whether short non-filler words should check-in or stay dropped.

### Other cross-cutting
- **Turn-taking:** longer Silero stops preferred over cutting mid–code-switch.  
- **Fillers:** Track A short ASR filler OK; Track B cold-start Hinglish fillers; no Groq Whisper fallback.  
- **Observability:** `call_id`, VAD, per-stage latency, transcripts, backends, barge-in counters, errors.  
- **Secrets:** Plivo (1+), Groq (3+), Runpod (8+). Never commit credentials.

---

## 8. Key Spikes

1. Track A ASR — multilingual whisper.cpp + Hinglish WER — **done**  
2. Track A TTS — Kokoro pipeline scorecard — **done**  
3. Track A e2e — full local PSTN exit gate (LLM = `llama-3.1-8b-instant`) — **done 2026-08-11**  
4. **Groq LLM A/B (later)** — GPT-OSS 20B vs Llama 4 Scout (§2.1); offline / when convenient  

5. Barge-in anti-thrash — three-way gate live validation — **done** (e85a96c8 + live cough)  
5b. Hindi FAQ BM25 lexical hygiene (hybrid EN/HI stop preprocess; no iNLTK) — **done 2026-08-12** (`cba0aa4`; §4 Phase 5)  
5c. Kokoro TTS speaking rate (`TTS_SPEED` / `KOKORO_SPEED`, default 1.25 locked for now) — **done 2026-08-12** (§4 Phase 4a)  
5d. **Education & Awareness Copilot Framework** — one shared conversation + JSON workflow engine + LanguageManager + hybrid retrieval; **KB Manager** (`kb_id` ingest/index/version); agent instance config (`data/agents/*.json` → `flow_id` + `kb_id`). First instance: Patika schemes (`schemes_v1` / `patika_schemes_v1`). Verify: `voice-agent-verify-flow`, `voice-agent-verify-kb`. Add complexity only if metrics force it.  
6. Hindi TTS dialect exploration — **closed keep Kokoro** (spike S2b); revisit only if dialect SLO fails  
7. Track B TTS wire (8b-shaped) — chosen backend on PSTN (deferred while Kokoro kept)  
8. Latency polish (living) — local stack first (ASR dominant)  
9. Track B ASR — Runpod Whisper (8a) — **deferred as long as possible**  
10. Track B e2e latency / colo — India prod SLOs (implies Runpod speech)  
11. **Track D multi-tenant platform** ← **NEXT** — §12; admin docs + Keycloak + scoped WebRTC  


---

## 9. What “done” means

| Milestone | Meaning |
|---|---|
| **Prototype done** | ✅ Track A exited 2026-08-11 — complete local pipeline on PSTN (`e85a96c8`) |
| **Production-ready speech** | Track B 8a + Hindi spike + 8b + 6 + 7b on Runpod Whisper + chosen TTS |
| **Not a surprise** | Memory in Track A; Runpod is later cutover, not mid-prototype |

---

## 10. How to update this plan

1. Edit **this file** first with the decision, owners, and phase impact.  
2. Update or create a satellite only as a **subset** (checklist / deep excerpt) that links to the section(s) above.  
3. Never leave a satellite as the only place a locked decision exists.

---

## 11. Track C — WebRTC transport swap (copilot testing)

**Satellite:** [`addendum-webrtc-transport-swap.md`](./addendum-webrtc-transport-swap.md) (execution excerpt; this section wins on conflict).

**Why:** Education & Awareness Copilot does not need a DID for document Q&A testing. Avoid Plivo per-minute cost; full-band mic audio should help Hinglish ASR; browser can later show source passages (UI parked).

| Step | Work | Status |
|---|---|---|
| C1 | Inventory telephony surface (Plivo XML/WS/serializer/8 kHz) | Done (addendum Step 1) |
| C2 | `start_session(...)` transport-agnostic; adapters for Plivo + SmallWebRTC | Implement |
| C3 | `POST /webrtc/token` — `WEBRTC_JOIN_SECRET` + bind `AGENT_INSTANCE`/`kb_id` | Implement |
| C4 | Minimal client: Join / Leave / mute / transcript | Implement |
| C5 | `TRANSPORT=webrtc\|plivo`; Plivo lifespan gated; do not delete phone code | Implement |
| C6 | `AUDIO_*_SAMPLE_RATE` env (WebRTC 16 kHz; Plivo forces 8 kHz) | Implement |
| C7 | Per-stage latency JSONL baseline + narrowband downsample comparison run | Implement |
| C8 | **Parked:** telephony reintro latency A/B vs WebRTC baseline; citation UI. **Full OAuth superseded by §12 Track D (Keycloak).** | Later / → D |

**Isolation rule:** token/session bind supplies an already-scoped `kb_id`; the agent must not look up another tenant mid-session.

**Switches:** `TRANSPORT=webrtc|plivo`, `WEBRTC_JOIN_SECRET`, `AUDIO_IN_SAMPLE_RATE`, `AUDIO_OUT_SAMPLE_RATE`, `LATENCY_BASELINE=1`.

---

## 12. Track D — Multi-tenant application platform

**Satellite:** [`addendum-multi-tenant-architecture.md`](./addendum-multi-tenant-architecture.md) (execution excerpt; this section wins on conflict).  
**Provenance:** `Voice_AI_Agent_Multi_Tenant_Architecture_Addendum.docx`.

**Why:** Education & Awareness Copilot is multi-customer: each admin uploads documents; their user group talks to a Voice AI agent grounded only in that tenant’s knowledge. “Instance” = **logical tenant space**, not a new server per customer.

| Step | Work | Status |
|---|---|---|
| D0 | Promote addendum into master + satellite; journey NEXT = Track D | Done |
| D1 | PostgreSQL tenant/member/document/agent schema + tenant-context enforcement; seed Patika | Done |
| D2 | Keycloak JWT (`AUTH_MODE=keycloak`) + `AUTH_MODE=dev` break-glass; RBAC admin/user | Done |
| D3 | Admin UI `/admin/` + MinIO/local object store + chunk/embed ingest by `tenant_id`; audit | Done |
| D4 | Authenticated `POST /webrtc/token` binds tenant; offer overwrites claims; user login→Join | Done |
| D5 | Isolation tests (`voice-agent-verify-tenants`) + compose postgres/keycloak/minio + ops docs | Done |

**Locked decisions**

| Decision | Lock |
|---|---|
| Tenancy model | Logical tenants on shared infra; dedicated physical deploy only if required later |
| Isolation | Every doc/chunk/conversation/config tagged + filtered by `tenant_id`; server-derived context only |
| Roles | `tenant_admin` vs `tenant_user` |
| Stack | Keycloak, PostgreSQL, Qdrant (shared + filter), MinIO/S3, FastAPI |
| Voice bind | Session mint → scoped retrieval handle (same boundary as Track C) |

**Security:** Never trust client-only `tenant_id`. Offer path must **overwrite** `session_id` / `kb_id` / `agent_id` / `tenant_id` from validated token claims. LLM prompts cannot override tenant authorization.

**Switches:** `DATABASE_URL`, `AUTH_MODE=dev|keycloak`, `DEV_AUTH_SECRET`, `KEYCLOAK_*`, `MINIO_*` / `OBJECT_STORE_ROOT`, `WEBRTC_JOIN_SECRET` (break-glass).
