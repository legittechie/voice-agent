# Voice Agent

## 3.1 Project Introduction

- **Name:** Voice Agent
- **What it does:** A Hindi and English code-mixed voice agent over the browser, with an optional phone path.
- **Intended purpose:** Speak with a caller, retrieve from a tenant knowledge base, and answer with speech.
- **Target users:** An operator running a tenant-scoped voice demo. No public customer is named.
- **Current development status:** Partially implemented. Track A is complete. A live call is not recorded.
- **Repository:** https://github.com/legittechie/voice-agent (branch `restore_hindi_debug_stack`)
- **Demo:** Not available
- **Further documentation:** `voice-agent-stitching-plan.md`, `addendum-multi-tenant-architecture.md`, `addendum-webrtc-transport-swap.md`

## 3.2 Problem Statement

- A text chat does not serve a caller who speaks Hindi and English in the same conversation and who interrupts.
- The session is a voice session, either in the browser or through a phone number.
- Local speech, a language model, and a memory store are the pieces of that session.
- There is no market study. The work records which track replaced which earlier idea.
- One pipeline can start from WebRTC or from Plivo and still use the same session.

## 3.3 Proposed Solution

- The pipeline uses Pipecat: Silero VAD, whisper.cpp speech recognition, Groq as the language model, Kokoro speech output, and Qdrant, Mem0, and Redis for memory.
- Browser path: login, `POST /webrtc/token`, SmallWebRTC, `start_session`.
- Phone path: Plivo answer XML, `/ws`, the same session.
- Admin path: upload documents into a tenant `kb_id` filtered in Qdrant.
- WebRTC is the primary test entry. Plivo stays available with `TRANSPORT=plivo`.
- Practical value is a spoken answer grounded in a tenant knowledge base. No call-success rate is recorded.

## 3.4 Current Development Status

### Overall status

- Track A exited on 2026-08-11: local whisper.cpp, Groq, Kokoro, and memory.
- Track B keeps Kokoro and defers Runpod Whisper.
- Track D is admin docs plus logical tenants, with a separate addendum.
- Status: Partially implemented.

### Implemented capabilities

| Feature | Description | Implementation Status | Verification |
|---------|-------------|----------------------|--------------|
| WebRTC session | SmallWebRTC token and `start_session` | Implemented | Not Tested |
| Plivo session | Optional `TRANSPORT=plivo` | Implemented | Not Tested |
| Speech pipeline | VAD, whisper.cpp, Groq, Kokoro | Implemented | Not Tested |
| Tenant knowledge base | Admin upload and Qdrant filter | Implemented | Not Tested |
| Multi-tenant platform | Admin docs and logical tenants | Partial | Not Tested |
| Runpod Whisper | Deferred | Planned | Not Applicable |

### Working functionality

Install from `requirements.lock`, run `docker compose up -d`, start the setup app on port 7861, run `scripts/start_whisper_server.py`, and start the bot in a second terminal. A lockfile install does not prove a live call.

### Incomplete functionality

Kokoro voice files and the whisper.cpp `ggml-medium.bin` model are not in git. `.env` is not in git. Runpod Whisper is deferred. Track D is not a finished hosted platform.

### Verification summary

- Implemented in source code: `src/`, `docker-compose.yml`, `deploy/`, `scripts/`, `requirements.lock`.
- Successfully tested: Not recorded. The setup app includes automatable checks. Results are not recorded here.
- Successfully deployed: Not recorded as a public deployment. Compose services are local.
- Used in a real-world setting: Not recorded.
- Supported by measured results: Not recorded.

## 3.5 Technical Architecture

- **Technology stack:** Python 3.11, Pipecat, SmallWebRTC, Plivo, Silero VAD, whisper.cpp, Groq, Kokoro, Qdrant, Mem0, Redis, Postgres, MinIO, Keycloak.
- **Major components:** `src` voice agent, whisper server script, Compose backends, setup app.
- **Application architecture:** One session pipeline. Transport is WebRTC or Plivo. Memory and the language model sit behind the session.
- **Service interactions:** Browser or phone enters `start_session`. The pipeline calls whisper.cpp, Groq, Kokoro, Qdrant, Mem0, and Redis.
- **Data flow:** Audio in, transcript, tool and FAQ lookup, language-model text, speech out.
- **APIs and external integrations:** Groq, Plivo, and Hugging Face for the embedding model.
- **Database and storage:** Qdrant for FAQ, Redis, Postgres 16, MinIO. Versions are pinned for `docker-compose.yml`.
- **Deployment:** Local Docker Compose. No Cloud Run deploy is recorded.
- **Security and authentication:** `AUTH_MODE=dev` with `DEV_AUTH_SECRET`, or Keycloak. `WEBRTC_JOIN_SECRET` is break-glass. Secrets stay in `.env`.

### Diagram

```mermaid
flowchart LR
  browser[Browser] --> token[WebRTCToken]
  phone[Plivo] --> ws[Websocket]
  token --> session[start_session]
  ws --> session
  session --> whisper[whisper_cpp]
  whisper --> groq[Groq]
  groq --> kokoro[Kokoro]
  session --> qdrant[Qdrant]
```

Implemented session flow.

## 3.6 Current Impact and Results

| Metric | Current Result |
|--------|----------------|
| Users / Customers | Not Measured |
| Usage / Transactions | Not Measured |
| Revenue | Not Measured |
| Processing Performance | Not Measured |
| Accuracy / Reliability | Not Measured |

## 3.7 Current Limitations and Open Challenges

- Models and voice files must be downloaded separately.
- A live Groq key, Qdrant, and Redis are required. The bot fail-closes when they are missing.
- Plivo is optional for WebRTC and required for the phone path.
- Track D and Runpod Whisper are not finished.
- A live call is not recorded.

## 3.8 Future Directions and Development Roadmap

Proposed, not an approved commitment.

### A. Product direction

A tenant voice agent whose browser path and phone path share one measured session, with the knowledge base limited to that tenant.

### B. Planned features and improvements

| Planned Work | Expected Benefit | Priority | Status |
|--------------|------------------|----------|--------|
| Run a local WebRTC session and record whether it starts | Verification replaces Not Tested | High | Proposed |
| Finish or explicitly drop Track D beyond the addendum | The multi-tenant claim matches the code | Medium | Proposed |

### C. Technical improvements

`voice-agent-stitching-plan.md` is the roadmap.

### D. Development milestones

1. Objective: one local WebRTC session. Work: install the lockfile, start Compose, start whisper.cpp, start the bot. Outcome: a recorded pass or the missing prerequisite. Acceptance: the setup commands either complete or the failing check is named. Effort: Unknown. Status: Not started.

### E. Longer-term opportunities

Runpod Whisper remains deferred. It is not an immediate milestone.

## 3.9 Scalability and Performance

- Architectural scalability: one pipeline per session, with Compose for data services. Track D names Postgres, MinIO, and Keycloak for a later platform.
- Actual deployment capacity: local Compose. No instance count.
- Known bottlenecks: Not measured. Qdrant and Redis must be up.
- Concurrent workload: Not recorded.
- Performance measurements: Not recorded.
- Load-testing results: Not recorded.
- Future scalability improvements: Proposed only inside Track D. The addendum is not deployed capacity.

## 3.10 Setup and Execution Instructions

```bash
git clone --branch restore_hindi_debug_stack https://github.com/legittechie/voice-agent.git
cd voice-agent
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.lock
cp .env.example .env
docker compose up -d
```

Download Kokoro voices and multilingual `ggml-medium.bin`. Fill Groq and auth values locally. Then `python -m voice_agent.setup_app` and `python3 scripts/start_whisper_server.py`. Do not commit `.env`.

## 3.11 Contribution and Engineering Notes

- This is the personal voice-agent repository. It is not an upstream fork.
- Kokoro stays, WebRTC is the default transport, and Runpod Whisper stays deferred.
- Pipecat, Groq, Plivo, whisper.cpp, Qdrant, Redis, Postgres, MinIO, and Keycloak are third-party components.
- Further documentation: `voice-agent-stitching-plan.md`.

## 3.12 Project Status and Update History

| Date | Update | Outcome |
|------|--------|---------|
| 2026-08-11 | Track A exited: local whisper.cpp, Groq, Kokoro, and memory | Completed |
| 2026-12-04 | Account of the current branch written | Completed |

**Latest documentation update:** 2026-12-04
