# Addendum: Replace Telephony Transport with WebRTC / App Layer

**Status:** Satellite excerpt of master plan **§11 Track C WebRTC** — [`voice-agent-stitching-plan.md`](./voice-agent-stitching-plan.md) wins on conflict.  
**Scope:** Transport layer only — no change to STT, orchestration, RAG, or TTS  
**Objective:** Remove the phone leg for the current testing phase, add a browser/app entry point, and keep telephony re-attachable as a configuration change rather than a rewrite.

---

## Context

The master plan assumed a phone-first agent. The product has since been re-scoped as a multi-tenant educational and informational copilot: each tenant gets an instance, tenant admins upload documents, and their users talk to the agent to get answers grounded in those documents.

For that use case a phone number is not required. For the current testing phase it is also an avoidable per-minute cost. Telephony returns later as an additional interface, not as a replacement for this one.

**Secondary benefit:** phone audio is narrowband (8 kHz). Full-bandwidth microphone audio should measurably reduce word error rate, particularly on code-switched Hinglish. The app layer also provides a screen, which allows showing the source passage behind an answer — meaningful for an educational tool where the user needs to trust the citation.

---

## Step 1 — Inventory the telephony surface

List every place telephony touches the codebase:

- Trunk / carrier configuration
- Inbound call webhook or handler
- Whatever currently triggers session start
- Audio format assumptions (sample rate, mono/stereo, codec)
- Any call-specific metadata used downstream (caller ID, call SID)

This list is the entire scope of the change. Anything not on it should not be touched.

---

## Step 2 — Introduce a transport-agnostic session-start contract

Define a single entry function that starts an agent session:

```
start_session(tenant_id, room_name, session_metadata) -> session_handle
```

Both the phone path and the web path call into this. Neither is aware of the other. The agent joins a room; it does not answer a call.

Everything downstream of this function — VAD, STT, orchestration, retrieval, TTS — remains unchanged and unaware of transport.

---

## Step 3 — Add the token endpoint

Backend endpoint that:

1. Authenticates the user
2. Resolves their tenant
3. Binds the tenant's document index to the session
4. Mints a short-lived, single-room join token

**This is where tenant isolation lives.** The agent should receive an already-scoped retrieval handle, not a tenant ID it looks up itself. Keeping isolation at the session boundary means a bug in the agent cannot cross tenants.

Token TTL should be short (minutes, not hours) and scoped to exactly one room.

---

## Step 4 — Build a minimal client

Thinnest viable surface:

- Join / leave button
- Microphone mute
- Live transcript pane

No styling work, no source-passage display yet. The client exists to exercise the pipeline, not to be demoed.

---

## Step 5 — Detach the phone path (do not delete it)

- Remove the trunk from active routing
- Leave the inbound handler in the codebase behind a feature flag, defaulted off
- Keep credentials in configuration, not in code

Re-attaching later should be: flip the flag, restore the trunk, add credits. Nothing more.

---

## Step 6 — Move audio settings into configuration

Un-hardcode:

- Sample rate
- Channel count
- Codec selection
- Any voice / TTS output format assumptions

This is the single most likely place for a rewrite to sneak in when telephony returns, since the phone path will want different values. Making these configurable now is cheap; retrofitting them later is not.

---

## Step 7 — End-to-end test with per-stage latency logging

Instrument and log each stage separately rather than measuring only end-to-end:

| Stage | What to measure |
|---|---|
| Speech detection | End of user speech → VAD endpoint fired |
| Transcription | Audio in → final transcript out |
| Retrieval | Query issued → context returned |
| Generation | Context assembled → first token |
| Speech synthesis | First token → first audio byte out |

Without per-stage numbers, a regression after adding the phone leg is untraceable.

**Test with degraded audio too.** Deliberately downsample some test runs to narrowband. A WebRTC-only test set will flatter the ASR and hide problems that telephony will surface later.

---

## Final-stage item (parked)

**Telephony reintroduction and latency review.**

When the phone path is re-attached, re-run the per-stage latency measurements and compare against the WebRTC baseline captured in Step 7. Expect regression from the carrier leg and narrowband audio. Budget separately for:

- Carrier / SIP transport latency
- Narrowband resampling
- ASR accuracy degradation at 8 kHz

The baseline from this phase is what makes that comparison meaningful — capture it properly now.
