# TTS Hindi dialect — subset of master plan

**Master (full planning truth):** [`../voice-agent-stitching-plan.md`](../voice-agent-stitching-plan.md) — especially **§2** (Hindi TTS exploration) and Phase **8b** / Hindi spike in **§4**.

This file is a **focused excerpt only**. Do not add policy here that is not already in the master; promote new decisions to the master first.

## Excerpt — shortlist

| Priority | Candidate |
|---|---|
| 1 | AI4Bharat **IndicF5** (+ Indic Parler-TTS if needed) |
| 2 | Hindi **fine-tuned XTTS** (e.g. Viraj / Abhinay HF) |
| 3 | **Kokoro** baseline (not Hindi quality target) |

Track A kept Kokoro and **exited 2026-08-11**. Hindi TTS spike is **in progress** on local whisper.cpp. Runpod Whisper deferred; rent GPU for TTS only if the candidate won’t run locally.

**Spike tree:** [`spikes/hindi-tts/`](spikes/hindi-tts/) (runbook, frozen `scorecard.json`, generators).

**Status 2026-08-11:** Kokoro baselines generated. IndicF5 ran (torchcodec fixed) but **first listen failed** (loud bed noise on GitHub Punjabi ref). Live `TTS_BACKEND=kokoro` unchanged.

**Fair listen policy:** Plivo is **8 kHz μ-law** — SCORECARD go/no-go must use `spikes/hindi-tts/out/pstn_8k/` from `render_pstn_preview.py`, not native 24 kHz WAVs. Model input for IndicF5 may still be prepared at 24 kHz (`prepare_indicf5_ref.py`).

**Next:** clean Hindi ref → regenerate IndicF5 → PSTN 8 kHz A/B → update SCORECARD. No Pipecat wire until PASS.

## Spike method (recommended order)

**Goal:** pick a Hindi/Hinglish voice good enough for rural PSTN — dialect first, then TTFB/RTF — **before** wiring into Pipecat hot path.

### Phase S0 — prep (same afternoon)
1. Keep bot on `TTS_BACKEND=kokoro` for live calls (unchanged).
2. Accept HF gating for [ai4bharat/IndicF5](https://huggingface.co/ai4bharat/IndicF5); set `HF_TOKEN`.
3. Prefer a **separate** Python 3.10 venv for the spike (IndicF5 deps clash with the bot’s torch stack).
4. Fix a **reference voice**: 3–10s clean mono Hindi WAV @ 24 kHz + matching transcript (IndicF5 is zero-shot clone).
5. Freeze a **scorecard script** (same lines for every model):
   - Pure Devanagari FAQ line (PM-Kisan / Ayushman style)
   - Hinglish mixed line
   - Short phone turn (~15–25 words)
   - Numbers / ₹ amounts
6. Record **Kokoro `hf_alpha`** on those lines → baseline WAVs (what callers hear today).

### Phase S1 — IndicF5 offline (primary)
1. Install per upstream: `pip install git+https://github.com/ai4bharat/IndicF5.git` in the spike venv.
2. Generate scorecard WAVs with the fixed ref audio/text.
3. Listen on phone speaker / cheap earbuds (rural-ish): naturalness, Devanagari, code-mix, numbers.
4. Log wall-clock + RTF / rough TTFB (full utterance OK for spike).
5. If M1/local is too slow or OOM → note “needs rented GPU for TTS only” (still **not** Runpod Whisper).

### Phase S2 — only if S1 fails dialect or ops
- Try **Indic Parler-TTS** (same AI4Bharat family) or **Hindi fine-tuned XTTS**.
- Do **not** spend time on stock XTTS Hindi.

### Phase S3 — lock + wire
- Lock `TTS_BACKEND` candidate (or **hybrid**: En-Kokoro + Hi-Indic).
- Then implement Pipecat service + live dial; measure `tts_ttfb_ms` on PSTN.
- If dialect wins but latency regresses badly → hybrid or chunking before abandoning the model.

## Scorecard (pass/fail)

| Axis | Pass bar (spike) |
|---|---|
| Hindi dialect | Clearly better than Kokoro on Devanagari; not “English accent reading Hindi” |
| Hinglish | Intelligible; no catastrophic script mishandling |
| Numbers / ₹ | Listenable on phone |
| Latency | Record RTF/TTFB; flag if worse than Kokoro by a large margin |
| Ops | License OK; runs local or document rented-GPU-for-TTS |

## Out of scope for this spike

- Runpod Whisper (8a)  
- Replacing Groq LLM  
- Full colo / multi-caller
