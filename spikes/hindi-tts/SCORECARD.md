# Hindi TTS spike — SCORECARD

**Date:** 2026-08-11  
**Listener:** user (offline `afplay` on native 24 kHz WAVs — **not PSTN-fair**; see below)  
**Ref voice (IndicF5):** GitHub `PAN_F_HAPPY_00001.wav` (Punjabi sample) — noisy bed; not a rural Hindi target  
**Machine:** local Mac  

Dialect / quality: **1 = worse than Kokoro … 5 = clearly better**.  
Intelligibility: **pass / fail**.

### Method note (important)

Live Plivo path is **`audio/x-mulaw;rate=8000`** ([`bot.py`](../../src/voice_agent/bot.py) `audio_out_sample_rate=8000`).  
**24 kHz listen is not justified for go/no-go.** Native model WAVs may stay 24 kHz for generation; **SCORECARD decisions must use** `out/pstn_8k/{kokoro,indicf5}/*.wav` from `render_pstn_preview.py` (8 kHz + μ-law round-trip).

Scores below are from the **first 24 kHz listen** — provisional until PSTN preview re-listen.

| Line id | Kokoro (1–5) | IndicF5 dialect (1–5) | Intelligibility (IndicF5) | RTF notes | Notes |
|---|---|---|---|---|---|
| devanagari_faq | **4** (offline native) | **1** | **fail** | Kokoro RTF ~0.59; IndicF5 RTF ~12.6 / wall ~108 s | User: Kokoro much cleaner offline than remembered on calls; IndicF5 **loud background noise** |
| hinglish_mixed | _pending PSTN re-listen_ | _no WAV yet / pending_ | — | Kokoro RTF ~0.34 | Finish IndicF5 gen + PSTN render |
| short_phone_turn | _pending PSTN re-listen_ | _pending_ | — | Kokoro RTF ~0.31 | |
| numbers_rupee | _pending PSTN re-listen_ | _pending_ | — | Kokoro RTF ~0.31 | |

## Pass / fail (spike gate)

- [ ] IndicF5 dialect clearly beats Kokoro on Devanagari (**fail on current ref @ 24 kHz listen**)
- [ ] Hinglish usable
- [ ] Numbers / ₹ listenable
- [x] Metrics JSONL for Kokoro (4/4)
- [ ] Metrics JSONL for IndicF5 (need remaining lines)
- [ ] **PSTN-fair re-listen** on `out/pstn_8k/` completed

**Overall:** **FAIL (current IndicF5 ref config)** — provisional; confirm on 8 kHz previews. Live bot stays Kokoro.

**Caveat:** Kokoro sounding better offline than on calls is expected (24 kHz local vs 8 kHz μ-law PSTN). Do not lock Kokoro as “rural-good” from native WAVs alone.

## How to improve IndicF5 (concrete)

1. Record or obtain a **clean Hindi** clip: ~3–10 s, quiet room, no music/bed noise, matching Devanagari transcript.
2. Prepare model ref (24 kHz mono — **model input**, not listen rate):

```bash
cd spikes/hindi-tts && source .venv/bin/activate
python prepare_indicf5_ref.py --wav /path/to/clean_hi.wav --text-file /path/to/clean_hi.txt
```

3. Regenerate + **PSTN-fair** render:

```bash
export HF_TOKEN=...
python generate_indicf5.py
python render_pstn_preview.py
```

4. Listen **only**:

```bash
afplay out/pstn_8k/kokoro/devanagari_faq.wav
afplay out/pstn_8k/indicf5/devanagari_faq.wav
```

5. If noise remains → IndicF5 **FAIL** this spike → S2b (Parler / Hindi fine-tuned XTTS) with same scorecard.  
   If dialect wins at 8 kHz → update this SCORECARD to PASS and lock docs.

## Lock recommendation (S4)

- Candidate: **stay Kokoro on live path**; IndicF5 **not locked** (noise on current ref; RTF poor)
- Hybrid En-Kokoro + Hi-Indic? `n/a` until clean-ref + PSTN re-listen
- Next action: clean Hindi ref → regenerate → **PSTN 8 kHz A/B only** → update scores
