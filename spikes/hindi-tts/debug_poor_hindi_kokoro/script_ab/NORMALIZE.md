# TTS input normalisation — design (after script_ab confirm)

**Invariant:** every chunk sent to Kokoro is either **Latin English** or **Devanagari Hindi**.  
**Forbidden on the wire:** Latin Hinglish / romanised Hindi (confirmed poor in [`COMPARE.md`](COMPARE.md)).

## Why

[`pick_voice_lang`](../../../../src/voice_agent/tts_kokoro.py) is script-only. Latin-only text → English voice whether the words are English or romanised Hindi. Forcing Hindi voice on Roman text is still weaker than Devanagari. Fix the **text**, not the voice picker alone.

## Target pipeline

```mermaid
flowchart LR
  llm[LLM_reply] --> class[Classify_chunk]
  class -->|Devanagari_Hindi| hi[Kokoro_hf_alpha_hi]
  class -->|Latin_English| en[Kokoro_af_heart_en]
  class -->|Latin_Hinglish_romanised| toDev[Rewrite_to_Devanagari]
  toDev --> hi
```

## Two complementary levers

### A — Generate originally as Devanagari (prefer)

- Prompt / reply policy: when the user is in Hindi (or Hindi-intent), **emit Devanagari** for Hindi meaning.
- English answers stay **Latin English**.
- Few-shot examples of Devanagari FAQ turns (reuse scorecard / FIXED_SENTENCE style).
- Cheap, no extra model; reduces romanised output at the source.

### B — Convert before TTS (safety net)

- Before `run_tts` / speak: if chunk is Latin and looks like romanised Hindi (not English), rewrite to Devanagari.
- True Latin English passes through unchanged → existing English voice path.
- Detection options (light → heavier):
  1. Heuristic: Hindi closed-class / high-frequency roman tokens (`hai`, `mein`, `yojana`, `rupaye`, `kya`, …) + low English function-word density.
  2. Small LLM rewrite: “output the same meaning in Devanagari only.”
  3. Dedicated transliterator (e.g. indic-transliteration) for clearly Hindi Roman — weaker on mixed Hinglish; prefer rewrite for meaning.

**Recommendation:** ship **A first** (prompt), add **B** as a guard so one leaked romanised line cannot hit English TTS.

## Non-goals (this design)

- Full language-ID model as day-one dependency.
- Changing sample rates / Plivo codec.
- IndicF5 swap.
- Teaching English voice to “speak Hinglish.”

## Implementation sketch (next coding pass — not done here)

1. Prompt change in LLM system / speak policy: Devanagari for Hindi; Latin for English.
2. Optional `normalize_tts_text(text) -> text` in TTS path (or just before `TTSSpeakFrame` / Kokoro `run_tts`):
   - If Devanagari present → unchanged (or strip accidental Latin Hinglish later).
   - If Latin-only + romanised-Hindi heuristic → Devanagari rewrite.
   - Else Latin → unchanged.
3. Log `tts_normalize reason=passthrough|to_devanagari|…` for dial evidence.
4. Re-run `script_ab` after: latin twin should never be spoken as-is in prod; if forced through normaliser, audio should match Devanagari quality class.

## Implementation status

**Shipped in product code** (2026-08-11):

1. Prompt — [`llm_graph.py`](../../../../src/voice_agent/llm_graph.py) `SYSTEM_PROMPT` requires Devanagari for Hindi meaning.
2. Safety net — [`tts_normalize.py`](../../../../src/voice_agent/tts_normalize.py) lexicon rewrite before Kokoro `run_tts`; log `tts_normalize reason=…`.
3. Env — `TTS_NORMALIZE_ROMAN_HI=1` (default on); set `0` to disable.
4. Hardcoded speak lines moved to Devanagari (miss line, barge check-in, escalate, filler, multi-name).

## Acceptance

- Live dials: Hindi FAQ answers heard in Devanagari voice quality (same class as `pstn_8k/devanagari.wav`).
- No intentional romanised-Hindi strings in TTS logs (`tts_start` text).
- English-only turns still use Latin + English voice.
- Verify: `voice-agent-verify-4a` includes `tts-normalize` check.
