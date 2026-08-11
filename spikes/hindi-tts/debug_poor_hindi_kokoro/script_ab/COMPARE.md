# COMPARE — Devanagari vs Latin Hinglish (romanised Hindi)

**Run:** `script_ab/` after `generate_script_ab.py`  
**Fair listen path:** `pstn_8k/*.wav` (8 kHz μ-law round-trip)

## Routing (from metrics.jsonl) — factual

| Clip | Voice | Lang | Pick reason |
|------|-------|------|-------------|
| `devanagari` | `hf_alpha` | `hi` | `devanagari` |
| `latin_hinglish_prod` | `af_heart` | `en-us` | `latin` |
| `latin_hinglish_force_hi` | `hf_alpha` | `hi` | `forced_hi_on_latin` |

**Confirmed:** romanised Hindi (Latin Hinglish) is **not** distinguished from Latin English. Production send → **English voice**.

## Listen checklist

```bash
AB=spikes/hindi-tts/debug_poor_hindi_kokoro/script_ab/pstn_8k
afplay "$AB/devanagari.wav"
afplay "$AB/latin_hinglish_prod.wav"
afplay "$AB/latin_hinglish_force_hi.wav"
```

### Subjective (human listen 2026-08-11)

| Question | Verdict |
|----------|---------|
| Devanagari dialect / pronunciation good? | **yes** — **only useful clip** |
| `latin_hinglish_prod` poor for Hindi meaning? | **yes** — not useful |
| `latin_hinglish_force_hi` still poor / unnatural vs Devanagari? | **yes** — not useful (forcing hi voice does not fix Roman input) |

**Romanised Hindi / Latin Hinglish speaks poorly vs Devanagari: yes**

Evidence one-liner: Listener — only `pstn_8k/devanagari.wav` is useful; both Latin clips fail. Do not feed romanised Hindi to TTS; normalise to Devanagari (or Latin English only).

## Objective notes (non-listen)

- `latin_hinglish_prod` PSTN RMS ~0.07 vs Devanagari / force_hi ~0.16 (quieter English-voice render of the same FAQ).
- Same meaning texts: [`FIXED_SENTENCE.txt`](../FIXED_SENTENCE.txt) / [`FIXED_SENTENCE_LATIN.txt`](../FIXED_SENTENCE_LATIN.txt).

## Next

Proceed to [`NORMALIZE.md`](NORMALIZE.md): TTS input ∈ {Latin English, Devanagari Hindi} only.
