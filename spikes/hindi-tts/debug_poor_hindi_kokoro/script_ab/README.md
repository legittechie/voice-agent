# Script A/B — Devanagari vs Latin Hinglish (romanised Hindi)

Same PM-Kisan FAQ meaning. Prefer **`pstn_8k/`** for fair listen (8 kHz μ-law round-trip).

## Regenerate

```bash
# from repo root
.venv/bin/python spikes/hindi-tts/debug_poor_hindi_kokoro/script_ab/generate_script_ab.py
```

## Listen

```bash
AB=spikes/hindi-tts/debug_poor_hindi_kokoro/script_ab/pstn_8k
afplay "$AB/devanagari.wav"              # Hindi voice, Devanagari
afplay "$AB/latin_hinglish_prod.wav"     # production pick → English voice on Roman
afplay "$AB/latin_hinglish_force_hi.wav" # forced hf_alpha/hi on same Roman text
```

Texts: [`../FIXED_SENTENCE.txt`](../FIXED_SENTENCE.txt) vs [`../FIXED_SENTENCE_LATIN.txt`](../FIXED_SENTENCE_LATIN.txt).

Fill [`COMPARE.md`](COMPARE.md). After confirm, see [`NORMALIZE.md`](NORMALIZE.md).
