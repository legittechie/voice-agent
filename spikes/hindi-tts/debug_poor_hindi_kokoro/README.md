# debug_poor_hindi_kokoro — Hindi Kokoro offline vs PSTN probe

Find where Hindi quality drops: **raw Kokoro** → **Plivo μ-law wire** → **handset**.

## Enable

```bash
git checkout debug_poor_hindi_kokoro   # if needed
export DEBUG_POOR_HINDI_KOKORO=1
# optional: export DEBUG_POOR_HINDI_KOKORO_DIR=/abs/path/to/run
python3 scripts/start_bot.py --restart
```

Dial and converse normally. Probe dumps Stage1/Stage2 only when the spoken text matches [`FIXED_SENTENCE.txt`](FIXED_SENTENCE.txt) (no forced PM-Kisan line on connect).

## Compare

```bash
RUN=spikes/hindi-tts/debug_poor_hindi_kokoro/runs/<stamp>
afplay "$RUN/stage1_raw.wav"    # ~24 kHz native Kokoro
afplay "$RUN/stage2_8k.wav"     # 8 kHz after μ-law (what we send toward Plivo)
# then judge the handset vs stage2
# edit SUMMARY.md in that run dir
```

Each run directory is created automatically under `runs/<UTC-stamp>/` when the probe env is on.

## Env

| Variable | Meaning |
|----------|---------|
| `DEBUG_POOR_HINDI_KOKORO=1` | Enable Stage1/Stage2 dumps (no forced speak) |
| `DEBUG_POOR_HINDI_KOKORO_DIR` | Optional absolute run directory |

Unset the flag for normal calls (zero probe overhead).
## Script A/B — Devanagari vs Latin Hinglish

Romanised Hindi is **not** detected separately from Latin English (both → English voice). Offline confirm + normalisation design:

See [`script_ab/README.md`](script_ab/README.md) → [`COMPARE.md`](script_ab/COMPARE.md) → [`NORMALIZE.md`](script_ab/NORMALIZE.md).

```bash
.venv/bin/python spikes/hindi-tts/debug_poor_hindi_kokoro/script_ab/generate_script_ab.py
afplay spikes/hindi-tts/debug_poor_hindi_kokoro/script_ab/pstn_8k/devanagari.wav
afplay spikes/hindi-tts/debug_poor_hindi_kokoro/script_ab/pstn_8k/latin_hinglish_prod.wav
```

## Out of scope

IndicF5 wire, changing production sample rates, new scorecard lines.
