# Hindi TTS spike (offline)

**Policy:** master plan §2 / §4 + [`tts-hindi-language-strategy-addendum.md`](../../tts-hindi-language-strategy-addendum.md).

Live bot stays on `ASR_BACKEND=whisper_cpp` + `TTS_BACKEND=kokoro`. **Do not** install IndicF5 into the project `.venv`. **Do not** change default `.env` `TTS_BACKEND` during this spike.

## Fair listening = call rate (8 kHz), not 24 kHz

Plivo Stream is **`audio/x-mulaw;rate=8000`**; the bot uses `audio_out_sample_rate=8000`.  
Models may **synthesize** at 24 kHz (Kokoro / IndicF5 native). That is fine for generation.  
**Go/no-go listening must use PSTN preview files** after downsample + μ-law round-trip:

```bash
python render_pstn_preview.py
afplay out/pstn_8k/kokoro/<id>.wav
afplay out/pstn_8k/indicf5/<id>.wav
```

Do **not** score SCORECARD from raw `out/kokoro` or `out/indicf5` 24 kHz WAVs.

**Live call degradation probe:** see [`debug_poor_hindi_kokoro/README.md`](debug_poor_hindi_kokoro/README.md) (`DEBUG_POOR_HINDI_KOKORO=1`).

## Layout

```
spikes/hindi-tts/
  README.md
  scorecard.json              # frozen lines
  SCORECARD.md
  requirements-indicf5.txt
  generate_kokoro_baseline.py
  generate_indicf5.py
  fetch_indicf5_ref.py
  prepare_indicf5_ref.py      # clean Hindi ref → ref/ @ 24 kHz (model input)
  render_pstn_preview.py      # 24 kHz outs → out/pstn_8k/ @ 8 kHz μ-law
  ref/                        # IndicF5 reference (model input)
  out/kokoro/  out/indicf5/   # native model WAVs
  out/pstn_8k/{kokoro,indicf5}/  # LISTEN HERE
  .venv/
```

## S0 — Hugging Face gating (IndicF5 weights)

1. Accept https://huggingface.co/ai4bharat/IndicF5  
2. `export HF_TOKEN=hf_...`

## S1 — Kokoro baseline (project `.venv`)

```bash
cd /Users/dhananjayarya/Research/voice-agent
.venv/bin/python spikes/hindi-tts/generate_kokoro_baseline.py
```

## S2 — IndicF5 (spike `.venv`)

**Default GitHub Punjabi sample is a weak rural Hindi ref** (user heard loud bed noise). Prefer a clean Hindi clip:

```bash
cd spikes/hindi-tts && source .venv/bin/activate
python prepare_indicf5_ref.py --wav /path/to/clean_hi.wav --text "…matching Devanagari…"
export HF_TOKEN=hf_...
python generate_indicf5.py   # needs torchcodec (in requirements)
```

`prepare_indicf5_ref.py` writes **24 kHz** `ref/ref.wav` because that is what IndicF5 expects as **model input**. Listening still goes through `render_pstn_preview.py`.

## S3 — PSTN-fair listen + SCORECARD

```bash
python render_pstn_preview.py
# phone speaker / earbuds — 8 kHz only
afplay out/pstn_8k/kokoro/devanagari_faq.wav
afplay out/pstn_8k/indicf5/devanagari_faq.wav
```

Fill [SCORECARD.md](SCORECARD.md).

| Axis | Pass |
|---|---|
| Hindi dialect @ **8 kHz** | Clearly better than Kokoro on Devanagari |
| Hinglish / numbers | Intelligible on phone speaker |
| Latency | Log RTF; do not reject dialect solely on speed |

## S4 — Lock (docs only)

After PSTN-fair SCORECARD: update master §2 + addendum. **No Pipecat wire until PASS.**

## Foolproofing

- Never mutate bot `.venv` with IndicF5.
- Same four `scorecard.json` lines for every model.
- Never lock from 24 kHz `afplay` of native outs.
