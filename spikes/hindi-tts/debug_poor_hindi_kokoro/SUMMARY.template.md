# Hindi Kokoro offline vs PSTN — SUMMARY

**Run dir:** (this folder)  
**Date / listener:**  
**Call id:**  

## Artifacts

| File | Present? | Notes |
|------|----------|-------|
| `stage1_raw.wav` | | Raw Kokoro PCM (~24 kHz) |
| `stage1_meta.json` | | |
| `stage2_wire.ulaw` | | Exact μ-law bytes toward Plivo |
| `stage2_8k.wav` | | Decoded 8 kHz for listening |
| `stage2_meta.json` | | |

## Subjective notes

### Stage 1 (afplay stage1_raw.wav) — pronunciation / dialect

(fill)

### Stage 2 (afplay stage2_8k.wav) — vs Stage 1

- Sonically **same** / **different**:  
- If different, what changed (muffled / thin / noise / dialect worse):  

### Stage 3 (handset during live dial) — vs Stage 2

- Sonically **same** / **different**:  
- If different, what changed:  

## Verdict

- Stage1 → Stage2: **same** / **different**
- Stage2 → handset: **same** / **different**
- **First change point:** `generation` | `resample_or_mulaw` | `plivo_or_handset` | `inconclusive`

Evidence one-liner:
