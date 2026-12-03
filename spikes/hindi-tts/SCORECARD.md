# Hindi TTS spike — SCORECARD

**Date:** Kokoro / IndicF5 / XTTS / Parler PSTN **2026-09-01**  
**Listener:** user  
**Kokoro listen path:** `out/pstn_8k/kokoro/*.wav` (8 kHz + μ-law) — **authoritative**  
**IndicF5 listen path:** `out/pstn_8k/indicf5/*.wav`  
**XTTS Hindi listen path:** `out/pstn_8k/xtts_hindi/*.wav`  
**Indic Parler listen path:** `out/pstn_8k/parler/*.wav`  
**Machine:** local Mac  

Dialect / quality (Kokoro absolute): **1 = poor … 5 = excellent for rural PSTN**.  
Alternates (IndicF5 / XTTS / Parler) vs Kokoro on same line: **1 = worse than Kokoro … 5 = clearly better**.  
Intelligibility: **pass / fail**.

### Method note

Live Plivo path is **`audio/x-mulaw;rate=8000`**. SCORECARD go/no-go uses `out/pstn_8k/` only.

### IndicF5 refs tried

| Ref | Source | Result |
|---|---|---|
| v1 (Aug) | GitHub `PAN_F_HAPPY_00001.wav` (Punjabi, noisy bed) | FAIL — bed noise, dialect 1 |
| v2 (Sep 1) | Clean Hindi: Kokoro `devanagari_faq` @ 24 kHz + matching Devanagari transcript | FAIL — **strong background noise remains** on all lines |

| Line id | Kokoro PSTN (1–5) | IndicF5 vs K | XTTS vs K | Parler vs K | Notes |
|---|---|---|---|---|---|
| devanagari_faq | **5** | **1** | **4** | **4** | Kokoro still best absolute; XTTS/Parler close |
| hinglish_mixed | **2** | **1** | **3** | **2** | All weak; keep Devanagari TTS input |
| short_phone_turn | **4** | **1** | **4** | **5** | **Parler clear win** on this line |
| numbers_rupee | **5** | **1** | **4** | **4** | Kokoro absolute 5; XTTS/Parler strong |

**RTF (this machine):** Kokoro ~0.59; XTTS Hindi ~1.4–1.9; Parler ~7.7–12.6; IndicF5 ~15–21.

## Pass / fail (spike gate)

- [x] Kokoro PSTN baseline scored (4/4) — 2026-09-01 — **5 / 2 / 4 / 5**
- [x] IndicF5 clean-Hindi-ref redo @ PSTN 8 kHz — **FAIL** (noise; **1 / 1 / 1 / 1**)
- [ ] IndicF5 dialect clearly beats Kokoro — **no**
- [ ] Hinglish usable on IndicF5 — **no**
- [x] Hindi XTTS PSTN scored (4/4) — vs Kokoro **4 / 3 / 4 / 4**
- [ ] XTTS clearly beats Kokoro overall — **no**
- [x] Indic Parler PSTN scored (4/4) — vs Kokoro **4 / 2 / 5 / 4**
- [ ] Parler clearly beats Kokoro overall — **no** (wins short_phone_turn; weaker/slower elsewhere)
- [x] Numbers / ₹ listenable on Kokoro (5), XTTS (4), Parler (4); not on IndicF5
- [x] Metrics JSONL for Kokoro / IndicF5 / XTTS / Parler (4/4 each)
- [x] PSTN-fair listen completed for all four models

**Overall:** **IndicF5 FAIL**. **XTTS** competitive (**4/3/4/4**). **Parler** competitive (**4/2/5/4**) with one clear win on `short_phone_turn`, but Hinglish still **2** and RTF ~8–12× worse than Kokoro. Live bot stays **Kokoro**.

**Kokoro product note:** strong on Devanagari + numbers; weak on Latin Hinglish (2) — keep Devanagari TTS path.

## Lock recommendation (S4)

- Candidate: **Kokoro** on live path  
- IndicF5: **not locked** — FAIL  
- Hindi XTTS: **not locked** — **4 / 3 / 4 / 4** vs Kokoro; no flip  
- Indic Parler: **not locked** — **4 / 2 / 5 / 4** vs Kokoro; quality win on short turns only; latency too high for live  
- Hybrid En-Kokoro + Hi-IndicF5: **n/a**  
- **S2b closed (2026-09-01):** keep Kokoro; park Parler/XTTS unless product needs dialect swap and can absorb RTF
