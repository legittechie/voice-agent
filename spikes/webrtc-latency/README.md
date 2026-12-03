# WebRTC latency baselines (Track C)

JSONL rows are appended to [`baseline.jsonl`](./baseline.jsonl) at session end when
`TRANSPORT=webrtc` or `LATENCY_BASELINE=1`.

Each row includes `stages`:

- `asr_latency_avg_ms` — VAD endpoint → STT final (whisper.cpp)
- `retrieval_ms` — last FAQ / KB lookup
- `llm_ttft_ms` — LLM time-to-first-token
- `tts_ttfb_ms` — TTS time-to-first-audio-byte

## Capture a WebRTC baseline

```bash
# defaults: TRANSPORT=webrtc AUDIO_*=16000
PYTHONPATH=src .venv/bin/python -m voice_agent.xml_server
# open http://127.0.0.1:7860/webrtc/ — Join with WEBRTC_JOIN_SECRET
# hang up / Leave → inspect spikes/webrtc-latency/baseline.jsonl
```

## Narrowband comparison (telephony-comparable)

Run one session with 8 kHz pipeline rates (still WebRTC, no Plivo credits):

```bash
AUDIO_IN_SAMPLE_RATE=8000 AUDIO_OUT_SAMPLE_RATE=8000 \
  PYTHONPATH=src .venv/bin/python -m voice_agent.xml_server
```

Or append a marker row without a live call:

```bash
PYTHONPATH=src .venv/bin/python spikes/webrtc-latency/run_narrowband_marker.py
```

Re-attach telephony later: `TRANSPORT=plivo`, ngrok, `PYTHONPATH=src python -m voice_agent.hook_plivo`, Plivo credits.
