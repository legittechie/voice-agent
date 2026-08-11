# Track A — whisper.cpp server (Whispr)

Reuse the existing build at `/Users/dhananjayarya/Whispr/whisper.cpp`.

## Multilingual model (required for Hinglish)

Do **not** use `*.en` models for Track A.

```bash
cd /Users/dhananjayarya/Whispr/whisper.cpp
./models/download-ggml-model.sh medium   # Track A default: models/ggml-medium.bin (multilingual)
# or: ./models/download-ggml-model.sh small
# or: ./models/download-ggml-model.sh large-v3-turbo
# Do NOT use *.en.bin for Hinglish
```

## Start server

```bash
cd /Users/dhananjayarya/Whispr/whisper.cpp
./build/bin/whisper-server \
  -m models/ggml-medium.bin \
  -l auto \
  --host 127.0.0.1 \
  --port 8080
```

Health / inference:

```bash
curl -s http://127.0.0.1:8080/health
curl -s http://127.0.0.1:8080/inference \
  -H "Content-Type: multipart/form-data" \
  -F file="@/path/to/segment.wav" \
  -F response_format="json" \
  -F language="auto"
```

## voice-agent `.env`

```bash
ASR_BACKEND=whisper_cpp
WHISPER_CPP_URL=http://127.0.0.1:8080
WHISPER_CPP_LANGUAGE=auto
WHISPER_CPP_MODEL_PATH=/Users/dhananjayarya/Whispr/whisper.cpp/models/ggml-medium.bin
```

Then start the bot: `python3 scripts/start_bot.py`

## Helper scripts

```bash
# start server (uses WHISPER_CPP_* from .env when set)
python3 scripts/start_whisper_server.py

# ping + optional WAV
PYTHONPATH=src .venv/bin/python scripts/test_whisper_cpp.py
```
