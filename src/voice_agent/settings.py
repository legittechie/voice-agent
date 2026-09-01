"""Load / validate / persist project settings into `.env`."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# Project root: .../voice-agent (parent of src/)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_PATH = PROJECT_ROOT / ".env"

REQUIRED_KEYS = (
    "PLIVO_AUTH_ID",
    "PLIVO_AUTH_TOKEN",
    "PLIVO_PHONE_NUMBER",
    "PUBLIC_WS_HOST",
)

SECRET_KEEP_IF_EMPTY = (
    "PLIVO_AUTH_TOKEN",
    "PLIVO_AUTH_ID",
    "GROQ_API_KEY",
)

OPTIONAL_DEFAULTS = {
    "ENV": "local",
    "PLIVO_APP_NAME": "voice-agent-phase1",
    # Spoken persona (+ Pipecat Cloud agent id when ENV=production)
    "AGENT_NAME": "Patika",
    "AGENT_NAME_HI": "पतिका",
    "AGENT_INSTANCE": "patika_schemes",
    "FLOW_ENGINE": "1",
    "DEFAULT_KB_ID": "schemes_v1",
    "HOST": "0.0.0.0",
    "PORT": "7860",
    "LOGURU_LEVEL": "INFO",
    "PIPECAT_CLOUD_REGION": "ap-south",
    "ASR_BACKEND": "whisper_cpp",
    "WHISPER_CPP_URL": "http://127.0.0.1:8080",
    "WHISPER_CPP_LANGUAGE": "auto",
    "WHISPER_CPP_TIMEOUT_S": "60",
    "WHISPER_CPP_ROOT": "/Users/dhananjayarya/Whispr/whisper.cpp",
    "WHISPER_CPP_MODEL_PATH": "/Users/dhananjayarya/Whispr/whisper.cpp/models/ggml-medium.bin",
    "LLM_BACKEND": "groq",
    "GROQ_MODEL": "llama-3.1-8b-instant",
    "GROQ_MAX_TOKENS": "128",
    "GROQ_REASONING_EFFORT": "low",
    "GROQ_TEMPERATURE": "0.4",
    "TTS_BACKEND": "kokoro",
    # Kokoro IDs: [lang][f|m]_name — hf_alpha = Hindi female, af_heart = American female
    "KOKORO_VOICE_HI": "hf_alpha",
    "KOKORO_VOICE_EN": "af_heart",
    "TTS_SPEED": "1.25",
    "TTS_NORMALIZE_ROMAN_HI": "1",
    "TTS_SCRIPT_SPLIT": "0",
    "LANG_DEFAULT": "hi",
    "LANG_EN_STREAK": "2",
    "LANG_HI_STREAK": "1",
    "KOKORO_LANG_HI": "hi",
    "KOKORO_LANG_EN": "en-us",
    # Phase 5 memory
    "QDRANT_URL": "http://127.0.0.1:6333",
    "REDIS_URL": "redis://127.0.0.1:6379/0",
    "MEMORY_FAQ_COLLECTION": "voice_faq",
    "MEMORY_FAQ_EMBED_MODEL": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    "MEMORY_MEM0_COLLECTION": "voice_mem0",
    "MEMORY_SESSION_TTL_S": "86400",
    "MEMORY_RETENTION_DAYS": "30",
    "MEMORY_CONTEXT_TOP_K": "5",
    "MEMORY_CONTEXT_MAX_CHARS": "800",
    "MEMORY_FAQ_REBUILD": "0",
    "MEMORY_FAQ_SCORE_THRESHOLD": "0.55",
    "MEMORY_FAQ_GATE_HIGH": "0.55",
    "MEMORY_FAQ_GATE_LOW": "0.35",
    "MEMORY_FAQ_LEX_FLOOR": "0.18",
    "MEMORY_FAQ_SEM_ONLY_HIGH": "0.78",
    "MEMORY_FAQ_BM25_NORM_K": "2.0",
    "MEMORY_FAQ_RERANK_CAP": "20",
    "MEMORY_FAQ_CACHE_SIM": "0.92",
    "MEMORY_FAQ_CACHE_TTL_S": "86400",
    "MEMORY_MEM0_INFER": "0",
    "MEMORY_BACKEND": "qdrant+mem0",
    "MEMORY_CONFIRM_BATCH_SIZE": "3",
    "MEMORY_FALLBACK_THRESHOLD": "3",
    "MEMORY_RETENTION_DAYS_CHURNED": "30",
    "MEMORY_RETENTION_DAYS_NEVER_ONBOARDED": "7",
    "HELPLINE_TRANSFER_NUMBER": "",
    "ESCALATION_SPEAK_LINE": "मैं आपको अब एक व्यक्ति से जोड़ रही हूँ। Please hold.",
    "ASR_SOFT_TIMEOUT_S": "8",
    "PROTOTYPE_FILLER_PHRASE": "एक सेकंड, मैं सुन रही हूँ।",
    "FAQ_LOOKUP_FILLER_PHRASE_HI": "एक सेकंड, मैं दस्तावेज़ देख रही हूँ।",
    "FAQ_LOOKUP_FILLER_PHRASE_EN": "One second, let me check that.",
    # Barge-in three-way gate (Track A latency addendum)
    "BARGE_IN_MIN_DURATION_MS": "450",
    "BARGE_IN_MIN_WORDS": "2",
    "BARGE_IN_NOISE_LEXICON": "um,uh,hmm,ah,oh,bye,mm",
    "BARGE_IN_CHECK_IN_PHRASE": (
        "Excuse me, are you trying to speak something? "
        "क्या आप कुछ कहना चाहते थे?"
    ),
}

# Ordered groups for readable .env writes (all OPTIONAL_DEFAULTS keys covered).
_ENV_WRITE_GROUPS: list[list[str]] = [
    ["PLIVO_AUTH_ID", "PLIVO_AUTH_TOKEN", "PLIVO_PHONE_NUMBER", "PLIVO_APP_NAME"],
    ["ENV", "PUBLIC_WS_HOST", "AGENT_NAME", "AGENT_NAME_HI", "AGENT_INSTANCE", "ORGANIZATION_NAME", "FLOW_ENGINE", "DEFAULT_KB_ID"],
    ["HOST", "PORT", "LOGURU_LEVEL", "PIPECAT_CLOUD_REGION"],
    [
        "ASR_BACKEND",
        "WHISPER_CPP_URL",
        "WHISPER_CPP_LANGUAGE",
        "WHISPER_CPP_TIMEOUT_S",
        "WHISPER_CPP_ROOT",
        "WHISPER_CPP_MODEL_PATH",
    ],
    [
        "LLM_BACKEND",
        "GROQ_MODEL",
        "GROQ_API_KEY",
        "GROQ_MAX_TOKENS",
        "GROQ_REASONING_EFFORT",
        "GROQ_TEMPERATURE",
    ],
    [
        "TTS_BACKEND",
        "KOKORO_VOICE_HI",
        "KOKORO_VOICE_EN",
        "KOKORO_LANG_HI",
        "KOKORO_LANG_EN",
        "TTS_SPEED",
        "TTS_NORMALIZE_ROMAN_HI",
        "TTS_SCRIPT_SPLIT",
        "LANG_DEFAULT",
        "LANG_EN_STREAK",
        "LANG_HI_STREAK",
    ],
    [
        "MEMORY_BACKEND",
        "QDRANT_URL",
        "REDIS_URL",
        "MEMORY_FAQ_COLLECTION",
        "MEMORY_FAQ_EMBED_MODEL",
        "MEMORY_MEM0_COLLECTION",
        "MEMORY_SESSION_TTL_S",
        "MEMORY_RETENTION_DAYS",
        "MEMORY_CONTEXT_TOP_K",
        "MEMORY_CONTEXT_MAX_CHARS",
        "MEMORY_FAQ_REBUILD",
        "MEMORY_FAQ_SCORE_THRESHOLD",
        "MEMORY_FAQ_GATE_HIGH",
        "MEMORY_FAQ_GATE_LOW",
        "MEMORY_FAQ_LEX_FLOOR",
        "MEMORY_FAQ_SEM_ONLY_HIGH",
        "MEMORY_FAQ_BM25_NORM_K",
        "MEMORY_FAQ_RERANK_CAP",
        "MEMORY_FAQ_CACHE_SIM",
        "MEMORY_FAQ_CACHE_TTL_S",
        "MEMORY_MEM0_INFER",
        "MEMORY_CONFIRM_BATCH_SIZE",
        "MEMORY_FALLBACK_THRESHOLD",
        "MEMORY_RETENTION_DAYS_CHURNED",
        "MEMORY_RETENTION_DAYS_NEVER_ONBOARDED",
        "HELPLINE_TRANSFER_NUMBER",
        "ESCALATION_SPEAK_LINE",
        "ASR_SOFT_TIMEOUT_S",
        "PROTOTYPE_FILLER_PHRASE",
        "FAQ_LOOKUP_FILLER_PHRASE_HI",
        "FAQ_LOOKUP_FILLER_PHRASE_EN",
        "BARGE_IN_MIN_DURATION_MS",
        "BARGE_IN_MIN_WORDS",
        "BARGE_IN_NOISE_LEXICON",
        "BARGE_IN_CHECK_IN_PHRASE",
    ],
]


@dataclass
class Settings:
    plivo_auth_id: str = ""
    plivo_auth_token: str = ""
    plivo_phone_number: str = ""
    public_ws_host: str = ""
    plivo_app_name: str = "voice-agent-phase1"
    env: str = "local"
    host: str = "0.0.0.0"
    port: str = "7860"

    def missing(self) -> list[str]:
        missing: list[str] = []
        if not self.plivo_auth_id:
            missing.append("PLIVO_AUTH_ID")
        if not self.plivo_auth_token:
            missing.append("PLIVO_AUTH_TOKEN")
        if not self.plivo_phone_number:
            missing.append("PLIVO_PHONE_NUMBER")
        if not self.public_ws_host:
            missing.append("PUBLIC_WS_HOST")
        return missing

    def ready_for_hook(self) -> bool:
        return not self.missing()

    def ready_for_server(self) -> bool:
        return bool(self.plivo_auth_id and self.plivo_auth_token)

    def masked(self) -> dict[str, str]:
        def mask(value: str, keep: int = 4) -> str:
            if not value:
                return ""
            if len(value) <= keep:
                return "*" * len(value)
            return "*" * (len(value) - keep) + value[-keep:]

        return {
            "PLIVO_AUTH_ID": mask(self.plivo_auth_id),
            "PLIVO_AUTH_TOKEN": mask(self.plivo_auth_token),
            "PLIVO_PHONE_NUMBER": self.plivo_phone_number,
            "PUBLIC_WS_HOST": self.public_ws_host,
            "PLIVO_APP_NAME": self.plivo_app_name,
            "ENV": self.env,
            "HOST": self.host,
            "PORT": self.port,
        }


def _strip_host(host: str) -> str:
    host = host.strip()
    for prefix in ("https://", "http://", "wss://", "ws://"):
        if host.startswith(prefix):
            host = host[len(prefix) :]
    return host.rstrip("/")


def load_settings(env_path: Path | None = None) -> Settings:
    path = env_path or ENV_PATH
    if path.exists():
        load_dotenv(path, override=True)
    else:
        load_dotenv(override=True)

    return Settings(
        plivo_auth_id=os.getenv("PLIVO_AUTH_ID", "").strip(),
        plivo_auth_token=os.getenv("PLIVO_AUTH_TOKEN", "").strip(),
        plivo_phone_number=os.getenv("PLIVO_PHONE_NUMBER", "").strip(),
        public_ws_host=_strip_host(os.getenv("PUBLIC_WS_HOST", "")),
        plivo_app_name=os.getenv("PLIVO_APP_NAME", "voice-agent-phase1").strip()
        or "voice-agent-phase1",
        env=os.getenv("ENV", "local").strip() or "local",
        host=os.getenv("HOST", "0.0.0.0").strip() or "0.0.0.0",
        port=os.getenv("PORT", "7860").strip() or "7860",
    )


def _parse_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, _, value = stripped.partition("=")
        values[key.strip()] = value.strip().strip("'").strip('"')
    return values


def save_settings(
    updates: dict[str, str],
    *,
    env_path: Path | None = None,
) -> Settings:
    """Merge updates into `.env`, preserving unrelated keys."""
    path = env_path or ENV_PATH
    existing = _parse_env_file(path)

    cleaned: dict[str, str] = {}
    for key, value in updates.items():
        if value is None:
            continue
        value = str(value).strip()
        if key == "PUBLIC_WS_HOST":
            value = _strip_host(value)
        if value == "" and key in SECRET_KEEP_IF_EMPTY:
            continue
        cleaned[key] = value

    merged = {**OPTIONAL_DEFAULTS, **existing, **cleaned}

    lines = [
        "# Voice agent local settings — generated/updated by /setup",
        "# Do not commit this file.",
        "",
    ]
    written: set[str] = set()
    for group in _ENV_WRITE_GROUPS:
        for key in group:
            lines.append(f"{key}={merged.get(key, '')}")
            written.add(key)
        lines.append("")

    # Preserve any extra keys (e.g. KOKORO_MODEL_PATH, PLIVO_TEST_MOBILE)
    for key in sorted(k for k in merged if k not in written):
        lines.append(f"{key}={merged.get(key, '')}")
        written.add(key)

    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    load_dotenv(path, override=True)
    return load_settings(path)


def validate_phone(number: str) -> str | None:
    digits = re.sub(r"\D", "", number or "")
    if len(digits) < 8:
        return "Phone number looks too short"
    return None
