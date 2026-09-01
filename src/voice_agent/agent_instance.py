"""Agent instance config — one framework, many domain copilots.

Each instance points at ``flow_id`` + ``kb_id`` (+ persona / lang / TTS).
Load via ``AGENT_INSTANCE=patika_schemes`` or ``AGENT_CONFIG_PATH=...``.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from loguru import logger

from voice_agent.settings import PROJECT_ROOT

DEFAULT_AGENTS_DIR = PROJECT_ROOT / "data" / "agents"
DEFAULT_INSTANCE_ID = "patika_schemes"


@dataclass(frozen=True)
class AgentInstance:
    id: str
    agent_name: str
    agent_name_hi: str
    flow_id: str
    kb_id: str
    lang_default: str = "hi"
    tts_voice_hi: str = "hf_alpha"
    tts_voice_en: str = "af_heart"
    raw: dict[str, Any] | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "agent_name": self.agent_name,
            "agent_name_hi": self.agent_name_hi,
            "flow_id": self.flow_id,
            "kb_id": self.kb_id,
            "lang_default": self.lang_default,
            "tts_voice_hi": self.tts_voice_hi,
            "tts_voice_en": self.tts_voice_en,
        }


_cached: AgentInstance | None = None


def agents_dir() -> Path:
    raw = os.getenv("AGENTS_DIR", "").strip()
    if raw:
        return Path(raw).expanduser()
    return DEFAULT_AGENTS_DIR


def _config_path() -> Path | None:
    override = os.getenv("AGENT_CONFIG_PATH", "").strip()
    if override:
        return Path(override).expanduser()
    instance = os.getenv("AGENT_INSTANCE", DEFAULT_INSTANCE_ID).strip() or DEFAULT_INSTANCE_ID
    path = agents_dir() / f"{instance}.json"
    return path


def load_agent_instance(*, path: Path | None = None, refresh: bool = False) -> AgentInstance:
    """Load active agent instance (cached)."""
    global _cached
    if _cached is not None and not refresh and path is None:
        return _cached

    cfg_path = path or _config_path()
    if cfg_path is None or not cfg_path.is_file():
        # Hardcoded fallback — schemes education instance.
        inst = AgentInstance(
            id=DEFAULT_INSTANCE_ID,
            agent_name=os.getenv("AGENT_NAME", "Patika").strip() or "Patika",
            agent_name_hi=os.getenv("AGENT_NAME_HI", "पतिका").strip() or "पतिका",
            flow_id="patika_schemes_v1",
            kb_id=os.getenv("DEFAULT_KB_ID", "schemes_v1").strip() or "schemes_v1",
            lang_default=os.getenv("LANG_DEFAULT", "hi").strip() or "hi",
            tts_voice_hi=os.getenv("KOKORO_VOICE_HI", "hf_alpha").strip() or "hf_alpha",
            tts_voice_en=os.getenv("KOKORO_VOICE_EN", "af_heart").strip() or "af_heart",
        )
        logger.warning(
            "agent_instance_fallback id={} (config missing at {})",
            inst.id,
            cfg_path,
        )
        _cached = inst
        return inst

    data = json.loads(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise RuntimeError(f"Agent config must be object: {cfg_path}")
    inst = AgentInstance(
        id=str(data.get("id") or cfg_path.stem).strip(),
        agent_name=str(data.get("agent_name") or "Patika").strip(),
        agent_name_hi=str(data.get("agent_name_hi") or "पतिका").strip(),
        flow_id=str(data.get("flow_id") or "").strip(),
        kb_id=str(data.get("kb_id") or "").strip(),
        lang_default=str(data.get("lang_default") or "hi").strip().lower() or "hi",
        tts_voice_hi=str(data.get("tts_voice_hi") or "hf_alpha").strip(),
        tts_voice_en=str(data.get("tts_voice_en") or "af_heart").strip(),
        raw=data,
    )
    if not inst.flow_id or not inst.kb_id:
        raise RuntimeError(f"Agent config requires flow_id and kb_id: {cfg_path}")
    logger.info(
        "agent_instance_loaded id={} flow_id={} kb_id={} path={}",
        inst.id,
        inst.flow_id,
        inst.kb_id,
        cfg_path,
    )
    _cached = inst
    return inst


def apply_agent_instance_env(inst: AgentInstance | None = None) -> AgentInstance:
    """Push persona / TTS / lang defaults into process env (non-destructive overlay)."""
    agent = inst or load_agent_instance()
    os.environ.setdefault("AGENT_NAME", agent.agent_name)
    os.environ.setdefault("AGENT_NAME_HI", agent.agent_name_hi)
    os.environ.setdefault("LANG_DEFAULT", agent.lang_default)
    os.environ.setdefault("DEFAULT_KB_ID", agent.kb_id)
    os.environ.setdefault("KOKORO_VOICE_HI", agent.tts_voice_hi)
    os.environ.setdefault("KOKORO_VOICE_EN", agent.tts_voice_en)
    return agent


def flow_engine_enabled() -> bool:
    raw = os.getenv("FLOW_ENGINE", "1").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return False
    if raw in ("1", "true", "yes", "on"):
        return True
    return True
