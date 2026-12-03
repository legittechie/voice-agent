"""Transport selection and audio sample-rate configuration (Track C)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal

TransportName = Literal["webrtc", "plivo"]

DEFAULT_WEBRTC_SAMPLE_RATE = 16000
DEFAULT_PLIVO_SAMPLE_RATE = 8000


def transport_mode() -> TransportName:
    # ENABLE_PLIVO=0 forces webrtc even if TRANSPORT was left as plivo.
    enable_plivo = (os.getenv("ENABLE_PLIVO") or "").strip().lower()
    if enable_plivo in ("0", "false", "no", "off"):
        return "webrtc"
    if enable_plivo in ("1", "true", "yes", "on"):
        return "plivo"
    raw = (os.getenv("TRANSPORT") or "webrtc").strip().lower()
    if raw in ("plivo", "phone", "telephony"):
        return "plivo"
    return "webrtc"


def plivo_enabled() -> bool:
    return transport_mode() == "plivo"


@dataclass(frozen=True)
class SessionAudioConfig:
    in_sample_rate: int
    out_sample_rate: int
    transport: TransportName


def resolve_audio_config(*, transport: TransportName | None = None) -> SessionAudioConfig:
    """Resolve pipeline sample rates.

    Plivo adapter always forces 8 kHz (μ-law PSTN). WebRTC defaults to 16 kHz
    unless AUDIO_IN_SAMPLE_RATE / AUDIO_OUT_SAMPLE_RATE override.
    """
    mode = transport or transport_mode()
    if mode == "plivo":
        return SessionAudioConfig(
            in_sample_rate=DEFAULT_PLIVO_SAMPLE_RATE,
            out_sample_rate=DEFAULT_PLIVO_SAMPLE_RATE,
            transport="plivo",
        )
    in_sr = int(
        os.getenv("AUDIO_IN_SAMPLE_RATE", str(DEFAULT_WEBRTC_SAMPLE_RATE)) or DEFAULT_WEBRTC_SAMPLE_RATE
    )
    out_sr = int(
        os.getenv("AUDIO_OUT_SAMPLE_RATE", str(DEFAULT_WEBRTC_SAMPLE_RATE))
        or DEFAULT_WEBRTC_SAMPLE_RATE
    )
    return SessionAudioConfig(
        in_sample_rate=max(8000, in_sr),
        out_sample_rate=max(8000, out_sr),
        transport="webrtc",
    )


@dataclass
class SessionMetadata:
    """Transport-agnostic session bind (addendum start_session contract)."""

    session_id: str
    transport: TransportName
    kb_id: str = ""
    agent_id: str = ""
    tenant_id: str = ""
    user_id: str = ""
    caller_from: str = ""
    audio: SessionAudioConfig | None = None

    def resolved_audio(self) -> SessionAudioConfig:
        return self.audio or resolve_audio_config(transport=self.transport)
