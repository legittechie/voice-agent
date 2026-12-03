"""In-memory live transcript rings for the WebRTC test client."""

from __future__ import annotations

import threading
from collections import defaultdict, deque
from typing import Any

_LOCK = threading.Lock()
_BUFFERS: dict[str, deque[dict[str, Any]]] = defaultdict(lambda: deque(maxlen=200))
_SEQ: dict[str, int] = defaultdict(int)


def append_transcript(session_id: str, role: str, text: str) -> None:
    sid = (session_id or "").strip()
    if not sid or not text:
        return
    with _LOCK:
        _SEQ[sid] += 1
        _BUFFERS[sid].append(
            {"seq": _SEQ[sid], "role": role, "text": text.strip()}
        )


def get_transcripts(session_id: str, after_seq: int = 0) -> list[dict[str, Any]]:
    sid = (session_id or "").strip()
    if not sid:
        return []
    with _LOCK:
        return [row for row in list(_BUFFERS.get(sid, ())) if int(row["seq"]) > after_seq]


def clear_transcript(session_id: str) -> None:
    sid = (session_id or "").strip()
    if not sid:
        return
    with _LOCK:
        _BUFFERS.pop(sid, None)
        _SEQ.pop(sid, None)
