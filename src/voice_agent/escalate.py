"""Stage B escalate stub + Stage D live transfer when HELPLINE_TRANSFER_NUMBER set."""

from __future__ import annotations

import os
from typing import Any

from loguru import logger


def helpline_transfer_number() -> str:
    return os.getenv("HELPLINE_TRANSFER_NUMBER", "").strip()


def escalation_speak_line() -> str:
    return (
        os.getenv(
            "ESCALATION_SPEAK_LINE",
            "Main aapko ab ek vyakti se jod raha hoon. Please hold.",
        ).strip()
        or "Main aapko ab ek vyakti se jod raha hoon. Please hold."
    )


def try_live_transfer(call_id: str) -> dict[str, Any]:
    """Escalate path: speak-line always; live Plivo transfer when DID + deps ready.

    Never raises into the call path. Until HELPLINE_TRANSFER_NUMBER is set, status=stub.
    """
    dest = helpline_transfer_number()
    speak = escalation_speak_line()
    if not dest:
        logger.info(
            "escalate_stub call_id={} reason=no_helpline_did speak={!r}",
            call_id,
            speak[:80],
        )
        return {"status": "stub", "reason": "no_helpline_did", "speak": speak}

    auth_id = os.getenv("PLIVO_AUTH_ID", "").strip()
    auth_token = os.getenv("PLIVO_AUTH_TOKEN", "").strip()
    if not auth_id or not auth_token:
        logger.warning("escalate_transfer_blocked call_id={} reason=missing_plivo_creds", call_id)
        return {"status": "error", "reason": "missing_plivo_creds", "speak": speak, "dest": dest}

    # Live transfer wiring is telephony-ops dependent (Answer XML / Transfer API).
    # Log clearly for Stage D go/no-go; do not invent a broken API call.
    logger.info(
        "escalate_transfer_ready call_id={} dest={} "
        "(ops: wire Plivo Transfer/Dial to staffed DID)",
        call_id,
        dest,
    )
    return {
        "status": "transfer_ready",
        "dest": dest,
        "speak": speak,
        "note": "Configure Plivo Transfer toward HELPLINE_TRANSFER_NUMBER in ops",
    }
