#!/usr/bin/env python3
"""Snapshot Plivo number app + recent calls (masks secrets)."""

from __future__ import annotations

import json
import os
import ssl
import urllib.parse
import urllib.request
from pathlib import Path

import certifi
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    load_dotenv(ROOT / ".env", override=True)
    auth_id = os.environ["PLIVO_AUTH_ID"].strip()
    auth_token = os.environ["PLIVO_AUTH_TOKEN"].strip()
    number = "".join(ch for ch in os.environ.get("PLIVO_PHONE_NUMBER", "") if ch.isdigit())
    ctx = ssl.create_default_context(cafile=certifi.where())

    def req(method: str, path: str, data: dict | None = None) -> dict:
        url = f"https://api.plivo.com/v1/Account/{auth_id}{path}"
        body = None
        headers = {"User-Agent": "voice-agent-check-inbound/0.1"}
        if data is not None:
            body = urllib.parse.urlencode(data).encode()
            headers["Content-Type"] = "application/x-www-form-urlencoded"
        request = urllib.request.Request(url, data=body, method=method, headers=headers)
        pw = urllib.request.HTTPPasswordMgrWithDefaultRealm()
        pw.add_password(None, "https://api.plivo.com/v1/Account", auth_id, auth_token)
        opener = urllib.request.build_opener(
            urllib.request.HTTPSHandler(context=ctx),
            urllib.request.HTTPBasicAuthHandler(pw),
        )
        with opener.open(request, timeout=30) as resp:
            raw = resp.read().decode()
            return json.loads(raw) if raw else {}

    num = req("GET", f"/Number/{number}/")
    app_uri = num.get("application") or ""
    calls = req("GET", "/Call/?limit=10")
    objects = calls.get("objects") or []
    print(
        json.dumps(
            {
                "number": number,
                "active": num.get("active"),
                "voice_enabled": num.get("voice_enabled"),
                "application": app_uri,
                "recent_call_count": len(objects),
            },
            indent=2,
        )
    )
    if len(objects) == 0:
        print(
            "NOTE: Plivo has 0 recent calls. If you just dialed and heard "
            "'could not be connected', the PSTN attempt likely never reached Plivo "
            "(wrong dial string / carrier / number routing) — not the bot Answer URL."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
