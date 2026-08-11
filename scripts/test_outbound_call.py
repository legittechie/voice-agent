#!/usr/bin/env python3
"""Place an outbound Plivo call that answers on this project's Answer URL.

Use this when inbound DID fails to reach Plivo so you can still exercise Phase 1
echo/VAD. The destination phone receives the call; Plivo hits
https://<PUBLIC_WS_HOST>/ for XML → WebSocket stream.

  PLIVO_TEST_MOBILE=+91XXXXXXXXXX python scripts/test_outbound_call.py
"""

from __future__ import annotations

import json
import os
import ssl
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import certifi
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]


def _digits(raw: str) -> str:
    return "".join(ch for ch in raw if ch.isdigit())


def main() -> int:
    load_dotenv(ROOT / ".env", override=True)
    auth_id = os.environ.get("PLIVO_AUTH_ID", "").strip()
    auth_token = os.environ.get("PLIVO_AUTH_TOKEN", "").strip()
    frm = _digits(os.environ.get("PLIVO_PHONE_NUMBER", ""))
    to = _digits(
        os.environ.get("PLIVO_TEST_MOBILE", "")
        or (sys.argv[1] if len(sys.argv) > 1 else "")
    )
    host = os.environ.get("PUBLIC_WS_HOST", "").strip()
    for prefix in ("https://", "http://", "wss://", "ws://"):
        if host.startswith(prefix):
            host = host[len(prefix) :]
    host = host.rstrip("/")

    if not all([auth_id, auth_token, frm, to, host]):
        print(
            "Need PLIVO_AUTH_ID, PLIVO_AUTH_TOKEN, PLIVO_PHONE_NUMBER, "
            "PUBLIC_WS_HOST, and PLIVO_TEST_MOBILE (or pass mobile as argv).",
            file=sys.stderr,
        )
        return 1

    answer_url = f"https://{host}/"
    ctx = ssl.create_default_context(cafile=certifi.where())
    url = f"https://api.plivo.com/v1/Account/{auth_id}/Call/"
    data = urllib.parse.urlencode(
        {
            "from": frm,
            "to": to,
            "answer_url": answer_url,
            "answer_method": "POST",
        }
    ).encode()
    req = urllib.request.Request(
        url,
        data=data,
        method="POST",
        headers={
            "Content-Type": "application/x-www-form-urlencoded",
            "User-Agent": "voice-agent-outbound-test/0.1",
        },
    )
    pw = urllib.request.HTTPPasswordMgrWithDefaultRealm()
    pw.add_password(None, "https://api.plivo.com/v1/Account", auth_id, auth_token)
    opener = urllib.request.build_opener(
        urllib.request.HTTPSHandler(context=ctx),
        urllib.request.HTTPBasicAuthHandler(pw),
    )

    try:
        with opener.open(req, timeout=30) as resp:
            body = json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")[:500]
        print(f"error: HTTP {exc.code}: {detail}", file=sys.stderr)
        return 1

    print(
        json.dumps(
            {
                "status": "queued",
                "from": frm,
                "to": to,
                "answer_url": answer_url,
                "request_uuid": body.get("request_uuid"),
                "message": body.get("message"),
                "next": "Answer the phone; bot logs should show inbound_call + echo/VAD.",
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
