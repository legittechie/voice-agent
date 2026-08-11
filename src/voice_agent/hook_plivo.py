"""Hook a Plivo phone number to this project's Answer URL (XML Application).

Creates or reuses a Plivo XML Application whose Answer URL is
https://<PUBLIC_WS_HOST>/, then assigns that application to PLIVO_PHONE_NUMBER.

Usage:
  1. Fill .env (see .env.example)
  2. Start ngrok → set PUBLIC_WS_HOST to the ngrok host (no scheme)
  3. python -m voice_agent.hook_plivo
"""

from __future__ import annotations

import json
import os
import ssl
import sys
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

import certifi
from dotenv import load_dotenv
from loguru import logger

load_dotenv(override=True)

PLIVO_API = "https://api.plivo.com/v1/Account"


class PlivoAPIError(RuntimeError):
    pass


def _ssl_context() -> ssl.SSLContext:
    """Use certifi CA bundle so macOS python.org installs verify HTTPS without
    running Install Certificates.command.
    """
    return ssl.create_default_context(cafile=certifi.where())


def _require(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(
            f"{name} is required. Add it to .env (see .env.example), then re-run."
        )
    return value


def _normalize_number(raw: str) -> str:
    """Plivo Number API path uses digits; keep leading country code, drop '+' / spaces."""
    digits = "".join(ch for ch in raw.strip() if ch.isdigit())
    if len(digits) < 8:
        raise RuntimeError(f"PLIVO_PHONE_NUMBER looks invalid: {raw!r}")
    return digits


def _public_https_base() -> str:
    host = os.getenv("PUBLIC_WS_HOST", "").strip()
    if not host:
        raise RuntimeError(
            "PUBLIC_WS_HOST is required for hooking. Start ngrok (ngrok http 7860), "
            "put the host in .env (e.g. abcd.ngrok-free.app), then re-run."
        )
    for prefix in ("https://", "http://", "wss://", "ws://"):
        if host.startswith(prefix):
            host = host[len(prefix) :]
    host = host.rstrip("/")
    return f"https://{host}"


def _request(
    method: str,
    path: str,
    auth_id: str,
    auth_token: str,
    data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    url = f"{PLIVO_API}/{auth_id}{path}"
    body = None
    headers = {"User-Agent": "voice-agent-hook/0.1"}
    if data is not None:
        body = urllib.parse.urlencode(data).encode("utf-8")
        headers["Content-Type"] = "application/x-www-form-urlencoded"

    req = urllib.request.Request(url, data=body, method=method, headers=headers)
    password_mgr = urllib.request.HTTPPasswordMgrWithDefaultRealm()
    password_mgr.add_password(None, PLIVO_API, auth_id, auth_token)
    https_handler = urllib.request.HTTPSHandler(context=_ssl_context())
    opener = urllib.request.build_opener(
        https_handler,
        urllib.request.HTTPBasicAuthHandler(password_mgr),
    )

    try:
        with opener.open(req, timeout=30) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise PlivoAPIError(f"{method} {path} → HTTP {exc.code}: {detail}") from exc


def list_applications(auth_id: str, auth_token: str) -> list[dict[str, Any]]:
    objects: list[dict[str, Any]] = []
    offset = 0
    while True:
        page = _request(
            "GET",
            f"/Application/?limit=20&offset={offset}",
            auth_id,
            auth_token,
        )
        batch = page.get("objects") or []
        objects.extend(batch)
        if len(batch) < 20:
            break
        offset += 20
    return objects


def find_app_by_name(
    apps: list[dict[str, Any]], name: str
) -> dict[str, Any] | None:
    for app in apps:
        if app.get("app_name") == name:
            return app
    return None


def create_application(
    auth_id: str,
    auth_token: str,
    *,
    app_name: str,
    answer_url: str,
) -> str:
    resp = _request(
        "POST",
        "/Application/",
        auth_id,
        auth_token,
        data={
            "app_name": app_name,
            "answer_url": answer_url,
            "answer_method": "POST",
            "hangup_url": answer_url,
            "hangup_method": "POST",
        },
    )
    app_id = resp.get("app_id")
    if not app_id:
        raise PlivoAPIError(f"Create Application missing app_id: {resp}")
    return str(app_id)


def update_application(
    auth_id: str,
    auth_token: str,
    app_id: str,
    *,
    answer_url: str,
) -> None:
    _request(
        "POST",
        f"/Application/{app_id}/",
        auth_id,
        auth_token,
        data={
            "answer_url": answer_url,
            "answer_method": "POST",
            "hangup_url": answer_url,
            "hangup_method": "POST",
        },
    )


def assign_number(
    auth_id: str,
    auth_token: str,
    number: str,
    app_id: str,
) -> dict[str, Any]:
    return _request(
        "POST",
        f"/Number/{number}/",
        auth_id,
        auth_token,
        data={"app_id": app_id},
    )


def get_number(auth_id: str, auth_token: str, number: str) -> dict[str, Any]:
    return _request("GET", f"/Number/{number}/", auth_id, auth_token)


def hook() -> None:
    auth_id = _require("PLIVO_AUTH_ID")
    auth_token = _require("PLIVO_AUTH_TOKEN")
    phone_raw = _require("PLIVO_PHONE_NUMBER")
    number = _normalize_number(phone_raw)
    app_name = os.getenv("PLIVO_APP_NAME", "voice-agent-phase1").strip() or "voice-agent-phase1"
    answer_url = f"{_public_https_base()}/"

    logger.info("hook_start number={} app_name={} answer_url={}", number, app_name, answer_url)

    apps = list_applications(auth_id, auth_token)
    existing = find_app_by_name(apps, app_name)

    if existing:
        app_id = str(existing["app_id"])
        logger.info("reusing_application app_id={} app_name={}", app_id, app_name)
        update_application(auth_id, auth_token, app_id, answer_url=answer_url)
        logger.info("updated_application answer_url={}", answer_url)
    else:
        app_id = create_application(
            auth_id, auth_token, app_name=app_name, answer_url=answer_url
        )
        logger.info("created_application app_id={} app_name={}", app_id, app_name)

    assign_number(auth_id, auth_token, number, app_id)
    logger.info("assigned_number number={} app_id={}", number, app_id)

    details = get_number(auth_id, auth_token, number)
    linked_app = details.get("app_id") or details.get("application")
    logger.info(
        "hook_ok number={} app_id={} verified_app_id={} number_alias={}",
        number,
        app_id,
        linked_app,
        details.get("alias") or details.get("number"),
    )
    print(
        "\n".join(
            [
                "",
                "Plivo number hooked to this project.",
                f"  Number:     +{number}" if not phone_raw.startswith("+") else f"  Number:     {phone_raw}",
                f"  App name:   {app_name}",
                f"  App id:     {app_id}",
                f"  Answer URL: {answer_url}",
                "",
                "Next: keep ngrok + `python -m voice_agent.xml_server` running, then dial the number.",
                "",
            ]
        )
    )


def main() -> None:
    try:
        hook()
    except (RuntimeError, PlivoAPIError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
