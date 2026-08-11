"""Local settings concierge — collect Plivo values, hook number, run checks.

Does NOT require credentials to start (unlike xml_server).

  python -m voice_agent.setup_app
  open http://127.0.0.1:7861/setup
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from loguru import logger

from voice_agent.settings import ENV_PATH, load_settings, save_settings, validate_phone

load_dotenv(ENV_PATH if ENV_PATH.exists() else None, override=True)

SETUP_PORT = int(os.getenv("SETUP_PORT", "7861"))

app = FastAPI(title="Voice Agent Setup", docs_url=None, redoc_url=None)


def _page(body: str, *, title: str = "Voice Agent Setup") -> HTMLResponse:
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{title}</title>
  <style>
    :root {{
      --bg: #0f1419;
      --card: #1a222c;
      --text: #e7eef7;
      --muted: #9aa8b5;
      --accent: #3d9cf0;
      --ok: #3ecf8e;
      --warn: #f0b429;
      --bad: #f07178;
      --border: #2a3542;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0; font-family: "IBM Plex Sans", ui-sans-serif, system-ui, sans-serif;
      background: radial-gradient(1200px 600px at 10% -10%, #1b2a3a, var(--bg));
      color: var(--text); min-height: 100vh; padding: 2rem 1rem 4rem;
    }}
    main {{ max-width: 720px; margin: 0 auto; }}
    h1 {{ font-size: 1.6rem; margin: 0 0 0.35rem; letter-spacing: -0.02em; }}
    .sub {{ color: var(--muted); margin-bottom: 1.5rem; line-height: 1.45; }}
    .card {{
      background: var(--card); border: 1px solid var(--border);
      border-radius: 14px; padding: 1.25rem 1.35rem; margin-bottom: 1rem;
    }}
    label {{ display: block; font-size: 0.85rem; color: var(--muted); margin: 0.85rem 0 0.35rem; }}
    input {{
      width: 100%; padding: 0.7rem 0.8rem; border-radius: 10px;
      border: 1px solid var(--border); background: #101820; color: var(--text);
      font: inherit;
    }}
    input:focus {{ outline: 2px solid color-mix(in srgb, var(--accent) 55%, transparent); }}
    .row {{ display: flex; gap: 0.6rem; flex-wrap: wrap; margin-top: 1.1rem; }}
    button, .btn {{
      appearance: none; border: 0; border-radius: 999px; padding: 0.65rem 1.1rem;
      font: inherit; font-weight: 600; cursor: pointer; text-decoration: none;
      display: inline-flex; align-items: center; gap: 0.35rem;
      background: var(--accent); color: #041018;
    }}
    button.secondary, .btn.secondary {{ background: #2a3542; color: var(--text); }}
    button.danger {{ background: var(--bad); color: #1a0508; }}
    .flash {{
      border-radius: 10px; padding: 0.75rem 0.9rem; margin-bottom: 1rem;
      border: 1px solid var(--border); white-space: pre-wrap; font-size: 0.92rem;
    }}
    .flash.ok {{ background: color-mix(in srgb, var(--ok) 18%, transparent); }}
    .flash.err {{ background: color-mix(in srgb, var(--bad) 18%, transparent); }}
    .flash.info {{ background: color-mix(in srgb, var(--accent) 14%, transparent); }}
    .status {{ display: grid; gap: 0.45rem; }}
    .status div {{
      display: flex; justify-content: space-between; gap: 1rem;
      font-size: 0.92rem; border-bottom: 1px solid var(--border); padding: 0.35rem 0;
    }}
    .pill {{
      font-size: 0.75rem; font-weight: 700; padding: 0.15rem 0.55rem;
      border-radius: 999px; background: #2a3542;
    }}
    .pill.ok {{ background: color-mix(in srgb, var(--ok) 35%, #2a3542); }}
    .pill.bad {{ background: color-mix(in srgb, var(--bad) 35%, #2a3542); }}
    code {{ font-family: "IBM Plex Mono", ui-monospace, monospace; font-size: 0.86em; }}
    ol {{ color: var(--muted); line-height: 1.5; padding-left: 1.2rem; }}
  </style>
</head>
<body>
  <main>
    <h1>Phase 1 settings + hook</h1>
    <p class="sub">
      Enter Plivo credentials and your existing number, set the public tunnel host,
      then hook the number to this project and run automatable concierge checks.
    </p>
    {body}
  </main>
</body>
</html>"""
    return HTMLResponse(html)


@app.get("/")
async def root():
    return RedirectResponse("/setup")


@app.get("/setup", response_class=HTMLResponse)
async def setup_get(request: Request):
    s = load_settings()
    flash = request.query_params.get("msg", "")
    kind = request.query_params.get("kind", "info")
    flash_html = f'<div class="flash {kind}">{flash}</div>' if flash else ""

    missing = s.missing()
    status_rows = []
    for key, label in [
        ("PLIVO_AUTH_ID", "Auth ID"),
        ("PLIVO_AUTH_TOKEN", "Auth Token"),
        ("PLIVO_PHONE_NUMBER", "Phone number"),
        ("PUBLIC_WS_HOST", "Public tunnel host"),
    ]:
        ok = key not in missing
        status_rows.append(
            f"<div><span>{label}</span>"
            f"<span class='pill {'ok' if ok else 'bad'}'>{'set' if ok else 'missing'}</span></div>"
        )

    masked = s.masked()
    body = f"""
    {flash_html}
    <div class="card">
      <strong>Readiness</strong>
      <div class="status" style="margin-top:0.6rem">{''.join(status_rows)}</div>
      <p class="sub" style="margin:0.8rem 0 0">
        Saved file: <code>{ENV_PATH}</code>
      </p>
    </div>

    <form class="card" method="post" action="/setup/save">
      <strong>Required values</strong>
      <label>PLIVO_AUTH_ID</label>
      <input name="plivo_auth_id" value="{s.plivo_auth_id}" placeholder="from Plivo console" autocomplete="off" />

      <label>PLIVO_AUTH_TOKEN (leave blank to keep existing)</label>
      <input name="plivo_auth_token" type="password" value="" placeholder="{'•••• saved' if s.plivo_auth_token else 'from Plivo console'}" autocomplete="off" />

      <label>PLIVO_PHONE_NUMBER</label>
      <input name="plivo_phone_number" value="{s.plivo_phone_number}" placeholder="+91XXXXXXXXXX" autocomplete="off" />

      <label>PUBLIC_WS_HOST (ngrok / tunnel host, no https://)</label>
      <input name="public_ws_host" value="{s.public_ws_host}" placeholder="abcd.ngrok-free.app" autocomplete="off" />

      <label>PLIVO_APP_NAME</label>
      <input name="plivo_app_name" value="{s.plivo_app_name}" />

      <div class="row">
        <button type="submit">Save settings</button>
        <a class="btn secondary" href="/setup/status">Refresh status</a>
      </div>
    </form>

    <div class="card">
      <strong>Actions</strong>
      <p class="sub">Order: save settings → start tunnel → hook number → start bot → dial → verify.</p>
      <div class="row">
        <form method="post" action="/setup/hook"><button type="submit">Hook Plivo number</button></form>
        <form method="post" action="/setup/verify"><button class="secondary" type="submit">Run automatable checks</button></form>
      </div>
      <ol>
        <li>Save Auth ID, Token, phone number here.</li>
        <li>Start a tunnel to bot port <code>7860</code> (e.g. <code>ngrok http 7860</code>) and paste the host above.</li>
        <li>Click <em>Hook Plivo number</em>.</li>
        <li>Start the bot with <code>python3 scripts/start_bot.py</code> (not system <code>python3 -m voice_agent…</code> — that hits ModuleNotFoundError).</li>
        <li>Dial the number; use Phase 2a Verification Concierge for ASR/PSTN criteria.</li>
      </ol>
      <p class="sub">Current masked token: <code>{masked['PLIVO_AUTH_TOKEN'] or '(empty)'}</code></p>
    </div>
    """
    return _page(body)


@app.get("/setup/status")
async def setup_status():
    return RedirectResponse("/setup")


@app.post("/setup/save")
async def setup_save(
    plivo_auth_id: str = Form(""),
    plivo_auth_token: str = Form(""),
    plivo_phone_number: str = Form(""),
    public_ws_host: str = Form(""),
    plivo_app_name: str = Form("voice-agent-phase1"),
):
    phone_err = validate_phone(plivo_phone_number) if plivo_phone_number.strip() else None
    if phone_err:
        return RedirectResponse(
            f"/setup?kind=err&msg={phone_err}",
            status_code=303,
        )

    save_settings(
        {
            "PLIVO_AUTH_ID": plivo_auth_id,
            "PLIVO_AUTH_TOKEN": plivo_auth_token,
            "PLIVO_PHONE_NUMBER": plivo_phone_number,
            "PUBLIC_WS_HOST": public_ws_host,
            "PLIVO_APP_NAME": plivo_app_name or "voice-agent-phase1",
            "ENV": "local",
        }
    )
    s = load_settings()
    missing = s.missing()
    if missing:
        msg = f"Saved to .env. Still missing: {', '.join(missing)}"
        kind = "info"
    else:
        msg = "All required settings saved. Next: Hook Plivo number (tunnel host must be reachable)."
        kind = "ok"
    from urllib.parse import quote

    return RedirectResponse(f"/setup?kind={kind}&msg={quote(msg)}", status_code=303)


@app.post("/setup/hook")
async def setup_hook():
    from urllib.parse import quote

    s = load_settings()
    if not s.ready_for_hook():
        msg = f"Cannot hook — missing {', '.join(s.missing())}"
        return RedirectResponse(f"/setup?kind=err&msg={quote(msg)}", status_code=303)

    # Ensure child process sees latest .env
    load_dotenv(ENV_PATH, override=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1]) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "voice_agent.hook_plivo"],
            cwd=str(Path(__file__).resolve().parents[2]),
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    except Exception as exc:  # noqa: BLE001
        return RedirectResponse(
            f"/setup?kind=err&msg={quote(f'Hook failed to launch: {exc}')}",
            status_code=303,
        )

    out = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
    out = out.strip() or f"exit={proc.returncode}"
    kind = "ok" if proc.returncode == 0 else "err"
    # Keep flash readable
    if len(out) > 1200:
        out = out[:1200] + "…"
    return RedirectResponse(f"/setup?kind={kind}&msg={quote(out)}", status_code=303)


@app.post("/setup/verify")
async def setup_verify():
    from urllib.parse import quote

    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1]) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    proc = subprocess.run(
        [sys.executable, "-m", "voice_agent.verify_phase3"],
        cwd=str(Path(__file__).resolve().parents[2]),
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    out = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
    out = out.strip() or f"exit={proc.returncode}"
    kind = "ok" if proc.returncode == 0 else "err"
    if len(out) > 1600:
        out = out[:1600] + "…"
    return RedirectResponse(f"/setup?kind={kind}&msg={quote(out)}", status_code=303)


@app.get("/api/settings")
async def api_settings():
    s = load_settings()
    return JSONResponse(
        {
            "path": str(ENV_PATH),
            "missing": s.missing(),
            "ready_for_hook": s.ready_for_hook(),
            "ready_for_server": s.ready_for_server(),
            "masked": s.masked(),
        }
    )


def main() -> None:
    logger.info("setup UI on http://127.0.0.1:{} /setup  (.env → {})", SETUP_PORT, ENV_PATH)
    uvicorn.run(
        "voice_agent.setup_app:app",
        host="127.0.0.1",
        port=SETUP_PORT,
        reload=False,
    )


if __name__ == "__main__":
    main()
