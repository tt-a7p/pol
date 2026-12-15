"""ASGI app: dashboard + JSON API + background tasks.

Security defaults (stricter than the original bot):
  * No DASHBOARD_PASSWORD -> every page except /health answers 503. Set ALLOW_NO_PASSWORD=true only for local testing.
  * POST actions need the header X-Requested-With (a browser would auto-send Basic credentials on a cross-site form post).
  * /health shows nothing sensitive.
"""
import asyncio
import base64
import json
import logging
import os
import secrets
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import httpx
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, PlainTextResponse, Response
from starlette.routing import Route

from pm_config import BUILD_TAG, CFG
from pm_engine import Engine
from pm_feeds import PriceStore, coinbase_loop, polybolt_loop
from pm_polymarket import PMClient
from pm_stats import risk_report
from pm_telegram import Telegram

log = logging.getLogger("web")
HTML = (Path(__file__).parent / "dashboard.html").read_text(encoding="utf-8")


class Runtime:
    def __init__(self, engine: Engine, tg: Optional[Telegram], store: PriceStore, pm: PMClient, background: bool = True):
        self.engine, self.tg, self.store, self.pm, self.background = engine, tg, store, pm, background
        self.tasks: list = []


def build_runtime(background: bool = True) -> Runtime:
    store = PriceStore(CFG.coins)
    pm = PMClient()
    tg = Telegram() if CFG.tg_on else None
    return Runtime(Engine(store, pm, tg), tg, store, pm, background)


# ----------------------------------------------------------------------------- auth
def _authorized(request: Request) -> bool:
    h = request.headers.get("authorization", "")
    if not h.lower().startswith("basic "):
        return False
    try:
        user_pass = base64.b64decode(h[6:]).decode("utf-8")
        pw = user_pass.split(":", 1)[1] if ":" in user_pass else ""
    except Exception:      # noqa: BLE001
        return False
    return secrets.compare_digest(pw.encode(), CFG.dashboard_password.encode())


def guard(request: Request, post: bool = False) -> Optional[Response]:
    if not CFG.dashboard_password:
        if CFG.allow_no_password:
            return None
        return PlainTextResponse("Дашборд вимкнено: задайте змінну DASHBOARD_PASSWORD у налаштуваннях Render.", status_code=503)
    if not _authorized(request):
        return Response("Потрібен пароль", status_code=401, headers={"WWW-Authenticate": 'Basic realm="pm-bot", charset="UTF-8"'})
    if post and request.headers.get("x-requested-with") != "pmbot":
        return PlainTextResponse("forbidden", status_code=403)
    return None


def _protected(fn, post: bool = False):
    async def wrapper(request: Request):
        bad = guard(request, post)
        return bad if bad is not None else await fn(request)
    return wrapper


# ----------------------------------------------------------------------------- routes
def make_app(rt: Optional[Runtime] = None) -> Starlette:
    rt = rt or build_runtime()
    E = rt.engine

    async def index(request: Request):
        return HTMLResponse(HTML)

    async def health(request: Request):
        s = rt.store.feed_problem()
        return JSONResponse({"ok": True, "build": BUILD_TAG, "uptime": int(time.time() - E.started), "feed_ok": not s})

    async def api_status(request: Request):
        return JSONResponse(E.status())

    async def api_signals(request: Request):
        return JSONResponse(E.recent(40))

    async def api_cells(request: Request):
        tfk = request.query_params.get("tf") or next(iter(CFG.tfs))
        return JSONResponse({"tf": tfk, "cells": E.calib.table(tfk), "calibration": E.calib.calibration(tfk)})

    async def api_filters(request: Request):
        return JSONResponse(E.filters_report())

    async def api_risk(request: Request):
        return JSONResponse(risk_report(list(E.wallet.closed), E.wallet.deposit))

    async def api_csv(request: Request):
        return Response(E.csv_history(), media_type="text/csv", headers={"Content-Disposition": "attachment; filename=signals.csv"})

    async def api_pause(request: Request):
        try:
            mins = max(1.0, min(float(request.query_params.get("min", "30")), 1440.0))
        except ValueError:
            mins = 30.0
        E.paused_until = time.time() + mins * 60
        E.dirty = True
        return JSONResponse({"paused_until": E.paused_until})

    async def api_resume(request: Request):
        E.paused_until = 0.0
        E.coin_pause.clear()
        E.dirty = True
        return JSONResponse({"paused_until": 0})

    routes = [
        Route("/", _protected(index)),
        Route("/health", health),
        Route("/api/status", _protected(api_status)),
        Route("/api/signals", _protected(api_signals)),
        Route("/api/cells", _protected(api_cells)),
        Route("/api/risk", _protected(api_risk)),
        Route("/api/filters", _protected(api_filters)),
        Route("/api/history.csv", _protected(api_csv)),
        Route("/api/pause", _protected(api_pause, post=True), methods=["POST"]),
        Route("/api/resume", _protected(api_resume, post=True), methods=["POST"]),
    ]

    @asynccontextmanager
    async def lifespan(app):
        if rt.background:
            await _start(rt)
        yield
        if rt.background:
            await _stop(rt)

    app = Starlette(routes=routes, lifespan=lifespan)
    app.state.rt = rt
    return app


# ----------------------------------------------------------------------------- background tasks
def _write_state(path: str, state: dict):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, separators=(",", ":"), default=str)
    os.replace(tmp, path)


async def _restore(rt: Runtime):
    best, src = None, ""
    try:
        if os.path.exists(CFG.state_file):
            with open(CFG.state_file, encoding="utf-8") as f:
                best, src = json.load(f), "file"
    except Exception as e:      # noqa: BLE001
        log.warning("state file unreadable: %r", e)
    if rt.tg is not None and CFG.state_backup:
        remote = await rt.tg.restore()
        if remote and (best is None or float(remote.get("saved", 0)) > float(best.get("saved", 0))):
            best, src = remote, "telegram"
    if best:
        rt.engine.load(best)
        log.info("state restored from %s: %d log records, balance %.2f", src, len(rt.engine.ledger.recs), rt.engine.wallet.balance)
        if rt.tg is not None:
            rt.engine.notify(f"♻️ Стан відновлено ({src}): {len(rt.engine.ledger.recs)} записів, баланс ${rt.engine.wallet.balance:.2f}")


async def _save_loop(rt: Runtime):
    last_backup = 0.0
    while True:
        await asyncio.sleep(20)
        E = rt.engine
        if not E.dirty:
            continue
        try:
            state = E.snapshot()
            await asyncio.to_thread(_write_state, CFG.state_file, state)
            E.dirty = False
            if rt.tg is not None and CFG.state_backup and time.time() - last_backup >= CFG.state_backup_sec:
                if await rt.tg.backup(state):
                    last_backup = time.time()
        except Exception as e:      # noqa: BLE001
            log.warning("save failed: %r", e)


async def _keepalive(rt: Runtime):
    """Render's free web service sleeps after ~15 min without traffic; a request to our own public URL keeps it awake."""
    if not CFG.render_url:
        return
    async with httpx.AsyncClient(timeout=10.0) as c:
        while True:
            await asyncio.sleep(240)
            try:
                await c.get(CFG.render_url + "/health")
            except Exception:      # noqa: BLE001
                pass


async def _start(rt: Runtime):
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if not CFG.dashboard_password and not CFG.allow_no_password:
        log.warning("DASHBOARD_PASSWORD is not set: the dashboard stays disabled (503) until you set it")
    # Safe credential diagnostics: never log credential contents or reversible values.
    for label, env_name, cfg_value in (
        ("api_key", CFG.pb_key_env, CFG.pb_key),
        ("api_secret", CFG.pb_secret_env, CFG.pb_secret),
        ("api_passphrase", CFG.pb_pass_env, CFG.pb_pass),
    ):
        log.info(
            "PolyBolt credential check: %s source=%s present=%s length=%d",
            label, env_name or "missing", bool(cfg_value), len(cfg_value),
        )
    log.info("PolyBolt credential set complete: %s", CFG.pb_on)
    if CFG.pb_make_keys:
        if CFG.pb_key_setup == "derived_from_private_key":
            log.info("PolyBolt CLOB credentials: derived successfully from wallet private key")
        elif CFG.pb_key_setup_error:
            log.error("PolyBolt automatic key derivation failed (%s); check wallet type, funder settings, and SDK/network access", CFG.pb_key_setup_error)
        elif not CFG.pb_private_key_present:
            log.error("MAKE_KEYS is enabled but POLYMARKET_PRIVATE_KEY is missing")
    if not CFG.pb_on:
        log.warning("POLYMARKET_API_* keys not set: using Coinbase only (not the settlement price; less accurate)")
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)      # the dashboard polls every 2 s: do not drown the logs
    await _restore(rt)
    spawn = lambda c: rt.tasks.append(asyncio.ensure_future(c))      # noqa: E731
    if CFG.pb_on:
        spawn(polybolt_loop(rt.store))
    if CFG.cb_on:
        spawn(coinbase_loop(rt.store))
    spawn(rt.engine.run())
    spawn(rt.engine.verify_loop())
    spawn(rt.engine.heartbeat_loop())
    spawn(_save_loop(rt))
    spawn(_keepalive(rt))
    if rt.tg is not None:
        spawn(rt.tg.poll_loop(rt.engine.command))
        rt.engine.notify(f"🚀 {BUILD_TAG} запущено (віртуальний режим). Монети: {', '.join(CFG.coins)} · {', '.join(CFG.tfs)}. /help")


async def _stop(rt: Runtime):
    for t in rt.tasks:
        t.cancel()
    await asyncio.gather(*rt.tasks, return_exceptions=True)
    try:
        _write_state(CFG.state_file, rt.engine.snapshot())
    except Exception:      # noqa: BLE001
        pass
    await rt.pm.aclose()
    if rt.tg is not None:
        await rt.tg.aclose()
