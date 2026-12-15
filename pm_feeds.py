"""Price sources.

  1. PolyBolt (wss://ws-live-v2.polymarket.com/ws): Chainlink spot + 60 s TWAP, the same numbers Polymarket settles on.
     Needs CLOB API credentials (POLYMARKET_API_KEY / _SECRET / _PASSPHRASE).
  2. Coinbase spot (public): fallback and a second opinion. NOT the settlement price, so the engine rescales it
     (basis fix) with the Polymarket open.

The parsers are separate functions so they can be tested without a network.
"""
import asyncio
import json
import logging
import time
from collections import deque
from typing import Deque, Dict, List, Optional, Tuple

import websockets

from pm_config import CFG

log = logging.getLogger("feeds")

CB_PRODUCTS = {"BTC": "BTC-USD", "ETH": "ETH-USD", "SOL": "SOL-USD", "XRP": "XRP-USD", "DOGE": "DOGE-USD"}
CB_REV = {v: k for k, v in CB_PRODUCTS.items()}


def _num(v) -> Optional[float]:
    """Price from a string/number; legacy TWAP frames carry an E18 fixed-point integer, newer ones a plain decimal."""
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    if x > 1e12 and "." not in str(v):
        x /= 1e18
    return x if x > 0 else None


def _ts(v) -> Optional[float]:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x / 1000.0 if x > 1e11 else x


class PriceStore:
    def __init__(self, coins: List[str]):
        self.coins = coins
        self.cl: Dict[str, Deque[Tuple[float, float]]] = {c: deque(maxlen=2400) for c in coins}      # Chainlink spot (ts, price)
        self.twap: Dict[str, Deque[Tuple[float, float]]] = {c: deque(maxlen=1800) for c in coins}    # official 60 s TWAP
        self.cb: Dict[str, Deque[Tuple[float, float]]] = {c: deque(maxlen=3000) for c in coins}      # Coinbase (ts, price), <=2 per second
        self.cl_mono: Dict[str, float] = {}
        self.cb_mono: Dict[str, float] = {}
        self.diag = {"pb_connected": False, "pb_authed": False, "pb_msgs": 0, "pb_error": None, "pb_reconnects": 0, "pb_last": 0.0,
                     "cb_connected": False, "cb_msgs": 0, "cb_error": None, "cb_reconnects": 0, "cb_last": 0.0}
        self._cb_last_store: Dict[str, float] = {}

    # ---- writers (called by parsers) ----
    def add_cl(self, coin: str, ts: float, price: float, live: bool = True):
        h = self.cl.get(coin)
        if h is None:
            return
        if not h or ts >= h[-1][0] + 0.3:
            h.append((ts, price))
        if live:
            self.cl_mono[coin] = time.monotonic()

    def add_twap(self, coin: str, ts: float, v: float):
        h = self.twap.get(coin)
        if h is not None and (not h or ts > h[-1][0] + 1e-6):
            h.append((ts, v))

    def add_cb(self, coin: str, price: float, now: Optional[float] = None):
        now = now or time.time()
        self.cb_mono[coin] = time.monotonic()
        if now - self._cb_last_store.get(coin, 0.0) >= 0.5:
            self._cb_last_store[coin] = now
            self.cb[coin].append((now, price))

    # ---- readers ----
    def best(self, coin: str) -> Optional[Tuple[float, str, float]]:
        """(price, source, feed_timestamp). Chainlink while fresh; otherwise Coinbase if allowed. None = no usable price."""
        t = self.cl_mono.get(coin)
        if t is not None and time.monotonic() - t < CFG.cl_fresh_sec and self.cl[coin]:
            ts, px = self.cl[coin][-1]
            return px, "chainlink", ts
        if CFG.cb_on and coin in CB_PRODUCTS:
            t2 = self.cb_mono.get(coin)
            if t2 is not None and time.monotonic() - t2 < CFG.cb_carry_sec and self.cb[coin]:
                ts, px = self.cb[coin][-1]
                return px, "coinbase", ts
        return None

    def twap_at(self, coin: str, t_unix: float, tol: float = 2.0) -> Optional[float]:
        best, best_d = None, tol + 1e-9
        for t, v in reversed(self.twap.get(coin) or ()):
            d = abs(t - t_unix)
            if d < best_d:
                best, best_d = v, d
            if t < t_unix - tol:
                break
        return best

    def mean_between(self, hist: Deque[Tuple[float, float]], t0: float, t1: float, min_pts: int = 15) -> Optional[float]:
        pts = [p for t, p in hist if t0 <= t < t1]
        return sum(pts) / len(pts) if len(pts) >= min_pts else None

    def cl_mean(self, coin: str, t0: float, t1: float) -> Optional[float]:
        """Own 60 s mean of Chainlink ticks: the rule Polymarket uses, as a fallback when the official TWAP frame is missing."""
        h = self.cl.get(coin) or ()
        pts = [(t, p) for t, p in h if t0 <= t < t1]
        if len(pts) < 15 or pts[0][0] > t0 + 12 or pts[-1][0] < t1 - 8:
            return None
        return sum(p for _, p in pts) / len(pts)

    def cb_level_at(self, coin: str, start: float) -> Optional[float]:
        """Coinbase price level at a window start, to rescale Coinbase onto the Polymarket open. Polymarket's open is the mean of the
        minute before the start, so prefer that mean (>=5 ticks). A thinly traded coin may print fewer ticks: then the last
        trade before the start is still its price, if it is not older than 3 minutes."""
        m = self.cb_mean(coin, start - 60, start, min_pts=5)
        if m:
            return m
        for t, p in reversed(self.cb.get(coin) or ()):
            if t < start:
                return p if start - t <= 180 else None
        return None

    def cb_mean(self, coin: str, t0: float, t1: float, min_pts: int = 20) -> Optional[float]:
        return self.mean_between(self.cb.get(coin) or deque(), t0, t1, min_pts)

    def price_ago(self, hist: Deque[Tuple[float, float]], seconds: float) -> Optional[float]:
        if not hist:
            return None
        target = hist[-1][0] - seconds
        return next((p for t, p in reversed(hist) if t <= target), None)

    def feed_problem(self) -> str:
        d = self.diag
        if not CFG.pb_on and not CFG.cb_on:
            return "немає джерела цін: задайте POLYMARKET_API_* або увімкніть COINBASE_FALLBACK"
        if CFG.pb_on and not d["pb_connected"]:
            return "PolyBolt: немає з'єднання" + (f" ({d['pb_error']})" if d["pb_error"] else "")
        if CFG.pb_on and not d["pb_authed"]:
            return "PolyBolt: ключі не прийняті" + (f" ({d['pb_error']})" if d["pb_error"] else "")
        if not CFG.pb_on and CFG.cb_on and not d["cb_connected"]:
            return "Coinbase: немає з'єднання" + (f" ({d['cb_error']})" if d["cb_error"] else "")
        return ""


# ----------------------------------------------------------------------------- parsers
def parse_pb(store: PriceStore, m: dict) -> str:
    """Handle one PolyBolt frame. Returns 'twap' | 'spot' | 'op' | 'ignored'."""
    op = m.get("op")
    if op:
        return "op"
    ch = m.get("channel")
    payload = m.get("payload") or {}
    sym = str(payload.get("symbol") or "").lower().replace("/", "")
    coin = (sym[:-4] if sym.endswith("usdt") else sym[:-3] if sym.endswith("usd") else sym).upper()
    if coin not in store.coins:
        return "ignored"
    rows = payload.get("data") if isinstance(payload.get("data"), list) else [payload]
    snapshot = bool(m.get("snapshot"))
    if ch == "price.crypto.twap":
        for r in rows:
            if isinstance(r, dict):
                v = _num(r.get("full_accuracy_value") if r.get("full_accuracy_value") not in (None, "") else r.get("value"))
                t = _ts(r.get("timestamp"))
                if v is not None and t is not None:
                    store.add_twap(coin, t, v)
        return "twap"
    if ch == "price.crypto":
        last_t, last_v = None, None
        for r in rows:
            if not isinstance(r, dict):
                continue
            v = _num(r.get("full_accuracy_value") if r.get("full_accuracy_value") not in (None, "") else r.get("value"))
            t = _ts(r.get("timestamp"))
            if v is None or t is None:
                continue
            store.add_cl(coin, t, v, live=not snapshot)
            last_t, last_v = t, v
        # a snapshot holds the last ~2 minutes: use its newest point right away so a coin has a price after every (re)connect,
        # but only if that point is itself still fresh
        if snapshot and last_t is not None and 0 <= time.time() - last_t <= CFG.cl_fresh_sec - 1.0:
            store.cl_mono[coin] = time.monotonic() - (time.time() - last_t)
        store.diag["pb_last"] = time.time()
        return "spot"
    return "ignored"


def parse_cb(store: PriceStore, raw) -> bool:
    try:
        msg = json.loads(raw)
        if not isinstance(msg, dict) or msg.get("type") != "ticker":
            return False
        coin = CB_REV.get(msg.get("product_id"))
        px = float(msg.get("price"))
        if not coin or px <= 0 or coin not in store.coins:
            return False
    except (TypeError, ValueError):
        return False
    store.add_cb(coin, px)
    store.diag["cb_last"] = time.time()
    return True


# ----------------------------------------------------------------------------- websocket loops
async def _pb_session(store: PriceStore):
    async with websockets.connect(CFG.pb_url, open_timeout=10, close_timeout=5) as ws:
        d = store.diag
        d["pb_connected"], d["pb_authed"], d["pb_error"] = True, False, None

        # Match the PolyBolt auth payload used by Terminal-v1:
        # only the three Polymarket CLOB API credentials, nested under "auth".
        # A separate Chainlink API key is not part of this auth message.
        auth_message = {
            "op": "auth",
            "rid": "a1",
            "auth": {
                "apiKey": CFG.pb_key,
                "secret": CFG.pb_secret,
                "passphrase": CFG.pb_pass,
            },
        }
        await ws.send(json.dumps(auth_message))

        deadline = time.monotonic() + 15.0
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RuntimeError("PolyBolt auth timeout: no authed response within 15s")
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=remaining)
            except asyncio.TimeoutError as exc:
                raise RuntimeError("PolyBolt auth timeout: no authed response within 15s") from exc

            try:
                message = json.loads(raw)
            except (TypeError, ValueError) as exc:
                raise RuntimeError("PolyBolt returned invalid JSON during authentication") from exc

            if not isinstance(message, dict):
                continue
            if message.get("op") == "authed":
                break
            if message.get("op") == "error":
                code = _scrub(str(message.get("code") or "unknown")[:120])
                raise RuntimeError(f"PolyBolt auth refused: {code}")

        d["pb_authed"] = True
        subs = []
        for coin in store.coins:
            c = coin.lower()
            subs.append({"channel": "price.crypto.twap", "filter": {"symbol": c + "usd", "window_seconds": 60}})
            subs.append({"channel": "price.crypto", "filter": {"symbol": c + "usd", "provider": "chainlink"}})

        await ws.send(json.dumps({"op": "subscribe", "rid": "s1", "subscriptions": subs[:64]}))
        log.info("PolyBolt authenticated; requested %d subscriptions", min(len(subs), 64))

        last = time.monotonic()
        while True:
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=10.0)
            except asyncio.TimeoutError:
                if time.monotonic() - last > 45:
                    raise RuntimeError("PolyBolt silent for 45s")
                continue

            last = time.monotonic()
            d["pb_msgs"] += 1
            try:
                message = json.loads(raw)
            except (TypeError, ValueError):
                log.warning("PolyBolt sent a non-JSON frame after authentication")
                continue
            if not isinstance(message, dict):
                continue

            op = message.get("op")
            if op == "error":
                d["pb_error"] = _scrub(str(message.get("code") or message)[:120])
                log.warning("PolyBolt error: %s", d["pb_error"])
                continue
            if op == "subscribed":
                log.info(
                    "PolyBolt subscription accepted: channel=%s provider=%s rid=%s",
                    message.get("channel"),
                    message.get("provider"),
                    message.get("rid"),
                )
                continue
            if op == "authed":
                log.info("PolyBolt authentication accepted")
                continue

            parse_pb(store, message)


def _scrub(text: str) -> str:
    for s in (CFG.pb_key, CFG.pb_secret, CFG.pb_pass, CFG.tg_token):
        if s:
            text = text.replace(s, "***")
    return text


async def polybolt_loop(store: PriceStore):
    delay = 3.0
    while True:
        try:
            await _pb_session(store)
            delay = 3.0
        except asyncio.CancelledError:
            raise
        except Exception as e:    # noqa: BLE001
            store.diag["pb_connected"] = store.diag["pb_authed"] = False
            store.diag["pb_error"] = _scrub(repr(e))[:150]
            store.diag["pb_reconnects"] += 1
            if "auth refused" in store.diag["pb_error"]:
                delay = max(delay, 300.0)         # wrong keys: retrying every few seconds does not help
            log.warning("PolyBolt reconnect in %.0fs: %s", delay, store.diag["pb_error"])
        await asyncio.sleep(delay)
        delay = min(delay * 2, 300.0 if delay >= 300.0 else 60.0)


async def _cb_session(store: PriceStore):
    products = [CB_PRODUCTS[c] for c in store.coins if c in CB_PRODUCTS]
    if not products:
        await asyncio.sleep(3600)
        return
    async with websockets.connect(CFG.cb_url, ping_interval=20, close_timeout=5, open_timeout=10) as ws:
        await ws.send(json.dumps({"type": "subscribe", "product_ids": products, "channels": ["ticker"]}))
        store.diag["cb_connected"], store.diag["cb_error"] = True, None
        last = time.monotonic()
        while True:
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=10.0)
            except asyncio.TimeoutError:
                raw = None
            if raw is not None:
                store.diag["cb_msgs"] += 1
                if parse_cb(store, raw):
                    last = time.monotonic()
            if time.monotonic() - last > 40:
                raise RuntimeError("no Coinbase prices for 40s")


async def coinbase_loop(store: PriceStore):
    delay = 3.0
    while True:
        try:
            await _cb_session(store)
            delay = 3.0
        except asyncio.CancelledError:
            raise
        except Exception as e:    # noqa: BLE001
            store.diag["cb_connected"] = False
            store.diag["cb_error"] = _scrub(repr(e))[:150]
            store.diag["cb_reconnects"] += 1
            log.warning("Coinbase reconnect in %.0fs: %s", delay, store.diag["cb_error"])
        await asyncio.sleep(delay)
        delay = min(delay * 2, 30.0)
