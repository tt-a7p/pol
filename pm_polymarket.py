"""Polymarket HTTP endpoints used by the bot. Public, read-only: no orders are ever sent from here.

  * polymarket.com/api/crypto/crypto-price   -> openPrice / closePrice of a 5m / 15m window (the "price to beat")
  * gamma-api.polymarket.com/events?slug=    -> market metadata, token ids, official outcome once closed
  * clob.polymarket.com/book?token_id=       -> order book
"""
import logging
import time
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

import httpx

from pm_config import TF
from pm_mathx import outcome_tokens, retry

log = logging.getLogger("polymarket")

Level = Tuple[float, float]


def slug_for(coin: str, tf: TF, start: int) -> str:
    return f"{coin.lower()}-updown-{tf.key}-{start}"


def _iso(unix: int) -> str:
    return datetime.fromtimestamp(unix, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_book(book: dict, ask_cap: float = 0.99) -> Dict[str, List[Level]]:
    """{'asks': [(price,size)] best (lowest) first, 'bids': best (highest) first, 'raw_best_ask': cheapest ask even above the cap}.
    Asks above ask_cap are not real liquidity, but raw_best_ask lets the bot say WHY there is nothing to buy."""
    raw_asks: List[float] = []

    def lv(name: str, cap: float) -> List[Level]:
        out = []
        for x in (book.get(name) or []):
            try:
                p, s = float(x["price"]), float(x["size"])
            except (KeyError, TypeError, ValueError):
                continue
            if name == "asks" and 0 < p < 1.0 and s > 0:
                raw_asks.append(p)
            if 0 < p <= cap and s > 0:
                out.append((p, s))
        return out
    asks, bids = sorted(lv("asks", ask_cap)), sorted(lv("bids", 1.0), reverse=True)
    return {"asks": asks, "bids": bids, "raw_best_ask": min(raw_asks) if raw_asks else None}


class PMClient:
    def __init__(self, http: Optional[httpx.AsyncClient] = None):
        self.http = http or httpx.AsyncClient(timeout=8.0, headers={"User-Agent": "Mozilla/5.0"})
        self._cool_until = 0.0
        self._meta: Dict[str, Dict[str, str]] = {}
        self._books: Dict[str, Tuple[float, Dict[str, List[Level]]]] = {}
        self.diag = {"open_ok": 0, "open_miss": 0, "rate_limited": 0, "book_ok": 0, "book_empty": 0, "book_err": 0, "meta_err": 0, "no_tokens": 0}

    async def aclose(self):
        await self.http.aclose()

    # ---- window prices -----------------------------------------------------------------------------------------
    async def _crypto_price(self, coin: str, tf: TF, start: int, field: str) -> Optional[float]:
        if time.monotonic() < self._cool_until:
            return None
        try:
            r = await self.http.get("https://polymarket.com/api/crypto/crypto-price", timeout=4.0, params={
                "symbol": coin, "eventStartTime": _iso(start), "variant": tf.variant, "endDate": _iso(start + tf.seconds)})
        except httpx.HTTPError as e:
            log.debug("crypto-price %s: %r", coin, e)
            return None
        if r.status_code == 429:                       # do not hammer the endpoint: back off
            try:
                wait = float(r.headers.get("retry-after", "10"))
            except ValueError:
                wait = 10.0
            self._cool_until = time.monotonic() + min(max(wait, 8.0), 30.0)
            self.diag["rate_limited"] += 1
            return None
        if r.status_code != 200:
            return None
        try:
            v = r.json().get(field)
            return float(v) if v is not None else None
        except (ValueError, TypeError, AttributeError):
            return None

    async def open_price(self, coin: str, tf: TF, start: int) -> Optional[float]:
        v = await self._crypto_price(coin, tf, start, "openPrice")
        self.diag["open_ok" if v is not None else "open_miss"] += 1
        return v

    async def close_price(self, coin: str, tf: TF, start: int) -> Optional[float]:
        return await self._crypto_price(coin, tf, start, "closePrice")

    # ---- market metadata / book / outcome -----------------------------------------------------------------------
    async def _event(self, slug: str) -> Optional[dict]:
        async def go():
            r = await self.http.get("https://gamma-api.polymarket.com/events", params={"slug": slug}, timeout=6.0)
            r.raise_for_status()
            return r.json()
        data = await retry(go, tries=2, delays=(0.3, 1.0))
        ev = data[0] if isinstance(data, list) and data else None
        mk = (ev or {}).get("markets") or []
        return mk[0] if mk else None

    async def tokens(self, coin: str, tf: TF, start: int) -> Optional[Dict[str, str]]:
        slug = slug_for(coin, tf, start)
        if slug in self._meta:
            return self._meta[slug]
        try:
            m0 = await self._event(slug)
        except Exception as e:     # noqa: BLE001
            self.diag["meta_err"] += 1
            log.debug("meta %s: %r", slug, e)
            return None
        toks = outcome_tokens((m0 or {}).get("outcomes"), (m0 or {}).get("clobTokenIds")) if m0 else {}
        if "UP" in toks and "DOWN" in toks:
            self._meta[slug] = toks
            if len(self._meta) > 400:
                for k in list(self._meta)[:200]:
                    self._meta.pop(k, None)
            return toks
        return None

    async def book(self, token: str, ttl: float = 1.0) -> Optional[Dict[str, List[Level]]]:
        c = self._books.get(token)
        if c and time.monotonic() - c[0] < ttl:
            return c[1]
        try:
            async def go():
                r = await self.http.get("https://clob.polymarket.com/book", params={"token_id": token}, timeout=4.0)
                r.raise_for_status()
                return r.json()
            raw = await retry(go, tries=2, delays=(0.2, 0.8))
            res = parse_book(raw) if isinstance(raw, dict) else None
        except Exception as e:     # noqa: BLE001
            self.diag["book_err"] += 1
            log.debug("book %s: %r", token[:8], e)
            return None
        self.diag["book_ok"] += 1
        if res is not None and not res["asks"]:
            self.diag["book_empty"] += 1
        self._books[token] = (time.monotonic(), res)
        if len(self._books) > 300:
            for k, _ in sorted(self._books.items(), key=lambda kv: kv[1][0])[:150]:
                self._books.pop(k, None)
        return res

    async def side_book(self, coin: str, tf: TF, start: int, side: str, ttl: float = 1.0):
        toks = await self.tokens(coin, tf, start)
        if not toks:
            self.diag["no_tokens"] += 1
            return None
        return await self.book(toks[side], ttl)

    async def official_outcome(self, coin: str, tf: TF, start: int) -> Optional[str]:
        """'UP' / 'DOWN' as resolved by Polymarket; None while the market is not closed or the answer is unclear.
        A market that trades at 99c is not a resolved market: it must be closed AND the winner priced >= 0.99."""
        try:
            m0 = await self._event(slug_for(coin, tf, start))
        except Exception:      # noqa: BLE001
            return None
        if not m0 or m0.get("closed") is not True:
            return None
        import json as _json

        def lst(v):
            if isinstance(v, str):
                try:
                    v = _json.loads(v)
                except ValueError:
                    return []
            return v if isinstance(v, list) else []
        outs, prs = lst(m0.get("outcomes")), lst(m0.get("outcomePrices"))
        if not outs or len(outs) != len(prs):
            return None
        try:
            vals = [float(x) for x in prs]
        except (TypeError, ValueError):
            return None
        best = max(range(len(vals)), key=lambda i: vals[i])
        if vals[best] < 0.99:
            return None
        name = str(outs[best]).strip().lower()
        return "UP" if name == "up" else "DOWN" if name == "down" else None
