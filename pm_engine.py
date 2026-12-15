"""The engine: one pass per second over every (coin, timeframe).

Flow of one window:
  start        -> fetch the "price to beat" from Polymarket (must be stable for OPEN_STABLE_SEC) -> confirmed open
  every second -> price (Chainlink, or rescaled Coinbase) -> model probability -> gates -> filters -> signal -> paper trade
  checkpoints  -> record who leads and by how many sigmas (calibration, independent of trading)
  end          -> final 60 s TWAP -> result -> calibration, ledger, wallet, Telegram -> later: official Polymarket result check
"""
import asyncio
import csv
import io
import logging
import time
from collections import deque
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

from pm_config import BUILD_TAG, CFG, TF
from pm_feeds import CB_PRODUCTS, PriceStore
from pm_mathx import fee_per_share, prob_side, realized_sigma
from pm_paper import Wallet
from pm_polymarket import PMClient
from pm_filters import acc_check, jump_check, price_check, rev_check
from pm_stats import Calib, Ledger, risk_report, summarize

log = logging.getLogger("engine")
VERIFY_MAX_TRIES = 8


class Win:
    """State of one coin in one window."""

    def __init__(self, start: int):
        self.start = start
        self.open_px: Optional[float] = None
        self.open_conf = False
        self.open_src = ""
        self.open_seen_ts = 0.0
        self.open_next_poll = 0.0
        self.open_busy = False
        self.series: List[Tuple[float, float]] = []
        self.last_fts: Optional[float] = None
        self.series_src = ""
        self.tainted = False
        self.src = ""
        self.price: Optional[float] = None
        self.cb_pre: Optional[float] = None
        self.cb_pre_next = 0.0
        self.cps_done: set = set()
        self.pending: List[tuple] = []        # (cp, z, p_eff, leader_side) waiting for the result
        self.signaled = False
        self.busy = False
        self.cand: Optional[dict] = None      # last candidate that passed the model gate
        self.reason = ""                      # shown live: why the candidate is not traded right now
        self.block_log = ""                   # last filter that said no in this window (kept for the skipped-signal log)
        self.gate_ok = False                  # does the model gate pass at the moment (reason is only shown while it does)
        self.first_cand: Optional[dict] = None   # the FIRST moment the model approved: what a trade would have looked like
        self.first_block = ""                 # why it was not traded at that moment
        self.first_logged = False
        self.first_ask: Optional[float] = None   # cheapest offer at that moment (None = nothing to buy or no data)
        self.first_ask_side = ""
        self.first_book = ""                  # "ok" | "fail"
        self.wallet_retry = 0.0
        self.state = "…"
        self.info: dict = {}


class Engine:
    def __init__(self, store: PriceStore, pm: PMClient, tg=None):
        self.store, self.pm, self.tg = store, pm, tg
        self.calib = Calib()
        self.ledger = Ledger(CFG.log_max)
        self.wallet = Wallet()
        self.win: Dict[Tuple[str, str], Win] = {}
        self.paused_until = 0.0
        self.coin_pause: Dict[str, float] = {}
        self.dirty = False
        self.started = time.time()
        self.final_wait = 3.0
        self._tasks: set = set()
        self.verify = {"checked": 0, "matched": 0, "mismatch": 0, "unresolved": 0, "last_mismatch": ""}

    # ------------------------------------------------------------------ helpers
    def spawn(self, coro):
        t = asyncio.ensure_future(coro)
        self._tasks.add(t)
        t.add_done_callback(self._task_done)
        return t

    def _task_done(self, t):
        self._tasks.discard(t)
        if not t.cancelled() and t.exception():
            log.warning("background task failed: %r", t.exception())

    async def drain(self):
        while self._tasks:
            await asyncio.gather(*list(self._tasks), return_exceptions=True)

    def notify(self, text: str):
        if CFG.tg_on and self.tg is not None:
            self.spawn(self.tg.send(text))

    @staticmethod
    def _block(w: "Win", why: str):
        """Record why a candidate was refused. It is always kept for the log; it is shown live only while the coin still passes the model gate."""
        w.block_log = why
        if not w.first_block:
            w.first_block = why
        if w.gate_ok:
            w.reason = why

    def paused(self, coin: str, now: float) -> str:
        if now < self.paused_until:
            return f"пауза (/pause) ще {int(self.paused_until - now)} с"
        if now < self.coin_pause.get(coin, 0.0):
            return f"різкий стрибок ціни {coin}: пауза ще {int(self.coin_pause[coin] - now)} с"
        return ""

    # ------------------------------------------------------------------ main loop
    async def run(self):
        while True:
            await asyncio.sleep(1.0 - (time.time() % 1.0))
            now = time.time()
            for tf in CFG.tfs.values():
                start = int(now - now % tf.seconds)
                for coin in CFG.coins:
                    try:
                        self.process(coin, tf, start, now)
                    except Exception:      # noqa: BLE001
                        log.exception("process %s %s failed", coin, tf.key)

    # ------------------------------------------------------------------ one coin, one second
    def process(self, coin: str, tf: TF, start: int, now: float):
        key = (coin, tf.key)
        w = self.win.get(key)
        if w is None or w.start != start:
            if w is not None:
                self.spawn(self.finalize(coin, tf, w))
            w = self.win[key] = Win(start)
        t = now - start
        if t < 0:
            return
        q = self.store.best(coin)
        if q is None:
            w.state, w.price = "немає свіжої ціни", None
            return
        px, src, fts = q
        if w.series_src and w.series_src != src:
            w.tainted = True
        w.series_src = w.series_src or src
        w.src = src
        if not w.open_conf:
            self._poll_open(coin, tf, w, t, now, px)
        adj = px
        if src == "coinbase":
            if w.open_px is None:
                w.state, w.price = "чекаю open", px
                return
            if w.cb_pre is None and now >= w.cb_pre_next:
                w.cb_pre = self.store.cb_level_at(coin, start)
                w.cb_pre_next = now + 5.0
            if not w.cb_pre:
                w.state, w.price = "немає бази Coinbase (бот не бачив цін цієї монети перед стартом вікна)", px
                return
            adj = px * (w.open_px / w.cb_pre)
        w.price = adj
        if fts != w.last_fts:
            w.last_fts = fts
            w.series.append((t, adj))
            if len(w.series) > 4000:
                del w.series[:1000]
        sigma = realized_sigma(w.series)
        if sigma:
            zj = jump_check(w.series, t, adj, sigma)
            if zj is not None and zj >= CFG.jump_z and now >= self.coin_pause.get(coin, 0.0):
                self.coin_pause[coin] = now + CFG.jump_cooldown
                log.info("%s: price jump %.1f sigma -> paused %.0fs", coin, zj, CFG.jump_cooldown)
        if w.open_px is None:
            w.state = "чекаю open від Polymarket"
            return
        if not w.open_conf and not CFG.allow_unconfirmed_open:
            w.state = "open ще не підтверджено"
            return
        if w.tainted:
            w.state = "джерело ціни змінилось у вікні, пропускаю"
            return

        # leader and model
        side = "UP" if adj >= w.open_px else "DOWN"
        ps = prob_side(w.open_px, adj, t, w.series, tf.seconds, side)
        lead_bps = abs(adj - w.open_px) / w.open_px * 1e4
        if ps is None:
            w.state = "мало даних для моделі"
            return
        w.info = {"side": side, "lead_bps": round(lead_bps, 2), "z": round(ps["z"], 2), "p": round(ps["p_eff"], 4),
                  "touch": None if ps["touch"] is None else round(ps["touch"], 3), "t": int(t)}

        # calibration checkpoints: recorded for every coin and window, traded or not
        for cp in tf.cps:
            if t >= cp and cp not in w.cps_done and t < cp + 10:
                w.cps_done.add(cp)
                w.pending.append((cp, ps["z"], ps["p_eff"], side))

        if w.signaled:
            w.state = f"сигнал {w.cand['side']} подано" if w.cand else "сигнал подано"
            return
        gate = None
        if t < tf.min_seconds:
            gate = f"розігрів до {int(tf.min_seconds)} с"
        elif t > tf.seconds - tf.end_guard:
            gate = "занадто пізно"
        elif lead_bps < CFG.min_lead_bps * tf.lead_scale:
            gate = f"відрив {lead_bps:.1f} bps замалий"
        elif ps["p_eff"] < CFG.min_p:
            gate = f"модель {ps['p_eff'] * 100:.0f}% < {CFG.min_p * 100:.0f}%"
        w.gate_ok = gate is None
        if gate is not None:
            w.state, w.reason = gate, ""          # an old block reason must not hang on a coin that is no longer a candidate
        else:
            w.cand = {"side": side, "t": int(t), "lead_bps": round(lead_bps, 2), "z": round(ps["z"], 2),
                      "p_model": round(ps["p_eff"], 4), "price": adj, "open": w.open_px, "src": src}
            if w.first_cand is None:
                w.first_cand = dict(w.cand)
            why = self.paused(coin, now)
            if why:
                self._block(w, why)
                w.state = f"кандидат {side}: {why}"
            elif w.busy or now < w.wallet_retry:
                w.state = f"кандидат {side}: перевіряю…"
            else:
                w.busy = True
                w.state = f"кандидат {side}: перевіряю…"
                self.spawn(self.evaluate(coin, tf, w, side, ps, t, adj, sigma or 3e-5, now))

    def _poll_open(self, coin: str, tf: TF, w: Win, t: float, now: float, px: float):
        if t >= CFG.open_fallback_sec * tf.k and not w.open_conf:
            tw = self.store.twap_at(coin, w.start, 3.0)
            if tw:
                w.open_px, w.open_conf, w.open_src = tw, True, "pb_twap"
                return
            if CFG.allow_unconfirmed_open and w.open_px is None:
                w.open_px, w.open_src = px, "first_tick"
        if now >= w.open_next_poll and not w.open_busy and t < tf.seconds - tf.end_guard:
            w.open_next_poll, w.open_busy = now + 1.5, True
            self.spawn(self._fetch_open(coin, tf, w))

    async def _fetch_open(self, coin: str, tf: TF, w: Win):
        try:
            v = await self.pm.open_price(coin, tf, w.start)
            if v is None:
                return
            now = time.time()
            if w.open_src == "api" and w.open_px is not None and abs(v - w.open_px) <= 1e-12 * max(1.0, abs(v)):
                if not w.open_conf and now - w.open_seen_ts >= CFG.open_stable_sec:
                    w.open_conf = True
            else:
                w.open_px, w.open_src, w.open_seen_ts = v, "api", now
                w.open_conf = CFG.open_stable_sec <= 0
        finally:
            w.open_busy = False

    # ------------------------------------------------------------------ candidate -> signal
    async def evaluate(self, coin: str, tf: TF, w: Win, side: str, ps: dict, t: float, adj: float, sigma: float, now: float):
        try:
            if not w.first_logged and w.first_cand and w.first_cand["side"] == side:
                w.first_logged = True
                b0 = await self.pm.side_book(coin, tf, w.start, side, CFG.book_ttl)
                w.first_book = "fail" if b0 is None else "ok"
                w.first_ask_side = side
                if b0 is not None:
                    w.first_ask = b0["asks"][0][0] if b0.get("asks") else b0.get("raw_best_ask")
            ref = None
            cbh = self.store.cb.get(coin)
            if cbh and w.src == "chainlink":
                p0 = self.store.price_ago(cbh, 10.0)
                if p0 and time.time() - cbh[-1][0] < 5.0:
                    ref = (cbh[-1][1] / p0 - 1.0) * 1e4
            rv = rev_check(w.series, side, w.open_px, adj, t, tf, sigma, ref)
            if rv["block"]:
                self._block(w, rv["why"])
                return
            ac = acc_check(self.calib, tf, t, ps["z"])
            if ac["block"]:
                self._block(w, ac["why"])
                return
            cell = ac["cell"]
            hist_wr = cell["wr"] if cell and cell["n"] >= CFG.acc_min_n else None
            book = await self.pm.side_book(coin, tf, w.start, side, CFG.book_ttl)
            ask0 = (book or {}).get("asks", [(None, 0)])[0][0] if (book or {}).get("asks") else None
            hint = CFG.min_stake_usd
            if ask0:
                hint = max(self.wallet.plan_stake(ask0, min(ps["p_eff"] - CFG.pc_haircut, hist_wr or 1.0)), CFG.min_stake_usd)
            pc = price_check(book, ps["p_eff"], hint, hist_wr)
            if pc["block"]:
                self._block(w, pc["why"])
                return
            await self._emit(coin, tf, w, side, ps, t, adj, pc, cell)
        finally:
            w.busy = False

    async def _emit(self, coin: str, tf: TF, w: Win, side: str, ps: dict, t: float, adj: float, pc: dict, cell: Optional[dict]):
        rec = {"coin": coin, "tf": tf.key, "start": w.start, "side": side, "t": int(t),
               "lead_bps": w.cand["lead_bps"], "z": round(ps["z"], 2), "p_model": round(ps["p_eff"], 4), "open": w.open_px,
               "price": adj, "src": w.src, "ask": pc.get("ask"), "avg": pc.get("avg"), "ev_c": pc.get("ev_c"),
               "p_est": pc.get("p_est"), "cell_n": cell["n"] if cell else 0, "cell_wr": round(cell["wr"], 4) if cell else None,
               "status": "signal", "reason": "", "stake": None}
        pos = None
        if tf.key in CFG.paper_tfs:
            pos, why = self.wallet.try_open(coin, tf.key, side, w.start, pc["asks"], pc["p_est"], now=time.time())
            if pos is None:
                self._block(w, f"гаманець: {why}")
                w.wallet_retry = time.time() + 3.0
                return
            rec["status"], rec["stake"] = "taken", round(pos["cost"], 2)
            rec["avg"] = round(pos["vwap"], 4)
        rec = self.ledger.add(rec)
        if pos is not None:
            pos["rec_id"] = rec["id"]
        w.signaled, w.reason = True, ""
        self.dirty = True
        arrow = "🟢 UP" if side == "UP" else "🔴 DOWN"
        txt = (f"{arrow} · {coin} · {tf.key} · {int(t)} с\n"
               f"Відрив {w.cand['lead_bps']:+.1f} bps · z {ps['z']:.1f} · модель {ps['p_eff'] * 100:.1f}%\n"
               f"Ціна {pc['avg'] * 100:.0f}¢ (комісія {pc['fee_c']:.1f}¢) · очікуваний прибуток {pc['ev_c']:+.1f}¢ на акцію")
        if cell:
            txt += f"\nІсторія такої ситуації: {cell['wr'] * 100:.0f}% з {cell['n']} (нижня межа {cell['lb'] * 100:.0f}%)"
        txt += (f"\nВіртуально: ${pos['cost']:.2f} → {pos['shares']:.1f} акцій" if pos else "\nЛише сигнал (без віртуальної угоди)")
        self.notify(txt)

    # ------------------------------------------------------------------ window end
    async def finalize(self, coin: str, tf: TF, w: Win):
        if w.open_px is None or (not w.open_conf and not CFG.allow_unconfirmed_open) or w.tainted:
            return
        end = w.start + tf.seconds
        if self.final_wait:
            await asyncio.sleep(self.final_wait)
        fin, how = self.store.twap_at(coin, end, 2.0), "pb_twap"
        if fin is None:
            for _ in range(3):
                fin = await self.pm.close_price(coin, tf, w.start)
                if fin is not None:
                    how = "api_close"
                    break
                await asyncio.sleep(1.5 if self.final_wait else 0)
        if fin is None:
            fin, how = self.store.cl_mean(coin, end - 60, end), "cl_mean"
        if fin is None:
            tail = [p for t_, p in w.series if t_ >= tf.seconds - 60]
            if len(tail) >= 5:
                fin, how = sum(tail) / len(tail), "own_tail"
        if fin is None and w.price:
            fin, how = w.price, "last_tick"
        if fin is None:
            return
        actual = "UP" if fin >= w.open_px else "DOWN"
        for cp, z, p_eff, side in w.pending:
            self.calib.add(tf.key, cp, z, p_eff, side == actual)
        if not w.signaled and w.first_cand:
            c = w.first_cand
            ask = w.first_ask if w.first_ask_side == c["side"] else None
            self.ledger.add({"coin": coin, "tf": tf.key, "start": w.start, "side": c["side"], "t": c["t"], "lead_bps": c["lead_bps"],
                             "z": c["z"], "p_model": c["p_model"], "open": w.open_px, "price": c["price"], "src": c["src"],
                             "ask": ask, "book_first": w.first_book or None, "status": "skipped",
                             "reason": w.first_block or "не пройшов фільтри", "last_reason": w.block_log or "", "stake": None})
        for r in self.ledger.settle(coin, tf.key, w.start, actual, fin):
            r["final_src"] = how
            if r.get("status") == "skipped" and r.get("ask") and 0 < r["ask"] < 1:
                fee = fee_per_share(r["ask"], CFG.fee_rate)
                r["hyp_c"] = round(((1.0 - r["ask"]) - fee if r["result"] == "win" else -r["ask"] - fee) * 100.0, 2)
            pos = self.wallet.settle(coin, tf.key, w.start, actual)
            if pos is not None:
                r["pnl"] = round(pos["pnl"], 4)
                ok = pos["result"] == "win"
                self.notify(f"{'✅' if ok else '❌'} {coin} {r['side']} · {tf.key}: {'виграш' if ok else 'програш'} "
                            f"{pos['pnl']:+.2f}$ · баланс ${self.wallet.balance:.2f}")
        self.dirty = True

    # ------------------------------------------------------------------ official result check (+ void of orphans)
    async def verify_cycle(self, max_requests: int = 15) -> int:
        now, done, cache = time.time(), 0, {}
        by_key = {tf.key: tf for tf in CFG.tfs.values()}
        for r in list(self.ledger.recs):
            if done >= max_requests:
                break
            tf = by_key.get(r["tf"])
            if tf is None or r.get("result") not in ("win", "loss") or r.get("official") is not None \
                    or int(r.get("verify_tries") or 0) >= VERIFY_MAX_TRIES:
                continue
            end = r["start"] + tf.seconds
            if now < end + 60 or now > end + 3 * 3600:
                continue
            k = (r["coin"], r["tf"], r["start"])
            if k not in cache:
                r["verify_tries"] = int(r.get("verify_tries") or 0) + 1
                done += 1
                cache[k] = await self.pm.official_outcome(r["coin"], tf, r["start"])
            off = cache[k]
            if off is None:
                self.verify["unresolved"] += 1
                continue
            r["official"] = off
            self.verify["checked"] += 1
            if off == r.get("actual"):
                self.verify["matched"] += 1
                continue
            old = r["result"]
            r["bot_actual"], r["actual"] = r.get("actual"), off
            r["result"] = "win" if r["side"] == off else "loss"
            r["corrected"] = True
            self.verify["mismatch"] += 1
            self.verify["last_mismatch"] = f"{r['coin']} {r['tf']} {r['side']}: бот {old}, Polymarket {off}"
            pos = self.wallet.correct(r["coin"], r["tf"], r["start"], off)
            if pos is not None:
                r["pnl"] = round(pos["pnl"], 4)
            self.notify(f"⚠️ Виправлення результату: {self.verify['last_mismatch']}. Тепер: "
                        f"{'виграш ✅' if r['result'] == 'win' else 'програш ❌'}")
            self.dirty = True
        # a position whose market never gave us a result: settle by the official outcome, or void (refund) after 3 hours
        for k, pos in list(self.wallet.open.items()):
            tf = by_key.get(pos["tf"])
            if tf is None:
                continue
            end = pos["start"] + tf.seconds
            if now < end + 120:
                continue
            off = await self.pm.official_outcome(pos["coin"], tf, pos["start"]) if done < max_requests else None
            done += 1
            if off:
                closed = self.wallet.settle(pos["coin"], pos["tf"], pos["start"], off)
                self.dirty = True
                if closed:
                    self.notify(f"ℹ️ {pos['coin']} {pos['side']} закрито за офіційним результатом: {closed['pnl']:+.2f}$")
            elif now > end + 3 * 3600:
                self.wallet.open.pop(k, None)
                self.wallet.balance += pos["cost"] + pos["fee"]
                self.notify(f"ℹ️ {pos['coin']} {pos['side']} {pos['tf']}: результату немає 3 години, ставку повернуто (void).")
                self.dirty = True
        return done

    async def verify_loop(self):
        while True:
            await asyncio.sleep(45)
            if CFG.verify_on:
                try:
                    await self.verify_cycle()
                except Exception as e:      # noqa: BLE001
                    log.debug("verify_loop: %r", e)

    async def heartbeat_loop(self):
        """One readable line every 5 minutes in the Render logs (the per-request access log is silenced)."""
        while True:
            await asyncio.sleep(300)
            rows = list(self.win.values())
            priced = sum(1 for w in rows if w.price)
            f = self.store.diag
            d = self.pm.diag
            log.info("alive: prices %d/%d · PolyBolt=%s Coinbase=%s · books ok %s empty %s failed %s · log %d · calibration %d · balance %.2f · open %d%s",
                     priced, len(rows), "ok" if f["pb_authed"] else "no", "ok" if f["cb_connected"] else "no",
                     d.get("book_ok", 0), d.get("book_empty", 0), d.get("book_err", 0) + d.get("no_tokens", 0),
                     len(self.ledger.recs), self.calib.total(), self.wallet.balance, len(self.wallet.open),
                     (" · " + self.store.feed_problem()) if self.store.feed_problem() else "")

    # ------------------------------------------------------------------ persistence
    def snapshot(self) -> dict:
        return {"v": 1, "saved": time.time(), "build": BUILD_TAG, "calib": self.calib.to_json(), "ledger": self.ledger.to_json(),
                "wallet": self.wallet.to_json(), "paused_until": self.paused_until}

    def load(self, d: dict):
        if not isinstance(d, dict) or d.get("v") != 1:
            return
        self.calib.from_json(d.get("calib") or {})
        self.ledger.from_json(d.get("ledger") or {})
        self.wallet.from_json(d.get("wallet") or {})
        self.paused_until = float(d.get("paused_until") or 0.0)

    # ------------------------------------------------------------------ reports
    def status(self) -> dict:
        now = time.time()
        rows = []
        for (coin, tfk), w in sorted(self.win.items()):
            i = w.info if w.price else {}
            rows.append({"coin": coin, "tf": tfk, "price": w.price, "src": w.src, "open": w.open_px, "open_ok": w.open_conf,
                         "lead_bps": i.get("lead_bps"), "side": i.get("side"), "z": i.get("z"), "p": i.get("p"), "t": i.get("t"),
                         "state": w.state, "reason": w.reason, "signaled": w.signaled})
        wl = self.wallet
        return {"build": BUILD_TAG, "mode": "paper", "now": now, "uptime": int(now - self.started), "paused_until": self.paused_until,
                "feed_problem": self.store.feed_problem(), "feeds": self.store.diag, "pm": self.pm.diag, "verify": self.verify,
                "cfg": CFG.public_summary(), "calib_samples": self.calib.total(), "rows": rows,
                "wallet": {"balance": round(wl.balance, 2), "equity": round(wl.equity(), 2), "deposit": wl.deposit,
                           "pnl": round(wl.equity() - wl.deposit, 2), "pnl_today": round(wl.pnl_today(), 2),
                           "open": list(wl.open.values())}}

    def recent(self, n: int = 40) -> List[dict]:
        return list(self.ledger.recs)[-n:][::-1]

    def stats_text(self) -> str:
        recs = list(self.ledger.recs)
        tk, sk, sg = summarize(recs, "taken"), summarize(recs, "skipped"), summarize(recs, "signal")

        def line(name, s):
            if not s["n"]:
                return f"{name}: ще немає закритих"
            return f"{name}: {s['wins']}/{s['n']} = {s['wr'] * 100:.1f}% (нижня межа {s['lb'] * 100:.1f}%)"
        wl = self.wallet
        rr = risk_report(list(wl.closed), wl.deposit)
        out = [f"📊 {BUILD_TAG} (віртуальний режим)", line("Угоди", tk), line("Лише сигнали", sg),
               line("Заблоковано фільтрами (що було б)", sk),
               f"Баланс ${wl.balance:.2f} · капітал ${wl.equity():.2f} · P&L {wl.equity() - wl.deposit:+.2f}$ · сьогодні {wl.pnl_today():+.2f}$",
               f"Калібровка: {self.calib.total()} вимірювань"]
        if rr["n"]:
            out.append(f"Просадка {rr['max_dd_pct']:.1f}% · серія програшів {rr['max_loss_streak']} · середня угода {rr['avg']:+.2f}$"
                       + (f" · t-стат {rr['t_stat']:.1f}" if rr.get("t_stat") is not None else ""))
        return "\n".join(out)

    @staticmethod
    def block_category(reason: str) -> str:
        r = str(reason or "")
        if r.startswith("ризик розвороту"):
            return "розворот"
        if "ринок не згоден" in r:
            return "ринок не згоден з моделлю"
        if "не вдалося отримати" in r:
            return "книга недоступна (збій)"
        if "продавців немає" in r or "найкраща пропозиція" in r:
            return "ринок вирішений (нема що купити)"
        if r.startswith("ціна:"):
            return "ціна / очікуваний прибуток"
        if "accuracy" in r:
            return "accuracy gate"
        if r.startswith("гаманець"):
            return "гаманець (ліміти)"
        if "пауза" in r or "стрибок" in r:
            return "пауза / стрибок"
        return "інше"

    def filters_report(self) -> List[dict]:
        """For every filter: how many first-moment signals it stopped, how many of them would have won, and, where the offer price
        is known, what buying one share at that price would have earned on average (cents, fee included)."""
        agg: Dict[str, dict] = {}
        for r in self.ledger.recs:
            if r.get("status") != "skipped" or r.get("result") not in ("win", "loss"):
                continue
            if "book_first" not in r:        # records from before v2.2 hold the LAST second of the window: biased, left out
                continue
            a = agg.setdefault(self.block_category(r.get("reason")), {"n": 0, "wins": 0, "priced": 0, "hyp": 0.0, "ask_sum": 0.0})
            a["n"] += 1
            a["wins"] += 1 if r["result"] == "win" else 0
            if r.get("hyp_c") is not None:
                a["priced"] += 1
                a["hyp"] += r["hyp_c"]
                a["ask_sum"] += r["ask"]
        out = []
        for k, a in sorted(agg.items(), key=lambda kv: -kv[1]["n"]):
            out.append({"filter": k, "n": a["n"], "wins": a["wins"], "wr": a["wins"] / a["n"], "priced": a["priced"],
                        "avg_ask": (a["ask_sum"] / a["priced"]) if a["priced"] else None,
                        "hyp_c": (a["hyp"] / a["priced"]) if a["priced"] else None})
        return out

    def csv_history(self) -> bytes:
        cols = ["id", "ts", "coin", "tf", "start", "side", "t", "lead_bps", "z", "p_model", "open", "price", "ask", "avg", "ev_c",
                "p_est", "status", "reason", "last_reason", "book_first", "hyp_c", "stake", "result", "actual", "official", "pnl", "final",
                "final_src", "corrected"]
        buf = io.StringIO()
        wr = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore")
        wr.writeheader()
        for r in self.ledger.recs:
            row = dict(r)
            row["ts"] = datetime.fromtimestamp(r.get("ts", 0), tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
            wr.writerow(row)
        return buf.getvalue().encode("utf-8")

    # ------------------------------------------------------------------ telegram commands
    async def command(self, cmd: str, args: List[str], chat: str) -> Optional[str]:
        if cmd in ("/start", "/help"):
            return ("Команди:\n/status стан і фіди\n/stats результати\n/risk ризик-звіт\n/cells таблиця точності\n"
                    "/signals останні сигнали\n/filters що блокують фільтри\n/history CSV з журналом\n/pause [хв] пауза входів\n/resume зняти паузу\n/backup зберегти стан зараз")
        if cmd == "/status":
            s = self.status()
            f = s["feeds"]
            return (f"{BUILD_TAG} · аптайм {s['uptime'] // 60} хв\nPolyBolt: {'ок' if f['pb_authed'] else 'ні'} · Coinbase: {'ок' if f['cb_connected'] else 'ні'}"
                    + (f"\n⚠️ {s['feed_problem']}" if s["feed_problem"] else "")
                    + (f"\nПауза ще {int(s['paused_until'] - time.time())} с" if s["paused_until"] > time.time() else "")
                    + f"\nВідкритих угод: {len(s['wallet']['open'])}")
        if cmd == "/stats":
            return self.stats_text()
        if cmd == "/risk":
            rr = risk_report(list(self.wallet.closed), self.wallet.deposit)
            if not rr["n"]:
                return "Ще немає закритих угод."
            return (f"Угод {rr['n']} · виграшів {rr['wr'] * 100:.1f}% (нижня межа {rr['wr_lb'] * 100:.1f}%)\nP&L {rr['pnl']:+.2f}$ · середня {rr['avg']:+.2f}$\n"
                    f"Макс. просадка {rr['max_dd_pct']:.1f}% · серія програшів {rr['max_loss_streak']}\nНайгірша угода {rr['worst']:+.2f}$ · VaR5% {rr['var5']:+.2f}$ · сер. хвіст {rr['shortfall5']:+.2f}$")
        if cmd == "/cells":
            tfk = next(iter(CFG.tfs))
            rows = self.calib.table(tfk)
            if not rows:
                return "Калібровка ще порожня: потрібні закриті вікна."
            return f"Точність лідера ({tfk}): секунда / відрив у σ / n / виграші\n" + "\n".join(
                f"{r['cp']:>3}с  ≥{r['band']:.1f}σ  n={r['n']:<4} {r['wr'] * 100:5.1f}%  (нижня {r['lb'] * 100:.0f}%)" for r in rows[-40:])
        if cmd == "/signals":
            rs = self.recent(10)
            if not rs:
                return "Сигналів ще не було."
            return "\n".join(f"{r['coin']} {r['side']} {r['tf']} · {r['status']} · "
                             f"{r.get('result') or '…'}" + (f" {r['pnl']:+.2f}$" if r.get("pnl") is not None else "")
                             + (f" · {r['reason'][:70]}" if r.get("reason") else "") for r in rs)
        if cmd == "/filters":
            rows = self.filters_report()
            if not rows:
                return "Заблокованих сигналів із результатом ще немає."
            lines = ["Що блокують фільтри (перший момент сигналу): кількість · влучило · середня ціна · що дала б покупка, ¢/акцію"]
            for r in rows:
                price = f" · {r['avg_ask'] * 100:.0f}¢ · {r['hyp_c']:+.1f}¢" if r["hyp_c"] is not None else " · ціна невідома"
                lines.append(f"{r['filter']}: {r['n']} · {r['wr'] * 100:.0f}%{price}")
            return "\n".join(lines)
        if cmd == "/history":
            if self.tg:
                await self.tg.send_document(chat, "signals.csv", self.csv_history(), f"{len(self.ledger.recs)} записів")
            return None
        if cmd == "/pause":
            mins = 30.0
            try:
                mins = float(args[0]) if args else 30.0
            except ValueError:
                pass
            self.paused_until = time.time() + max(1.0, min(mins, 1440.0)) * 60
            self.dirty = True
            return f"⏸ Нові входи на паузі {mins:g} хв. /resume щоб зняти."
        if cmd == "/resume":
            self.paused_until = 0.0
            self.coin_pause.clear()
            self.dirty = True
            return "▶️ Паузу знято."
        if cmd == "/backup":
            ok = await self.tg.backup(self.snapshot()) if self.tg else False
            return "💾 Збережено і закріплено." if ok else "Не вдалося зберегти (дивись /status)."
        return "Невідома команда. /help"
