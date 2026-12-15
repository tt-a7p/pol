import asyncio
import math
import time

import pytest

from pm_config import CFG
from pm_engine import Engine
from pm_feeds import PriceStore


class FakePM:
    def __init__(self, open_px=100.0, asks=None, official=None):
        self.open_px, self.asks, self.official = open_px, asks if asks is not None else [(0.80, 5000.0)], official
        self.fail = False                 # simulate a failed order-book request
        self.diag = {}

    async def open_price(self, coin, tf, start):
        return self.open_px

    async def close_price(self, coin, tf, start):
        return None

    async def side_book(self, coin, tf, start, side, ttl=1.0):
        if self.fail:
            return None
        bids = [(self.asks[0][0] - 0.01, 5000.0)] if self.asks else []
        return {"asks": list(self.asks), "bids": bids, "raw_best_ask": None}

    async def official_outcome(self, coin, tf, start):
        return self.official

    async def aclose(self):
        pass


@pytest.fixture(autouse=True)
def cfg(monkeypatch):
    monkeypatch.setattr(CFG, "open_stable_sec", 0.0)
    monkeypatch.setattr(CFG, "tg_on", False)
    monkeypatch.setattr(CFG, "acc_strict", False)
    monkeypatch.setattr(CFG, "coins", ["BTC"])
    monkeypatch.setattr(CFG, "pc_max_gap", 0.0)          # the old scenarios buy at 80c with a ~99% model; the gap guard has its own tests


def window_start():
    return (int(time.time()) - 3600) // 300 * 300


def make(pm=None):
    store = PriceStore(["BTC"])
    eng = Engine(store, pm or FakePM(), None)
    eng.final_wait = 0
    return store, eng


def price_path(t, drift_bps_per_10s=10.0, open_px=100.0):
    noise = 0.4e-4 * (1 if t % 2 == 0 else -1)           # tiny deterministic noise
    return open_px * (1 + drift_bps_per_10s * 1e-4 * t / 10.0 + noise)


async def play(store, eng, start, up=True, end_twap=None, upto=300, path=price_path):
    tf = CFG.tfs["5m"]
    for t in range(0, upto):
        now = start + t + 0.5
        px = path(t) if up else 100.0 * 2 - path(t)
        store.add_cl("BTC", now, px, live=True)
        eng.process("BTC", tf, start, now)
        await eng.drain()
    if end_twap is not None:
        store.add_twap("BTC", start + 300, end_twap)
    eng.process("BTC", tf, start + 300, start + 300.5)       # next window starts -> previous one is finalized
    await eng.drain()


def test_signal_trade_and_win():
    store, eng = make()
    start = window_start()
    asyncio.run(play(store, eng, start, up=True, end_twap=101.0))
    recs = [r for r in eng.ledger.recs if r["status"] == "taken"]
    assert len(recs) == 1, [r for r in eng.ledger.recs]
    r = recs[0]
    assert r["side"] == "UP" and r["result"] == "win" and r["p_model"] >= CFG.min_p
    assert r["t"] >= CFG.tfs["5m"].min_seconds
    assert len(eng.wallet.closed) == 1 and eng.wallet.closed[0]["pnl"] > 0
    assert eng.wallet.balance > CFG.deposit
    assert eng.wallet.open == {}
    assert eng.calib.total() >= 4                              # checkpoints recorded for calibration


def test_down_signal_and_loss_when_price_comes_back():
    store, eng = make()
    start = window_start()
    asyncio.run(play(store, eng, start, up=False, end_twap=101.0))     # we bet DOWN, final ends UP -> loss
    r = [x for x in eng.ledger.recs if x["status"] == "taken"][0]
    assert r["side"] == "DOWN" and r["result"] == "loss"
    assert eng.wallet.closed[0]["pnl"] < 0
    assert eng.wallet.balance < CFG.deposit


def test_expensive_price_is_blocked_but_recorded_as_shadow():
    store, eng = make(FakePM(asks=[(0.99, 5000.0)]))
    start = window_start()
    asyncio.run(play(store, eng, start, up=True, end_twap=101.0))
    assert not [r for r in eng.ledger.recs if r["status"] == "taken"]
    sk = [r for r in eng.ledger.recs if r["status"] == "skipped"]
    assert len(sk) == 1 and "ціна" in sk[0]["reason"] and sk[0]["result"] == "win"     # filter blocked a winner: visible in stats
    assert eng.wallet.balance == CFG.deposit


def test_pause_blocks_entries():
    store, eng = make()
    eng.paused_until = time.time() + 600
    start = window_start()
    asyncio.run(play(store, eng, start, up=True, end_twap=101.0))
    assert not [r for r in eng.ledger.recs if r["status"] == "taken"]
    assert eng.wallet.balance == CFG.deposit


def test_no_signal_without_confirmed_open(monkeypatch):
    class NoOpen(FakePM):
        async def open_price(self, *a):
            return None
    store, eng = make(NoOpen())
    start = window_start()
    asyncio.run(play(store, eng, start, up=True, end_twap=101.0))
    assert len(eng.ledger.recs) == 0 and eng.wallet.balance == CFG.deposit


def test_official_result_corrects_bot_result_and_wallet():
    pm = FakePM()
    store, eng = make(pm)
    start = window_start()
    asyncio.run(play(store, eng, start, up=True, end_twap=101.0))
    bal_win = eng.wallet.balance
    assert eng.wallet.closed[0]["result"] == "win"
    pm.official = "DOWN"                                         # Polymarket says the opposite
    asyncio.run(eng.verify_cycle())
    r = [x for x in eng.ledger.recs if x["status"] == "taken"][0]
    assert r["result"] == "loss" and r.get("corrected") and r["official"] == "DOWN"
    assert eng.wallet.closed[0]["result"] == "loss"
    assert eng.wallet.balance < bal_win
    assert eng.wallet.balance == pytest.approx(CFG.deposit - eng.wallet.closed[0]["cost"] - eng.wallet.closed[0]["fee"], abs=1e-6)
    assert eng.verify["mismatch"] == 1
    asyncio.run(eng.verify_cycle())                              # already verified: no second correction
    assert eng.verify["mismatch"] == 1


def test_coinbase_fallback_is_rescaled_to_the_polymarket_open():
    store, eng = make()
    start = window_start()
    tf = CFG.tfs["5m"]

    async def go():
        for s in range(-70, 0):                                  # a minute of Coinbase data before the window start
            store.add_cb("BTC", 50000.0, now=start + s + 0.1)
        for t in range(0, 30):
            now = start + t + 0.5
            store.add_cb("BTC", 50000.0 * (1 + 2e-4 * t / 10), now=now)
            eng.process("BTC", tf, start, now)
            await eng.drain()
    asyncio.run(go())
    w = eng.win[("BTC", "5m")]
    assert w.src == "coinbase" and w.open_px == 100.0
    assert 99.9 < w.price < 100.2                                # 50000 USD price mapped onto the ~100 open scale


def test_state_survives_snapshot_and_load():
    store, eng = make()
    start = window_start()
    asyncio.run(play(store, eng, start, up=True, end_twap=101.0))
    snap = eng.snapshot()
    import json
    snap = json.loads(json.dumps(snap, default=str))
    store2, eng2 = make()
    eng2.load(snap)
    assert eng2.wallet.balance == pytest.approx(eng.wallet.balance)
    assert len(eng2.ledger.recs) == len(eng.ledger.recs)
    assert eng2.calib.total() == eng.calib.total()
    assert "Угоди" in eng2.stats_text()


def test_daily_loss_limit_stops_new_trades(monkeypatch):
    monkeypatch.setattr(CFG, "daily_loss_usd", 0.01)
    store, eng = make()
    start = window_start()
    asyncio.run(play(store, eng, start, up=False, end_twap=101.0))      # a loss
    assert eng.wallet.pnl_today() < -0.01
    why = eng.wallet.risk_block("BTC", "5m", "UP", start + 600)
    assert why is not None and "денний ліміт" in why


def test_stale_block_reason_is_cleared_but_kept_in_the_log():
    """A candidate blocked by price whose model gate later fails must not keep showing the old reason on the dashboard,
    yet the skipped-signal log must still say why it was blocked."""
    store, eng = make(FakePM(asks=[(0.99, 5000.0)]))
    start = window_start()
    tf = CFG.tfs["5m"]

    def path(t):                                   # strong lead until second 150, then price falls back below the open
        return price_path(t) if t < 150 else 100.0 * (1 - 3e-4)

    async def go():
        seen_reason_while_candidate = False
        for t in range(0, 299):
            now = start + t + 0.5
            store.add_cl("BTC", now, path(t), live=True)
            eng.process("BTC", tf, start, now)
            await eng.drain()
            w = eng.win[("BTC", "5m")]
            if w.gate_ok and w.reason:
                seen_reason_while_candidate = True
        return seen_reason_while_candidate
    assert asyncio.run(go()) is True                           # while it was a candidate the reason was shown
    w = eng.win[("BTC", "5m")]
    assert not w.gate_ok and w.reason == "" and "ціна" in w.block_log      # later: not shown, but remembered
    store.add_twap("BTC", start + 300, 99.0)

    async def finish():
        eng.process("BTC", tf, start + 300, start + 300.5)
        await eng.drain()
    asyncio.run(finish())
    sk = [r for r in eng.ledger.recs if r["status"] == "skipped"]
    assert len(sk) == 1 and "ціна" in sk[0]["reason"]


def _drive(store, eng, start, until=299, hook=None, path=price_path, end_twap=101.0):
    """Run one window second by second; hook(t) may change the fake exchange mid-window; then roll into the next window."""
    tf = CFG.tfs["5m"]

    async def go():
        for t in range(0, until):
            if hook:
                hook(t)
            now = start + t + 0.5
            store.add_cl("BTC", now, path(t), live=True)
            eng.process("BTC", tf, start, now)
            await eng.drain()
        store.add_twap("BTC", start + 300, end_twap)
        eng.process("BTC", tf, start + 300, start + 300.5)
        await eng.drain()
    asyncio.run(go())


def test_market_disagreement_guard_blocks_a_big_gap(monkeypatch):
    monkeypatch.setattr(CFG, "pc_max_gap", 0.10)
    store, eng = make(FakePM(asks=[(0.80, 5000.0)]))            # model ~99.5%, market asks 80c: the market disagrees
    _drive(store, eng, window_start())
    assert not [r for r in eng.ledger.recs if r["status"] == "taken"] and eng.wallet.balance == CFG.deposit
    sk = [r for r in eng.ledger.recs if r["status"] == "skipped"]
    assert len(sk) == 1 and "ринок не згоден" in sk[0]["reason"] and sk[0]["ask"] == 0.80
    assert sk[0]["hyp_c"] == pytest.approx((0.20 - 0.25 * (0.8 * 0.2) ** 2) * 100, abs=0.05)     # what buying would have earned


def test_guard_lets_an_agreeing_market_through(monkeypatch):
    monkeypatch.setattr(CFG, "pc_max_gap", 0.10)
    store, eng = make(FakePM(asks=[(0.95, 5000.0)]))
    _drive(store, eng, window_start())
    assert len([r for r in eng.ledger.recs if r["status"] == "taken"]) == 1


def test_skipped_log_keeps_the_first_candidate_moment_not_the_last():
    pm = FakePM(asks=[(0.99, 5000.0)])                           # too expensive at first ...
    store, eng = make(pm)
    start = window_start()
    _drive(store, eng, start, hook=lambda t: setattr(pm, "asks", []) if t == 200 else None)     # ... and later nobody sells at all
    sk = [r for r in eng.ledger.recs if r["status"] == "skipped"]
    assert len(sk) == 1
    r = sk[0]
    assert r["t"] < 120, r["t"]                                  # the first moment (not second ~291)
    assert "ціна" in r["reason"] and r["ask"] == 0.99
    assert "продавців немає" in r["last_reason"]                 # the later state is kept separately
    assert r["hyp_c"] is not None and r["book_first"] == "ok"


def test_failed_book_request_is_a_failure_not_an_empty_market():
    pm = FakePM()
    pm.fail = True
    store, eng = make(pm)
    _drive(store, eng, window_start())
    sk = [r for r in eng.ledger.recs if r["status"] == "skipped"]
    assert len(sk) == 1 and "не вдалося отримати" in sk[0]["reason"] and sk[0]["book_first"] == "fail"
    assert sk[0]["ask"] is None and "hyp_c" not in sk[0]


def test_filters_report_groups_by_filter(monkeypatch):
    monkeypatch.setattr(CFG, "pc_max_gap", 0.10)
    store, eng = make(FakePM(asks=[(0.80, 5000.0)]))
    _drive(store, eng, window_start())
    eng.ledger.add({"coin": "BTC", "tf": "5m", "start": 1, "side": "UP", "status": "skipped", "result": "win",
                    "reason": "книга ордерів порожня або недоступна"})        # old-format record: must not enter the report
    rep = {r["filter"]: r for r in eng.filters_report()}
    assert "інше" not in rep and sum(r["n"] for r in rep.values()) == 1
    g = rep["ринок не згоден з моделлю"]
    assert g["n"] == 1 and g["wins"] == 1 and g["priced"] == 1 and g["hyp_c"] > 19
    assert Engine.block_category("продавців немає: ринок майже вирішений") == "ринок вирішений (нема що купити)"
    assert Engine.block_category("книгу ордерів не вдалося отримати (збій запиту)") == "книга недоступна (збій)"
    assert Engine.block_category("ризик розвороту: x") == "розворот"
