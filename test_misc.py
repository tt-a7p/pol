import asyncio
import io
import json
import time

import httpx
import pytest
from starlette.testclient import TestClient

from pm_config import CFG
from pm_engine import Engine
from pm_feeds import PriceStore, parse_cb, parse_pb
from pm_polymarket import parse_book
from pm_filters import acc_check, jump_check, price_check, rev_check
from pm_stats import Calib
from pm_telegram import Telegram
from pm_web import Runtime, make_app

TF = CFG.tfs["5m"]


def flat(n=60, p=100.0, noise=1e-5):
    return [(float(t), p * (1 + (noise if t % 2 else -noise))) for t in range(n)]


# ------------------------------------------------------------------ filters
def test_rev_blocks_retrace_and_wrong_side():
    s = flat(30) + [(30 + i, 100 * (1 + 12e-4 * (1 - i / 30))) for i in range(30)]   # went +12 bps, then gave it all back
    s = [(float(i), p) for i, (_, p) in enumerate(s)]
    p_now = s[-1][1]
    r = rev_check(s, "UP", 100.0, p_now, 59.0, TF, 3e-5)
    assert r["block"] and "розвороту" in r["why"]
    r2 = rev_check(flat(60), "UP", 100.05, 99.99, 59.0, TF, 3e-5)                   # price below the open for an UP bet
    assert r2["block"]


def test_rev_passes_clean_trend():
    s = [(float(t), 100 * (1 + 1e-4 * t / 10 + (4e-6 if t % 2 else -4e-6))) for t in range(90)]
    r = rev_check(s, "UP", 100.0, s[-1][1], 89.0, TF, 4e-5)
    assert not r["block"], r


def test_rev_exchange_disagreement_blocks():
    s = [(float(t), 100 * (1 + 1e-4 * t / 10)) for t in range(90)]
    assert rev_check(s, "UP", 100.0, s[-1][1], 89.0, TF, 4e-5, ref_mom10_bps=-5.0)["block"]


def test_jump_check():
    s = flat(60)
    assert jump_check(s, 59.0, 100.0, 3e-5) < 1.0
    assert jump_check(s, 59.0, 100.5, 3e-5) > 6.0            # +50 bps in 10 s is news-like for sigma = 0.3 bps/sqrt(s)


def test_acc_gate_blocks_weak_history_and_passes_strong_or_missing():
    c = Calib()
    for i in range(100):
        c.add("5m", 120, 2.2, 0.97, win=(i % 20 != 0))       # 95% over 100 samples -> lower bound ~90%
    ok = acc_check(c, TF, 125, 2.2)
    assert not ok["block"] and ok["cell"]["n"] == 100
    for i in range(100):
        c.add("5m", 150, 2.2, 0.97, win=(i % 2 == 0))        # 50%: a bad cell
    bad = acc_check(c, TF, 155, 2.2)
    assert bad["block"] and "accuracy" in bad["why"]
    assert not acc_check(c, TF, 61, 2.2)["block"]            # no history yet -> passes (data is collected)


def test_acc_gate_is_strict_about_small_samples():
    c = Calib()
    for i in range(100):
        c.add("5m", 120, 2.2, 0.97, win=(i % 10 != 0))       # a measured 90%, but only n=100: lower bound ~84% < 85%
    assert acc_check(c, TF, 125, 2.2)["block"]


def test_acc_gate_strict_mode(monkeypatch):
    monkeypatch.setattr(CFG, "acc_strict", True)
    assert acc_check(Calib(), TF, 125, 2.2)["block"]


def test_price_check_edge_logic(monkeypatch):
    monkeypatch.setattr(CFG, "pc_max_gap", 0.0)
    cheap = {"asks": [(0.80, 1000)], "bids": [(0.79, 1000)]}
    r = price_check(cheap, 0.97, 20.0)
    assert not r["block"] and r["ev_c"] > 10
    dear = {"asks": [(0.96, 1000)], "bids": [(0.95, 1000)]}
    r = price_check(dear, 0.97, 20.0)
    assert r["block"] and "очікуваний прибуток" in r["why"] and r["ev_c"] < 1.0           # 0.95 trusted - 0.96 price < 0
    over_cap = {"asks": [(0.985, 1000)], "bids": [(0.98, 1000)]}
    assert price_check(over_cap, 0.999, 20.0)["block"]
    wide = {"asks": [(0.80, 1000)], "bids": [(0.60, 1000)]}
    assert price_check(wide, 0.97, 20.0)["block"]
    thin = {"asks": [(0.80, 5)], "bids": [(0.79, 5)]}
    assert price_check(thin, 0.97, 50.0)["block"]
    assert price_check(None, 0.97, 20.0)["block"] and price_check({"asks": [], "bids": []}, 0.97, 20.0)["block"]
    # own history caps the trusted probability
    r = price_check(cheap, 0.97, 20.0, hist_wr=0.78)
    assert r["block"] and r["p_est"] == 0.78


def test_parse_book_filters_and_sorts():
    raw = {"asks": [{"price": "0.93", "size": "10"}, {"price": "0.91", "size": "5"}, {"price": "0.999", "size": "50"}, {"price": "x", "size": "1"}],
           "bids": [{"price": "0.88", "size": "3"}, {"price": "0.90", "size": "4"}]}
    b = parse_book(raw)
    assert b["asks"] == [(0.91, 5.0), (0.93, 10.0)] and b["bids"][0] == (0.90, 4.0)


# ------------------------------------------------------------------ feed parsers
def test_parse_pb_spot_and_twap_and_snapshot():
    st = PriceStore(["BTC", "ETH"])
    now = time.time()
    assert parse_pb(st, {"channel": "price.crypto", "payload": {"symbol": "btcusd", "data": [{"timestamp": now * 1000, "value": 65000.5}]}}) == "spot"
    assert st.cl["BTC"][-1][1] == 65000.5 and st.best("BTC")[1] == "chainlink"
    assert parse_pb(st, {"channel": "price.crypto.twap", "payload": {"symbol": "btcusd", "timestamp": now * 1000, "value": 65001.0}}) == "twap"
    assert st.twap_at("BTC", now, 2.0) == 65001.0
    assert parse_pb(st, {"channel": "price.crypto", "payload": {"symbol": "dogeusd", "value": 1, "timestamp": now}}) == "ignored"
    assert parse_pb(st, {"op": "authed"}) == "op"
    old = {"channel": "price.crypto", "snapshot": True, "payload": {"symbol": "ethusd", "data": [{"timestamp": (now - 300) * 1000, "value": 3000.0}]}}
    parse_pb(st, old)
    assert st.best("ETH") is None                             # a stale snapshot must not look like a live price


def test_parse_cb_and_best_prefers_chainlink():
    st = PriceStore(["BTC"])
    assert parse_cb(st, json.dumps({"type": "ticker", "product_id": "BTC-USD", "price": "64000.1"}))
    assert not parse_cb(st, json.dumps({"type": "heartbeat"})) and not parse_cb(st, "not json")
    assert st.best("BTC")[1] == "coinbase"
    st.add_cl("BTC", time.time(), 64010.0, live=True)
    assert st.best("BTC")[1] == "chainlink"


# ------------------------------------------------------------------ web
def make_client(monkeypatch, password="s3cret"):
    monkeypatch.setattr(CFG, "dashboard_password", password)
    monkeypatch.setattr(CFG, "tg_on", False)
    st = PriceStore(["BTC"])
    eng = Engine(st, object(), None) if False else Engine(st, type("P", (), {"diag": {}})(), None)
    return TestClient(make_app(Runtime(eng, None, st, eng.pm, background=False))), eng


def test_web_requires_password_and_health_is_open(monkeypatch):
    c, _ = make_client(monkeypatch)
    assert c.get("/health").json()["ok"] is True
    assert c.get("/api/status").status_code == 401
    assert c.get("/api/status", auth=("x", "wrong")).status_code == 401
    r = c.get("/api/status", auth=("x", "s3cret"))
    assert r.status_code == 200 and r.json()["mode"] == "paper" and "polybolt" in r.json()["cfg"]
    assert "Polymarket" in c.get("/", auth=("x", "s3cret")).text
    dump = json.dumps(r.json())
    assert "s3cret" not in dump


def test_web_disabled_without_password(monkeypatch):
    monkeypatch.setattr(CFG, "allow_no_password", False)
    c, _ = make_client(monkeypatch, password="")
    assert c.get("/api/status").status_code == 503
    assert c.get("/health").status_code == 200


def test_web_post_needs_csrf_header(monkeypatch):
    c, eng = make_client(monkeypatch)
    assert c.post("/api/pause?min=5", auth=("x", "s3cret")).status_code == 403
    r = c.post("/api/pause?min=5", auth=("x", "s3cret"), headers={"X-Requested-With": "pmbot"})
    assert r.status_code == 200 and eng.paused_until > time.time() + 200
    c.post("/api/resume", auth=("x", "s3cret"), headers={"X-Requested-With": "pmbot"})
    assert eng.paused_until == 0.0
    assert c.get("/api/history.csv", auth=("x", "s3cret")).text.startswith("id,ts,coin")


# ------------------------------------------------------------------ telegram backup roundtrip
def test_telegram_backup_pin_and_restore(monkeypatch):
    monkeypatch.setattr(CFG, "tg_token", "TOKEN123")
    monkeypatch.setattr(CFG, "tg_chats", ["42"])
    monkeypatch.setattr(CFG, "tg_on", True)
    stored = {"doc": None, "next_id": 100, "pinned": None, "deleted": []}

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/sendDocument"):
            body = request.read()
            start = body.find(b"\x1f\x8b")                      # gzip magic inside the multipart body
            stored["doc"] = body[start:body.rfind(b"\r\n--")]
            stored["next_id"] += 1
            return httpx.Response(200, json={"ok": True, "result": {"message_id": stored["next_id"]}})
        if path.endswith("/pinChatMessage"):
            stored["pinned"] = json.loads(request.content)["message_id"]
            return httpx.Response(200, json={"ok": True, "result": True})
        if path.endswith("/deleteMessage"):
            stored["deleted"].append(json.loads(request.content)["message_id"])
            return httpx.Response(200, json={"ok": True, "result": True})
        if path.endswith("/getChat"):
            return httpx.Response(200, json={"ok": True, "result": {"pinned_message": {
                "message_id": stored["pinned"], "document": {"file_name": "bot_state.json.gz", "file_id": "FID"}}}})
        if path.endswith("/getFile"):
            return httpx.Response(200, json={"ok": True, "result": {"file_path": "docs/file.gz"}})
        if "/file/bot" in path:
            return httpx.Response(200, content=stored["doc"])
        return httpx.Response(404, json={"ok": False, "description": "nope"})

    tg = Telegram(httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    state = {"v": 1, "saved": 123.0, "wallet": {"balance": 777.7}, "ledger": {"recs": [{"id": 1, "coin": "BTC"}], "next": 2}}
    assert asyncio.run(tg.backup(state)) is True and stored["pinned"] == 101
    assert asyncio.run(tg.backup(state)) is True and stored["pinned"] == 102 and stored["deleted"] == [101]     # old copy removed
    restored = asyncio.run(tg.restore())
    assert restored == state


def test_token_never_reaches_scrubbed_errors(monkeypatch):
    monkeypatch.setattr(CFG, "tg_token", "SECRETTOKEN")
    from pm_telegram import scrub
    assert "SECRETTOKEN" not in scrub("failed https://api.telegram.org/botSECRETTOKEN/sendMessage")


def test_book_message_explains_a_nearly_decided_market():
    raw = {"asks": [{"price": "0.995", "size": "500"}, {"price": "0.999", "size": "900"}], "bids": [{"price": "0.99", "size": "10"}]}
    b = parse_book(raw)
    assert b["asks"] == [] and b["raw_best_ask"] == 0.995
    r = price_check(b, 0.99, 20.0)
    assert r["block"] and "майже вирішено" in r["why"] and "99.5" in r["why"]
    empty = price_check({"asks": [], "bids": [], "raw_best_ask": None}, 0.99, 20.0)
    assert empty["block"] and "продавців немає" in empty["why"] and not empty.get("book_error")
    failed = price_check(None, 0.99, 20.0)
    assert failed["block"] and failed["book_error"] and "не вдалося отримати" in failed["why"]


def test_coinbase_base_level_works_for_thinly_traded_coins():
    st = PriceStore(["DOGE"])
    start = 1_000_000.0
    assert st.cb_level_at("DOGE", start) is None                       # nothing seen at all
    for i, s in enumerate((-50, -30, -9)):                              # only 3 trades in the last minute (DOGE-like)
        st.add_cb("DOGE", 0.0460 + i * 1e-5, now=start + s)
    assert st.cb_level_at("DOGE", start) == pytest.approx(0.04602)    # falls back to the last trade
    st2 = PriceStore(["DOGE"])
    st2.add_cb("DOGE", 0.05, now=start - 400)                           # last trade too old to trust
    assert st2.cb_level_at("DOGE", start) is None
    st3 = PriceStore(["DOGE"])
    for s in range(-58, 0, 5):                                          # enough ticks: use the 60 s mean like Polymarket's open
        st3.add_cb("DOGE", 0.0470, now=start + s)
    assert st3.cb_level_at("DOGE", start) == pytest.approx(0.0470)


def test_price_check_gap_guard(monkeypatch):
    monkeypatch.setattr(CFG, "pc_max_gap", 0.10)
    cheap = {"asks": [(0.62, 1000)], "bids": [(0.61, 1000)]}
    r = price_check(cheap, 0.97, 20.0)
    assert r["block"] and "ринок не згоден" in r["why"] and r["ev_c"] > 20      # a huge "edge" is the symptom, not the opportunity
    near = {"asks": [(0.90, 1000)], "bids": [(0.89, 1000)]}
    assert not price_check(near, 0.97, 20.0)["block"]                           # 7 points apart: fine
    monkeypatch.setattr(CFG, "pc_max_gap", 0.0)
    assert not price_check(cheap, 0.97, 20.0)["block"]                          # guard switched off


def test_polymarket_client_tells_empty_book_from_failure_and_missing_market():
    from pm_polymarket import PMClient

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "gamma-api" in url:
            if "-123" in url:
                return httpx.Response(200, json=[{"markets": [{"outcomes": ["Up", "Down"], "clobTokenIds": ["tU", "tD"]}]}])
            return httpx.Response(200, json=[])                                   # market not found
        if "clob.polymarket.com/book" in url:
            if request.url.params.get("token_id") == "tU":
                return httpx.Response(200, json={"asks": [], "bids": [{"price": "0.97", "size": "10"}]})
            return httpx.Response(500, json={"error": "boom"})
        return httpx.Response(404)

    pm = PMClient(httpx.AsyncClient(transport=httpx.MockTransport(handler)))

    async def go():
        a = await pm.side_book("BTC", TF, 123, "UP")        # reachable book without sellers
        b = await pm.side_book("BTC", TF, 123, "DOWN")      # request fails
        c = await pm.side_book("BTC", TF, 999, "UP")        # no such market
        return a, b, c
    a, b, c = asyncio.run(go())
    assert a is not None and a["asks"] == [] and b is None and c is None
    assert pm.diag["book_empty"] == 1 and pm.diag["book_err"] == 1 and pm.diag["no_tokens"] == 1
