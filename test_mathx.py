import asyncio
import math
import random

import pytest

import pm_mathx as m


def test_t4_cdf_symmetry_and_range():
    assert m.t4_cdf(0.0) == pytest.approx(0.5)
    for x in (0.3, 1.0, 2.5, 6.0):
        assert m.t4_cdf(x) + m.t4_cdf(-x) == pytest.approx(1.0)
        assert 0.5 < m.t4_cdf(x) < 1.0
    # heavier tails than the normal curve: less certain far from the centre
    z = 3.0
    assert m.t4_cdf(z * math.sqrt(2)) < m.phi(z)


def test_wilson_lower_penalises_small_samples():
    assert m.wilson_lower(0, 0) == 0.0
    small = m.wilson_lower(39, 40)       # 97.5% measured
    big = m.wilson_lower(1170, 1200)     # 97.5% measured
    assert small < big < 0.975
    assert 0.88 < small < 0.95


def test_fee_is_largest_at_fifty_cents_and_tiny_near_edges():
    assert m.fee_per_share(0.5) > m.fee_per_share(0.9) > m.fee_per_share(0.98)
    assert m.fee_per_share(0.5) == pytest.approx(0.25 * 0.0625)
    assert m.fee_per_share(0.0) == 0.0 and m.fee_per_share(1.0) == 0.0


def test_max_price_for_ev():
    x = m.max_price_for_ev(0.95, 0.01)
    assert 0.93 < x < 0.95
    assert 0.95 - x - m.fee_per_share(x) == pytest.approx(0.01, abs=1e-4)
    assert m.max_price_for_ev(0.02, 0.05) == 0.0


def test_fill_buy_walks_the_book():
    asks = [(0.90, 10), (0.92, 10), (0.95, 100)]
    f = m.fill_buy(asks, 9.0)                       # fits in the first level
    assert f["vwap"] == pytest.approx(0.90) and f["slippage_c"] == 0 and f["enough"]
    f = m.fill_buy(asks, 20.0)                      # 9.0 + 11.0 -> second level touched
    assert f["levels"] == 3 or f["levels"] == 2
    assert 0.90 < f["vwap"] < 0.95 and f["slippage_c"] > 0 and f["enough"]
    f = m.fill_buy([(0.9, 1)], 50.0)                # thin book
    assert not f["enough"] and f["fill_ratio"] < 0.1
    assert m.fill_buy([], 10)["shares"] == 0


def test_kelly_guards():
    # no edge -> zero stake
    assert m.kelly_stake(1000, 0.95, 0.90, 0.25, 0.05) == 0.0
    # positive edge -> positive but capped
    s = m.kelly_stake(1000, 0.80, 0.97, 0.25, 0.05)
    assert 0 < s <= 50.0 + 1e-9
    # more edge = bigger stake (until the cap)
    s1 = m.kelly_stake(1000, 0.80, 0.85, 1.0, 1.0)
    s2 = m.kelly_stake(1000, 0.80, 0.95, 1.0, 1.0)
    assert s2 > s1 > 0
    # degenerate input
    assert m.kelly_stake(1000, 1.0, 0.99, 0.25, 0.05) == 0.0
    assert m.kelly_stake(1000, 0.0, 0.99, 0.25, 0.05) == 0.0
    assert m.kelly_stake(0, 0.5, 0.99, 0.25, 0.05) == 0.0
    # no probability at all: the floor, never the cap
    assert m.kelly_stake(1000, 0.5, None, 0.25, 0.05, no_signal_fraction=0.0) == 0.0
    assert m.kelly_stake(1000, 0.5, None, 0.25, 0.05, no_signal_fraction=0.01) == pytest.approx(10.0)


def test_outcome_tokens_any_order_and_json_strings():
    assert m.outcome_tokens(["Up", "Down"], ["a", "b"]) == {"UP": "a", "DOWN": "b"}
    assert m.outcome_tokens(["Down", "Up"], ["a", "b"]) == {"UP": "b", "DOWN": "a"}
    assert m.outcome_tokens('["Down", "Up"]', '["a", "b"]') == {"UP": "b", "DOWN": "a"}
    assert m.outcome_tokens(["Yes", "No"], ["a", "b"]) == {}
    assert m.outcome_tokens(None, None) == {}


def test_retry_succeeds_after_failures_and_raises_at_the_end():
    calls = {"n": 0}

    async def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise RuntimeError("boom")
        return "ok"

    assert asyncio.run(m.retry(flaky, tries=3, delays=(0.001,))) == "ok" and calls["n"] == 3

    async def always():
        raise ValueError("x")

    with pytest.raises(ValueError):
        asyncio.run(m.retry(always, tries=2, delays=(0.001,)))


def _walk(rng, n, sig_bps_per_sqrt_s, p0=100.0):
    pts, p = [], p0
    for t in range(n + 1):
        pts.append((float(t), p))
        p *= math.exp(rng.gauss(0, sig_bps_per_sqrt_s * 1e-4))
    return pts


def test_prob_side_basic_properties():
    rng = random.Random(1)
    path = _walk(rng, 300, 1.0)
    t = 150
    series = [(a, b) for a, b in path if a <= t]
    price = series[-1][1]
    up = m.prob_side(price * 0.997, price, t, series, 300, "UP")        # open 30 bps below price (~3 sigma) -> UP very likely
    dn = m.prob_side(price * 0.997, price, t, series, 300, "DOWN")
    assert up["p_eff"] > 0.99 and dn["p_eff"] < 0.01
    assert up["p_eff"] <= up["p_norm"] + 1e-12 and up["p_eff"] <= up["p_t"] + 1e-12
    assert up["touch"] is not None and 0 <= up["touch"] <= 1
    assert m.prob_side(price, price, t, series[:5], 300, "UP") is None   # too little history


def test_model_is_calibrated_on_a_random_walk():
    """If the world is a driftless random walk, then of all windows where the model says ~p, a fraction ~p must really win.
    This checks the implementation (TWAP variance, sigma estimate), not that the market is a random walk."""
    rng = random.Random(7)
    T, t_check = 300, 150
    bins = {}
    for _ in range(2500):
        path = _walk(rng, T, 1.0)
        series = [(a, b) for a, b in path if a <= t_check]
        price = series[-1][1]
        # open placed at a random distance from the price, in units of the typical noise
        open_px = price * (1 - rng.uniform(-3.0, 3.0) * 1e-4 * math.sqrt(150) / 2.2)
        final = sum(p for a, p in path if a >= T - 60) / len([1 for a, _ in path if a >= T - 60])
        res = m.prob_side(open_px, price, t_check, series, T, "UP")
        if res is None:
            continue
        key = min(int(res["p_norm"] * 10), 9)
        b = bins.setdefault(key, [0, 0, 0.0])
        b[0] += 1
        b[1] += 1 if final >= open_px else 0
        b[2] += res["p_norm"]
    checked = 0
    for k, (n, wins, sp) in bins.items():
        if n >= 150:
            checked += 1
            assert abs(wins / n - sp / n) < 0.06, (k, n, wins / n, sp / n)
    assert checked >= 4
