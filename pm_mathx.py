"""Pure math. No network, no global state. Everything here is covered by test_mathx.py.

Ideas taken from the two source projects:
  * model of the final 60 s TWAP as a driftless random walk, with fat tails (Terminal-v1)
  * Wilson lower bound for honest win-rate estimates (Terminal-v1)
  * order-book walk for VWAP / slippage and fractional Kelly with guards (Polymarket_trader)
  * outcome-token orientation and jittered retries (Polymarket_trader)
"""
import asyncio
import json
import math
import random
from typing import Awaitable, Callable, Dict, List, Optional, Sequence, Tuple

Book = Sequence[Tuple[float, float]]   # [(price, size_in_shares), ...] sorted from best to worst


# ----------------------------------------------------------------------------- probability model
def phi(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def t4_cdf(x: float) -> float:
    """CDF of Student-t with 4 degrees of freedom (closed form). Fat tails: crypto jumps more than a normal curve admits."""
    return 0.5 + 0.375 * (x / math.sqrt(1.0 + x * x / 4.0)) * (1.0 - (x * x / (1.0 + x * x / 4.0)) / 12.0)


def realized_sigma(series: Sequence[Tuple[float, float]], max_pts: int = 80) -> Optional[float]:
    """Realized volatility per sqrt(second) (relative, drift-free) from the latest (t, price) points."""
    pts = list(series)[-max_pts:]
    if len(pts) < 8:
        return None
    s2, total = 0.0, 0.0
    for (t0, p0), (t1, p1) in zip(pts, pts[1:]):
        dt = t1 - t0
        if dt <= 0 or p0 <= 0 or p1 <= 0:
            continue
        r = math.log(p1 / p0)
        s2 += r * r
        total += dt
    if total <= 0:
        return None
    return max(math.sqrt(s2 / total), 3e-5)


def final_twap_stats(open_px: float, price: float, t_now: float, series: Sequence[Tuple[float, float]],
                     T: float, twap_w: float = 60.0) -> Optional[Tuple[float, float]]:
    """(expected final TWAP, its standard deviation) in price units. The market settles on the mean of the last
    `twap_w` seconds, not on the last tick, so the variance is much smaller than a spot-price model would give."""
    if not open_px or not price:
        return None
    sig = realized_sigma(series)
    if sig is None:
        return None
    sigma = sig * price
    if t_now <= T - twap_w:
        a = (T - twap_w) - t_now
        mean = price
        var = sigma * sigma * (a + twap_w / 3.0)
    else:
        f = min(1.0, (t_now - (T - twap_w)) / twap_w)
        obs = [p for t, p in series if t >= T - twap_w]
        m_obs = sum(obs) / len(obs) if obs else price
        r = max(T - t_now, 0.0)
        mean = f * m_obs + (1 - f) * price
        var = ((1 - f) ** 2) * sigma * sigma * (r / 3.0)
    var = max(var, sigma * sigma * 0.5)          # never claim certainty
    return mean, math.sqrt(var)


def prob_side(open_px: float, price: float, t_now: float, series, T: float, side: str) -> Optional[dict]:
    """Probability that `side` wins, by a normal model and by a fat-tailed one; p_eff is the smaller (the honest one).
    z = distance of the expected final TWAP from the open in standard deviations (positive = in favour of `side`).
    touch = chance the spot price still touches the open before the end (reflection principle; an informational risk number)."""
    ms = final_twap_stats(open_px, price, t_now, series, T)
    sig = realized_sigma(series)
    if ms is None or sig is None:
        return None
    mean, std = ms
    sgn = 1.0 if side == "UP" else -1.0
    z = sgn * (mean - open_px) / std
    left = max(T - t_now, 1.0)
    sd_rem = sig * price * math.sqrt(left)
    cur = sgn * (price - open_px)
    touch = 1.0 if cur <= 0 else (min(1.0, 2.0 * (1.0 - phi(cur / sd_rem))) if sd_rem > 0 else None)
    p_n, p_t = phi(z), t4_cdf(z * math.sqrt(2.0))
    return {"z": z, "p_norm": p_n, "p_t": p_t, "p_eff": min(p_n, p_t), "touch": touch,
            "std_bps": std / open_px * 1e4, "sigma": sig}


# ----------------------------------------------------------------------------- fees and statistics
def fee_per_share(p: float, rate: float = 0.25) -> float:
    """Approximate Polymarket taker fee for short crypto markets: rate * (p*(1-p))**2 per share.
    This is an approximation inherited from Terminal-v1: check it against the current Polymarket fee schedule."""
    p = min(max(p, 0.0), 1.0)
    return rate * (p * (1.0 - p)) ** 2


def wilson_lower(wins: int, n: int, z: float = 1.645) -> float:
    """Lower bound (one-sided 95%) of a measured win rate, as a fraction. Small samples are penalised."""
    if n <= 0:
        return 0.0
    p = wins / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    a = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (c - a) / d)


def max_price_for_ev(p_est: float, min_ev: float, rate: float = 0.25) -> float:
    """Highest price x (0..1) such that p_est - x - fee(x) >= min_ev. 0.0 if even a 1-cent price is not worth it."""
    lo, hi = 0.01, 0.99
    if p_est - lo - fee_per_share(lo, rate) - min_ev < 0:
        return 0.0
    for _ in range(40):
        m = (lo + hi) / 2
        if p_est - m - fee_per_share(m, rate) - min_ev >= 0:
            lo = m
        else:
            hi = m
    return lo


# ----------------------------------------------------------------------------- order book and sizing
def fill_buy(asks: Book, usd: float) -> dict:
    """Walk the ask side and buy for `usd`. Returns shares, cost, vwap, best ask, slippage in cents and fill ratio."""
    out = dict(shares=0.0, cost=0.0, vwap=0.0, best=0.0, slippage_c=0.0, fill_ratio=0.0, levels=0, enough=False)
    if usd <= 0 or not asks:
        return out
    levels = [(float(p), float(s)) for p, s in asks if p > 0 and s > 0]
    if not levels:
        return out
    out["best"] = levels[0][0]
    remaining, shares, cost, used = float(usd), 0.0, 0.0, 0
    for p, s in levels:
        take = min(s, remaining / p)
        shares += take
        cost += take * p
        remaining -= take * p
        used += 1
        if remaining < 1e-9:
            break
    if shares <= 0:
        return out
    vwap = cost / shares
    out.update(shares=shares, cost=cost, vwap=vwap, slippage_c=max(0.0, (vwap - out["best"]) * 100.0),
               fill_ratio=cost / usd, levels=used, enough=remaining < 0.01)
    return out


def kelly_stake(balance: float, price: float, p: Optional[float], kelly_fraction: float, max_fraction: float,
                fee_rate: float = 0.25, no_signal_fraction: float = 0.0) -> float:
    """Fractional-Kelly stake in USD for a binary share that pays $1.
    Guards: no/zero probability or a degenerate price never gets the cap; fee is included in the cost per share."""
    if balance <= 0 or not price or price <= 0 or price >= 1.0:
        return 0.0
    if p is None or p <= 0:
        return balance * max(0.0, min(no_signal_fraction, max_fraction))
    p = min(p, 0.999)
    c = price + fee_per_share(price, fee_rate)          # real cost of one share
    if c >= 1.0:
        return 0.0
    b = (1.0 - c) / c
    full = max(0.0, (p * b - (1.0 - p)) / b)
    frac = min(full * kelly_fraction, max_fraction)
    return balance * frac if frac > 0 else 0.0


def outcome_tokens(outcomes, token_ids) -> Dict[str, str]:
    """{'UP': token, 'DOWN': token} no matter in which order Gamma returned them (values may be JSON strings)."""
    def lst(v):
        if isinstance(v, str):
            try:
                v = json.loads(v)
            except Exception:
                return []
        return list(v) if isinstance(v, (list, tuple)) else []
    outs, toks = lst(outcomes), lst(token_ids)
    res: Dict[str, str] = {}
    for o, t in zip(outs, toks):
        name = str(o).strip().lower()
        if name == "up":
            res["UP"] = str(t)
        elif name == "down":
            res["DOWN"] = str(t)
    return res


async def retry(fn: Callable[[], Awaitable], tries: int = 3, delays: Tuple[float, ...] = (0.3, 1.5, 6.0)):
    """Await fn() up to `tries` times with jittered back-off (0.5x..1.5x) so parallel callers do not retry in lockstep."""
    last: Optional[BaseException] = None
    for i in range(tries):
        try:
            return await fn()
        except asyncio.CancelledError:
            raise
        except Exception as e:      # noqa: BLE001
            last = e
            if i < tries - 1:
                await asyncio.sleep(delays[min(i, len(delays) - 1)] * (0.5 + random.random()))
    assert last is not None
    raise last
