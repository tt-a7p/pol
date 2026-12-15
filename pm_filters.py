"""Entry filters. Pure functions: data in, verdict out. The engine decides what to do with the verdict.

A candidate signal must pass, in this order:
  model gate (in engine)  ->  reversal filter  ->  accuracy gate (own history)  ->  price control (book, fee, EV)
A blocked candidate is not discarded: the engine keeps re-checking it for the rest of the window and records the last reason.
"""
import math
from typing import Dict, List, Optional, Sequence, Tuple

from pm_config import CFG, TF
from pm_mathx import fee_per_share, fill_buy, max_price_for_ev
from pm_stats import Calib


def _ago(series: Sequence[Tuple[float, float]], t_now: float, seconds: float) -> Optional[float]:
    target = t_now - seconds
    return next((p for t, p in reversed(series) if t <= target), None)


def rev_check(series: Sequence[Tuple[float, float]], side: str, open_px: float, price: float, t: float, tf: TF,
              sigma: float, ref_mom10_bps: Optional[float] = None) -> dict:
    """Is the move still going our way? Blocks when (a) price already crossed the open, (b) it moved against the side over the
    lookback by more than normal noise, (c) it gave back a big share of its recent peak, (d) the exchange moves against us."""
    out = {"block": False, "why": "", "mom_bps": None, "retrace": None}
    if not CFG.rev_on or not open_px:
        return out
    sgn = 1.0 if side == "UP" else -1.0
    cur = sgn * (price - open_px) / open_px * 1e4
    why: List[str] = []
    if cur <= 0:
        why.append("ціна вже по інший бік від open")
    p0 = _ago(series, t, CFG.rev_lookback)
    if p0 and p0 > 0:
        mom = sgn * (price / p0 - 1.0) * 1e4
        out["mom_bps"] = round(mom, 2)
        thr = CFG.rev_mom_z * sigma * math.sqrt(CFG.rev_lookback) * 1e4
        if mom < -thr:
            why.append(f"рух {mom:+.1f} bps проти сторони за {CFG.rev_lookback:g} с (звичайний шум {thr:.1f})")
    age = CFG.rev_peak_age * tf.k
    peak = cur
    for ts, p in series:
        if ts >= t - age:
            peak = max(peak, sgn * (p - open_px) / open_px * 1e4)
    if peak >= CFG.rev_min_peak_bps * tf.lead_scale and cur < peak:
        ret = (peak - cur) / peak
        out["retrace"] = round(ret, 2)
        if ret >= CFG.rev_retrace:
            why.append(f"віддала {ret * 100:.0f}% нещодавнього піку ({peak:.1f} bps)")
    if ref_mom10_bps is not None:
        rm = sgn * ref_mom10_bps
        if rm < -CFG.rev_ref_bps:
            why.append(f"біржова ціна рушила {rm:+.1f} bps проти сторони за 10 с")
    if why:
        out["block"], out["why"] = True, "ризик розвороту: " + "; ".join(why)
    return out


def jump_check(series: Sequence[Tuple[float, float]], t: float, price: float, sigma: float, span: float = 10.0) -> Optional[float]:
    """Size of the latest move in units of this coin's normal noise (sigma*sqrt(span)); None if unknown. A spike of
    NEWS_JUMP_Z sigmas or more means 'news-like': the engine then pauses that coin for NEWS_COOLDOWN_SEC."""
    p0 = _ago(series, t, span)
    if not p0 or p0 <= 0 or price <= 0 or sigma <= 0:
        return None
    return abs(math.log(price / p0)) / (sigma * math.sqrt(span))


def acc_check(calib: Calib, tf: TF, t: float, z: float) -> dict:
    """Accuracy gate: our own recorded statistics for this second + strength of lead must prove a high enough win rate
    (Wilson lower bound). With too little history the signal passes (data is being collected) unless ACC_STRICT=true."""
    out = {"block": False, "why": "", "cell": None}
    if not CFG.acc_on:
        return out
    c = calib.cell(tf.key, tf.cps, t, z)
    out["cell"] = c
    if c is None or c["n"] < CFG.acc_min_n:
        if CFG.acc_strict:
            out["block"], out["why"] = True, "accuracy gate: ще замало власної історії для такої ситуації"
        return out
    if c["lb"] < CFG.acc_min_lb:
        out["block"] = True
        out["why"] = (f"accuracy gate: історія {c['wr'] * 100:.0f}% (нижня межа {c['lb'] * 100:.0f}%, n={c['n']}) "
                      f"< {CFG.acc_min_lb * 100:.0f}%")
    return out


def price_check(book: Optional[dict], p_eff: float, stake_hint: float, hist_wr: Optional[float] = None) -> dict:
    """Is the price worth it? Edge = (probability we trust) - (average fill price) - fee. The probability we trust is the model
    value minus a haircut, and never above what our own history measured in this situation."""
    out = {"block": False, "why": "", "ok_data": False}
    if book is None:                       # the request failed or the market was not found: a data problem, not a market state
        out["block"], out["why"], out["book_error"] = True, "книгу ордерів не вдалося отримати (збій запиту)", True
        return out
    asks = book.get("asks") or []
    bids = book.get("bids") or []
    if not asks:
        raw = book.get("raw_best_ask")
        out["block"] = True
        out["why"] = (f"найкраща пропозиція {raw * 100:.1f}¢: результат майже вирішено, вигоди немає" if raw
                      else "продавців немає: ринок майже вирішений")
        return out
    ask = asks[0][0]
    bid = bids[0][0] if bids else None
    f = fill_buy(asks, max(stake_hint, CFG.min_stake_usd))
    avg = f["vwap"] or ask
    fee = fee_per_share(avg, CFG.fee_rate)
    p_est = p_eff - CFG.pc_haircut
    if hist_wr is not None:
        p_est = min(p_est, hist_wr)
    ev_c = (p_est - avg - fee) * 100.0
    max_px = min(max_price_for_ev(p_est, CFG.pc_min_ev_c / 100.0, CFG.fee_rate), CFG.pc_max_price_c / 100.0)
    spread_c = (ask - bid) * 100.0 if bid is not None else None
    out.update(ok_data=True, ask=round(ask, 4), bid=None if bid is None else round(bid, 4), avg=round(avg, 4), p_est=round(p_est, 4),
               fee_c=round(fee * 100, 2), ev_c=round(ev_c, 2), slip_c=round(f["slippage_c"], 2), max_px=round(max_px, 4),
               spread_c=None if spread_c is None else round(spread_c, 1), asks=asks)
    if not CFG.pc_on:
        return out
    why = []
    gap = p_eff - avg
    if CFG.pc_max_gap > 0 and gap > CFG.pc_max_gap:
        why.append(f"ринок не згоден з моделлю: модель {p_eff * 100:.0f}%, ринок просить {avg * 100:.0f}¢ "
                   f"(різниця {gap * 100:.0f} п.п. > {CFG.pc_max_gap * 100:.0f}); найімовірніше, помилка в даних")
    if ask > CFG.pc_max_price_c / 100.0:
        why.append(f"ціна {ask * 100:.0f}¢ вища за ліміт {CFG.pc_max_price_c:g}¢")
    if ev_c < CFG.pc_min_ev_c:
        tail = f"; вигідно купувати до {max_px * 100:.0f}¢" if max_px > 0 else ""
        why.append(f"очікуваний прибуток {ev_c:+.1f}¢ на акцію після комісії < {CFG.pc_min_ev_c:g}¢ (ціна {avg * 100:.0f}¢, ймовірність {p_est * 100:.0f}%){tail}")
    if spread_c is not None and spread_c > CFG.pc_max_spread_c:
        why.append(f"спред {spread_c:.1f}¢ > {CFG.pc_max_spread_c:g}¢")
    if f["slippage_c"] > CFG.pc_max_slip_c:
        why.append(f"проковзування {f['slippage_c']:.1f}¢ > {CFG.pc_max_slip_c:g}¢")
    if not f["enough"]:
        why.append("книга замала для планової ставки")
    if why:
        out["block"], out["why"] = True, "ціна: " + "; ".join(why)
    return out
