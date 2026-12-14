"""Own recorded statistics. They feed the accuracy gate and the reports.

Calib  : for every window and coin, at fixed checkpoints, the bot records who leads and by how many sigmas, and later whether
         the leader really won. That is the ground truth for "when the model is X sure, how often is it right?", and it does
         not depend on whether a trade was taken.
Ledger : every signal (taken or skipped by a filter), with the result, so the filters can be judged by what they blocked.
"""
import math
import time
from collections import deque
from typing import Deque, Dict, List, Optional

from pm_mathx import wilson_lower

Z_BANDS = (1.0, 1.5, 2.0, 2.5, 3.0)
P_BIN = 0.02


def z_band(z: float) -> Optional[float]:
    band = None
    for b in Z_BANDS:
        if z >= b:
            band = b
    return band


class Calib:
    def __init__(self) -> None:
        self.cells: Dict[str, List[int]] = {}      # "tf|cp|band" -> [n, wins]
        self.bins: Dict[str, List[float]] = {}     # "tf|pbin"    -> [n, wins, sum_p]

    @staticmethod
    def _ck(tf: str, cp: int, band: float) -> str:
        return f"{tf}|{cp}|{band}"

    def add(self, tf: str, cp: int, z: float, p_eff: float, win: bool) -> None:
        b = z_band(z)
        if b is not None:
            c = self.cells.setdefault(self._ck(tf, cp, b), [0, 0])
            c[0] += 1
            c[1] += 1 if win else 0
        pb = f"{tf}|{round(math.floor(p_eff / P_BIN) * P_BIN, 2)}"
        x = self.bins.setdefault(pb, [0, 0, 0.0])
        x[0] += 1
        x[1] += 1 if win else 0
        x[2] += p_eff

    def cell(self, tf: str, cps, t: float, z: float) -> Optional[dict]:
        """Recorded stats for the latest checkpoint at/below second t and the z-band; None if there is no such cell yet."""
        cp = max([c for c in cps if c <= t], default=None)
        b = z_band(z)
        if cp is None or b is None:
            return None
        c = self.cells.get(self._ck(tf, cp, b))
        if not c or c[0] <= 0:
            return None
        n, w = c
        return {"cp": cp, "band": b, "n": n, "wins": w, "wr": w / n, "lb": wilson_lower(w, n)}

    def table(self, tf: str) -> List[dict]:
        rows = []
        for k, (n, w) in self.cells.items():
            t, cp, b = k.split("|")
            if t == tf and n:
                rows.append({"cp": int(cp), "band": float(b), "n": n, "wr": round(w / n, 4), "lb": round(wilson_lower(w, n), 4)})
        return sorted(rows, key=lambda r: (r["cp"], r["band"]))

    def calibration(self, tf: str) -> List[dict]:
        rows = []
        for k, (n, w, sp) in self.bins.items():
            t, pb = k.split("|")
            if t == tf and n:
                rows.append({"p_from": float(pb), "n": int(n), "said": round(sp / n, 4), "real": round(w / n, 4)})
        return sorted(rows, key=lambda r: r["p_from"])

    def total(self) -> int:
        return int(sum(c[0] for c in self.cells.values()))

    def to_json(self) -> dict:
        return {"cells": self.cells, "bins": self.bins}

    def from_json(self, d: dict) -> None:
        self.cells = {k: [int(x) for x in v] for k, v in (d.get("cells") or {}).items()}
        self.bins = {k: [float(x) for x in v] for k, v in (d.get("bins") or {}).items()}
        for v in self.bins.values():
            v[0], v[1] = int(v[0]), int(v[1])


class Ledger:
    """One record per signal. status: 'taken' (paper position opened) or 'skipped' (a filter said no)."""

    def __init__(self, maxlen: int = 5000):
        self.recs: Deque[dict] = deque(maxlen=maxlen)
        self._next = 1

    def add(self, rec: dict) -> dict:
        rec["id"] = self._next
        rec.setdefault("ts", time.time())
        rec.setdefault("result", None)
        self._next += 1
        self.recs.append(rec)
        return rec

    def find(self, coin: str, tf: str, start: int) -> List[dict]:
        return [r for r in self.recs if r["coin"] == coin and r["tf"] == tf and r["start"] == start]

    def settle(self, coin: str, tf: str, start: int, actual: str, final: float) -> List[dict]:
        out = []
        for r in self.find(coin, tf, start):
            if r.get("result") is None:
                r["actual"], r["final"] = actual, final
                r["result"] = "win" if r["side"] == actual else "loss"
                out.append(r)
        return out

    def to_json(self) -> dict:
        return {"recs": list(self.recs), "next": self._next}

    def from_json(self, d: dict) -> None:
        self.recs = deque(d.get("recs") or [], maxlen=self.recs.maxlen)
        self._next = int(d.get("next") or (max([r["id"] for r in self.recs], default=0) + 1))


def summarize(recs: List[dict], status: str) -> dict:
    rs = [r for r in recs if r.get("status") == status and r.get("result") in ("win", "loss")]
    n = len(rs)
    w = sum(1 for r in rs if r["result"] == "win")
    return {"n": n, "wins": w, "wr": (w / n) if n else None, "lb": wilson_lower(w, n) if n else None}


def risk_report(trades: List[dict], deposit: float) -> dict:
    """Risk numbers over closed paper trades (each has 'pnl' in USD and 'closed_ts')."""
    ts = sorted([t for t in trades if t.get("pnl") is not None], key=lambda t: t.get("closed_ts", 0))
    n = len(ts)
    if n == 0:
        return {"n": 0}
    pnls = [t["pnl"] for t in ts]
    wins = sum(1 for p in pnls if p > 0)
    eq, peak, mdd, run, mx_ls = deposit, deposit, 0.0, 0, 0
    for p in pnls:
        eq += p
        peak = max(peak, eq)
        mdd = max(mdd, (peak - eq) / peak if peak > 0 else 0.0)
        run = run + 1 if p <= 0 else 0
        mx_ls = max(mx_ls, run)
    mean = sum(pnls) / n
    sd = math.sqrt(sum((p - mean) ** 2 for p in pnls) / (n - 1)) if n > 1 else 0.0
    tstat = mean / (sd / math.sqrt(n)) if sd > 0 else None
    srt = sorted(pnls)
    k = max(1, int(0.05 * n))
    return {"n": n, "wins": wins, "wr": wins / n, "wr_lb": wilson_lower(wins, n), "pnl": sum(pnls), "avg": mean,
            "t_stat": tstat, "max_dd_pct": mdd * 100.0, "max_loss_streak": mx_ls, "var5": srt[k - 1],
            "shortfall5": sum(srt[:k]) / k, "best": srt[-1], "worst": srt[0], "equity": deposit + sum(pnls)}
