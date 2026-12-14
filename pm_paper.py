"""Virtual wallet. Real prices and real order books, simulated money. There is no live-trading code in this project.

Sizing: fractional Kelly on the haircut model probability, capped by a percent of balance and by a USD ceiling.
Fill: walks the real ask side of the book (VWAP), so thin books cost what they would really cost.
Settlement: a share pays $1 if the side wins, else 0. Fee per share = rate * (p*(1-p))**2 (approximation, see mathx.fee_per_share).
"""
import time
from collections import deque
from datetime import datetime, timezone
from typing import Deque, Dict, List, Optional, Tuple

from pm_config import CFG
from pm_mathx import fee_per_share, fill_buy, kelly_stake


def _day(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")


class Wallet:
    def __init__(self) -> None:
        self.deposit = CFG.deposit
        self.balance = CFG.deposit
        self.open: Dict[str, dict] = {}
        self.closed: Deque[dict] = deque(maxlen=3000)
        self._next = 1

    # ---- helpers ----
    @staticmethod
    def key(coin: str, tf: str, start: int) -> str:
        return f"{coin}:{tf}:{start}"

    def equity(self) -> float:
        """Cash + open positions valued at cost."""
        return self.balance + sum(p["cost"] for p in self.open.values())

    def pnl_today(self, now: Optional[float] = None) -> float:
        d = _day(now or time.time())
        return sum(t["pnl"] for t in self.closed if _day(t["closed_ts"]) == d)

    # ---- risk ----
    def risk_block(self, coin: str, tf: str, side: str, start: int, now: Optional[float] = None) -> Optional[str]:
        if self.key(coin, tf, start) in self.open:
            return "вже є позиція в цьому ринку"
        if len(self.open) >= CFG.max_open:
            return f"максимум відкритих позицій ({CFG.max_open})"
        same = sum(1 for p in self.open.values() if p["tf"] == tf and p["start"] == start and p["side"] == side)
        if same >= CFG.max_same_dir:
            return f"{same} монет уже {side} у цьому вікні (ліміт кореляції {CFG.max_same_dir})"
        if self.pnl_today(now) <= -CFG.daily_loss_usd:
            return f"досягнуто денний ліміт збитку ({CFG.daily_loss_usd:g} USD)"
        return None

    # ---- open ----
    def plan_stake(self, price: float, p_est: Optional[float]) -> float:
        s = kelly_stake(self.balance, price, p_est, CFG.kelly_fraction, CFG.max_stake_pct, CFG.fee_rate)
        return min(s, CFG.max_stake_usd, self.balance * 0.999)

    def try_open(self, coin: str, tf: str, side: str, start: int, asks: List[Tuple[float, float]], p_est: Optional[float],
                 rec_id: Optional[int] = None, now: Optional[float] = None) -> Tuple[Optional[dict], str]:
        now = now or time.time()
        why = self.risk_block(coin, tf, side, start, now)
        if why:
            return None, why
        if not asks:
            return None, "у книзі немає пропозицій"
        stake = self.plan_stake(asks[0][0], p_est)
        if stake < CFG.min_stake_usd:
            return None, f"ставка Kelly {stake:.2f} < {CFG.min_stake_usd:g} USD (за цієї ціни переваги немає)"
        f = fill_buy(asks, stake)
        if not f["enough"]:
            return None, f"книга замала: виконується лише {f['fill_ratio'] * 100:.0f}% з {stake:.0f} USD"
        if f["slippage_c"] > CFG.pc_max_slip_c:
            return None, f"проковзування {f['slippage_c']:.1f}¢ > {CFG.pc_max_slip_c:g}¢"
        fee = f["shares"] * fee_per_share(f["vwap"], CFG.fee_rate)
        if f["cost"] + fee > self.balance:
            return None, "недостатньо балансу"
        self.balance -= f["cost"] + fee
        pos = {"id": self._next, "coin": coin, "tf": tf, "side": side, "start": start, "opened_ts": now, "rec_id": rec_id,
               "shares": f["shares"], "cost": f["cost"], "vwap": f["vwap"], "best": f["best"], "slip_c": f["slippage_c"],
               "fee": fee, "p_est": p_est, "status": "open"}
        self._next += 1
        self.open[self.key(coin, tf, start)] = pos
        return pos, ""

    # ---- settle / correct ----
    @staticmethod
    def _apply(pos: dict, actual: str) -> None:
        win = pos["side"] == actual
        pos["result"] = "win" if win else "loss"
        pos["payout"] = pos["shares"] if win else 0.0
        pos["pnl"] = pos["payout"] - pos["cost"] - pos["fee"]

    def settle(self, coin: str, tf: str, start: int, actual: str, now: Optional[float] = None) -> Optional[dict]:
        pos = self.open.pop(self.key(coin, tf, start), None)
        if not pos:
            return None
        self._apply(pos, actual)
        self.balance += pos["payout"]
        pos["status"], pos["actual"], pos["closed_ts"] = "closed", actual, now or time.time()
        self.closed.append(pos)
        return pos

    def correct(self, coin: str, tf: str, start: int, official: str) -> Optional[dict]:
        """Polymarket's official result differs from the bot's own: redo the payout of that closed position."""
        for pos in reversed(self.closed):
            if pos["coin"] == coin and pos["tf"] == tf and pos["start"] == start:
                if pos.get("actual") == official:
                    return None
                self.balance -= pos["payout"]
                self._apply(pos, official)
                self.balance += pos["payout"]
                pos["actual"], pos["corrected"] = official, True
                return pos
        return None

    # ---- persistence ----
    def to_json(self) -> dict:
        return {"deposit": self.deposit, "balance": self.balance, "open": self.open, "closed": list(self.closed), "next": self._next}

    def from_json(self, d: dict) -> None:
        self.deposit = float(d.get("deposit", CFG.deposit))
        self.balance = float(d.get("balance", self.deposit))
        self.open = dict(d.get("open") or {})
        self.closed = deque(d.get("closed") or [], maxlen=self.closed.maxlen)
        self._next = int(d.get("next") or 1)

    def reset(self) -> None:
        self.__init__()
