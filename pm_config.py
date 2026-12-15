"""All settings come from environment variables (Render -> Environment). Every value has a safe default.
Secrets are never logged. Paper mode only: this version has no code path that sends real orders."""
import math
import os
from typing import Dict, List, Optional

BUILD_TAG = "v2.2.2-paper"


def _s(name: str, default: str = "") -> str:
    return (os.getenv(name, default) or "").strip()


def _b(name: str, default: bool) -> bool:
    v = _s(name, "true" if default else "false").lower()
    return v in ("1", "true", "yes", "on")


def _f(name: str, default: float, lo: Optional[float] = None, hi: Optional[float] = None) -> float:
    try:
        v = float(_s(name, str(default)))
    except ValueError:
        v = default
    if lo is not None:
        v = max(lo, v)
    if hi is not None:
        v = min(hi, v)
    return v


def _i(name: str, default: int, lo: Optional[int] = None, hi: Optional[int] = None) -> int:
    return int(_f(name, default, lo, hi))


def _list(name: str, default: str) -> List[str]:
    return [x.strip() for x in _s(name, default).split(",") if x.strip()]


def clean_cred(v: str) -> str:
    """Trim copy/paste wrapping without silently changing the credential itself."""
    value = (v or "").strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ("\"", "'"):
        value = value[1:-1].strip()
    return value


def _first_env(*names: str) -> tuple[str, str]:
    """Return the first non-empty environment value and its variable name."""
    for name in names:
        value = os.getenv(name, "") or ""
        if value.strip():
            return clean_cred(value), name
    return "", ""


class TF:
    """One market timeframe. 5m is the base profile; longer windows scale thresholds with sqrt(time) and timings linearly."""

    def __init__(self, key: str, seconds: int, variant: str, min_seconds: float, checkpoints=(30, 60, 90, 120, 150, 180, 240)):
        self.key, self.seconds, self.variant = key, seconds, variant
        self.k = seconds / 300.0
        self.lead_scale = math.sqrt(self.k)
        self.min_seconds = min_seconds * self.k
        self.end_guard = 8.0 * self.k
        self.cps = tuple(int(round(c * self.k)) for c in checkpoints)

    def __repr__(self) -> str:
        return f"TF({self.key})"


class Config:
    def __init__(self) -> None:
        # --- access ---
        self.dashboard_password = _s("DASHBOARD_PASSWORD")
        self.allow_no_password = _b("ALLOW_NO_PASSWORD", False)     # local testing only
        self.tg_token = _s("TELEGRAM_BOT_TOKEN")
        self.tg_chats = [c for c in _list("TELEGRAM_CHAT_ID", "") if c]
        self.tg_on = bool(self.tg_token and self.tg_chats) and _b("TELEGRAM_ENABLED", True)
        # --- price feed credentials (optional: without them Coinbase is used) ---
        self.pb_key, self.pb_key_env = _first_env(
            "POLYMARKET_CLOB_API_KEY", "POLYMARKET_API_KEY", "CLOB_API_KEY"
        )
        self.pb_secret, self.pb_secret_env = _first_env(
            "POLYMARKET_CLOB_API_SECRET", "POLYMARKET_API_SECRET", "CLOB_API_SECRET"
        )
        self.pb_pass, self.pb_pass_env = _first_env(
            "POLYMARKET_CLOB_API_PASSPHRASE", "POLYMARKET_API_PASSPHRASE",
            "POLYMARKET_PASSPHRASE", "CLOB_API_PASSPHRASE"
        )
        self.pb_make_keys = _b("MAKE_KEYS", False)
        self.pb_key_setup = "environment"
        self.pb_key_setup_error = ""
        self.pb_private_key_present = bool(_s("POLYMARKET_PRIVATE_KEY"))
        self.pb_url = _s("POLYBOLT_URL", "wss://ws-live-v2.polymarket.com/ws")

        # MAKE_KEYS=1 means derive the L2 CLOB API key/secret/passphrase from
        # the wallet's L1 private key using Polymarket's official Python SDK.
        # Do this before starting the feed; never print or persist the secrets.
        if self.pb_make_keys and self.pb_private_key_present:
            try:
                private_key = clean_cred(_s("POLYMARKET_PRIVATE_KEY"))
                if private_key.startswith("0x"):
                    raw_key = private_key[2:]
                else:
                    raw_key = private_key
                if len(raw_key) != 64 or any(c not in "0123456789abcdefABCDEF" for c in raw_key):
                    raise ValueError("POLYMARKET_PRIVATE_KEY must be a 32-byte hex key")

                signature_type = _i("POLYMARKET_SIGNATURE_TYPE", 0, 0, 2)
                funder = clean_cred(_s("POLYMARKET_FUNDER_ADDRESS"))
                if signature_type in (1, 2) and not funder:
                    raise ValueError("POLYMARKET_FUNDER_ADDRESS is required for signature type 1 or 2")

                from py_clob_client.client import ClobClient

                client = ClobClient(
                    "https://clob.polymarket.com",
                    key=private_key if private_key.startswith("0x") else "0x" + private_key,
                    chain_id=137,
                    signature_type=signature_type,
                    funder=funder or None,
                )
                creds = client.create_or_derive_api_creds()
                key = getattr(creds, "api_key", None) or getattr(creds, "apiKey", None)
                secret = getattr(creds, "api_secret", None) or getattr(creds, "secret", None)
                passphrase = getattr(creds, "api_passphrase", None) or getattr(creds, "passphrase", None)
                if not all(isinstance(v, str) and v for v in (key, secret, passphrase)):
                    raise RuntimeError("Polymarket SDK returned an incomplete credential set")
                self.pb_key, self.pb_secret, self.pb_pass = key, secret, passphrase
                self.pb_key_env = self.pb_secret_env = self.pb_pass_env = "derived_from_private_key"
                self.pb_key_setup = "derived_from_private_key"
            except Exception as exc:  # noqa: BLE001 - keep Coinbase fallback available
                # Only the exception class is retained: SDK/network exceptions can
                # sometimes include request data. Never expose wallet material.
                self.pb_key_setup_error = type(exc).__name__

        self.pb_on = bool(self.pb_key and self.pb_secret and self.pb_pass)
        self.cb_on = _b("COINBASE_FALLBACK", True)
        self.cb_url = _s("COINBASE_WS_URL", "wss://ws-feed.exchange.coinbase.com")
        self.cl_fresh_sec = _f("CL_FRESH_SEC", 15.0, 3.0, 120.0)
        self.cb_carry_sec = _f("CB_CARRY_SEC", 45.0, 5.0, 300.0)
        # --- markets ---
        self.coins = [c.upper() for c in _list("COINS", "BTC,ETH,SOL,XRP,DOGE,BNB,HYPE")]
        tfs: Dict[str, TF] = {}
        min_s = _f("MIN_SECONDS", 60.0, 10.0, 200.0)
        if "5m" in _list("TIMEFRAMES", "5m"):
            tfs["5m"] = TF("5m", 300, "fiveminute", min_s)
        if "15m" in _list("TIMEFRAMES", "5m"):
            tfs["15m"] = TF("15m", 900, _s("PM_VARIANT_15", "fifteen"), min_s)
        self.tfs = tfs or {"5m": TF("5m", 300, "fiveminute", min_s)}
        self.paper_tfs = [t for t in _list("PAPER_TIMEFRAMES", "5m") if t in self.tfs]
        # --- signal gate (model) ---
        self.min_p = _f("MIN_P", 0.93, 0.5, 0.999)                  # min model probability (the smaller of normal / fat-tailed)
        self.min_lead_bps = _f("MIN_LEAD_BPS", 2.0, 0.0, 100.0)     # sanity floor, scaled by sqrt(time) for longer windows
        self.allow_unconfirmed_open = _b("ALLOW_UNCONFIRMED_OPEN", False)
        self.open_stable_sec = _f("OPEN_STABLE_SEC", 4.0, 0.0, 60.0)
        self.open_fallback_sec = _f("OPEN_FALLBACK_SEC", 40.0, 5.0, 200.0)
        # --- reversal filter ---
        self.rev_on = _b("REV_FILTER", True)
        self.rev_lookback = _f("REV_LOOKBACK_SEC", 8.0, 2.0, 60.0)
        self.rev_mom_z = _f("REV_MOM_Z", 1.2, 0.2, 10.0)            # move against the side, in sigmas of the lookback
        self.rev_retrace = _f("REV_RETRACE", 0.35, 0.05, 1.0)       # share of the recent peak lead that may be given back
        self.rev_min_peak_bps = _f("REV_MIN_PEAK_BPS", 4.0, 0.0, 100.0)
        self.rev_peak_age = _f("REV_PEAK_AGE_SEC", 45.0, 5.0, 600.0)
        self.rev_ref_bps = _f("REV_REF_BPS", 2.0, 0.0, 100.0)       # exchange (Coinbase) move against the side over 10 s
        self.jump_z = _f("NEWS_JUMP_Z", 6.0, 2.0, 50.0)             # spike detector: pause that coin after a jump this many sigmas
        self.jump_cooldown = _f("NEWS_COOLDOWN_SEC", 120.0, 10.0, 3600.0)
        # --- accuracy gate (own recorded statistics) ---
        self.acc_on = _b("ACC_GATE", True)
        self.acc_min_n = _i("ACC_MIN_N", 40, 5, 100000)
        self.acc_min_lb = _f("ACC_MIN_LB", 0.85, 0.5, 0.999)        # Wilson lower bound of the recorded win rate
        self.acc_strict = _b("ACC_STRICT", False)                   # True: no history = no trade (default: collect data first)
        # --- price control (edge after price, fee, spread, slippage) ---
        self.pc_on = _b("PRICE_CONTROL", True)
        self.fee_rate = _f("FEE_RATE", 0.25, 0.0, 2.0)
        self.pc_haircut = _f("PC_HAIRCUT", 0.02, 0.0, 0.3)          # model probability is reduced by this before the EV test
        self.pc_min_ev_c = _f("PC_MIN_EV_C", 1.0, -50.0, 50.0)      # min expected profit per share, cents
        self.pc_max_price_c = _f("PC_MAX_PRICE_C", 97.0, 1.0, 99.0)
        self.pc_max_spread_c = _f("PC_MAX_SPREAD_C", 6.0, 0.1, 100.0)
        self.pc_max_slip_c = _f("PC_MAX_SLIP_C", 2.0, 0.0, 100.0)
        # market-disagreement guard: if the market asks much less than our model says, trust the market (0 = off).
        # Chosen after looking at 70 paper trades (13 had a gap > 10 points: 8 won, net -157 USD), so treat it as a hypothesis to keep testing.
        self.pc_max_gap = _f("PC_MAX_GAP", 0.10, 0.0, 1.0)
        self.book_ttl = _f("BOOK_TTL_SEC", 1.0, 0.2, 10.0)
        # --- paper wallet and risk ---
        self.deposit = _f("PAPER_DEPOSIT", 1000.0, 10.0, 1e9)
        self.kelly_fraction = _f("KELLY_FRACTION", 0.25, 0.01, 1.0)
        self.max_stake_pct = _f("MAX_STAKE_PCT", 0.05, 0.001, 1.0)
        self.max_stake_usd = _f("MAX_STAKE_USD", 50.0, 1.0, 1e7)
        self.min_stake_usd = _f("MIN_STAKE_USD", 1.0, 0.1, 1e4)
        self.max_open = _i("MAX_OPEN", 6, 1, 100)
        self.max_same_dir = _i("MAX_SAME_DIR", 3, 1, 100)           # correlated coins: max positions in one direction per window
        self.daily_loss_usd = _f("DAILY_LOSS_USD", 50.0, 1.0, 1e9)  # stop opening for the rest of the UTC day
        # --- persistence, verification ---
        self.state_file = _s("STATE_FILE", "state.json")
        self.state_backup = _b("STATE_BACKUP", True) and self.tg_on
        self.state_backup_sec = _f("STATE_BACKUP_SEC", 600.0, 60.0, 86400.0)
        self.verify_on = _b("VERIFY_OUTCOMES", True)
        self.log_max = _i("LOG_MAX", 5000, 100, 100000)
        self.render_url = _s("RENDER_EXTERNAL_URL").rstrip("/")

    def public_summary(self) -> dict:
        """Safe to show on the dashboard: no secrets."""
        return {
            "build": BUILD_TAG, "mode": "paper", "coins": self.coins, "timeframes": list(self.tfs), "paper_timeframes": self.paper_tfs,
            "min_p": self.min_p, "acc_gate": self.acc_on, "acc_min_lb": self.acc_min_lb, "price_control": self.pc_on,
            "pc_min_ev_c": self.pc_min_ev_c, "kelly_fraction": self.kelly_fraction, "polybolt": self.pb_on,
            "coinbase_fallback": self.cb_on, "telegram": self.tg_on,
            "polybolt_key_setup": self.pb_key_setup,
        }


CFG = Config()
