"""Self-check of the probability model on a simulated driftless random walk.

Run:  python calibration_sim.py
It prints, for 5-minute windows checked at second 150: what the model said, how often that side really won, and what the
fee costs at that price. This verifies the MATH of the model. It does NOT prove that real markets behave like a random walk,
and it does NOT prove any edge against Polymarket prices: that can only be measured by the paper log on live data.
"""
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pm_mathx import fee_per_share, prob_side  # noqa: E402


def walk(rng, n, sig_bps):
    p, out = 100.0, []
    for t in range(n + 1):
        out.append((float(t), p))
        p *= math.exp(rng.gauss(0, sig_bps * 1e-4))
    return out


def main(n_windows: int = 6000, t_check: int = 150, T: int = 300):
    rng = random.Random(2026)
    bins = {}
    for _ in range(n_windows):
        path = walk(rng, T, 1.0)
        series = [x for x in path if x[0] <= t_check]
        price = series[-1][1]
        open_px = price * (1 - rng.uniform(-3.0, 3.0) * 1e-4 * math.sqrt(t_check) / 2.2)
        fin = [p for t, p in path if t >= T - 60]
        final = sum(fin) / len(fin)
        for side in ("UP", "DOWN"):
            r = prob_side(open_px, price, t_check, series, T, side)
            if r is None:
                continue
            k = min(int(r["p_eff"] * 20), 19)
            b = bins.setdefault(k, [0, 0, 0.0])
            win = (final >= open_px) if side == "UP" else (final < open_px)
            b[0] += 1
            b[1] += 1 if win else 0
            b[2] += r["p_eff"]
    print(f"{'model said':>12} {'real':>8} {'n':>6}   fee at that price (c/share)")
    for k in sorted(bins):
        n, w, sp = bins[k]
        if n < 100:
            continue
        said = sp / n
        print(f"{said * 100:11.1f}% {w / n * 100:7.1f}% {n:6d}   {fee_per_share(said) * 100:6.2f}")
    print("\nIf the market price equals the true probability, expected profit per share is -fee. Edge exists only when the market")
    print("sells the likely side cheaper than its true probability. The paper log measures exactly that.")


if __name__ == "__main__":
    main()
