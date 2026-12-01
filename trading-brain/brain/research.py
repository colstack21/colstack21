"""Strategy research lab: run many candidate strategies on the same real price
history and compare them honestly.

    python -m brain.main research [--years 11]

Guards against fooling ourselves:
- every strategy uses the same data, costs (slippage) and daily rebalance band;
- results are reported separately for the first and second half of history,
  so a strategy has to work in both to look good;
- parameter grids are reported whole (and by median), not just the best cell.
Past results do not predict future returns.
"""
from __future__ import annotations

import math
import os
import statistics
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable

from .config import Config, StrategyConfig, load_config
from .strategy import compute_targets

WeightFn = Callable[[dict[str, list[float]]], dict[str, float]]
WINDOW = 320  # trading days of history handed to a strategy each day


@dataclass
class TakeProfit:
    gain: float        # sell the whole position once up this much from average cost
    buyback: float     # rebuy once price is this far below the sale price...
    timeout: int = 20  # ...or after this many trading days, whichever first


@dataclass
class Metrics:
    cagr: float
    vol: float
    sharpe: float
    max_dd: float
    worst_month: float
    pos_months: float


def align(bars: dict[str, dict[str, float]], symbols: list[str]
          ) -> tuple[list[str], dict[str, list[float]]]:
    """Keep only dates on which every symbol has a close."""
    common = sorted(set.intersection(*(set(bars.get(s, {})) for s in symbols)))
    return common, {s: [bars[s][d] for d in common] for s in symbols}


def simulate(dates: list[str], data: dict[str, list[float]], weight_fn: WeightFn,
             band: float = 0.02, slippage_bps: float = 5,
             take_profit: TakeProfit | None = None, warmup: int = 260
             ) -> list[tuple[str, float]]:
    """Daily simulation from `warmup` to the end. Returns (date, equity) pairs."""
    syms = list(data)
    slip = slippage_bps / 10_000
    cash, shares = 1.0, {s: 0.0 for s in syms}
    cost = {s: 0.0 for s in syms}             # average cost per share
    parked: dict[str, tuple[float, int]] = {}  # take-profit: sym -> (sale price, day)
    curve = []
    for t in range(warmup, len(dates)):
        px = {s: data[s][t] for s in syms}
        equity = cash + sum(shares[s] * px[s] for s in syms)
        lo = max(0, t + 1 - WINDOW)
        target = dict(weight_fn({s: data[s][lo:t + 1] for s in syms}))

        if take_profit:
            for s in syms:
                if s in parked:
                    sale, day = parked[s]
                    if px[s] <= sale * (1 - take_profit.buyback) or t - day >= take_profit.timeout:
                        del parked[s]          # rebuy allowed (if still selected)
                    else:
                        target[s] = 0.0
                elif shares[s] > 0 and px[s] / cost[s] - 1 >= take_profit.gain:
                    parked[s] = (px[s], t)
                    target[s] = 0.0

        orders = []
        for s in syms:
            cur = shares[s] * px[s]
            diff = target.get(s, 0.0) * equity - cur
            if (target.get(s, 0.0) == 0 and cur > 0) or abs(diff) >= band * equity:
                orders.append((s, diff))
        for s, diff in sorted(orders, key=lambda o: o[1]):   # sells first
            if diff < 0:
                q = min(shares[s], -diff / px[s])
                shares[s] -= q
                cash += q * px[s] * (1 - slip)
                if shares[s] < 1e-12:
                    shares[s] = 0.0
            else:
                amt = min(diff, cash / (1 + slip))
                if amt <= 0:
                    continue
                q = amt / px[s]
                cost[s] = (cost[s] * shares[s] + amt) / (shares[s] + q)
                shares[s] += q
                cash -= amt * (1 + slip)
        curve.append((dates[t], cash + sum(shares[s] * px[s] for s in syms)))
    return curve


def metrics(curve: list[tuple[str, float]]) -> Metrics:
    vals = [v for _, v in curve]
    rets = [vals[i] / vals[i - 1] - 1 for i in range(1, len(vals))]
    years = len(rets) / 252
    cagr = (vals[-1] / vals[0]) ** (1 / years) - 1 if years > 0 else 0.0
    sd = statistics.stdev(rets) if len(rets) > 1 else 0.0
    sharpe = statistics.mean(rets) / sd * math.sqrt(252) if sd else 0.0
    peak, dd = vals[0], 0.0
    for v in vals:
        peak = max(peak, v)
        dd = max(dd, 1 - v / peak)
    month_end: dict[str, float] = {}
    for d, v in curve:
        month_end[d[:7]] = v
    m = list(month_end.values())
    mrets = [m[i] / m[i - 1] - 1 for i in range(1, len(m))] or [0.0]
    return Metrics(cagr, sd * math.sqrt(252), sharpe, dd, min(mrets),
                   sum(r > 0 for r in mrets) / len(mrets))


# -- candidate strategies -----------------------------------------------------
def fixed(weights: dict[str, float]) -> WeightFn:
    return lambda _w: weights


def rules(cfg: StrategyConfig) -> WeightFn:
    return lambda w: compute_targets(w, cfg)[0]


def candidates(base: Config) -> list[tuple[str, WeightFn, TakeProfit | None]]:
    s = base.strategy
    conservative = replace(s, name="trend", max_positions=10, target_weight=0.10)
    aggressive = replace(s, name="trend", max_positions=3, target_weight=0.33)
    out: list[tuple[str, WeightFn, TakeProfit | None]] = [
        ("Buy & hold SPY", fixed({"SPY": 1.0}), None),
        ("60/40 SPY/IEF", fixed({"SPY": 0.6, "IEF": 0.4}), None),
        ("Trend conservative (10 x 10%)", rules(conservative), None),
        ("Trend aggressive (3 x 33%) [current]", rules(aggressive), None),
    ]
    for gain in (0.05, 0.10, 0.15):
        for bb in (0.03, 0.05):
            out.append((f"Aggressive + take-profit {gain:.0%} / rebuy -{bb:.0%}",
                        rules(aggressive), TakeProfit(gain, bb)))
    for tv in (0.10, 0.12, 0.15):
        for n in (3, 4, 5):
            cfg = replace(s, name="adaptive", max_positions=n, target_weight=0.40, target_vol=tv)
            out.append((f"Adaptive top {n}, vol target {tv:.0%}", rules(cfg), None))
    return out


def report(dates, data, base: Config) -> str:
    rows = []
    for name, fn, tp in candidates(base):
        curve = simulate(dates, data, fn, band=base.rebalance.band, take_profit=tp)
        half = len(curve) // 2
        rows.append((name, metrics(curve), metrics(curve[:half]), metrics(curve[half:])))
    first, last = dates[260], dates[-1]
    split = dates[260 + (len(dates) - 260) // 2]
    lines = [
        f"## Strategy research: {first} to {last}",
        f"First half: {first} to {split}. Second half: {split} to {last}. "
        "5 bps slippage per trade, 2% rebalance band, no taxes.",
        "",
        "| Strategy | CAGR | Max drawdown | Sharpe | Worst month | Up months "
        "| CAGR 1st half | CAGR 2nd half | Max DD 1st | Max DD 2nd |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, a, h1, h2 in rows:
        lines.append(f"| {name} | {a.cagr:+.1%} | {a.max_dd:.1%} | {a.sharpe:.2f} | "
                     f"{a.worst_month:+.1%} | {a.pos_months:.0%} | {h1.cagr:+.1%} | "
                     f"{h2.cagr:+.1%} | {h1.max_dd:.1%} | {h2.max_dd:.1%} |")

    def median_of(prefix):
        grp = [a for n, a, *_ in rows if n.startswith(prefix)]
        return (statistics.median(x.cagr for x in grp), statistics.median(x.max_dd for x in grp),
                statistics.median(x.sharpe for x in grp))
    lines += ["", "**Median across each parameter grid** (robustness, not the lucky best cell):", ""]
    for label, prefix in (("Take-profit variants", "Aggressive + take-profit"),
                          ("Adaptive variants", "Adaptive")):
        c, d, sh = median_of(prefix)
        lines.append(f"- {label}: CAGR {c:+.1%}, max drawdown {d:.1%}, Sharpe {sh:.2f}")
    return "\n".join(lines)


def research_cli(config_path: Path, years: int) -> int:
    from .broker import AlpacaClient

    base = load_config(config_path)
    client = AlpacaClient(live=False)
    bars = client.daily_bars(base.strategy.universe, days=int(365 * years))
    dates, data = align(bars, base.strategy.universe)
    if len(dates) < 600:
        print(f"Only {len(dates)} common trading days of data; need at least 600.")
        return 1
    text = report(dates, data, base)
    print(text)
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a") as f:
            f.write(text + "\n")
    return 0
