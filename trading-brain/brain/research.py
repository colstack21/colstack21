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
             take_profit: TakeProfit | None = None, warmup: int = 260,
             tp_exclude: set[str] | None = None, cash_etf: str | None = None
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
                elif (shares[s] > 0 and s not in (tp_exclude or ())
                      and px[s] / cost[s] - 1 >= take_profit.gain):
                    parked[s] = (px[s], t)
                    target[s] = 0.0

        if cash_etf:  # park all idle cash (incl. take-profit proceeds) in T-bills
            target.pop(cash_etf, None)
            left = 1 - sum(target.values())
            if left > 0.02:
                target[cash_etf] = left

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


CASH_ETF = "BIL"  # 1-3 month Treasury bills: a stand-in for interest on idle cash


Candidate = tuple  # (name, weight_fn, TakeProfit | None[, use_cash_etf])


def current_setup(base: Config) -> tuple[StrategyConfig, TakeProfit | None]:
    tp = base.take_profit
    overlay = TakeProfit(tp.gain_pct, tp.buyback_pct, round(tp.timeout_days * 252 / 365)) \
        if tp.enabled else None
    return base.strategy, overlay


def benchmarks(base: Config) -> list[Candidate]:
    s, tp = current_setup(base)
    return [
        ("Buy & hold SPY", fixed({"SPY": 1.0}), None),
        ("60/40 SPY/IEF", fixed({"SPY": 0.6, "IEF": 0.4}), None),
        ("Trend only, no take-profit", rules(s), None),
        ("CURRENT (live settings)", rules(s), tp),
        (f"CURRENT + idle cash in {CASH_ETF}", rules(s), tp, True),
    ]


def stress_tests(base: Config) -> list[Candidate]:
    """Change one setting at a time around the live configuration."""
    s, tp = current_setup(base)
    out: list[Candidate] = []
    for sma in (150, 250):
        out.append((f"Trend window {sma} days (now {s.trend_sma_days})",
                    rules(replace(s, trend_sma_days=sma)), tp))
    for n in (2, 4):
        w = min(round(0.99 / n, 2), base.risk.max_position_pct)
        out.append((f"Hold top {n} at {w:.0%} (now {s.max_positions})",
                    rules(replace(s, max_positions=n, target_weight=w)), tp))
    for lbs in ([126, 252], [21, 63, 126, 252]):
        out.append((f"Momentum periods {lbs} (now {s.momentum_lookbacks})",
                    rules(replace(s, momentum_lookbacks=lbs)), tp))
    if tp:
        for g in (tp.gain - 0.02, tp.gain + 0.02):
            out.append((f"Take profit at +{g:.0%} (now +{tp.gain:.0%})",
                        rules(s), replace(tp, gain=g)))
        for bb in (tp.buyback - 0.01, tp.buyback + 0.01):
            out.append((f"Rebuy at -{bb:.0%} (now -{tp.buyback:.0%})",
                        rules(s), replace(tp, buyback=bb)))
        for to in (10, 40):
            out.append((f"Rebuy timeout {to} trading days (now {tp.timeout})",
                        rules(s), replace(tp, timeout=to)))
    return out


def _run_all(dates, data, cands: list[Candidate], band: float):
    rows = []
    for name, fn, tp, *cash in cands:
        curve = simulate(dates, data, fn, band=band, take_profit=tp, tp_exclude={CASH_ETF},
                         cash_etf=CASH_ETF if cash and cash[0] else None)
        half = len(curve) // 2
        rows.append((name, metrics(curve), metrics(curve[:half]), metrics(curve[half:])))
    return rows


def passes(row, ref) -> bool:
    """Pre-set rule: better-or-equal Sharpe AND drawdown in BOTH halves."""
    _, _, h1, h2 = row
    _, _, r1, r2 = ref
    return (h1.sharpe > r1.sharpe and h2.sharpe > r2.sharpe
            and h1.max_dd <= r1.max_dd + 1e-9 and h2.max_dd <= r2.max_dd + 1e-9)


HEADER = ["| Strategy | CAGR | Max DD | Sharpe | Worst month | Sharpe 1st | Sharpe 2nd "
          "| CAGR 1st | CAGR 2nd | Max DD 1st | Max DD 2nd | Beats current? |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]


def _line(row, ref) -> str:
    name, a, h1, h2 = row
    verdict = "-" if row is ref else ("YES" if passes(row, ref) else "no")
    return (f"| {name} | {a.cagr:+.1%} | {a.max_dd:.1%} | {a.sharpe:.2f} | {a.worst_month:+.1%} "
            f"| {h1.sharpe:.2f} | {h2.sharpe:.2f} | {h1.cagr:+.1%} | {h2.cagr:+.1%} "
            f"| {h1.max_dd:.1%} | {h2.max_dd:.1%} | {verdict} |")


def report(dates, data, base: Config, feed: str = "") -> str:
    band = base.rebalance.band
    bench = _run_all(dates, data, benchmarks(base), band)
    ref = next(r for r in bench if r[0].startswith("CURRENT (live"))
    stress = _run_all(dates, data, stress_tests(base), band)
    first, last = dates[260], dates[-1]
    split = dates[260 + (len(dates) - 260) // 2]
    lines = [
        f"## Strategy research: {first} to {last}" + (f" ({feed.upper()} data)" if feed else ""),
        f"First half: {first} to {split}. Second half: {split} to {last}. "
        "5 bps slippage per trade, no taxes.",
        "",
        "**Beats current?** YES only if Sharpe is higher *and* max drawdown is no worse in "
        "**both** halves (rule fixed before seeing results).",
        "", "### Benchmarks and current setup", "", *HEADER,
        *(_line(r, ref) for r in bench),
        "", "### Stress test: one setting changed at a time", "", *HEADER, _line(ref, ref),
        *(_line(r, ref) for r in stress),
    ]
    sh = [r[1].sharpe for r in stress]
    lines += ["", f"Stress-test Sharpe range: {min(sh):.2f} to {max(sh):.2f} "
              f"(current {ref[1].sharpe:.2f}). A narrow range means the setup is robust, "
              "not lucky."]
    return "\n".join(lines)


def research_cli(config_path: Path, years: int, feed: str = "sip") -> int:
    from .broker import AlpacaClient, BrokerError

    base = load_config(config_path)
    client = AlpacaClient(live=False)
    symbols = [*base.strategy.universe, CASH_ETF]
    try:
        bars = client.daily_bars(symbols, days=int(365 * years), feed=feed)
    except BrokerError as e:
        if feed == "iex":
            raise
        print(f"{feed} data unavailable ({str(e)[:120]}); falling back to iex")
        feed = "iex"
        bars = client.daily_bars(symbols, days=int(365 * years), feed=feed)
    dates, data = align(bars, symbols)
    if len(dates) < 600:
        print(f"Only {len(dates)} common trading days of data; need at least 600.")
        return 1
    text = report(dates, data, base, feed)
    print(text)
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a") as f:
            f.write(text + "\n")
    return 0
