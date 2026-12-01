"""Daily-rebalanced backtest of the exact same strategy and position rules.

Ignores taxes and assumes fills at the close plus a slippage charge. Past
performance does not predict future results; use this to sanity-check
behaviour (drawdowns, turnover), not to forecast profits.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .config import Config, load_config
from .strategy import compute_targets


@dataclass
class Result:
    days: int
    total_return: float
    cagr: float
    max_drawdown: float
    benchmark_return: float
    benchmark_max_drawdown: float
    trades: int


def max_drawdown(curve: list[float]) -> float:
    peak, worst = curve[0], 0.0
    for v in curve:
        peak = max(peak, v)
        worst = max(worst, 1 - v / peak)
    return worst


def simulate(closes: dict[str, list[float]], cfg: Config, slippage_bps: float = 5,
             benchmark: str = "SPY") -> Result:
    syms = [s for s in cfg.strategy.universe if closes.get(s)]
    n = min(len(closes[s]) for s in syms)
    data = {s: closes[s][-n:] for s in syms}
    warmup = max(max(cfg.strategy.momentum_lookbacks), cfg.strategy.trend_sma_days) + 1
    if n <= warmup + 20:
        raise ValueError(f"need more than {warmup + 20} days of history, have {n}")

    cash, shares = 1.0, {s: 0.0 for s in syms}
    curve, trades = [], 0
    slip = slippage_bps / 10_000
    for t in range(warmup, n):
        px = {s: data[s][t] for s in syms}
        equity = cash + sum(shares[s] * px[s] for s in syms)
        targets, _ = compute_targets({s: data[s][: t + 1] for s in syms}, cfg.strategy)
        threshold = cfg.rebalance.band * equity
        for s in syms:
            cur = shares[s] * px[s]
            tgt = targets.get(s, 0.0) * equity
            diff = tgt - cur
            if (tgt == 0 and cur > 0) or abs(diff) >= threshold:
                if diff > 0:
                    diff = min(diff, cash / (1 + slip))
                    if diff <= 0:
                        continue
                shares[s] += diff / px[s]
                cash -= diff + abs(diff) * slip
                trades += 1
        curve.append(cash + sum(shares[s] * px[s] for s in syms))

    days = len(curve)
    total = curve[-1] / curve[0] - 1
    bench = data.get(benchmark) or data[syms[0]]
    bcurve = bench[warmup:]
    return Result(days, total, (1 + total) ** (252 / days) - 1, max_drawdown(curve),
                  bcurve[-1] / bcurve[0] - 1, max_drawdown(bcurve), trades)


def backtest_cli(config_path: Path, years: int) -> int:
    from .broker import AlpacaClient

    cfg = load_config(config_path)
    client = AlpacaClient(live=False)
    closes = client.daily_closes(cfg.strategy.universe, days=int(365 * (years + 1.5)))
    r = simulate(closes, cfg)
    print(f"Backtest over {r.days} trading days ({r.days / 252:.1f} years)")
    print(f"  Strategy : total {r.total_return:+.1%}  CAGR {r.cagr:+.1%}  "
          f"max drawdown {r.max_drawdown:.1%}  trades {r.trades}")
    print(f"  SPY hold : total {r.benchmark_return:+.1%}  "
          f"max drawdown {r.benchmark_max_drawdown:.1%}")
    return 0
