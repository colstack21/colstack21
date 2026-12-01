"""Strategies that decide target portfolio weights: "trend" and "adaptive"."""
from __future__ import annotations

import math
from dataclasses import dataclass

from .config import StrategyConfig


@dataclass
class Signal:
    symbol: str
    momentum: float | None
    above_trend: bool
    selected: bool = False
    reason: str = ""


def momentum_score(closes: list[float], lookbacks: list[int]) -> float | None:
    if len(closes) <= max(lookbacks):
        return None
    last = closes[-1]
    return sum(last / closes[-1 - lb] - 1 for lb in lookbacks) / len(lookbacks)


def sma(closes: list[float], n: int) -> float | None:
    if len(closes) < n:
        return None
    return sum(closes[-n:]) / n


def compute_targets(closes: dict[str, list[float]], cfg: StrategyConfig
                    ) -> tuple[dict[str, float], list[Signal]]:
    targets, signals = _trend_targets(closes, cfg)
    if cfg.name == "adaptive" and targets:
        targets = adaptive_weights(closes, list(targets), cfg)
    return targets, signals


def daily_returns(c: list[float], n: int) -> list[float]:
    tail = c[-(n + 1):]
    return [tail[i] / tail[i - 1] - 1 for i in range(1, len(tail))]


def stdev(xs: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def adaptive_weights(closes: dict[str, list[float]], picks: list[str],
                     cfg: StrategyConfig) -> dict[str, float]:
    """Inverse-volatility weights for the picks, scaled so the portfolio's
    recent realised volatility (correlations included) is about target_vol.
    Never exceeds 100% invested or target_weight per ETF; the rest is cash."""
    n = cfg.vol_lookback
    rets = {s: daily_returns(closes[s], n) for s in picks}
    vols = {s: stdev(r) * math.sqrt(252) for s, r in rets.items()}
    inv = {s: 1 / v for s, v in vols.items() if v > 0}
    if not inv:
        return {}
    total = sum(inv.values())
    raw = {s: x / total for s, x in inv.items()}               # sums to 1
    length = min(len(rets[s]) for s in raw)
    port = [sum(raw[s] * rets[s][-length + i] for s in raw) for i in range(length)]
    port_vol = stdev(port) * math.sqrt(252)
    scale = min(1.0, cfg.target_vol / port_vol) if port_vol > 0 else 1.0
    return {s: round(min(w * scale, cfg.target_weight), 4) for s, w in raw.items()}


def _trend_targets(closes: dict[str, list[float]], cfg: StrategyConfig
                   ) -> tuple[dict[str, float], list[Signal]]:
    """Return (symbol -> target weight, per-symbol signals for the journal).

    Rules: an ETF qualifies when its latest close is above its N-day SMA and its
    blended 3/6/12-month momentum is positive. The strongest qualifiers (up to
    max_positions) each get target_weight; everything else is cash.
    """
    signals: list[Signal] = []
    for sym in cfg.universe:
        c = closes.get(sym) or []
        mom = momentum_score(c, cfg.momentum_lookbacks)
        avg = sma(c, cfg.trend_sma_days)
        if mom is None or avg is None:
            signals.append(Signal(sym, mom, False, reason="insufficient history"))
            continue
        above = c[-1] > avg
        sig = Signal(sym, mom, above)
        if not above:
            sig.reason = "below trend"
        elif mom <= 0:
            sig.reason = "negative momentum"
        signals.append(sig)

    qualified = sorted((s for s in signals if s.above_trend and s.momentum and s.momentum > 0),
                       key=lambda s: s.momentum, reverse=True)
    targets: dict[str, float] = {}
    for rank, s in enumerate(qualified):
        if rank < cfg.max_positions:
            s.selected, s.reason = True, f"rank {rank + 1}"
            targets[s.symbol] = cfg.target_weight
        else:
            s.reason = "outside top picks"
    return targets, signals
