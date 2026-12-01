"""Trend-following momentum strategy: decides target portfolio weights."""
from __future__ import annotations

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
