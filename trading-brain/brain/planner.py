"""Turn target weights + current holdings into a list of proposed orders."""
from __future__ import annotations

from .broker import Position
from .config import Config
from .risk import Order


def plan_orders(cfg: Config, targets: dict[str, float], positions: dict[str, Position],
                equity: float) -> tuple[list[Order], list[Order]]:
    """Return (sells, buys). Only symbols in the universe are managed; anything
    else in the account is left untouched."""
    universe = set(cfg.strategy.universe)
    threshold = max(cfg.rebalance.band * equity, cfg.rebalance.min_trade_usd)
    sells: list[Order] = []
    buys: list[Order] = []

    for sym in sorted(universe):
        pos = positions.get(sym)
        current = pos.market_value if pos else 0.0
        target = targets.get(sym, 0.0) * equity

        if target == 0 and pos and pos.qty > 0:
            sells.append(Order(sym, "sell", qty=pos.qty, reason="exit: no longer selected"))
            continue
        diff = target - current
        if abs(diff) < threshold:
            continue
        if diff > 0:
            buys.append(Order(sym, "buy", notional=round(diff, 2),
                              reason="enter" if current == 0 else "top up"))
        else:
            sells.append(Order(sym, "sell", notional=round(-diff, 2), reason="trim"))
    return sells, buys
