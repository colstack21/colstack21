"""Hard risk limits. Every order passes through here; the strategy cannot bypass it."""
from __future__ import annotations

from dataclasses import dataclass, field

from .broker import Account
from .config import Config


class TradingHalted(RuntimeError):
    pass


@dataclass
class Order:
    symbol: str
    side: str                  # "buy" | "sell"
    notional: float | None = None
    qty: float | None = None   # used for full exits
    reason: str = ""
    tag: str = ""              # e.g. "tp" for take-profit sales (part of the order id)


@dataclass
class RiskState:
    daily_return: float
    drawdown: float
    allow_buys: bool = True
    notes: list[str] = field(default_factory=list)


def assess(cfg: Config, acct: Account, equity_history: list[float]) -> RiskState:
    """Account-level checks. Raises TradingHalted when nothing may trade."""
    if not cfg.trading_enabled:
        raise TradingHalted("trading_enabled is false in config.yaml (kill switch)")
    if acct.trading_blocked or acct.status not in ("ACTIVE", ""):
        raise TradingHalted(f"broker reports account not tradable (status={acct.status})")
    if acct.equity <= 0:
        raise TradingHalted("account equity is zero")

    daily = acct.equity / acct.last_equity - 1 if acct.last_equity > 0 else 0.0
    peak = max([acct.equity, *equity_history])
    dd = 1 - acct.equity / peak
    state = RiskState(daily_return=daily, drawdown=dd)

    if dd >= cfg.risk.max_drawdown_pct:
        raise TradingHalted(
            f"drawdown {dd:.1%} >= limit {cfg.risk.max_drawdown_pct:.0%}; "
            "review the strategy, then set trading_enabled and re-run")
    if daily <= -cfg.risk.daily_loss_stop_pct:
        state.allow_buys = False
        state.notes.append(f"daily loss {daily:.1%} hit stop; buys blocked today")
    return state


def filter_sells(cfg: Config, orders: list[Order]) -> list[Order]:
    allowed = set(cfg.strategy.universe)
    return [o for o in orders if o.side == "sell" and o.symbol in allowed]


def size_buys(cfg: Config, state: RiskState, buys: list[Order], equity: float,
              cash: float, current_values: dict[str, float]) -> tuple[list[Order], list[str]]:
    """Clip buys to position caps, gross exposure and available cash (no margin)."""
    notes: list[str] = []
    if not state.allow_buys:
        return [], ["buys skipped: daily loss stop"]
    allowed = set(cfg.strategy.universe)
    invested = sum(current_values.values())
    room_gross = max(0.0, cfg.risk.max_gross_exposure * equity - invested)
    room_cash = max(0.0, cash)
    out: list[Order] = []
    for o in sorted(buys, key=lambda o: o.notional or 0, reverse=True):
        if o.symbol not in allowed:
            notes.append(f"{o.symbol}: rejected, not in universe")
            continue
        cap = cfg.risk.max_position_pct * equity - current_values.get(o.symbol, 0.0)
        amt = min(o.notional or 0.0, cap, room_gross, room_cash)
        if amt < cfg.rebalance.min_trade_usd:
            if (o.notional or 0) >= cfg.rebalance.min_trade_usd:
                notes.append(f"{o.symbol}: buy dropped by risk caps")
            continue
        if amt < (o.notional or 0) - 0.01:
            notes.append(f"{o.symbol}: buy reduced by risk caps")
        out.append(Order(o.symbol, "buy", notional=round(amt, 2), reason=o.reason))
        room_gross -= amt
        room_cash -= amt
    return out, notes
