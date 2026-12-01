"""Take-profit / buy-back overlay on top of the strategy's targets.

Rule (tested in the research lab as "take-profit 10% / rebuy -5%"):
1. If a held ETF is up `gain_pct` from its average cost, sell the whole position.
2. While "parked", the ETF is not rebought, even if the strategy still likes it...
3. ...until its price falls `buyback_pct` below the sale price (rebuy more shares
   with the proceeds) or `timeout_days` pass, whichever comes first. After that it
   is rebought only if the strategy still selects it.

State is read from Alpaca's order history: take-profit sales use order ids
"tb-<date>-tp-<SYMBOL>", so a symbol is parked when its most recent filled bot
order is one of those. Nothing is stored locally, so reruns and restarts are safe.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime

from .broker import Position
from .config import TakeProfitConfig


@dataclass
class Parked:
    symbol: str
    sale_price: float
    sale_date: date


def find_parked(orders: list[dict]) -> dict[str, Parked]:
    """orders: Alpaca closed orders, any order. Uses each symbol's latest filled bot order."""
    latest: dict[str, dict] = {}
    for o in orders:
        coid = o.get("client_order_id") or ""
        if not coid.startswith("tb-") or o.get("status") != "filled" or not o.get("filled_at"):
            continue
        sym = o["symbol"]
        if sym not in latest or o["filled_at"] > latest[sym]["filled_at"]:
            latest[sym] = o
    out = {}
    for sym, o in latest.items():
        if "-tp-" in o["client_order_id"]:
            out[sym] = Parked(sym, float(o["filled_avg_price"]),
                              datetime.fromisoformat(o["filled_at"].replace("Z", "+00:00")).date())
    return out


def apply(cfg: TakeProfitConfig, targets: dict[str, float], positions: dict[str, Position],
          parked: dict[str, Parked], prices: dict[str, float], today: date
          ) -> tuple[dict[str, float], set[str], list[str]]:
    """Return (adjusted targets, symbols to sell as take-profit, log notes)."""
    targets = dict(targets)
    tp_sells: set[str] = set()
    notes: list[str] = []
    if not cfg.enabled:
        return targets, tp_sells, notes

    for sym, p in parked.items():
        price = prices.get(sym)
        days = (today - p.sale_date).days
        if price is None:
            targets.pop(sym, None)
            continue
        move = price / p.sale_price - 1
        if move <= -cfg.buyback_pct:
            notes.append(f"{sym}: dip reached ({move:+.1%} vs sale), rebuy allowed")
        elif days >= cfg.timeout_days:
            notes.append(f"{sym}: no dip after {days} days ({move:+.1%}), rebuy allowed")
        else:
            targets.pop(sym, None)
            notes.append(f"{sym}: waiting for dip ({move:+.1%} vs sale, "
                         f"need {-cfg.buyback_pct:.0%}; day {days}/{cfg.timeout_days})")

    for sym, pos in positions.items():
        if sym in parked or pos.qty <= 0 or pos.avg_entry_price <= 0:
            continue
        gain = pos.price / pos.avg_entry_price - 1
        if gain >= cfg.gain_pct:
            targets.pop(sym, None)
            tp_sells.add(sym)
            notes.append(f"{sym}: up {gain:+.1%} from cost, taking profit")
    return targets, tp_sells, notes
