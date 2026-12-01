"""Daily run: assess risk -> compute signals -> sell -> buy -> journal.

Usage:
    python -m brain.main run [--dry-run] [--config config.yaml]
    python -m brain.main backtest [--years 5]
    python -m brain.main research [--years 11]

Logs show tickers and percentages only, never dollar amounts, because GitHub
Actions logs on a public repository are visible to anyone.
"""
from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from . import risk, takeprofit
from .broker import AlpacaClient, BrokerError, DuplicateOrder
from .config import load_config
from .planner import plan_orders
from .strategy import compute_targets

HERE = Path(__file__).resolve().parent.parent


class Journal:
    def __init__(self):
        self.lines: list[str] = []
        self.failures = 0

    def __call__(self, line: str = ""):
        print(line, flush=True)
        self.lines.append(line)

    def flush_to_summary(self):
        path = os.environ.get("GITHUB_STEP_SUMMARY")
        if path:
            with open(path, "a") as f:
                f.write("```\n" + "\n".join(self.lines) + "\n```\n")


def pct(x: float, equity: float) -> str:
    return f"{x / equity:.1%}" if equity else "n/a"


def run(config_path: Path, dry_run: bool) -> int:
    cfg = load_config(config_path)
    log = Journal()
    today = datetime.now(timezone.utc).strftime("%Y%m%d")
    log(f"Trading Brain | {today} | mode={cfg.mode}{' | DRY RUN' if dry_run else ''}")

    client = AlpacaClient(live=cfg.is_live)
    try:
        return _run(cfg, client, log, today, dry_run)
    finally:
        log.flush_to_summary()


def _run(cfg, client: AlpacaClient, log: Journal, today: str, dry_run: bool) -> int:
    acct = client.account()
    try:
        state = risk.assess(cfg, acct, client.equity_history())
    except risk.TradingHalted as e:
        log(f"HALTED: {e}")
        # Kill switch is a deliberate stop; anything else should alert (non-zero exit).
        return 0 if not cfg.trading_enabled else 2
    log(f"Day P/L {state.daily_return:+.2%} | drawdown from 1y peak {state.drawdown:.2%}")
    for n in state.notes:
        log(f"RISK: {n}")

    if not dry_run and not client.market_is_open():
        log("Market closed today; nothing to do.")
        return 0

    closes = client.daily_closes(cfg.strategy.universe)
    targets, signals = compute_targets(closes, cfg.strategy)
    log("\nSignals:")
    for s in sorted(signals, key=lambda s: s.momentum or -9, reverse=True):
        mom = f"{s.momentum:+.1%}" if s.momentum is not None else "  n/a"
        log(f"  {s.symbol:<5} mom {mom:>7}  {'HOLD' if s.selected else '----'}  {s.reason}")

    positions = {k: v for k, v in client.positions().items() if k in cfg.strategy.universe}
    tp_syms: set[str] = set()
    if cfg.take_profit.enabled:
        tp = cfg.take_profit
        parked = takeprofit.find_parked(client.recent_orders(tp.timeout_days + 10))
        prices = {s: c[-1] for s, c in closes.items() if c}
        run_date = datetime.strptime(today, "%Y%m%d").date()
        targets, tp_syms, tp_notes = takeprofit.apply(tp, targets, positions, parked,
                                                      prices, run_date)
        log(f"\nTake-profit (sell at +{tp.gain_pct:.0%}, rebuy at -{tp.buyback_pct:.0%} "
            f"or after {tp.timeout_days} days):" + ("" if tp_notes else " nothing triggered"))
        for n in tp_notes:
            log(f"  {n}")
    log(f"Target: {len(targets)} ETFs, {sum(targets.values()):.0%} invested, rest cash")

    sells, buys = plan_orders(cfg, targets, positions, acct.equity)
    sells = risk.filter_sells(cfg, sells)
    for o in sells:
        if o.symbol in tp_syms:
            o.tag, o.reason = "tp", "take profit"
    if len(sells) + len(buys) > cfg.risk.max_orders_per_run:
        log(f"HALTED: {len(sells) + len(buys)} orders exceeds max_orders_per_run")
        return 2

    # 1) Sells first, so their proceeds fund the buys.
    log("\nSells:" if sells else "\nSells: none")
    sell_ids = []
    for o in sells:
        amount = "all" if o.qty is not None else pct(o.notional, acct.equity)
        log(f"  SELL {o.symbol:<5} {amount:>6}  ({o.reason})")
        if not dry_run:
            oid = _submit(client, o, today, log)
            if oid:
                sell_ids.append(oid)
    if sell_ids:
        for oid, st in client.wait_for_orders(sell_ids).items():
            if st != "filled":
                log(f"  WARNING: sell order {oid} ended as {st}")

    # 2) Re-read the account so buys are sized against real cash, then apply risk caps.
    if not dry_run and sells:
        acct = client.account()
        positions = {k: v for k, v in client.positions().items() if k in cfg.strategy.universe}
        _, buys = plan_orders(cfg, targets, positions, acct.equity)
    current_values = {k: p.market_value for k, p in positions.items()}
    cash = acct.cash
    if dry_run:  # no sells actually happened: simulate their effect on cash/holdings
        for o in sells:
            freed = current_values.get(o.symbol, 0.0) if o.qty is not None else o.notional
            cash += freed
            current_values[o.symbol] = current_values.get(o.symbol, 0.0) - freed
    buys, notes = risk.size_buys(cfg, state, buys, acct.equity, cash, current_values)
    for n in notes:
        log(f"RISK: {n}")

    log("\nBuys:" if buys else "\nBuys: none")
    for o in buys:
        log(f"  BUY  {o.symbol:<5} {pct(o.notional, acct.equity):>6}  ({o.reason})")
        if not dry_run:
            _submit(client, o, today, log)

    if log.failures:
        log(f"\nDone with {log.failures} rejected order(s); see above.")
        return 2  # fail the workflow so GitHub emails you
    log("\nDone." + (" (dry run: no orders sent)" if dry_run else ""))
    return 0


def _submit(client: AlpacaClient, o: risk.Order, today: str, log: Journal) -> str | None:
    # Deterministic client_order_id: a same-day rerun can never double-trade.
    coid = f"tb-{today}-{o.tag or o.side}-{o.symbol}"
    try:
        r = client.submit_order(o.symbol, o.side, coid, notional=o.notional, qty=o.qty)
        return r["id"]
    except DuplicateOrder:
        log(f"  {o.symbol}: already traded today, skipped")
        return None
    except BrokerError as e:
        # One rejected order (e.g. not fractionable, below minimum) must not stop the rest.
        log.failures += 1
        log(f"  {o.symbol}: ORDER REJECTED: {str(e).split('->')[-1].strip()[:200]}")
        return None


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="brain")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run today's trading cycle")
    r.add_argument("--dry-run", action="store_true", help="analyse and log, send no orders")
    r.add_argument("--config", default=str(HERE / "config.yaml"))
    b = sub.add_parser("backtest", help="simulate the strategy on historical data")
    b.add_argument("--years", type=int, default=5)
    b.add_argument("--config", default=str(HERE / "config.yaml"))
    rs = sub.add_parser("research", help="compare candidate strategies on real history")
    rs.add_argument("--years", type=int, default=11)
    rs.add_argument("--feed", choices=["sip", "iex"], default="sip")
    rs.add_argument("--config", default=str(HERE / "config.yaml"))
    args = p.parse_args(argv)

    if args.cmd == "run":
        return run(Path(args.config), args.dry_run)
    if args.cmd == "research":
        from .research import research_cli
        return research_cli(Path(args.config), args.years, args.feed)
    from .backtest import backtest_cli
    return backtest_cli(Path(args.config), args.years)


if __name__ == "__main__":
    sys.exit(main())
