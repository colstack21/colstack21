import math
from pathlib import Path

import pytest

from brain import main as brain_main
from brain import risk
from brain.backtest import simulate
from brain.broker import Account, BrokerError, DuplicateOrder, Position
from brain.config import load_config
from brain.planner import plan_orders
from brain.strategy import compute_targets

CONFIG = Path(__file__).resolve().parent / "fixture_config.yaml"
LIVE_CONFIG = Path(__file__).resolve().parent.parent / "config.yaml"


@pytest.fixture
def cfg():
    return load_config(CONFIG)


def series(n=300, daily=0.001, start=100.0):
    return [start * (1 + daily) ** i for i in range(n)]


def market(cfg):
    """Half the universe trending up (with different strength), half trending down."""
    out = {}
    for i, sym in enumerate(cfg.strategy.universe):
        out[sym] = series(daily=0.0005 * (i + 1)) if i % 2 == 0 else series(daily=-0.001)
    return out


# -- config -----------------------------------------------------------------
def test_live_mode_requires_env_confirmation(tmp_path, monkeypatch):
    p = tmp_path / "c.yaml"
    p.write_text(CONFIG.read_text().replace("mode: paper", "mode: live"))
    monkeypatch.delenv("ALPACA_LIVE_CONFIRM", raising=False)
    with pytest.raises(ValueError, match="refusing to trade real money"):
        load_config(p)
    monkeypatch.setenv("ALPACA_LIVE_CONFIRM", "I_UNDERSTAND")
    assert load_config(p).is_live


def test_target_weight_cannot_exceed_position_cap(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text(CONFIG.read_text().replace("target_weight: 0.10", "target_weight: 0.25"))
    with pytest.raises(ValueError):
        load_config(p)


# -- strategy ---------------------------------------------------------------
def test_strategy_holds_only_uptrends_ranked_by_momentum(cfg):
    targets, signals = compute_targets(market(cfg), cfg.strategy)
    uptrend = cfg.strategy.universe[::2]
    assert set(targets) == set(uptrend)
    assert all(w == cfg.strategy.target_weight for w in targets.values())
    top = next(s for s in signals if s.reason == "rank 1")
    assert top.symbol == uptrend[-1]  # strongest trend ranks first


def test_strategy_goes_to_cash_when_everything_falls(cfg):
    data = {s: series(daily=-0.001) for s in cfg.strategy.universe}
    targets, _ = compute_targets(data, cfg.strategy)
    assert targets == {}


def test_strategy_skips_short_history(cfg):
    data = {s: series(n=50) for s in cfg.strategy.universe}
    targets, signals = compute_targets(data, cfg.strategy)
    assert targets == {} and all(s.reason == "insufficient history" for s in signals)


# -- risk -------------------------------------------------------------------
def acct(equity=10_000, last=10_000, cash=10_000):
    return Account(equity, last, cash, False, "ACTIVE")


def test_drawdown_halts(cfg):
    with pytest.raises(risk.TradingHalted, match="drawdown"):
        risk.assess(cfg, acct(equity=8_900), [10_000, 9_500])


def test_daily_loss_blocks_buys_but_not_sells(cfg):
    st = risk.assess(cfg, acct(equity=9_790, last=10_000), [10_000])
    assert not st.allow_buys
    buys, _ = risk.size_buys(cfg, st, [risk.Order("SPY", "buy", notional=500)], 9_790, 9_790, {})
    assert buys == []
    sells = risk.filter_sells(cfg, [risk.Order("SPY", "sell", qty=1)])
    assert len(sells) == 1


def test_kill_switch(cfg):
    cfg.trading_enabled = False
    with pytest.raises(risk.TradingHalted, match="kill switch"):
        risk.assess(cfg, acct(), [])


def test_buys_clipped_to_position_cap_cash_and_universe(cfg):
    st = risk.assess(cfg, acct(), [])
    orders = [risk.Order("SPY", "buy", notional=5_000),
              risk.Order("TSLA", "buy", notional=500),
              risk.Order("QQQ", "buy", notional=1_000)]
    buys, notes = risk.size_buys(cfg, st, orders, 10_000, cash=1_500, current_values={})
    got = {o.symbol: o.notional for o in buys}
    assert got == {"SPY": 1_000, "QQQ": 500}  # 10% cap, then cash runs out
    assert any("TSLA" in n for n in notes)


def test_no_margin_gross_exposure(cfg):
    st = risk.assess(cfg, acct(), [])
    held = {s: 1_000 for s in cfg.strategy.universe[:10]}  # already 100% invested
    buys, _ = risk.size_buys(cfg, st, [risk.Order("TIP", "buy", notional=500)],
                             10_000, cash=5_000, current_values=held)
    assert buys == []


# -- planner ----------------------------------------------------------------
def test_planner_exits_enters_and_ignores_small_drift(cfg):
    positions = {"TLT": Position("TLT", 3.0, 900),     # not targeted -> full exit
                 "SPY": Position("SPY", 2.0, 950),     # within band -> no trade
                 "AAPL": Position("AAPL", 5.0, 1000)}  # outside universe -> untouched
    sells, buys = plan_orders(cfg, {"SPY": 0.1, "GLD": 0.1}, positions, 10_000)
    assert [(o.symbol, o.qty) for o in sells] == [("TLT", 3.0)]
    assert [(o.symbol, o.notional) for o in buys] == [("GLD", 1_000)]


# -- end-to-end with a fake broker -------------------------------------------
class FakeClient:
    def __init__(self, cfg):
        self.cfg = cfg
        self.orders = []
        self._acct = acct()
        self._positions = {"QQQ": Position("QQQ", 10, 1_000)}  # downtrend -> exit

    def account(self): return self._acct
    def equity_history(self): return [10_000]
    def market_is_open(self): return True
    def positions(self): return dict(self._positions)
    def daily_closes(self, symbols, days=420): return market(self.cfg)

    def submit_order(self, symbol, side, coid, notional=None, qty=None):
        if any(o[2] == coid for o in self.orders):
            raise DuplicateOrder(coid)
        self.orders.append((symbol, side, coid, notional, qty))
        if side == "sell":
            self._positions.pop(symbol, None)
        return {"id": coid}

    def wait_for_orders(self, ids, timeout_s=120): return {i: "filled" for i in ids}
    def recent_orders(self, days): return list(getattr(self, "history", []))


def test_full_run_sells_then_buys_and_rerun_is_idempotent(cfg, capsys):
    fake = FakeClient(cfg)
    log = brain_main.Journal()
    assert brain_main._run(cfg, fake, log, "20261201", dry_run=False) == 0
    sides = [o[1] for o in fake.orders]
    assert sides[0] == "sell" and fake.orders[0][0] == "QQQ"
    bought = {o[0] for o in fake.orders if o[1] == "buy"}
    assert bought == set(cfg.strategy.universe[::2])
    assert all(o[3] <= 1_000 for o in fake.orders if o[1] == "buy")
    assert "$" not in "\n".join(log.lines)  # never print dollar amounts

    n = len(fake.orders)
    brain_main._run(cfg, fake, brain_main.Journal(), "20261201", dry_run=False)
    assert len(fake.orders) == n  # same-day rerun places nothing new


def test_dry_run_sends_nothing(cfg):
    fake = FakeClient(cfg)
    assert brain_main._run(cfg, fake, brain_main.Journal(), "20261201", dry_run=True) == 0
    assert fake.orders == []


# -- backtest ---------------------------------------------------------------
def test_backtest_runs_and_avoids_falling_assets(cfg):
    data = {s: series(n=400, daily=-0.002) for s in cfg.strategy.universe}
    r = simulate(data, cfg)
    assert r.trades == 0 and math.isclose(r.total_return, 0.0)
    r2 = simulate(market(cfg) | {s: series(n=300, daily=0.001) for s in ["SPY"]}, cfg)
    assert r2.total_return > 0 and r2.max_drawdown < 0.05


def test_ten_dollar_account_buys_one_dollar_positions(cfg):
    fake = FakeClient(cfg)
    fake._acct = acct(equity=10, last=10, cash=10)
    fake._positions = {}
    fake.equity_history = lambda: [10]
    assert brain_main._run(cfg, fake, brain_main.Journal(), "20261201", dry_run=False) == 0
    buys = [o for o in fake.orders if o[1] == "buy"]
    assert len(buys) == len(cfg.strategy.universe[::2])
    assert all(o[3] == 1.0 for o in buys)


def test_one_rejected_order_does_not_stop_the_rest(cfg):
    fake = FakeClient(cfg)
    original = fake.submit_order

    def flaky(symbol, side, coid, notional=None, qty=None):
        if symbol == "GLD":
            raise BrokerError("POST /v2/orders -> 422: asset is not fractionable")
        return original(symbol, side, coid, notional=notional, qty=qty)

    fake.submit_order = flaky
    log = brain_main.Journal()
    assert brain_main._run(cfg, fake, log, "20261201", dry_run=False) == 2
    bought = {o[0] for o in fake.orders if o[1] == "buy"}
    assert bought == set(cfg.strategy.universe[::2]) - {"GLD"}
    assert any("GLD: ORDER REJECTED" in line for line in log.lines)


def test_real_config_is_valid_and_paper():
    cfg = load_config(LIVE_CONFIG)
    assert cfg.strategy.target_weight <= cfg.risk.max_position_pct
    assert cfg.strategy.target_weight * cfg.strategy.max_positions <= cfg.risk.max_gross_exposure


# -- research lab -------------------------------------------------------------
from brain.research import TakeProfit, align, fixed, metrics
from brain.research import simulate as research_sim
from brain.strategy import adaptive_weights


def test_align_keeps_common_dates():
    dates, data = align({"A": {"d1": 1, "d2": 2, "d3": 3}, "B": {"d2": 5, "d3": 6}}, ["A", "B"])
    assert dates == ["d2", "d3"] and data == {"A": [2, 3], "B": [5, 6]}


def test_buy_and_hold_tracks_price():
    prices = series(n=400, daily=0.001)
    dates = [f"d{i:04d}" for i in range(400)]
    curve = research_sim(dates, {"SPY": prices}, fixed({"SPY": 1.0}), slippage_bps=0)
    assert math.isclose(curve[-1][1] / curve[0][1], prices[-1] / prices[260], rel_tol=1e-9)


def test_take_profit_sells_then_rebuys_after_dip():
    # up 20%, then down 10%, then flat
    p = [100.0] * 261 + [100 * 1.01 ** i for i in range(1, 20)]
    p += [p[-1] * 0.99 ** i for i in range(1, 12)] + [p[-1] * 0.99 ** 11] * 30
    dates = [f"d{i:04d}" for i in range(len(p))]
    plain = research_sim(dates, {"X": p}, fixed({"X": 1.0}), slippage_bps=0)
    tp = research_sim(dates, {"X": p}, fixed({"X": 1.0}), slippage_bps=0,
                      take_profit=TakeProfit(gain=0.10, buyback=0.05))
    assert tp[-1][1] > plain[-1][1]  # sold high, bought back lower -> more shares


def test_adaptive_weights_favour_calm_assets_and_cap_risk(cfg):
    calm = [100 * (1 + 0.002 * ((-1) ** i)) for i in range(300)]
    wild = [100 * (1 + 0.02 * ((-1) ** i)) for i in range(300)]
    s = cfg.strategy
    s.target_weight, s.target_vol = 0.9, 0.10
    w = adaptive_weights({"CALM": calm, "WILD": wild}, ["CALM", "WILD"], s)
    assert w["CALM"] > w["WILD"]
    assert sum(w.values()) <= 1.0


def test_metrics_drawdown():
    m = metrics([("2020-01-01", 1.0), ("2020-02-01", 2.0), ("2020-03-01", 1.0), ("2020-04-01", 1.5)])
    assert math.isclose(m.max_dd, 0.5)



# -- take-profit / buy-back (live) ---------------------------------------------
from datetime import date

from brain import takeprofit
from brain.config import TakeProfitConfig

TP = TakeProfitConfig(enabled=True, gain_pct=0.10, buyback_pct=0.05, timeout_days=28)


def filled(coid, sym, at, price):
    return {"client_order_id": coid, "symbol": sym, "status": "filled",
            "filled_at": at, "filled_avg_price": str(price)}


def test_find_parked_uses_latest_bot_order_per_symbol():
    orders = [
        filled("tb-20261101-tp-SPY", "SPY", "2026-11-01T17:00:00Z", 110),
        filled("tb-20261110-tp-GLD", "GLD", "2026-11-10T17:00:00Z", 200),
        filled("tb-20261120-buy-GLD", "GLD", "2026-11-20T17:00:00Z", 190),  # rebought
        filled("manual-123", "QQQ", "2026-11-21T17:00:00Z", 400),           # not ours
        {**filled("tb-20261125-tp-IWM", "IWM", "2026-11-25T17:00:00Z", 1), "status": "canceled"},
    ]
    parked = takeprofit.find_parked(orders)
    assert set(parked) == {"SPY"}
    assert parked["SPY"].sale_price == 110 and parked["SPY"].sale_date == date(2026, 11, 1)


def test_take_profit_triggers_waits_and_releases():
    pos = {"SPY": Position("SPY", 10, 1_120, avg_entry_price=100),   # +12% -> sell
           "GLD": Position("GLD", 10, 1_050, avg_entry_price=100)}   # +5% -> keep
    t, sells, _ = takeprofit.apply(TP, {"SPY": .33, "GLD": .33}, pos, {}, {}, date(2026, 12, 1))
    assert sells == {"SPY"} and "SPY" not in t and "GLD" in t

    parked = {"SPY": takeprofit.Parked("SPY", 112.0, date(2026, 11, 25))}
    wait, _, _ = takeprofit.apply(TP, {"SPY": .33}, {}, parked, {"SPY": 110.0}, date(2026, 12, 1))
    assert "SPY" not in wait                       # only -1.8%: keep waiting
    dip, _, _ = takeprofit.apply(TP, {"SPY": .33}, {}, parked, {"SPY": 106.0}, date(2026, 12, 1))
    assert dip == {"SPY": .33}                     # -5.4%: rebuy
    late, _, _ = takeprofit.apply(TP, {"SPY": .33}, {}, parked, {"SPY": 115.0}, date(2026, 12, 30))
    assert late == {"SPY": .33}                    # 35 days: timeout rebuy


def test_take_profit_disabled_changes_nothing():
    pos = {"SPY": Position("SPY", 10, 2_000, avg_entry_price=100)}
    t, sells, notes = takeprofit.apply(TakeProfitConfig(), {"SPY": .33}, pos, {}, {}, date(2026, 12, 1))
    assert t == {"SPY": .33} and not sells and not notes


def test_full_run_take_profit_then_rebuy_on_dip(cfg):
    cfg.take_profit = TP
    spy = market(cfg)["SPY"][-1]
    fake = FakeClient(cfg)
    fake._positions = {"SPY": Position("SPY", 10, 10 * spy, avg_entry_price=spy / 1.2)}
    brain_main._run(cfg, fake, brain_main.Journal(), "20261201", dry_run=False)
    tp_orders = [o for o in fake.orders if o[0] == "SPY"]
    assert tp_orders == [("SPY", "sell", "tb-20261201-tp-SPY", None, 10)]

    # Next day: price hasn't dipped -> SPY stays out
    fake2 = FakeClient(cfg)
    fake2._positions = {}
    fake2.history = [filled("tb-20261201-tp-SPY", "SPY", "2026-12-01T17:00:00Z", spy)]
    brain_main._run(cfg, fake2, brain_main.Journal(), "20261202", dry_run=False)
    assert not any(o[0] == "SPY" for o in fake2.orders)

    # Price is now 6% below the sale -> rebuy SPY
    fake3 = FakeClient(cfg)
    fake3._positions = {}
    fake3.history = [filled("tb-20261201-tp-SPY", "SPY", "2026-12-01T17:00:00Z", spy / 0.94)]
    brain_main._run(cfg, fake3, brain_main.Journal(), "20261202", dry_run=False)
    assert any(o[0] == "SPY" and o[1] == "buy" for o in fake3.orders)


def test_live_config_has_take_profit_enabled():
    tp = load_config(LIVE_CONFIG).take_profit
    assert tp.enabled and tp.gain_pct == 0.10 and tp.buyback_pct == 0.06



def test_idle_cash_goes_to_tbills_including_take_profit_proceeds():
    p = [100.0] * 261 + [100 * 1.01 ** i for i in range(1, 20)] + [120.0] * 10
    bil = [100 * 1.0002 ** i for i in range(len(p))]
    dates = [f"d{i:04d}" for i in range(len(p))]
    data = {"X": p, "BIL": bil}
    tp = TakeProfit(gain=0.10, buyback=0.05, timeout=100)
    idle = research_sim(dates, data, fixed({"X": 0.5}), slippage_bps=0, take_profit=tp,
                        tp_exclude={"BIL"})
    earning = research_sim(dates, data, fixed({"X": 0.5}), slippage_bps=0, take_profit=tp,
                           tp_exclude={"BIL"}, cash_etf="BIL")
    assert earning[-1][1] > idle[-1][1]


def test_research_rule_requires_strict_improvement():
    from brain.research import Metrics, passes
    m = Metrics(0.1, 0.1, 1.0, 0.1, -0.05, 0.6)
    better = Metrics(0.1, 0.1, 1.1, 0.09, -0.05, 0.6)
    assert not passes(("a", m, m, m), ("b", m, m, m))
    assert passes(("a", better, better, better), ("b", m, m, m))
