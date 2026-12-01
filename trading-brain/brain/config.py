from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml

LIVE_CONFIRM_VALUE = "I_UNDERSTAND"


@dataclass
class StrategyConfig:
    universe: list[str]
    momentum_lookbacks: list[int] = field(default_factory=lambda: [63, 126, 252])
    trend_sma_days: int = 200
    max_positions: int = 10
    # "trend": equal target_weight per selected ETF.
    # "adaptive": inverse-volatility weights (capped at target_weight each), with the
    #   whole portfolio scaled so its expected annual volatility is about target_vol.
    target_weight: float = 0.10
    name: str = "trend"
    target_vol: float = 0.12
    vol_lookback: int = 63


@dataclass
class RebalanceConfig:
    band: float = 0.02
    min_trade_usd: float = 25.0


@dataclass
class RiskConfig:
    max_position_pct: float = 0.10
    max_gross_exposure: float = 1.0
    daily_loss_stop_pct: float = 0.02
    max_drawdown_pct: float = 0.10
    max_orders_per_run: int = 24


@dataclass
class TakeProfitConfig:
    enabled: bool = False
    gain_pct: float = 0.10      # sell the whole position once up this much from avg cost
    buyback_pct: float = 0.05   # rebuy once price is this far below the sale price...
    timeout_days: int = 28      # ...or after this many calendar days (~20 trading days)


@dataclass
class Config:
    mode: str
    trading_enabled: bool
    strategy: StrategyConfig
    rebalance: RebalanceConfig
    risk: RiskConfig
    take_profit: TakeProfitConfig = field(default_factory=TakeProfitConfig)

    @property
    def is_live(self) -> bool:
        return self.mode == "live"


def load_config(path: str | Path) -> Config:
    raw = yaml.safe_load(Path(path).read_text())
    cfg = Config(
        mode=str(raw.get("mode", "paper")).lower(),
        trading_enabled=bool(raw.get("trading_enabled", False)),
        strategy=StrategyConfig(**raw["strategy"]),
        rebalance=RebalanceConfig(**raw.get("rebalance", {})),
        risk=RiskConfig(**raw.get("risk", {})),
        take_profit=TakeProfitConfig(**raw.get("take_profit", {})),
    )
    validate(cfg)
    return cfg


def validate(cfg: Config) -> None:
    if cfg.mode not in ("paper", "live"):
        raise ValueError(f"mode must be 'paper' or 'live', got {cfg.mode!r}")
    if cfg.is_live and os.environ.get("ALPACA_LIVE_CONFIRM") != LIVE_CONFIRM_VALUE:
        raise ValueError(
            "config says mode: live but ALPACA_LIVE_CONFIRM is not set to "
            f"{LIVE_CONFIRM_VALUE!r}; refusing to trade real money."
        )
    s, r = cfg.strategy, cfg.risk
    if s.name not in ("trend", "adaptive"):
        raise ValueError("strategy.name must be 'trend' or 'adaptive'")
    if not 0 < s.target_vol <= 0.5 or s.vol_lookback < 10:
        raise ValueError("strategy.target_vol must be in (0, 0.5] and vol_lookback >= 10")
    if not s.universe:
        raise ValueError("strategy.universe is empty")
    if not 0 < s.target_weight <= r.max_position_pct:
        raise ValueError("strategy.target_weight must be > 0 and <= risk.max_position_pct")
    if not 0 < r.max_gross_exposure <= 1.0:
        raise ValueError("risk.max_gross_exposure must be in (0, 1]; margin is not allowed")
    tp = cfg.take_profit
    if tp.enabled and not (0 < tp.gain_pct < 5 and 0 < tp.buyback_pct < 1 and tp.timeout_days > 0):
        raise ValueError("take_profit settings out of range")
    for name in ("max_position_pct", "daily_loss_stop_pct", "max_drawdown_pct"):
        if not 0 < getattr(r, name) < 1:
            raise ValueError(f"risk.{name} must be between 0 and 1")
