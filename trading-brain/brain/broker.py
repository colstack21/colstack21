"""Minimal Alpaca REST client (trading + market data) using plain requests."""
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import requests

PAPER_URL = "https://paper-api.alpaca.markets"
LIVE_URL = "https://api.alpaca.markets"
DATA_URL = "https://data.alpaca.markets"


class BrokerError(RuntimeError):
    pass


class DuplicateOrder(BrokerError):
    """Alpaca rejected a client_order_id already used (e.g. a same-day rerun)."""


@dataclass
class Account:
    equity: float
    last_equity: float
    cash: float
    trading_blocked: bool
    status: str


@dataclass
class Position:
    symbol: str
    qty: float
    market_value: float
    avg_entry_price: float = 0.0

    @property
    def price(self) -> float:
        return self.market_value / self.qty if self.qty else 0.0


class AlpacaClient:
    def __init__(self, live: bool, key_id: str | None = None, secret: str | None = None,
                 session: requests.Session | None = None):
        key_id = key_id or os.environ.get("ALPACA_API_KEY_ID")
        secret = secret or os.environ.get("ALPACA_API_SECRET_KEY")
        if not key_id or not secret:
            raise BrokerError("ALPACA_API_KEY_ID and ALPACA_API_SECRET_KEY must be set")
        self.base = LIVE_URL if live else PAPER_URL
        self.s = session or requests.Session()
        self.s.headers.update({"APCA-API-KEY-ID": key_id, "APCA-API-SECRET-KEY": secret})

    # -- low level ---------------------------------------------------------
    def _req(self, method: str, url: str, **kw):
        for attempt in range(4):
            r = self.s.request(method, url, timeout=30, **kw)
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(2 ** attempt)
                continue
            break
        if r.status_code == 422 and "client_order_id must be unique" in r.text:
            raise DuplicateOrder(r.text)
        if not r.ok:
            raise BrokerError(f"{method} {url} -> {r.status_code}: {r.text[:300]}")
        return r.json() if r.content else None

    # -- trading -----------------------------------------------------------
    def account(self) -> Account:
        a = self._req("GET", f"{self.base}/v2/account")
        return Account(
            equity=float(a["equity"]),
            last_equity=float(a["last_equity"]),
            cash=float(a["cash"]),
            trading_blocked=bool(a.get("trading_blocked") or a.get("account_blocked")),
            status=a.get("status", ""),
        )

    def market_is_open(self) -> bool:
        return bool(self._req("GET", f"{self.base}/v2/clock")["is_open"])

    def positions(self) -> dict[str, Position]:
        out = {}
        for p in self._req("GET", f"{self.base}/v2/positions"):
            out[p["symbol"]] = Position(p["symbol"], float(p["qty"]), float(p["market_value"]),
                                        float(p.get("avg_entry_price") or 0))
        return out

    def recent_orders(self, days: int) -> list[dict]:
        """Closed orders from the last `days` days, newest first."""
        after = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
        return self._req("GET", f"{self.base}/v2/orders",
                         params={"status": "closed", "after": after, "limit": 500,
                                 "direction": "desc"}) or []

    def equity_history(self) -> list[float]:
        h = self._req("GET", f"{self.base}/v2/account/portfolio/history",
                      params={"period": "1A", "timeframe": "1D"})
        return [float(e) for e in (h.get("equity") or []) if e is not None]

    def submit_order(self, symbol: str, side: str, client_order_id: str, *,
                     notional: float | None = None, qty: float | None = None) -> dict:
        body = {"symbol": symbol, "side": side, "type": "market",
                "time_in_force": "day", "client_order_id": client_order_id}
        if notional is not None:
            body["notional"] = f"{notional:.2f}"
        else:
            body["qty"] = f"{qty:.9f}".rstrip("0").rstrip(".")
        return self._req("POST", f"{self.base}/v2/orders", json=body)

    def wait_for_orders(self, order_ids: list[str], timeout_s: int = 120) -> dict[str, str]:
        """Poll until orders reach a terminal state. Returns id -> status."""
        terminal = {"filled", "canceled", "expired", "rejected", "done_for_day"}
        status: dict[str, str] = {}
        deadline = time.time() + timeout_s
        pending = list(order_ids)
        while pending and time.time() < deadline:
            for oid in list(pending):
                o = self._req("GET", f"{self.base}/v2/orders/{oid}")
                status[oid] = o["status"]
                if o["status"] in terminal:
                    pending.remove(oid)
            if pending:
                time.sleep(3)
        return status

    # -- market data -------------------------------------------------------
    def daily_closes(self, symbols: list[str], days: int = 420) -> dict[str, list[float]]:
        """Split/dividend-adjusted daily closes, oldest first."""
        return {s: list(v.values()) for s, v in self.daily_bars(symbols, days).items()}

    def daily_bars(self, symbols: list[str], days: int, feed: str = "iex"
                   ) -> dict[str, dict[str, float]]:
        """symbol -> {YYYY-MM-DD: adjusted close}, oldest first.

        feed="iex" works for live use. feed="sip" (full US market, history from
        2016) is free only for data older than 15 minutes, so requests end 20
        minutes ago; it's used for research.
        """
        now = datetime.now(timezone.utc)
        start = (now - timedelta(days=days)).strftime("%Y-%m-%d")
        params = {"symbols": ",".join(symbols), "timeframe": "1Day", "start": start,
                  "adjustment": "all", "feed": feed, "limit": 10000}
        if feed == "sip":
            params["end"] = (now - timedelta(minutes=20)).strftime("%Y-%m-%dT%H:%M:%SZ")
        out: dict[str, dict[str, float]] = {s: {} for s in symbols}
        while True:
            d = self._req("GET", f"{DATA_URL}/v2/stocks/bars", params=params)
            for sym, bars in (d.get("bars") or {}).items():
                for b in bars:
                    out.setdefault(sym, {})[b["t"][:10]] = float(b["c"])
            token = d.get("next_page_token")
            if not token:
                return out
            params["page_token"] = token
