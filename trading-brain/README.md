# Trading Brain

A rules-based daily trading bot for an [Alpaca](https://alpaca.markets) account.
It runs on GitHub Actions every weekday and starts in **paper trading** (simulated money).

> **No strategy guarantees profit.** This bot can and will have losing days and
> losing months. The point is discipline: fixed rules, hard risk limits, and a
> log of every decision. Run it on paper first and only go live with money you
> can afford to lose.

## What it does each trading day

1. **Risk check.** It stops if the kill switch is off, the account is blocked, or
   equity is **25% below its 1-year peak** (exits with an error so GitHub emails you).
   If you're **down 5% on the day**, it still allows sells but blocks new buys.
2. **Signals.** For 12 broad ETFs (US stocks, international, bonds, gold, commodities,
   real estate) it computes blended 3/6/12-month momentum and checks whether the
   price is above its 200-day average.
3. **Targets.** The **3 strongest** ETFs in an uptrend with positive momentum get
   **33%** of the account each. If fewer than 3 qualify, the rest is **cash**, so in
   broad sell-offs it moves toward cash on its own.
4. **Orders.** It sells first: full exits, then trims. Then it buys with the cash it
   has, never on margin, and never more than 33% in one position. Moves smaller than
   2% of the account are skipped to avoid churn.
5. **Take-profit.** If a holding is up **10%** from what it cost, it sells the whole
   position. It buys back once the price dips **6%** below the sale price, so the same
   money gets more shares, or after **28 days** if no dip comes and the ETF still
   qualifies. It remembers this from your Alpaca order history, so nothing is stored
   locally. On 10 years of data (2016–2026) this setup returned about +11.5% a year
   with a worst drop of 14.8%, vs +14.4% and 33.8% for simply holding SPY.
6. **Safety.** Order IDs are fixed per day, so re-running a day can't double-trade.
   It only touches the 12 ETFs it manages. Anything else in the account is left alone.

These are the **aggressive** settings: concentrated in a few ETFs, so bigger swings
both ways. Everything above can be changed in [`config.yaml`](config.yaml), and the limits are
enforced in [`brain/risk.py`](brain/risk.py).

## Setup (about 10 minutes)

1. **Create a free Alpaca account** at alpaca.markets and open the **Paper Trading**
   dashboard. Generate an API key pair (Key ID + Secret).
2. **Add them as GitHub secrets.** In this repo go to *Settings → Secrets and
   variables → Actions → New repository secret* and add:
   - `ALPACA_API_KEY_ID`
   - `ALPACA_API_SECRET_KEY`

   Never paste keys into code, issues, or chat.
3. **Merge this branch into `main`.** GitHub only runs scheduled workflows from the
   default branch.
4. **Test it.** Go to *Actions → Trading Brain (daily) → Run workflow* with "Dry run"
   ticked. The log shows the signals and the orders it *would* place.
5. From then on it runs automatically at 17:00 UTC every weekday.

## Going live (only after reviewing several weeks of paper results)

1. Generate **live** API keys in Alpaca and replace the two secrets.
2. In `config.yaml` set `mode: live`.
3. Add a repository **variable** (not a secret) `ALPACA_LIVE_CONFIRM` = `I_UNDERSTAND`.

All three are required, so a single typo can't move real money.

## Strategy research lab

*Actions → Trading Brain (research) → Run workflow* compares these on ~10 years of real
prices: buy-and-hold SPY, 60/40, the conservative and aggressive trend setups, a
take-profit/buy-back overlay, and the volatility-targeted **adaptive** strategy. Results
are split into first and second halves of history to catch strategies that only worked
once. It's read-only and never places orders. Set `strategy.name: adaptive` in
`config.yaml` to switch the live bot to the adaptive strategy.

## Emergency stop

Any one of these stops trading:
- Set `trading_enabled: false` in `config.yaml`, or
- *Actions → Trading Brain (daily) → ⋯ → Disable workflow*, or
- Revoke the API keys in the Alpaca dashboard.

The bot never closes positions on its own when stopped. Use the Alpaca dashboard to
liquidate by hand if you want to.

## Running locally

```bash
cd trading-brain
pip install -r requirements.txt
python -m pytest -q                       # unit + end-to-end tests with a fake broker
export ALPACA_API_KEY_ID=... ALPACA_API_SECRET_KEY=...   # paper keys
python -m brain.main run --dry-run        # see today's signals, send nothing
python -m brain.main backtest --years 5   # historical simulation vs. buying SPY
```

## Notes and limitations

- **Privacy:** this repo is public, so anyone can read the Actions logs. The bot logs
  only tickers and percentages, never dollar amounts. For more privacy, move it to a
  private repo.
- The drawdown limit uses Alpaca's 1-year equity history. A large **withdrawal** looks
  like a loss and can trip it. If that happens, re-enable after checking.
- Market data comes from Alpaca's free IEX feed, which is fine for daily signals on
  liquid ETFs.
- Backtests skip taxes and assume close-price fills. Treat them as a sanity check, not a forecast.
