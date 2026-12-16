# AI algos: how to extract and run one

The roughcv Terminal (`/terminal`, AI ALGOS tab) shows volatility algos written by six AI models for each
market with a Cboe implied-volatility index (S&P 500, Nasdaq 100, Dow, gold, oil, Apple, Amazon, Alphabet).
Everything is research only, not investment advice.

## What an algo is

Each algo decides, at a month-end close, how much 1-month variance to **sell** on that market (0 = stand aside,
1 = full size). It is struck at the market's implied-vol index and pays the difference with realised variance.
The inputs are 16 features known at the close: the rough-volatility forecast and premium, roughness H, vol of
vol, momentum, and the market regime (VIX, VIX curve slopes, VVIX).

## Three ways to take one out

1. **One click (rule writer).** In the AI ALGOS tab pick a market and press **EXPORT ALGO (.py)**. You get a
   plain Python file with `decide(features) -> position` and today's features; run it with `python file.py`.
2. **Recompute daily (all six models).** With the library:

   ```bash
   pip install "roughcv[lab]" scikit-learn
   python lab/run_factory.py DATA_DIR     # Yahoo CSVs; writes factory_results.json
   ```

   `factory_results.json` holds, per market, today's position from every model (`today.positions`), the rule
   (`today.rule`, `today.rule_code`) and the full walk-forward record.
3. **From the daily feed (no code to run).** The public file
   `https://raw.githubusercontent.com/mash30hue/roughcv/live-data/live/out/lab/factory.json` is refreshed every day
   by a GitHub Action; read `assets[SYMBOL].today.positions`.

## Before trading anything

* The record is **walk-forward**: each model only saw the past when it decided. It still is a backtest: costs
  here are 0.5 vol points per trade, real variance-swap or option-strip costs vary.
* The **deflated Sharpe** column corrects for picking the best of the models shown; treat anything marked
  "no clear edge" as noise.
* Selling volatility loses big in crashes. Use the worst-month and drawdown columns to size, and paper-trade
  first with a real data feed.
