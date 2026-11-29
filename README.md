# Volatility Signals — Traders@CMU

Using the VIX term structure to decide when to sell S&P 500 volatility, with results we can defend.

## The idea in one paragraph

Option prices usually imply bigger S&P moves than actually happen, so **selling volatility**
(selling options) makes money most of the time — but loses big in crashes. This project adds a filter:
only sell when the VIX term structure is calm, i.e. when **VIX / VIX3M is below a level**
(near-term fear below 3-month fear), and close early when it signals stress.

## Repo layout

| Path | What it does |
|---|---|
| `src/get_data.py` | Downloads daily closes (VIX, VIX9D, VIX3M, VVIX, SKEW, MOVE, S&P 500) from Yahoo Finance → `data/vol_data.csv` |
| `src/signals.py` | The term-structure ratio and the entry filter rules |
| `src/pnl.py` | P&L formulas for one trade (versions 1–3) |
| `src/backtest.py` | v1–v3 engine: opens trades, applies filters, computes stats, tests every start date |
| `src/daily.py` | v4 engine: values open trades every day, exit rules (ratio / stop loss), Sharpe ratio |
| `src/sweep.py` | v5: tries 96 settings, train (2006–16) / test (2017–26) split |
| `run_idea2.py` | Runs versions 1–4 → `results/v1` … `v4` |
| `run_sweep.py` | Runs version 5 → `results/v5` |
| `run_robustness.py` | Re-runs the v5 selection on a 2006–12 / 2013–26 split and rolling walk-forward windows → `results/v5_robustness` |
| `src/etf.py`, `run_svxy.py` | Real-price check: the same rules on SVXY (real ETF), next-day trading, 5 bps per trade → `results/svxy` |

## How to run

```
python3 -m pip install -r requirements.txt
python3 src/get_data.py
python3 run_idea2.py
python3 run_sweep.py
python3 run_robustness.py
python3 run_svxy.py
```

## Method

- **Data:** daily closes from Yahoo Finance (via `yfinance`), July 2006 – present (VIX3M starts July 2006).
- **Trade:** sell 30-day S&P variance at the VIX level (a variance-swap stand-in for selling options, since historical option prices aren't free).
- **P&L (variance points):** premium collected (VIX²) minus variance realized; closing early also buys back the remaining days at that day's VIX.
- **Costs:** 0.5 vol points lost per open and per early close (tested 0 – 1.0).
- **Robustness:** results averaged over every possible start day; v5 picks settings on 2006–16 only and reports them on 2017–26.
- **No lookahead:** every decision uses only that day's close or earlier.

## Results

| Version | What changed | Main finding |
|---|---|---|
| v1 | 21-day trades, one start date | Filter skipped 2008 but not 2020 (ratio 0.97 at entry). |
| v2 | 5-day trades + every start date | Checking more often cuts crash losses; v1 was partly unlucky timing. |
| v3 | Buy-back cost + trading costs | Weekly trading loses money after costs. Filter beat no filter at every hold length and cost. |
| v4 | Daily mark-to-market, exit rules, Sharpe | Entry checked daily: 21d ratio < 1 Sharpe 1.04 vs 0.40 no filter, max DD −2,400 vs −9,280. Holds in both halves. |
| v5 | 96-setting sweep, train/test split | Chosen on 2006–16 (21d, enter < 0.90, exit > 1.10): **test Sharpe 1.19** vs 0.35 no filter; max DD −1,240 vs −8,299. Train/test rank correlation 0.78. |
| Robustness | Second split + walk-forward, no re-tuning | 2013–26 test Sharpe 1.11 vs 0.43. Walk-forward: big wins in crash windows (2019–20: 1.65 vs −0.22), lags in some calm windows. |

## Limitations

- P&L is a variance-swap stand-in, not real option prices.
- Trading cost is an assumption (tested 0 – 1.0 vol points).
- Decisions and trades happen at the same daily close (slightly optimistic).
- The filter reacts after stress starts, so it can't avoid the first day of a crash.

## Next

- Run the SVXY real-price check (`run_svxy.py`) and look for real put-selling data.
- Position sizing and max-loss rules; paper trade before any real money.
- **Idea 1:** variance risk premium (VIX minus trailing realized vol) for position sizing.
