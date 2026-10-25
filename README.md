# Volatility Signals — Traders@CMU

Using volatility indexes to decide when to trade S&P 500 volatility, with results we can defend.

## The idea in one paragraph

Option prices usually imply bigger S&P moves than actually happen, so **selling volatility**
(selling options) makes money most of the time — but loses big in crashes. **Idea 2** adds a filter:
stop selling when the VIX term structure signals stress, i.e. when **VIX / VIX3M > 1**
(near-term fear above 3-month fear).

## Repo layout

| Path | What it does |
|---|---|
| `src/get_data.py` | Downloads daily closes (VIX, VIX9D, VIX3M, VVIX, SKEW, MOVE, S&P 500) from Yahoo Finance → `data/vol_data.csv` |
| `src/signals.py` | The term-structure ratio and the filter rules |
| `src/pnl.py` | P&L formulas for one trade (versions 1–3) |
| `src/backtest.py` | Engine: opens trades, applies filters, computes stats, tests every start date |
| `run_idea2.py` | Runs versions 1–3 and saves tables + charts to `results/` |
| `results/v1`, `v2`, `v3` | Output tables (CSV) and charts for each version |

## How to run

```
python3 -m pip install -r requirements.txt
python3 src/get_data.py
python3 run_idea2.py
```

## Method

- **Data:** daily closes from Yahoo Finance (via `yfinance`), July 2006 – present (VIX3M starts July 2006).
- **Trade:** sell 30-day S&P variance at the VIX level (stand-in for selling options, since historical option prices aren't free). Trades don't overlap.
- **P&L (variance points):**
  - v1/v2: `(VIX² − RV²) × H/21`, where RV = realized S&P vol over the H days held
  - v3: adds the cost of buying back the remaining days at the closing VIX, and trading costs:
    `(VIX₀² − RV²)·H/21 + (VIX₀² − VIX_H²)·(21−H)/21 − costs`
- **Realized vol:** std of daily S&P returns × √252 × 100
- **Rules tested:** no filter; ratio < 1; ratio < 1 for 3 days; stop above 1.00 / restart below 0.95.
- **No lookahead:** the filter uses only the entry day's close.

## Results so far

| Version | What changed | Main finding |
|---|---|---|
| v1 | 21-day trades, one start date | Filter skipped 2008 but not 2020 (ratio 0.97 at entry). Drawdown −3%, profit −13%. |
| v2 | 5-day trades + every start date | Weekly checks: drawdown −8,401 → −589 and profit roughly doubled. v1 was partly unlucky timing. |
| v3 | Buy-back cost + trading costs | Weekly trading loses money after costs. Best: 21-day + filter (most profit) or 10-day + filter (smallest drawdown). Filter beat no filter at every hold length and cost level. |

## Limitations

- P&L is a variance-swap stand-in, not real option prices.
- Trading cost (0.5 vol points per side) is an assumption; v3 tests 0 – 1.0.
- The filter reacts after stress starts, so it can't avoid the first days of a crash.

## Next

- **v4:** hold 21 days, but close early if the ratio goes above 1 mid-trade.
- **Idea 1:** variance risk premium (VIX minus trailing realized vol) as a signal.
