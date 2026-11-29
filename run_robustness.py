"""Robustness checks for version 5. No new tuning: we re-run the SAME selection procedure
(pick the best Sharpe on training years) on different splits, and check it on unseen years.

1. A different split: choose on 2006-2012, test on 2013-2026.
2. Walk-forward: choose on a rolling 6-year window, test on the next 2 years, then roll forward.
   This is the closest thing to how the strategy would really have been run year by year.

Run from the repo root:  python3 run_robustness.py   -> results/v5_robustness/
"""
from pathlib import Path
import pandas as pd

from src.backtest import load_data
from src.daily import prepare
from src.sweep import slice_data, evaluate, sweep

RESULTS = Path(__file__).resolve().parent / "results" / "v5_robustness"
COST = 0.5
BENCHMARKS = {"No filter": dict(hold=21, entry=99.0, exit=None, stop=None),
              "Ratio < 1, no exit": dict(hold=21, entry=1.00, exit=None, stop=None)}


def choose_and_test(data, train_range, test_range):
    """Pick the best setting on the training years, report it (and the benchmarks) on the test years."""
    train, test = slice_data(data, *train_range), slice_data(data, *test_range)
    res = sweep(train, test, COST)
    best = res.iloc[0]
    row = {"train": f"{train_range[0][:4]}-{train_range[1][:4]}", "test": f"{test_range[0][:4]}-{test_range[1][:4]}",
           "chosen": best["settings"], "train sharpe": best["train sharpe"],
           "test sharpe": best["test sharpe"], "test max DD": best["test max DD"]}
    for name, kw in BENCHMARKS.items():
        r = evaluate(test, spread=COST, **kw)
        row[f"{name} sharpe"] = round(r["sharpe"], 2)
        row[f"{name} max DD"] = round(r["max DD"])
    row["rank corr"] = round(res["train sharpe"].rank().corr(res["test sharpe"].rank()), 2)
    return row


def main():
    data = prepare(load_data())
    RESULTS.mkdir(parents=True, exist_ok=True)

    split = pd.DataFrame([choose_and_test(data, ("2006-01-01", "2012-12-31"), ("2013-01-01", "2026-12-31"))])
    split.to_csv(RESULTS / "split_2012.csv", index=False)

    windows = [(y, y + 5, y + 6, y + 7) for y in range(2007, 2020, 2)]   # train y..y+5, test y+6..y+7
    wf = pd.DataFrame([choose_and_test(data, (f"{a}-01-01", f"{b}-12-31"), (f"{c}-01-01", f"{d}-12-31"))
                       for a, b, c, d in windows])
    wf.to_csv(RESULTS / "walk_forward.csv", index=False)

    show = ["train", "test", "chosen", "train sharpe", "test sharpe",
            "No filter sharpe", "Ratio < 1, no exit sharpe", "test max DD", "No filter max DD"]
    print("=== Different split: choose on 2006-2012, test on 2013-2026 ===")
    print(split[show].to_string(index=False))
    print("\n=== Walk-forward: choose on 6 years, test on the next 2 ===")
    print(wf[show].to_string(index=False))
    print("\nAverage test Sharpe across walk-forward windows:")
    print(f"  chosen each window : {wf['test sharpe'].mean():.2f}")
    print(f"  ratio < 1, no exit : {wf['Ratio < 1, no exit sharpe'].mean():.2f}")
    print(f"  no filter          : {wf['No filter sharpe'].mean():.2f}")
    print(f"Windows where the chosen setting beat no filter: "
          f"{(wf['test sharpe'] > wf['No filter sharpe']).sum()} of {len(wf)}")
    print(f"\nSaved to {RESULTS}")


if __name__ == "__main__":
    main()
