"""Version 5: choose settings on 2006-2016, report them on 2017-2026.

Run from the repo root:  python3 run_sweep.py   (after python3 src/get_data.py)
Saves tables + a chart to results/v5/.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.backtest import load_data
from src.daily import prepare, simulate
from src.sweep import slice_data, evaluate, sweep, label

RESULTS = Path(__file__).resolve().parent / "results" / "v5"
TRAIN = ("2006-01-01", "2016-12-31")     # settings are chosen here only
TEST = ("2017-01-01", "2026-12-31")      # never used for choosing
COST = 0.5                               # vol points per open / early close


def main():
    data = prepare(load_data())
    train, test = slice_data(data, *TRAIN), slice_data(data, *TEST)
    print(f"Train {train['dates'][0].date()} to {train['dates'][-1].date()}, "
          f"test {test['dates'][0].date()} to {test['dates'][-1].date()}\n")

    results = sweep(train, test, COST)
    best = results.iloc[0]

    # Benchmarks that were NOT tuned: how did simple rules do on the test years?
    bench = []
    for name, kw in [("No filter (always trade)", dict(hold=21, entry=99.0, exit=None, stop=None)),
                     ("Ratio < 1, no exit (v4 rule)", dict(hold=21, entry=1.00, exit=None, stop=None))]:
        r = evaluate(test, spread=COST, **kw)
        bench.append({"strategy": name, "test sharpe": round(r["sharpe"], 2),
                      "test total": round(r["total"]), "test max DD": round(r["max DD"])})
    bench.append({"strategy": f"Chosen on train: {best['settings']}", "test sharpe": best["test sharpe"],
                  "test total": best["test total"], "test max DD": best["test max DD"]})
    bench = pd.DataFrame(bench)

    # Is the chosen setting's test result sensitive to the trading-cost assumption?
    kw = dict(hold=int(best["hold"]), entry=best["entry"],
              exit=None if pd.isna(best["exit"]) else best["exit"],
              stop=None if pd.isna(best["stop"]) else best["stop"])
    costs = pd.DataFrame([{"cost": c, **{k: round(v, 2) for k, v in evaluate(test, spread=c, **kw).items()}}
                          for c in [0.0, 0.25, 0.5, 1.0]])

    # How well does train rank predict test rank? (near 1 = good settings stay good)
    rank_corr = results["train sharpe"].rank().corr(results["test sharpe"].rank())   # Spearman, no scipy needed

    RESULTS.mkdir(parents=True, exist_ok=True)
    results.to_csv(RESULTS / "all_settings.csv", index=False)
    bench.to_csv(RESULTS / "test_vs_benchmarks.csv", index=False)
    costs.to_csv(RESULTS / "chosen_cost_sensitivity.csv", index=False)

    # Chart: test-period P&L of the chosen setting vs the benchmarks (start day 0)
    fig, ax = plt.subplots(figsize=(11, 5))
    for name, k in [("No filter", dict(hold=21, entry=99.0, exit=None, stop=None)),
                    ("Ratio < 1, no exit", dict(hold=21, entry=1.00, exit=None, stop=None)),
                    (f"Chosen: {best['settings']}", kw)]:
        eq, _, _ = simulate(test, test["ratio"] < k["entry"], H=k["hold"], start=0, spread=COST,
                            exit_ratio=k["exit"], stop_mult=k["stop"])
        ax.plot(test["dates"], eq, label=name)
    ax.set_title(f"Version 5: test period 2017-2026, settings chosen on 2006-2016 (cost {COST} vol pts)")
    ax.set_ylabel("Cumulative P&L (variance points)")
    ax.axhline(0, color="gray", lw=0.8)
    ax.legend()
    plt.tight_layout()
    plt.savefig(RESULTS / "chart.png", dpi=150)
    plt.close(fig)

    cols = ["train rank", "settings", "train sharpe", "test sharpe", "test total", "test max DD", "test early exits"]
    print(f"=== VERSION 5: {len(results)} settings, chosen on {TRAIN[0][:4]}-{TRAIN[1][:4]} ===")
    print("Top 10 on the training years, and how they did on the test years:")
    print(results[cols].head(10).to_string(index=False))
    print("\nBottom 5 on the training years:")
    print(results[cols].tail(5).to_string(index=False))
    print(f"\nTrain vs test Sharpe rank correlation: {rank_corr:.2f}")
    print("\nTest years (2017-2026): chosen setting vs simple untuned rules")
    print(bench.to_string(index=False))
    print("\nChosen setting on test years at different trading costs")
    print(costs.to_string(index=False))
    print(f"\nSaved to {RESULTS}")


if __name__ == "__main__":
    main()
