"""Real-product check with SVXY. Needs SVXY in data/vol_data.csv (python3 src/get_data.py).

Run from the repo root:  python3 run_svxy.py   -> results/svxy/
Rules are fixed in advance (not tuned here): buy and hold, ratio < 1, and the v5 pick.
"""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.etf import hysteresis, backtest, stats

DATA = Path(__file__).resolve().parent / "data" / "vol_data.csv"
RESULTS = Path(__file__).resolve().parent / "results" / "svxy"
PERIODS = {"2011-2026 (all)": ("2011-01-01", "2026-12-31"),
           "Mar 2018-2026 (current SVXY)": ("2018-03-01", "2026-12-31")}


def main():
    df = pd.read_csv(DATA, index_col=0, parse_dates=True)
    if "SVXY" not in df:
        raise SystemExit("SVXY is missing from vol_data.csv. Run: python3 src/get_data.py")
    df = df[["^VIX", "^VIX3M", "SVXY"]].dropna()
    ratio = df["^VIX"] / df["^VIX3M"]
    ret = df["SVXY"].pct_change().fillna(0.0)

    rules = {
        "Buy and hold SVXY": pd.Series(True, index=df.index),
        "Hold when ratio < 1": ratio < 1,
        "v5 pick: enter < 0.90, exit > 1.10": hysteresis(ratio, 0.90, 1.10),
    }
    out = {name: backtest(ret, pos) for name, pos in rules.items()}
    daily = {name: d for name, (d, _) in out.items()}

    rows = []
    for p_name, (a, b) in PERIODS.items():
        for r_name, (d, pos) in out.items():
            rows.append({"period": p_name, "rule": r_name, **stats(d.loc[a:b], pos.loc[a:b])})
    table = pd.DataFrame(rows)

    RESULTS.mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULTS / "summary.csv", index=False)
    fig, ax = plt.subplots(figsize=(11, 5))
    for name, d in daily.items():
        ax.plot(d.index, (1 + d).cumprod(), label=name)
    ax.set_yscale("log")
    ax.set_title("SVXY (real ETF prices): buy and hold vs term-structure filter, 5 bps per trade")
    ax.set_ylabel("Growth of $1 (log scale)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(RESULTS / "chart.png", dpi=150)
    plt.close(fig)

    print(f"SVXY data: {df.index.min().date()} to {df.index.max().date()}\n")
    print(table.to_string(index=False))
    print(f"\nSaved to {RESULTS}")


if __name__ == "__main__":
    main()
