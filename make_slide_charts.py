"""Extra charts for the presentation, built from the saved result tables (no new backtests).

Run from the repo root after run_svxy.py and run_robustness.py:  python3 make_slide_charts.py
Saves to results/slides/.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent / "results"
OUT = ROOT / "slides"
GREY, BLUE = "#9aa3ab", "#2563eb"


def walk_forward():
    """Test-period Sharpe per 2-year window: filter vs no filter."""
    wf = pd.read_csv(ROOT / "v5_robustness" / "walk_forward.csv")
    x = np.arange(len(wf))
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(x - 0.2, wf["No filter sharpe"], 0.4, color=GREY, label="No filter")
    ax.bar(x + 0.2, wf["Ratio < 1, no exit sharpe"], 0.4, color=BLUE, label="Ratio < 1 filter")
    ax.set_xticks(x, wf["test"])
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("Sharpe ratio in that 2-year window")
    ax.set_title("Walk-forward: the filter's big win is the COVID window (2019-2020)")
    ax.legend()
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    plt.tight_layout()
    plt.savefig(OUT / "walk_forward_sharpe.png", dpi=150)
    plt.close(fig)


def svxy():
    """Real SVXY prices: Sharpe and max drawdown, buy-and-hold vs the simple filter."""
    t = pd.read_csv(ROOT / "svxy" / "summary.csv")
    t = t[t["rule"].isin(["Buy and hold SVXY", "Hold when ratio < 1"])]
    t["max dd"] = t["max drawdown"].str.rstrip("%").astype(float)
    periods = list(t["period"].unique())
    x = np.arange(len(periods))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, col, title in [(a1, "sharpe", "Sharpe ratio (higher is better)"),
                           (a2, "max dd", "Worst drop from a peak, % (closer to 0 is better)")]:
        for i, (rule, color) in enumerate([("Buy and hold SVXY", GREY), ("Hold when ratio < 1", BLUE)]):
            vals = [t[(t["period"] == p) & (t["rule"] == rule)][col].iloc[0] for p in periods]
            bars = ax.bar(x + (i - 0.5) * 0.4, vals, 0.4, color=color, label=rule.replace(" SVXY", ""))
            ax.bar_label(bars, fmt="%.2f" if col == "sharpe" else "%.0f%%", padding=2, fontsize=9)
        ax.set_xticks(x, periods)
        ax.set_title(title, fontsize=11)
        ax.axhline(0, color="black", lw=0.8)
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
    a1.legend()
    fig.suptitle("Real prices (SVXY ETF): the filter roughly halves the worst loss")
    plt.tight_layout()
    plt.savefig(OUT / "svxy_comparison.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    walk_forward()
    svxy()
    print(f"Saved charts to {OUT}")
