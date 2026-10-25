"""Idea2: VIX term-structure filter.

Run from the repo root:  python3 run_idea2.py
(First run python3 src/get_data.py to download data/vol_data.csv.)
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.backtest import load_data, run, stats, run_all_offsets, summarize_offsets, average_curve
from src.pnl import pnl_v2, pnl_v3
from src.signals import term_ratio, filter_rules

RESULTS = Path(__file__).resolve().parent / "results"
CRASH = ("2020-02-01", "2020-04-30")
BASE_COST = 0.5                       # vol points lost per trade side (assumption)
COSTS = [0.0, 0.25, 0.5, 1.0]


def save(table, folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    table.to_csv(folder / name, index=False)


def chart(curves, title, path):
    fig, ax = plt.subplots(figsize=(11, 5))
    for name, cum in curves.items():
        ax.plot(cum.index, cum.values, label=name)
    ax.set_title(title)
    ax.set_ylabel("Cumulative P&L (variance points)")
    ax.axhline(0, color="gray", lw=0.8)
    ax.legend()
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150)
    plt.close(fig)


def crash_table(index, pnls, ratio, rules, H, rule_names):
    entries = index[0::H]
    window = entries[(entries >= CRASH[0]) & (entries <= CRASH[1])]
    t = pd.DataFrame(index=window)
    t["ratio"] = ratio.loc[window].round(2)
    for label, p in pnls.items():
        t[label] = p.loc[window].round(0)
    for name in rule_names:
        t[name] = np.where(rules[name].loc[window], "traded", "SKIPPED")
    return t.rename_axis("date").reset_index()


def version1(df, ratio, rules):
    """21-day trades, one start date (July 2006), P&L from the days held."""
    H, pnl = 21, pnl_v2(df["^VIX"], df["^GSPC"], 21)
    rows, curves = [], {}
    for name, allow in rules.items():
        cum, p, take = run(df.index, pnl, allow, H, 0)
        s = stats(cum, p, take)
        rows.append({"rule": name, "trades": s["trades"], "win rate": f"{s['win rate']:.1%}",
                     "avg profit": round(s["avg profit"], 1), "total": round(s["total"]),
                     "worst trade": round(s["worst trade"]), "max drawdown": round(s["max drawdown"]),
                     "skipped": s["skipped"], "skipped winners": s["skipped winners"]})
        curves[name] = cum
    table = pd.DataFrame(rows)

    entries = run(df.index, pnl, rules["No filter"], H, 0)[1]
    worst = entries.nsmallest(8).round(0).to_frame("profit")
    worst["ratio at entry"] = ratio.loc[worst.index].round(2)
    for name in list(rules)[1:]:
        worst[name] = np.where(rules[name].loc[worst.index], "traded", "SKIPPED")
    worst = worst.rename_axis("date").reset_index()

    out = RESULTS / "v1"
    save(table, out, "summary.csv")
    save(worst, out, "worst_trades.csv")
    chart(curves, "Version 1: 21-day trades, with and without the term-structure filter", out / "chart.png")
    print("=== VERSION 1: 21-day trades, single start date ===")
    print(table.to_string(index=False))
    print("\nWorst 8 trades with no filter:")
    print(worst.to_string(index=False))


def version2(df, ratio, rules):
    """5- and 21-day trades, every start date, P&L from the days held."""
    rows, curves = [], {}
    for H in [21, 5]:
        pnl = pnl_v2(df["^VIX"], df["^GSPC"], H)
        for name, allow in rules.items():
            rows.append({"hold": f"{H}d", "rule": name,
                         **summarize_offsets(run_all_offsets(df.index, pnl, allow, H))})
            if H == 5:
                curves[name] = run(df.index, pnl, allow, H, 0)[0]
    table = pd.DataFrame(rows)
    crash = crash_table(df.index, {"P&L": pnl_v2(df["^VIX"], df["^GSPC"], 5)}, ratio, rules, 5, list(rules)[1:])

    out = RESULTS / "v2"
    save(table, out, "summary.csv")
    save(crash, out, "crash_2020.csv")
    chart(curves, "Version 2: 5-day trades, with and without the term-structure filter", out / "chart.png")
    print("\n=== VERSION 2: averaged over every start date ===")
    print(table.to_string(index=False))
    print("\n2020 crash, 5-day trades:")
    print(crash.to_string(index=False))


def version3(df, ratio, rules):
    """Adds buy-back cost at the closing VIX and trading costs. 5-, 10-, 21-day holds."""
    vix, spx = df["^VIX"], df["^GSPC"]
    holds = [5, 10, 21]

    # Part A: version 2 vs version 3 formula, no trading costs
    a = []
    for H in holds:
        for name, allow in rules.items():
            r2 = run_all_offsets(df.index, pnl_v2(vix, spx, H), allow, H)
            r3 = run_all_offsets(df.index, pnl_v3(vix, spx, H, 0.0), allow, H)
            a.append({"hold": f"{H}d", "rule": name,
                      "v2 total": round(r2["total"].mean()), "v3 total": round(r3["total"].mean()),
                      "v2 max DD": round(r2["max drawdown"].mean()), "v3 max DD": round(r3["max drawdown"].mean())})

    # Part B: full results with base-case trading cost
    b, curves = [], {}
    for H in holds:
        pnl = pnl_v3(vix, spx, H, BASE_COST)
        for name, allow in rules.items():
            b.append({"hold": f"{H}d", "rule": name,
                      **summarize_offsets(run_all_offsets(df.index, pnl, allow, H))})
            if name in ["No filter", "Ratio < 1"]:
                curves[f"{H}d, {name}"] = average_curve(df.index, pnl, allow, H)

    # Part C: sensitivity of total P&L to the trading-cost assumption
    c = []
    for H in holds:
        for name in ["No filter", "Ratio < 1"]:
            row = {"hold": f"{H}d", "rule": name}
            for s in COSTS:
                row[f"cost {s}"] = round(run_all_offsets(df.index, pnl_v3(vix, spx, H, s), rules[name], H)["total"].mean())
            c.append(row)

    # Part D: 2020 crash, 5-day trades
    crash = crash_table(df.index, {"v2 P&L": pnl_v2(vix, spx, 5), "v3 P&L (no cost)": pnl_v3(vix, spx, 5, 0.0)},
                        ratio, rules, 5, ["Ratio < 1"])
    crash.insert(1, "VIX open", vix.loc[crash["date"]].round(1).values)
    crash.insert(2, "VIX close", vix.shift(-5).loc[crash["date"]].round(1).values)

    out = RESULTS / "v3"
    for t, f in [(pd.DataFrame(a), "part_a_v2_vs_v3.csv"), (pd.DataFrame(b), "part_b_with_costs.csv"),
                 (pd.DataFrame(c), "part_c_cost_sensitivity.csv"), (crash, "part_d_crash_2020.csv")]:
        save(t, out, f)
    chart(curves, f"Version 3: no filter vs ratio < 1 by hold length, averaged over all start dates (cost {BASE_COST} vol pts)", out / "chart.png")
    print("\n=== VERSION 3 ===")
    print("Part A: v2 vs v3 formula (no trading costs)")
    print(pd.DataFrame(a).to_string(index=False))
    print(f"\nPart B: with trading cost {BASE_COST} vol pts per side")
    print(pd.DataFrame(b).to_string(index=False))
    print("\nPart C: total P&L at different trading costs")
    print(pd.DataFrame(c).to_string(index=False))
    print("\nPart D: 2020 crash, 5-day trades")
    print(crash.to_string(index=False))


if __name__ == "__main__":
    df = load_data()
    ratio = term_ratio(df)
    rules = filter_rules(ratio)
    print(f"Data: {df.index.min().date()} to {df.index.max().date()}, {len(df)} days\n")
    version1(df, ratio, rules)
    version2(df, ratio, rules)
    version3(df, ratio, rules)
    print(f"\nAll tables and charts saved in {RESULTS}")
