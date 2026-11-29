"""Version 5: parameter sweep with a train / test split.

Tries many combinations of settings, picks the best one using ONLY the training years,
then reports how that exact choice did on the test years it never saw.
This is how we avoid "test 100 settings, keep the luckiest one".
"""
from itertools import product
import numpy as np
import pandas as pd

from src.daily import simulate, metrics

GRID = {
    "hold": [10, 21],                       # max holding days
    "entry": [0.90, 0.95, 1.00],            # open a trade only if ratio < entry
    "exit": [None, 1.05, 1.10, 1.20],       # close early if ratio > exit (None = never)
    "stop": [None, 1.0, 2.0, 3.0],          # close early if loss > stop x premium (None = never)
}


def slice_data(data, start, end):
    """Keep only the days between start and end, so each period is tested from scratch."""
    mask = (data["dates"] >= start) & (data["dates"] <= end)
    return {"dates": data["dates"][mask], "vix": data["vix"][mask],
            "ratio": data["ratio"][mask], "r2": data["r2"][mask]}


def evaluate(data, hold, entry, exit, stop, spread):
    """Average results over every start day for one combination of settings."""
    ok = data["ratio"] < entry
    rows = []
    for s in range(hold):
        eq, it, tr = simulate(data, ok, H=hold, start=s, spread=spread, exit_ratio=exit, stop_mult=stop)
        rows.append(metrics(eq, it, tr, s))
    r = pd.DataFrame(rows)
    return {"sharpe": r["sharpe"].mean(), "total": r["total"].mean(),
            "max DD": r["max drawdown"].mean(), "trades": r["trades"].mean(),
            "early exits": r["early exits"].mean()}


def label(hold, entry, exit, stop):
    ex = "none" if exit is None else f">{exit:.2f}"
    st = "none" if stop is None else f"{stop:g}x"
    return f"{hold}d | enter <{entry:.2f} | exit {ex} | stop {st}"


def sweep(train, test, spread):
    """Run every combination on both periods. Returns one row per combination."""
    rows = []
    for hold, entry, exit, stop in product(*GRID.values()):
        if exit is not None and exit <= entry:
            continue
        tr = evaluate(train, hold, entry, exit, stop, spread)
        te = evaluate(test, hold, entry, exit, stop, spread)
        rows.append({"settings": label(hold, entry, exit, stop),
                     "hold": hold, "entry": entry, "exit": exit, "stop": stop,
                     "train sharpe": round(tr["sharpe"], 2), "train total": round(tr["total"]),
                     "train max DD": round(tr["max DD"]),
                     "test sharpe": round(te["sharpe"], 2), "test total": round(te["total"]),
                     "test max DD": round(te["max DD"]), "test trades": round(te["trades"]),
                     "test early exits": round(te["early exits"])})
    out = pd.DataFrame(rows).sort_values("train sharpe", ascending=False).reset_index(drop=True)
    out.insert(0, "train rank", out.index + 1)
    return out
