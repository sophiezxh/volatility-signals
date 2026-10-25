"""Signals and filter rules. Every rule uses only information known at that day's close."""
import pandas as pd


def term_ratio(df):
    """VIX / VIX3M. Below 1 = normal (contango). Above 1 = stress (backwardation)."""
    return df["^VIX"] / df["^VIX3M"]


def filter_rules(ratio, stop=1.00, restart=0.95, confirm_days=3):
    """Return a dict of rule name -> True/False series (True = allowed to trade that day)."""
    # Two-level rule: turn off when ratio > stop, turn back on only when ratio < restart
    state, allowed = True, []
    for r in ratio:
        if state and r > stop:
            state = False
        elif not state and r < restart:
            state = True
        allowed.append(state)

    return {
        "No filter": pd.Series(True, index=ratio.index),
        "Ratio < 1": ratio < 1,
        f"Ratio < 1 for {confirm_days} days": (ratio < 1).astype(int).rolling(confirm_days).sum() == confirm_days,
        f"Stop >{stop:.2f} / restart <{restart:.2f}": pd.Series(allowed, index=ratio.index),
    }
