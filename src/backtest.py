"""Backtest engine: load data, open non-overlapping trades, apply a filter, compute stats."""
from pathlib import Path
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data" / "vol_data.csv"


def load_data(path=DATA, cols=("^VIX", "^VIX3M", "^GSPC")):
    """Load vol_data.csv and keep only days where every needed column has a value."""
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    return df[list(cols)].dropna()


def run(index, pnl, allow, H, offset=0):
    """Open a trade every H days starting at `offset`; take it only if `allow` is True that day.

    Returns (cumulative P&L series, per-trade P&L of every entry, which entries were taken).
    A skipped trade counts as 0 P&L.
    """
    entries = index[offset::H]
    entries = entries[pnl.loc[entries].notna()]   # drop trades that haven't finished yet
    p = pnl.loc[entries]
    take = allow.loc[entries].astype(bool)
    cum = p.where(take, 0.0).cumsum()
    return cum, p, take


def stats(cum, p, take):
    """Summary numbers for one backtest run."""
    taken, skipped = p[take], p[~take]
    return {
        "trades": int(take.sum()),
        "win rate": (taken > 0).mean(),
        "avg profit": taken.mean(),
        "total": taken.sum(),
        "worst trade": taken.min(),
        "max drawdown": (cum - cum.cummax()).min(),   # biggest drop from a peak
        "skipped": len(skipped),
        "skipped winners": int((skipped > 0).sum()),
    }


def run_all_offsets(index, pnl, allow, H):
    """Run every possible start day (0..H-1) so results don't depend on lucky timing."""
    return pd.DataFrame([stats(*run(index, pnl, allow, H, o)) for o in range(H)])


def summarize_offsets(r):
    """Collapse the per-start-date results into one row."""
    return {
        "trades": round(r["trades"].mean()),
        "win rate": f"{r['win rate'].mean():.1%}",
        "total (avg)": round(r["total"].mean()),
        "total (min)": round(r["total"].min()),
        "total (max)": round(r["total"].max()),
        "max DD (avg)": round(r["max drawdown"].mean()),
        "max DD (worst)": round(r["max drawdown"].min()),
        "skipped won %": f"{r['skipped winners'].sum() / max(r['skipped'].sum(), 1):.0%}",
    }

def average_curve(index, pnl, allow, H):
    """Running total averaged over every start day (0..H-1), on a daily calendar.

    Each start day's running total only changes on its own trade dates, so it's filled
    forward to every day (and 0 before its first trade) before averaging.
    The last value equals the average total, so the chart matches the 'total (avg)' column.
    """
    curves = [run(index, pnl, allow, H, o)[0].reindex(index).ffill().fillna(0) for o in range(H)]
    return pd.concat(curves, axis=1).mean(axis=1)