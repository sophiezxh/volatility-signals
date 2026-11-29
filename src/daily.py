"""Version 4: day-by-day simulator for short-volatility trades, with exit rules.

Versions 1-3 only looked at a trade when it opened and when it ended. Here every open
trade is re-valued at every daily close (mark-to-market), which lets us:
  - close a trade early if the ratio goes above a level (exit rule)
  - close a trade early if its loss gets too big (stop loss)
  - compute a daily equity curve -> Sharpe ratio and a daily max drawdown

Value of an open short-variance trade after j days (opened at strike K = VIX on open day):
    (j/21) * K^2  -  12 * 10^4 * sum(r_i^2 for days 1..j)  +  ((21-j)/21) * (K^2 - VIX_today^2)
    = premium earned so far  -  variance realized so far  +  gain/loss on the days still left
(12 * 10^4 = 252/21 * 100^2: turns summed squared daily returns into the same units as VIX^2.)
At j = 21 the last term is 0, so a full-length trade pays K^2 - realized variance, like v1-v3.
"""
import numpy as np
import pandas as pd

VIX_DAYS = 21          # the VIX covers ~21 trading days
DAYS_PER_YEAR = 252
RV_SCALE = DAYS_PER_YEAR / VIX_DAYS * 100**2   # = 120,000


def prepare(df):
    """Turn the data table into plain arrays (fast to loop over)."""
    ret = df["^GSPC"].pct_change().fillna(0.0)
    return {
        "dates": df.index,
        "vix": df["^VIX"].to_numpy(float),
        "ratio": (df["^VIX"] / df["^VIX3M"]).to_numpy(float),
        "r2": (ret**2).to_numpy(float),        # squared daily S&P return
    }


def simulate(data, entry_ok, H=21, start=0, spread=0.5, exit_ratio=None, stop_mult=None):
    """Run one backtest day by day.

    entry_ok   : True/False array, can a NEW trade open today (an entry rule from signals.py)
    H          : max holding days; a trade that reaches day H expires normally
    start      : first day allowed to open a trade (used to test different start dates)
    spread     : trading cost in vol points per open / early close
    exit_ratio : close early if ratio > this (None = no ratio exit)
    stop_mult  : close early if the trade's loss > stop_mult * K^2 (None = no stop loss)
                 K^2 is the premium of the 30-day package, so 2 means "stop at 2x the premium"

    Returns (equity array: running P&L at every daily close, in_trade array, list of trades)
    """
    vix, ratio, r2 = data["vix"], data["ratio"], data["r2"]
    n = len(vix)
    equity = np.zeros(n)
    in_trade = np.zeros(n, dtype=bool)
    trades = []

    realized = 0.0          # P&L from closed trades
    is_open = False

    for t in range(n):
        reopen = False

        if is_open:
            j = t - t0                       # days held so far
            sum_r2 += r2[t]
            left = (VIX_DAYS - j) / VIX_DAYS # fraction of the 30-day package still open
            value = (j / VIX_DAYS) * K2 - RV_SCALE * sum_r2 + left * (K2 - vix[t] ** 2) - open_cost

            reason = None
            if j >= H:
                reason = "expired"
            elif exit_ratio is not None and ratio[t] > exit_ratio:
                reason = "ratio exit"
            elif stop_mult is not None and value < -stop_mult * K2:
                reason = "stop loss"

            if reason:
                close_cost = 2 * vix[t] * spread * max(left, 0.0)
                pnl = value - close_cost
                realized += pnl
                trades.append({"open": t0, "close": t, "days": j, "pnl": pnl, "reason": reason})
                is_open = False
                reopen = reason == "expired"   # roll straight into the next trade, like v1-v3
                equity[t] = realized
            else:
                equity[t] = realized + value
                in_trade[t] = True

        can_open = t >= start and t + 1 < n and entry_ok[t]
        if not is_open and can_open and (reopen or not trades or trades[-1]["close"] < t):
            t0, K2, sum_r2 = t, vix[t] ** 2, 0.0
            open_cost = 2 * vix[t] * spread
            is_open = True
            equity[t] = realized - open_cost
            in_trade[t] = True
        elif not is_open and not reopen:
            equity[t] = realized

    return equity, in_trade, trades


def metrics(equity, in_trade, trades, start):
    """Summary numbers from one daily backtest."""
    eq = equity[start:]
    daily = np.diff(eq)
    sd = daily.std()
    pnl = np.array([tr["pnl"] for tr in trades]) if trades else np.array([0.0])
    return {
        "sharpe": daily.mean() / sd * np.sqrt(DAYS_PER_YEAR) if sd > 0 else 0.0,
        "total": eq[-1],
        "max drawdown": (eq - np.maximum.accumulate(eq)).min(),
        "trades": len(trades),
        "win rate": (pnl > 0).mean(),
        "avg days held": np.mean([tr["days"] for tr in trades]) if trades else 0.0,
        "early exits": sum(tr["reason"] != "expired" for tr in trades),
        "time in market": in_trade[start:].mean(),
    }


def run_all_starts(data, entry_ok, H, **kwargs):
    """Run every start day 0..H-1. Returns (per-start metrics table, average equity curve)."""
    rows, curves = [], []
    for s in range(H):
        eq, it, tr = simulate(data, entry_ok, H=H, start=s, **kwargs)
        rows.append(metrics(eq, it, tr, s))
        curves.append(eq)
    avg_curve = pd.Series(np.mean(curves, axis=0), index=data["dates"])
    return pd.DataFrame(rows), avg_curve


def summarize(r):
    """Collapse per-start results into one row."""
    return {
        "sharpe": round(r["sharpe"].mean(), 2),
        "sharpe (min)": round(r["sharpe"].min(), 2),
        "total (avg)": round(r["total"].mean()),
        "max DD (avg)": round(r["max drawdown"].mean()),
        "max DD (worst)": round(r["max drawdown"].min()),
        "trades": round(r["trades"].mean()),
        "win rate": f"{r['win rate'].mean():.1%}",
        "avg days": round(r["avg days held"].mean(), 1),
        "early exits": round(r["early exits"].mean()),
        "in market": f"{r['time in market'].mean():.0%}",
    }


def period_metrics(data, entry_ok, H, periods, **kwargs):
    """Sharpe, total and max drawdown inside each date range, averaged over start days.

    periods: {"2006-2016": ("2006-01-01", "2016-12-31"), ...}
    Tells us whether the result holds in each half of history, not just overall.
    """
    dates = data["dates"]
    out = {name: [] for name in periods}
    for s in range(H):
        eq, _, _ = simulate(data, entry_ok, H=H, start=s, **kwargs)
        for name, (a, b) in periods.items():
            mask = (dates >= a) & (dates <= b)
            seg = eq[mask] - eq[mask][0]             # P&L earned inside this period only
            daily = np.diff(seg)
            sd = daily.std()
            out[name].append({
                "sharpe": daily.mean() / sd * np.sqrt(DAYS_PER_YEAR) if sd > 0 else 0.0,
                "total": seg[-1],
                "max drawdown": (seg - np.maximum.accumulate(seg)).min(),
            })
    rows = {}
    for name, lst in out.items():
        r = pd.DataFrame(lst)
        rows[name] = {"sharpe": round(r["sharpe"].mean(), 2), "total": round(r["total"].mean()),
                      "max DD": round(r["max drawdown"].mean())}
    return rows
