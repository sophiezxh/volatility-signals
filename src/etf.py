"""Real-product check: trade SVXY (a short-volatility ETF you can actually buy) with the filter.

The variance-swap P&L in v1-v5 is a stand-in. SVXY has real daily prices, so this gives
actual % returns. SVXY changed in Feb 2018: before, it moved about -1x the VIX futures;
after, about -0.5x. So results are also shown for March 2018 onward.

No same-day trading: the signal at today's close sets tomorrow's position.
"""
import numpy as np
import pandas as pd

DAYS_PER_YEAR = 252


def hysteresis(ratio, enter, exit):
    """In position once ratio < enter; stay in until ratio > exit. Returns True/False per day."""
    state, out = False, []
    for r in ratio:
        if not state and r < enter:
            state = True
        elif state and r > exit:
            state = False
        out.append(state)
    return pd.Series(out, index=ratio.index)


def backtest(ret, in_pos, cost_bps=5.0):
    """Daily returns of holding the ETF on days the rule says so (decided the day before), and the position."""
    pos = in_pos.shift(1, fill_value=False).astype(float)       # yesterday's signal -> today's position
    trades = pos.diff().abs().fillna(pos.iloc[0])                # 1 on every day we buy or sell
    return pos * ret - trades * cost_bps / 10_000, pos


def stats(daily, pos):
    """Sharpe, total return, yearly return, max drawdown (all in %)."""
    eq = (1 + daily).cumprod()
    years = len(daily) / DAYS_PER_YEAR
    sd = daily.std()
    return {
        "sharpe": round(daily.mean() / sd * np.sqrt(DAYS_PER_YEAR), 2) if sd > 0 else 0.0,
        "total return": f"{eq.iloc[-1] - 1:.0%}",
        "per year": f"{eq.iloc[-1] ** (1 / years) - 1:.1%}",
        "max drawdown": f"{(eq / eq.cummax() - 1).min():.0%}",
        "time in market": f"{pos.mean():.0%}",
    }
