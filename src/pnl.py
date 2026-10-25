"""P&L of one short-volatility trade, in variance points (VIX units squared).

We don't have historical option prices, so a trade is modeled as selling 30-day S&P variance
at the VIX level (a variance swap): you collect VIX^2 and pay the variance that actually happens.
"""
import numpy as np

DAYS_PER_YEAR = 252   # trading days in a year
VIX_DAYS = 21         # the VIX covers 30 calendar days ~ 21 trading days


def realized_vol_next(spx, H):
    """Realized vol of the S&P over the NEXT H trading days (days t+1..t+H), annualized, VIX units.
    This is the trade's outcome, so looking forward here is correct."""
    ret = spx.pct_change()
    return ret.rolling(H).std().shift(-H) * np.sqrt(DAYS_PER_YEAR) * 100


def pnl_v2(vix, spx, H):
    """Version 1/2: profit from the days held only. Scaled by H/21 so hold lengths are comparable."""
    rv = realized_vol_next(spx, H)
    return (vix**2 - rv**2) * H / VIX_DAYS


def pnl_v3(vix, spx, H, spread=0.0):
    """Version 3: days held + buying back the rest at the closing VIX - trading costs.

    piece1: (VIX_open^2 - RV^2) * H/21          profit on the days you held it
    piece2: (VIX_open^2 - VIX_close^2) * (21-H)/21  buy back the remaining days at the new VIX
    cost:   lose `spread` vol points when opening (whole trade) and closing early (part bought back);
            losing s vol points at level VIX costs about 2 * VIX * s variance points
    """
    rv = realized_vol_next(spx, H)
    vix_close = vix.shift(-H)
    w = H / VIX_DAYS
    piece1 = (vix**2 - rv**2) * w
    piece2 = (vix**2 - vix_close**2) * (1 - w)
    cost = 2 * vix * spread + 2 * vix_close * spread * (1 - w)
    return piece1 + piece2 - cost
