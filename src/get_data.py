"""Download daily closes for the volatility indexes and the S&P 500 from Yahoo Finance.

Run from the repo root:  python3 src/get_data.py
Saves:                   data/vol_data.csv
"""
from pathlib import Path
import pandas as pd
import yfinance as yf

TICKERS = ["^VIX", "^VIX9D", "^VIX3M", "^VVIX", "^SKEW", "^MOVE", "^GSPC", "SVXY"]   # SVXY: real short-vol ETF
START = "2005-01-01"
OUT = Path(__file__).resolve().parent.parent / "data" / "vol_data.csv"


def download(tickers=TICKERS, start=START):
    """Return one DataFrame: one column of daily closes per ticker, indexed by date."""
    raw = {t: yf.Ticker(t).history(start=start) for t in tickers}
    closes = {t: d["Close"].tz_localize(None) for t, d in raw.items() if len(d)}
    # Normalize to plain dates so every index lines up (VIX is stamped in Chicago time, others New York)
    for t in closes:
        closes[t].index = closes[t].index.normalize()
    summary = {t: (len(d), str(d.index.min().date()), str(d.index.max().date())) for t, d in raw.items() if len(d)}
    return pd.concat(closes, axis=1), summary


if __name__ == "__main__":
    df, summary = download()
    OUT.parent.mkdir(exist_ok=True)
    df.to_csv(OUT)
    for t, (n, first, last) in summary.items():
        print(f"{t:8s} {n:5d} days  {first} to {last}")
    print(f"\nSaved {OUT}")
