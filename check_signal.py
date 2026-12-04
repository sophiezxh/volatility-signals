"""Daily paper-trading check for the simple rule: hold SVXY only when VIX / VIX3M < 1.

Run once a day AFTER the market closes (after 4:15 pm ET):  python3 check_signal.py
It prints what to do, and adds a row to paper_trading/log.csv so you can later compare
the paper trades with what the backtest says should have happened.
Place the paper trade the NEXT trading day (the backtest assumes next-day trading).
"""
from pathlib import Path
import datetime as dt
from zoneinfo import ZoneInfo
import pandas as pd
import yfinance as yf

LOG = Path(__file__).resolve().parent / "paper_trading" / "log.csv"
THRESHOLD = 1.00


def latest_closes():
    """Last few daily closes for VIX, VIX3M and SVXY from Yahoo Finance."""
    closes = {t: yf.Ticker(t).history(period="10d")["Close"].tz_localize(None) for t in ["^VIX", "^VIX3M", "SVXY"]}
    for t in closes:
        closes[t].index = closes[t].index.normalize()
    df = pd.concat(closes, axis=1).dropna()
    # During market hours Yahoo's "today" row is a live price, not a close. Only use finished days.
    now_et = dt.datetime.now(ZoneInfo("America/New_York"))
    if now_et.hour * 60 + now_et.minute < 16 * 60 + 15:
        df = df[df.index.date < now_et.date()]
    return df


def main():
    df = latest_closes()
    last = df.iloc[-1]
    date = df.index[-1].date()
    ratio = last["^VIX"] / last["^VIX3M"]
    signal = "IN" if ratio < THRESHOLD else "OUT"

    prev = None
    if LOG.exists():
        log = pd.read_csv(LOG)
        if len(log):
            prev = log.iloc[-1]["signal"]
    if prev is None:
        action = "BUY SVXY" if signal == "IN" else "stay in cash"
    elif prev == signal:
        action = "no change (hold SVXY)" if signal == "IN" else "no change (stay in cash)"
    else:
        action = "BUY SVXY" if signal == "IN" else "SELL all SVXY"

    print(f"Data as of close on {date}")
    print(f"  VIX {last['^VIX']:.2f}   VIX3M {last['^VIX3M']:.2f}   ratio {ratio:.3f}   SVXY ${last['SVXY']:.2f}")
    print(f"  Signal: {signal}  ->  next trading day: {action}")

    LOG.parent.mkdir(parents=True, exist_ok=True)
    row = pd.DataFrame([{"date": date, "checked_at": dt.datetime.now().strftime("%Y-%m-%d %H:%M"),
                         "vix": round(last["^VIX"], 2), "vix3m": round(last["^VIX3M"], 2),
                         "ratio": round(ratio, 3), "svxy_close": round(last["SVXY"], 2),
                         "signal": signal, "action": action, "paper_fill_price": "", "notes": ""}])
    if LOG.exists() and str(date) in pd.read_csv(LOG)["date"].astype(str).values:
        print("  (Already logged today; not adding a second row.)")
    else:
        row.to_csv(LOG, mode="a", header=not LOG.exists(), index=False)
        print(f"  Logged to {LOG.relative_to(LOG.parent.parent)}. Fill in paper_fill_price after you trade.")


if __name__ == "__main__":
    main()
