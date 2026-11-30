"""One-off: per-ticker history stats to calibrate rules.yaml overrides. Prints a JSON line per ticker."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
import pandas as pd
import yaml
import yfinance as yf

from tracker.indicators import add_indicators

ROOT = Path(__file__).resolve().parent.parent
tickers = [h["ticker"] for h in yaml.safe_load((ROOT / "portfolio.yaml").read_text())["holdings"]]

for t in tickers:
    df = yf.download(t, period="10y", interval="1d", auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = add_indicators(df[["Open", "High", "Low", "Close", "Volume"]].dropna())
    c = df["Close"]
    ret = c.pct_change()
    dd = (c / c.cummax().rolling(252, min_periods=1).max() - 1) * 100
    dd52 = (c / df["High52"] - 1) * 100
    gap = df["Gap200"].dropna()
    rsi = df["RSI"].dropna()
    fwd = c.shift(-63) / c - 1
    def fq(mask):
        f = fwd[mask].dropna()
        return None if len(f) < 20 else {"n": int(len(f)), "med3m": round(float(f.median() * 100), 1), "win": round(float((f > 0).mean() * 100), 0)}
    out = {
        "t": t, "start": str(df.index[0].date()), "years": round(len(df) / 252, 1),
        "vol": round(float(ret.std() * np.sqrt(252) * 100), 1),
        "gap_p5": round(float(gap.quantile(.05)), 1), "gap_p10": round(float(gap.quantile(.10)), 1),
        "gap_min": round(float(gap.min()), 1), "gap_p90": round(float(gap.quantile(.90)), 1),
        "gap_p95": round(float(gap.quantile(.95)), 1),
        "rsi_lt30": round(float((rsi < 30).mean() * 100), 1), "rsi_gt70": round(float((rsi > 70).mean() * 100), 1),
        "rsi_p5": round(float(rsi.quantile(.05)), 1), "rsi_p95": round(float(rsi.quantile(.95)), 1),
        "dd52_p10": round(float(dd52.quantile(.10)), 1), "dd52_p25": round(float(dd52.quantile(.25)), 1),
        "dd52_min": round(float(dd52.min()), 1),
        "dd52_gt20": round(float((dd52 <= -20).mean() * 100), 1),
        "fwd_all": fq(fwd.notna()), "fwd_gap_le10": fq(df["Gap200"] <= -10),
        "fwd_gap_le_p10": fq(df["Gap200"] <= gap.quantile(.10)),
        "fwd_rsi_lt30": fq(df["RSI"] < 30), "fwd_rsi_gt70": fq(df["RSI"] > 70),
        "fwd_gap_ge15": fq(df["Gap200"] >= 15), "fwd_gap_ge_p90": fq(df["Gap200"] >= gap.quantile(.90)),
        "now_gap": round(float(gap.iloc[-1]), 1), "now_rsi": round(float(rsi.iloc[-1]), 1),
        "now_dd52": round(float(dd52.iloc[-1]), 1),
    }
    print("STAT " + json.dumps(out))
