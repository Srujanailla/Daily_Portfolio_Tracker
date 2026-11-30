"""Fetch prices, score every rule for every holding, write site/signals.json.

Usage:
    python -m tracker.build                 # live prices from Yahoo Finance
    python -m tracker.build --sample        # synthetic prices, for testing offline
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .indicators import add_indicators
from .rules import classify, evaluate

ROOT = Path(__file__).resolve().parent.parent
HISTORY_DAYS = 260      # rows of chart data per ticker
SCORE_DAYS = 90         # days of score history per ticker


def fetch_live(ticker: str) -> pd.DataFrame:
    import yfinance as yf
    df = yf.download(ticker, period="2y", interval="1d", auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    if len(df) < 210:
        raise RuntimeError(f"{ticker}: only {len(df)} rows, need 210+ for the 200-day average")
    return df


def fetch_sample(ticker: str) -> pd.DataFrame:
    """Deterministic random walk with a trend change, so rules have something to fire on."""
    rng = np.random.default_rng(sum(map(ord, ticker)))
    n = 504
    seed = sum(map(ord, ticker))
    late = [-0.005, -0.003, 0.0, 0.002, 0.004][seed % 5]
    drift = np.r_[np.full(n - 120, 0.0006), np.full(80, late), np.full(40, -late / 2)]
    vol = [0.01, 0.014, 0.018, 0.022][seed % 4]
    close = 100 * np.exp(np.cumsum(drift + rng.normal(0, vol, n)))
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n)
    hi = close * (1 + abs(rng.normal(0, vol / 2, n)))
    lo = close * (1 - abs(rng.normal(0, vol / 2, n)))
    return pd.DataFrame({"Open": close, "High": hi, "Low": lo, "Close": close,
                         "Volume": rng.integers(2e6, 8e6, n).astype(float)}, index=idx)


def _clean(x):
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return None
    if isinstance(x, (np.floating,)):
        return None if np.isnan(x) else round(float(x), 4)
    return x


def merged_overrides(ticker: str, asset_type: str | None, rules_cfg: dict) -> dict:
    """Asset-type settings first, then per-ticker overrides on top (per rule id)."""
    out: dict = {}
    for layer in ((rules_cfg.get("asset_types") or {}).get(asset_type) or {},
                  (rules_cfg.get("overrides") or {}).get(ticker) or {}):
        for rid, params in layer.items():
            out[rid] = {**out.get(rid, {}), **(params or {})}
    return out


def build_one(ticker: str, name: str, df: pd.DataFrame, rules_cfg: dict, asset_type: str | None = None) -> dict:
    df = add_indicators(df)
    rules = rules_cfg["rules"]
    if asset_type and asset_type not in (rules_cfg.get("asset_types") or {}):
        raise ValueError(f"unknown asset type '{asset_type}' (add it under asset_types in rules.yaml)")
    ov = merged_overrides(ticker, asset_type, rules_cfg)
    results = evaluate(df, rules, ov)
    cls = classify(results, rules_cfg["signal"])

    scores = []
    for end in range(len(df) - SCORE_DAYS + 1, len(df) + 1):
        sub = df.iloc[:end]
        c = classify(evaluate(sub, rules, ov), rules_cfg["signal"])
        scores.append({"d": sub.index[-1].strftime("%Y-%m-%d"), "buy": c["buy"], "sell": c["sell"], "sig": c["signal"]})

    h = df.iloc[-HISTORY_DAYS:]
    cols = {"c": "Close", "s50": "SMA50", "s200": "SMA200", "rsi": "RSI",
            "macd": "MACD", "sig": "MACDsig", "hist": "MACDhist", "gap": "Gap200"}
    history = [{"d": i.strftime("%Y-%m-%d"), **{k: _clean(round(float(r[v]), 4)) for k, v in cols.items()}}
               for i, r in h.iterrows()]

    last, prev = df.iloc[-1], df.iloc[-2]
    return {
        "ticker": ticker, "name": name, "type": asset_type, "date": df.index[-1].strftime("%Y-%m-%d"),
        "close": round(float(last["Close"]), 2),
        "change_pct": round(float(last["Close"] / prev["Close"] - 1) * 100, 2),
        **cls,
        "levels": {
            "high52": round(float(last["High52"]), 2), "low52": round(float(last["Low52"]), 2),
            "swing_low_20": round(float(df["Low"].iloc[-20:].min()), 2),
            "sma50": _clean(round(float(last["SMA50"]), 2)), "sma200": _clean(round(float(last["SMA200"]), 2)),
        },
        "rules": results, "scores": scores, "history": history,
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", action="store_true", help="use synthetic prices (offline test)")
    ap.add_argument("--out", default=str(ROOT / "site" / "signals.json"))
    ap.add_argument("--portfolio", default=str(ROOT / "portfolio.yaml"))
    args = ap.parse_args(argv)

    portfolio = yaml.safe_load(Path(args.portfolio).read_text())
    rules_cfg = yaml.safe_load((ROOT / "rules.yaml").read_text())
    fetch = fetch_sample if args.sample else fetch_live

    stocks, errors = [], []
    for h in portfolio["holdings"]:
        t = h["ticker"].upper()
        try:
            stocks.append(build_one(t, h.get("name", t), fetch(t), rules_cfg, h.get("type")))
            print(f"{t}: {stocks[-1]['signal']} (buy {stocks[-1]['buy']}, sell {stocks[-1]['sell']})")
        except Exception as e:  # keep going; show the failure on the page
            errors.append({"ticker": t, "error": str(e)})
            print(f"{t}: FAILED {e}")

    out = {
        "generated": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sample": args.sample,
        "signal_rules": rules_cfg["signal"],
        "rules": [{k: r[k] for k in ("id", "side", "name", "type")} | {"enabled": r.get("enabled", True)}
                  for r in rules_cfg["rules"]],
        "stocks": stocks, "errors": errors,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, separators=(",", ":")))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
