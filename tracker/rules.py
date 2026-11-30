"""Rule evaluation. Each rule type returns (passed: bool, value: float|None, detail: str)."""
from __future__ import annotations

import math

import pandas as pd


def _crossed(a: pd.Series, b: pd.Series, days: int, up: bool) -> tuple[bool, int | None]:
    """Did `a` cross above (up) or below `b` within the last `days` bars? Returns (hit, bars_ago)."""
    diff = (a - b).dropna()
    if len(diff) < 2:
        return False, None
    tail = diff.iloc[-(days + 1):]
    for i in range(len(tail) - 1, 0, -1):
        prev, cur = tail.iloc[i - 1], tail.iloc[i]
        if (up and prev <= 0 < cur) or (not up and prev >= 0 > cur):
            return True, len(tail) - 1 - i
    return False, None


def _num(x) -> float | None:
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), 2)


def rsi_below(df, level=30, **_):
    v = df["RSI"].iloc[-1]
    return bool(v < level), _num(v), f"RSI {v:.1f} vs {level}"


def rsi_above(df, level=70, **_):
    v = df["RSI"].iloc[-1]
    return bool(v > level), _num(v), f"RSI {v:.1f} vs {level}"


def gap200_below(df, pct=10, **_):
    v = df["Gap200"].iloc[-1]
    return bool(v <= -pct), _num(v), f"{v:+.1f}% from 200-day (needs -{pct}%)"


def gap200_above(df, pct=15, **_):
    v = df["Gap200"].iloc[-1]
    return bool(v >= pct), _num(v), f"{v:+.1f}% from 200-day (needs +{pct}%)"


def gap_narrowing(df, days=10, **_):
    """Gap is negative and today is above its lowest point of the last `days` bars,
    with the low at least 2 bars ago (it has stopped widening)."""
    g = df["Gap200"].dropna().iloc[-days:]
    if g.empty:
        return False, None, "not enough history"
    low_pos = int(g.values.argmin())
    bars_since_low = len(g) - 1 - low_pos
    today, low = g.iloc[-1], g.min()
    ok = today < 0 and bars_since_low >= 2 and today > low
    return bool(ok), _num(today), f"gap {today:+.1f}%, {days}-day low {low:+.1f}% set {bars_since_low} days ago"


def bullish_divergence(df, days=30, **_):
    """Price's latest swing low (last 10 bars) is below the earlier low in the window,
    but RSI at that point is higher than RSI at the earlier low."""
    w = df.iloc[-days:]
    recent, earlier = w.iloc[-10:], w.iloc[:-10]
    if earlier.empty:
        return False, None, "not enough history"
    r_idx, e_idx = recent["Low"].idxmin(), earlier["Low"].idxmin()
    p_lower = w.loc[r_idx, "Low"] < w.loc[e_idx, "Low"]
    rsi_higher = w.loc[r_idx, "RSI"] > w.loc[e_idx, "RSI"]
    ok = bool(p_lower and rsi_higher)
    return ok, _num(w.loc[r_idx, "RSI"]), (
        f"low {w.loc[r_idx, 'Low']:.2f} (RSI {w.loc[r_idx, 'RSI']:.0f}) vs "
        f"{w.loc[e_idx, 'Low']:.2f} (RSI {w.loc[e_idx, 'RSI']:.0f})")


def reclaim_sma(df, sma=50, days=5, **_):
    col = f"SMA{sma}"
    hit, ago = _crossed(df["Close"], df[col], days, up=True)
    above = df["Close"].iloc[-1] > df[col].iloc[-1]
    ok = hit and above
    return bool(ok), _num(df[col].iloc[-1]), (
        f"crossed above {ago} days ago" if ok else f"close {'above' if above else 'below'} {sma}-day, no cross in {days} days")


def macd_cross_up(df, days=5, **_):
    hit, ago = _crossed(df["MACD"], df["MACDsig"], days, up=True)
    return hit, _num(df["MACDhist"].iloc[-1]), f"crossed up {ago} days ago" if hit else f"no cross up in {days} days"


def macd_cross_down(df, days=5, **_):
    hit, ago = _crossed(df["MACD"], df["MACDsig"], days, up=False)
    return hit, _num(df["MACDhist"].iloc[-1]), f"crossed down {ago} days ago" if hit else f"no cross down in {days} days"


def obv_rising(df, days=20, **_):
    o = df["OBV"]
    chg = o.iloc[-1] - o.iloc[-1 - days]
    return bool(chg > 0), _num(chg), f"OBV {'up' if chg > 0 else 'down'} over {days} days"


def golden_cross(df, days=20, **_):
    hit, ago = _crossed(df["SMA50"], df["SMA200"], days, up=True)
    return hit, None, f"50-day crossed above 200-day {ago} days ago" if hit else f"no golden cross in {days} days"


def death_cross_state(df, **_):
    a, b = df["SMA50"].iloc[-1], df["SMA200"].iloc[-1]
    return bool(a < b), _num(a - b), f"50-day {a:.2f} vs 200-day {b:.2f}"


def below_falling_200(df, slope_days=20, **_):
    s = df["SMA200"]
    falling = s.iloc[-1] < s.iloc[-1 - slope_days]
    below = df["Close"].iloc[-1] < s.iloc[-1]
    return bool(below and falling), _num(s.iloc[-1]), (
        f"close {'below' if below else 'above'} 200-day, which is {'falling' if falling else 'rising'}")


def trailing_stop(df, pct=20, **_):
    hi = df["High52"].iloc[-1]
    dd = (df["Close"].iloc[-1] / hi - 1) * 100
    return bool(dd <= -pct), _num(dd), f"{dd:+.1f}% from 52-week high {hi:.2f} (stop at -{pct}%)"


RULE_TYPES = {f.__name__: f for f in [
    rsi_below, rsi_above, gap200_below, gap200_above, gap_narrowing, bullish_divergence,
    reclaim_sma, macd_cross_up, macd_cross_down, obv_rising, golden_cross,
    death_cross_state, below_falling_200, trailing_stop,
]}

PARAM_KEYS = {"level", "pct", "days", "sma", "slope_days"}


def evaluate(df: pd.DataFrame, rules: list[dict], overrides: dict | None = None) -> list[dict]:
    overrides = overrides or {}
    results = []
    for r in rules:
        ov = dict(overrides.get(r["id"], {}))
        if ov.pop("enabled", r.get("enabled", True)) is False:
            continue
        params = {k: v for k, v in r.items() if k in PARAM_KEYS}
        params.update(ov)
        fn = RULE_TYPES[r["type"]]
        try:
            ok, value, detail = fn(df, **params)
        except (IndexError, KeyError, ValueError) as e:
            ok, value, detail = False, None, f"not enough data ({e.__class__.__name__})"
        results.append({
            "id": r["id"], "side": r["side"], "name": r["name"], "weight": r.get("weight", 1),
            "pass": bool(ok), "value": value, "detail": detail, "params": params,
        })
    return results


def classify(results: list[dict], cfg: dict) -> dict:
    buy = sum(r["weight"] for r in results if r["side"] == "buy" and r["pass"])
    sell = sum(r["weight"] for r in results if r["side"] == "sell" and r["pass"])
    buy_max = sum(r["weight"] for r in results if r["side"] == "buy")
    sell_max = sum(r["weight"] for r in results if r["side"] == "sell")
    cb, cs, m = cfg["clear_buy"], cfg["clear_sell"], cfg.get("watch_margin", 1)
    if buy >= cb["min_buy"] and buy - sell >= cb["min_lead"]:
        sig = "BUY"
    elif sell >= cs["min_sell"] and sell - buy >= cs["min_lead"]:
        sig = "SELL"
    elif (buy >= cb["min_buy"] - m and buy - sell >= cb["min_lead"] - m) or \
            (sell >= cs["min_sell"] - m and sell - buy >= cs["min_lead"] - m):
        sig = "WATCH"
    else:
        sig = "NONE"
    return {"signal": sig, "buy": buy, "sell": sell, "buy_max": buy_max, "sell_max": sell_max}
