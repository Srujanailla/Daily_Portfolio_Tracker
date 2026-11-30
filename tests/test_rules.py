import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import yaml

from tracker.indicators import add_indicators, rsi
from tracker.rules import classify, evaluate

ROOT = Path(__file__).resolve().parent.parent
CFG = yaml.safe_load((ROOT / "rules.yaml").read_text())


def frame(close):
    close = np.asarray(close, dtype=float)
    idx = pd.bdate_range("2024-01-01", periods=len(close))
    return add_indicators(pd.DataFrame({"Open": close, "High": close * 1.005, "Low": close * 0.995,
                                        "Close": close, "Volume": np.full(len(close), 1e6)}, index=idx))


class Rules(unittest.TestCase):
    def test_rsi_extremes(self):
        self.assertGreater(rsi(pd.Series(np.linspace(100, 200, 60))).iloc[-1], 95)
        self.assertLess(rsi(pd.Series(np.linspace(200, 100, 60))).iloc[-1], 5)

    def test_crash_fires_oversold_and_trend_break(self):
        df = frame(np.r_[np.linspace(100, 150, 250), np.linspace(150, 100, 30)])
        r = {x["id"]: x["pass"] for x in evaluate(df, CFG["rules"])}
        self.assertTrue(r["B1"]); self.assertTrue(r["B2"]); self.assertTrue(r["S6"])
        self.assertFalse(r["S1"])

    def test_steady_rally_is_overbought(self):
        df = frame(np.linspace(100, 200, 300))
        r = {x["id"]: x["pass"] for x in evaluate(df, CFG["rules"])}
        self.assertTrue(r["S1"]); self.assertTrue(r["S2"]); self.assertFalse(r["B1"])

    def test_override_changes_threshold(self):
        df = frame(np.r_[np.linspace(100, 150, 250), np.linspace(150, 105, 30)])
        base = {x["id"]: x for x in evaluate(df, CFG["rules"])}
        tight = {x["id"]: x for x in evaluate(df, CFG["rules"], {"B2": {"pct": 50}})}
        self.assertEqual(tight["B2"]["params"]["pct"], 50)
        self.assertFalse(tight["B2"]["pass"])
        self.assertTrue(base["B2"]["pass"])

    def test_asset_type_then_ticker_override(self):
        from tracker.build import merged_overrides
        ov = merged_overrides("SLV", "commodity", CFG)
        self.assertEqual(ov["S2"], {"enabled": True, "pct": 25})
        df = frame(np.linspace(100, 200, 300))
        ids = {x["id"] for x in evaluate(df, CFG["rules"], merged_overrides("VOO", "broad_index", CFG))}
        self.assertNotIn("S1", ids); self.assertNotIn("S2", ids); self.assertIn("S6", ids)
        slv = {x["id"]: x for x in evaluate(df, CFG["rules"], ov)}
        self.assertEqual(slv["S2"]["params"]["pct"], 25)

    def test_classify(self):
        mk = lambda side, n, tot: [{"side": side, "weight": 1, "pass": i < n} for i in range(tot)]
        sig = CFG["signal"]
        self.assertEqual(classify(mk("buy", 6, 8) + mk("sell", 2, 6), sig)["signal"], "BUY")
        self.assertEqual(classify(mk("buy", 5, 8) + mk("sell", 4, 6), sig)["signal"], "WATCH")
        self.assertEqual(classify(mk("buy", 0, 8) + mk("sell", 3, 6), sig)["signal"], "SELL")
        self.assertEqual(classify(mk("buy", 1, 8) + mk("sell", 0, 6), sig)["signal"], "NONE")


if __name__ == "__main__":
    unittest.main()
