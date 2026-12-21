"""
score_models(): the always-trade variant ignores the bid limits, the
sensitive variant applies them (2026-12-21).
"""

import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import src.workflow_compute as wc  # noqa: E402


class _Log:
    def info(self, *a, **k):
        pass


def test_limits_apply_to_the_sensitive_variant_only(tmp_path):
    """
    DA at 600 is above the buy limit of 500: the sensitive buy is not filled
    and earns 0; the always-trade buy is filled and earns always_buy. A sell at
    DA -50 against a sell limit of 0 likewise: only the sensitive one is left
    unfilled.
    """
    ptus = pd.date_range("2026-12-15 23:00", periods=2, freq="15min", tz="UTC")
    decided = pd.Timestamp("2026-12-15 10:43", tz="UTC")
    scored = pd.Timestamp("2026-12-17 10:49", tz="UTC")
    decisions = pd.DataFrame({
        "delivery_ts": ptus, "knownby_ts": decided, "area": "BE",
        "model_kind": "logistic_regression", "model_name": "logreg_BE_v1",
        "action": pd.array([1, -1], dtype="Int8"),
        "action_sens": pd.array([1, -1], dtype="Int8"),
        "da_buy_limit": 500.0, "da_sell_limit": 0.0})
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    decisions.to_parquet(models_dir / "logistic_regression_BE.parquet", index=False)

    todo = pd.DataFrame({"delivery_ts": ptus, "price_da": [600.0, -50.0],
                         "always_buy": [7.0, -3.0], "always_sell": [-7.0, 3.0]})
    saved = wc.MODELS_DIR
    wc.MODELS_DIR = str(models_dir)
    try:
        out = wc.score_models(todo, scored, "BE", _Log(), persist=False)
    finally:
        wc.MODELS_DIR = saved

    out = out.sort_values("delivery_ts").reset_index(drop=True)
    assert list(out["filled_action"]) == [1, -1], "always trades: no limits"
    assert list(out["action_pnl"]) == [7.0, 3.0]
    assert list(out["filled_action_sens"]) == [0, 0], "sens: both bids unfilled"
    assert list(out["action_sens_pnl"]) == [0.0, 0.0]
