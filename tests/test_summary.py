"""
Tests for the v1 data interface.

Synthetic tables only — the point is the SHAPE of what a reader gets: one row
per delivery day, collapsed to the newest pass, in bytes that do not move when
the data does not.

Run:
    uv run pytest tests/test_summary.py -q
    uv run python tests/test_summary.py
"""

import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import src.summary as S  # noqa: E402


class _Log:
    def info(self, *a, **k): pass
    def warning(self, *a, **k): pass


def _day(day: str, knownby: str, seed: int = 0, area: str = "NL",
         n: int = 96, acted: bool = True) -> pd.DataFrame:
    """One graded delivery day, with the oracles built the way the method says."""
    from src.period import market_day_bounds

    rng = np.random.default_rng(seed)
    # The MARKET day, not the UTC one: NL's 05 August starts at 22:00 UTC on the
    # 4th, and a grid that ignores that spills into the next delivery day.
    start = pd.Timestamp(market_day_bounds(pd.Timestamp(day).date(), area)[0])
    ts = pd.date_range(start, periods=n, freq="15min", tz="UTC")
    buy = rng.normal(0, 10, n)
    sell = rng.normal(0, 10, n)
    action = pd.array([1] * n if acted else [None] * n, dtype="Int8")
    return pd.DataFrame({
        "delivery_ts": ts, "knownby_ts": pd.Timestamp(knownby, tz="UTC"),
        "area": area, "action": action,
        "action_pnl": buy if acted else np.nan,
        "always_buy": buy, "always_sell": sell,
        "ideal": np.maximum(buy, sell), "devil": np.minimum(buy, sell),
        "schema_version": 6, "methodology_version": 3})


def _collect(frame, floor=None, model_scores=None):
    """The public floor is patched too: these tests are built on August days,
    which the real settings now keep out of v1."""
    S_read, S_floor = S.read_results, S.cfg.public_from
    S_model_scores = S.read_model_scores
    if model_scores is None:
        model_scores = pd.DataFrame()
    S.read_results = lambda kind: frame
    S.cfg.public_from = lambda: floor
    S.read_model_scores = lambda: model_scores
    try:
        return S.collect(_Log())
    finally:
        S.read_results, S.cfg.public_from = S_read, S_floor
        S.read_model_scores = S_model_scores


def test_nothing_before_the_public_floor_reaches_a_reader():
    """Days before publication.public_from are drafts. They are dropped whole,
    and the day that survives keeps the pass ordinal it had over the full
    table — the cut must not renumber anything."""
    from datetime import date
    frame = pd.concat([
        _day("2026-09-16", "2026-09-17T09:40:00", seed=1),
        _day("2026-09-17", "2026-09-18T09:40:00", seed=2),
        _day("2026-09-17", "2026-10-20T09:40:00", seed=3),
    ], ignore_index=True)
    rows = _collect(frame, floor=date(2026, 9, 17))
    assert list(pd.to_datetime(rows["delivery_day"]).dt.strftime("%Y-%m-%d")) == ["2026-09-17"]
    assert int(rows.iloc[0]["calc_iteration"]) == 2


def test_the_oracles_and_the_passives_are_the_same_two_numbers():
    """
    Per PTU, ideal is the max of the two passive positions and adverse the min,
    so over any day `extractable + adverse == passive_buy + passive_sell`
    exactly. It is the cheapest possible check that the public names were not
    crossed on the way out: swap two of them and this breaks at once.
    """
    rows = _collect(_day("2026-08-05", "2026-08-06T09:40:00"))
    assert len(rows) == 1
    r = rows.iloc[0]
    assert abs((r["extractable_value"] + r["adverse_value"])
               - (r["passive_da_buy_value"] + r["passive_da_sell_value"])) < 1e-9


def test_a_day_collapses_to_its_newest_pass():
    """The store keeps every version; the shop window shows one. Which one it is
    has to be stated, not guessed, so `pass` and `calc_iteration` are columns."""
    first = _day("2026-08-05", "2026-08-06T09:40:00", seed=1)
    final = _day("2026-08-05", "2026-09-20T08:00:00", seed=2)
    rows = _collect(pd.concat([first, final], ignore_index=True))

    assert len(rows) == 1, "one delivery day is one row, whatever its history"
    r = rows.iloc[0]
    assert r["pass"] == "as-final" and r["calc_iteration"] == 2
    assert pd.Timestamp(r["knownby_ts"]) == pd.Timestamp("2026-09-20T08:00:00", tz="UTC")

    only_first = _collect(first).iloc[0]
    assert only_first["pass"] == "as-known" and only_first["calc_iteration"] == 1


def test_a_day_with_no_decision_keeps_its_market_values():
    """RO's first eleven days: graded on the market, empty where we decided
    nothing. An empty cell is the honest rendering of that, not a zero."""
    rows = _collect(_day("2026-08-05", "2026-08-06T09:40:00", acted=False))
    r = rows.iloc[0]
    assert pd.isna(r["trailing_bias_value"]) and r["ptu_with_action"] == 0
    assert not pd.isna(r["extractable_value"])
    assert ",,96,0,as-known," in S._csv(rows), "an empty cell, not a zero"


def test_a_short_day_says_so_in_a_column():
    """A day the source left short sums to less for a reason that has nothing to
    do with the market, so the denominator travels with the number."""
    rows = _collect(_day("2026-08-05", "2026-08-06T09:40:00", n=95))
    assert rows.iloc[0]["ptu"] == 95


def test_the_bytes_do_not_move_when_the_data_does_not():
    """No wall clock anywhere: a run that changes nothing writes nothing, so the
    daily backup commit does not record that time passed."""
    rows = _collect(_day("2026-08-05", "2026-08-06T09:40:00"))
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "NL_scores.csv"
        assert S._put(p, S._csv(rows)) is True
        assert S._put(p, S._csv(rows)) is False, "identical content, second write"


def test_the_flat_names_keep_the_zone_separable():
    """Zone codes carry hyphens of their own (DE-LU, IT-North), so the boundary
    is an underscore and it appears exactly once."""
    for zone in ("NL", "DE-LU", "IT-North"):
        for name in (f"{zone}_scores.csv", f"{zone}_scores-90d.csv",
                     f"{zone}_scores-latest.csv"):
            assert name.count("_") == 1
            assert name.split("_", 1)[0] == zone
    assert "_" not in "scores-latest.csv", "no prefix means every zone"


def _fc(day: str, knownby: str, actions, area: str = "NL",
        reason=None) -> pd.DataFrame:
    """One forecast for a delivery day: one action per PTU (1, -1 or None)."""
    from src.period import market_day_bounds
    start = pd.Timestamp(market_day_bounds(pd.Timestamp(day).date(), area)[0])
    n = len(actions)
    return pd.DataFrame({
        "delivery_ts": pd.date_range(start, periods=n, freq="15min", tz="UTC"),
        "knownby_ts": pd.Timestamp(knownby, tz="UTC"), "area": area,
        "action": pd.array(actions, dtype="Int8"),
        "data_through": pd.Timestamp(day, tz="UTC") - pd.Timedelta(days=2),
        "skip_reason": pd.array([reason] * n, dtype="str"),
        "schema_version": 6, "methodology_version": 3})


def _collect_fc(frame, floor=None, models=None):
    S_read, S_floor, S_models = S.read_results, S.cfg.public_from, S.read_models
    if models is None:
        models = pd.DataFrame()
    S.read_results = lambda kind: frame
    S.cfg.public_from = lambda: floor
    S.read_models = lambda: models
    try:
        return S.collect_forecasts(_Log())
    finally:
        S.read_results, S.cfg.public_from = S_read, S_floor
        S.read_models = S_models


def _model_fc(forecast, action, action_sens):
    """Model decisions for the same pass and PTU as `forecast`."""
    return pd.DataFrame({
        "delivery_ts": forecast["delivery_ts"].to_numpy(),
        "knownby_ts": forecast["knownby_ts"].iloc[0], "area": "NL",
        "action": pd.array(action, dtype="Int8"),
        "action_sens": pd.array(action_sens, dtype="Int8"),
        "model_kind": "logistic_regression", "model_name": "logreg_NL_v1",
        "model_mode": "shadow"})


def test_schema_7_a_forecast_has_one_row_per_strategy():
    """
    Schema 7: trailing_bias, then the model's two strategies, each counted on
    its own. A 0 is a decision to stay out and goes to ptu_zero, not to
    ptu_no_action; the four counters still add up to ptu.
    """
    f = _fc("2026-12-13", "2026-12-12T10:43:00", [1, -1, 1, None])
    f["schema_version"] = 7
    m = _model_fc(f, [1, 1, -1, -1], [1, 0, 0, None])
    rows = _collect_fc(f, models=m)
    assert list(rows["strategy"]) == ["trailing_bias",
                                      "logistic_regression_always_trades",
                                      "logistic_regression_sens"]
    assert list(rows["model"]) == ["", "logreg_NL_v1", "logreg_NL_v1"]
    sens = rows.iloc[2]
    assert (sens["ptu_buy"], sens["ptu_sell"], sens["ptu_zero"],
            sens["ptu_no_action"]) == (1, 0, 2, 1)
    total = rows["ptu_buy"] + rows["ptu_sell"] + rows["ptu_zero"] + rows["ptu_no_action"]
    assert (total == rows["ptu"]).all()


def test_schema_6_and_refused_days_list_trailing_bias_only():
    """Model rows follow the XML: none under schema 6, none on a day refused
    as a whole."""
    old = _fc("2026-12-13", "2026-12-12T10:43:00", [1, -1])
    m = _model_fc(old, [1, 1], [0, 0])
    assert list(_collect_fc(old, models=m)["strategy"]) == ["trailing_bias"]

    refused = _fc("2026-12-13", "2026-12-12T10:43:00", [None, None],
                  reason="input_incomplete:2026-12-11:IM")
    refused["schema_version"] = 7
    m = _model_fc(refused, [1, 1], [0, 0])
    assert list(_collect_fc(refused, models=m)["strategy"]) == ["trailing_bias"]


def test_a_forecast_counts_its_decision_in_ptu_and_the_counts_add_up():
    """decided, partly decided, declined — the three states the site must
    state, read from three counters that always sum to ptu."""
    frame = pd.concat([
        _fc("2026-09-20", "2026-09-19T09:40:00", [1] * 48 + [-1] * 48),
        _fc("2026-09-21", "2026-09-20T09:40:00", [1] * 40 + [None] * 56),
        _fc("2026-09-22", "2026-09-21T09:40:00", [None] * 96,
            reason="input_incomplete:2026-09-20:DA"),
    ], ignore_index=True)
    rows = _collect_fc(frame).set_index(
        pd.to_datetime(_collect_fc(frame)["delivery_day"]).dt.strftime("%m-%d"))
    for _, r in rows.iterrows():
        assert r["ptu_buy"] + r["ptu_sell"] + r["ptu_no_action"] == r["ptu"]
    assert (rows.loc["09-20", "ptu_buy"], rows.loc["09-20", "ptu_sell"]) == (48, 48)
    assert rows.loc["09-21", "ptu_no_action"] == 56
    assert rows.loc["09-22", "ptu_no_action"] == 96
    assert rows.loc["09-22", "skip_reason"] == "input_incomplete:2026-09-20:DA"
    assert rows.loc["09-20", "skip_reason"] == "", "unformed is not refused"


def test_a_forecast_with_nothing_to_cite_has_no_row():
    """No signal on any PTU and nothing refused: publish writes no file, so v1
    has no row — a row could not name the document behind it."""
    rows = _collect_fc(_fc("2026-09-20", "2026-09-19T09:40:00", [None] * 96))
    assert rows.empty


def test_forecasts_obey_the_public_floor_and_the_newest_wins():
    frame = pd.concat([
        _fc("2026-09-16", "2026-09-15T09:40:00", [1] * 96),
        _fc("2026-09-17", "2026-09-16T09:40:00", [1] * 96),
        _fc("2026-09-17", "2026-09-16T11:00:00", [-1] * 96),
    ], ignore_index=True)
    from datetime import date
    rows = _collect_fc(frame, floor=date(2026, 9, 17))
    assert len(rows) == 1
    r = rows.iloc[0]
    assert r["ptu_sell"] == 96, "the newest forecast of the day wins"
    csv = S._csv_forecasts(rows)
    assert "NL,2026-09-17,trailing_bias,,2026-09-16T11:00:00Z,96,0,96,0,0,2026-09-15T00:00:00Z,," in csv

def test_a_month_is_the_sum_of_its_days_and_settles_once():
    """
    The monthly line is the sum of the daily lines a reader can see - nothing
    recomputed - and it is final only when every day of the month has its
    as-final pass. Before that it is open: a running total, labelled so.
    """
    sep = pd.concat([_day("2026-09-01", "2026-09-02 09:40", seed=1),
                     _day("2026-09-02", "2026-09-03 09:40", seed=2, acted=False)])
    rows = _collect(sep)
    m = S.monthly(rows)
    assert len(m) == 1
    line = m.iloc[0]
    assert line["status"] == "open"
    assert line["days_in_month"] == 30 and line["days_scored"] == 2
    assert line["days_with_decision"] == 1
    for c in S.VALUE_COLS:
        expected = rows[c].sum(min_count=1)
        if pd.isna(expected):
            assert pd.isna(line[c]), c     # no value on any day: empty, not 0
        else:
            assert abs(line[c] - expected) < 1e-9, c

    # The as-final pass for both days, on the 20th of October: now it settles.
    final = pd.concat([sep,
                       _day("2026-09-01", "2026-10-20 09:40", seed=1),
                       _day("2026-09-02", "2026-10-20 09:40", seed=2, acted=False)])
    m = S.monthly(_collect(final))
    assert m.iloc[0]["status"] == "final"


def test_a_month_without_any_decision_has_an_empty_trailing_bias():
    """Empty, not zero: no decision is not a result of zero."""
    rows = _collect(_day("2026-09-01", "2026-09-02 09:40", acted=False))
    assert pd.isna(S.monthly(rows).iloc[0]["trailing_bias_value"])



def _model_scores_for(day_frame):
    """Model score rows for the same PTU and scoring pass as `day_frame`."""
    n = len(day_frame)
    return pd.DataFrame({
        "delivery_ts": day_frame["delivery_ts"].to_numpy(),
        "knownby_ts": day_frame["knownby_ts"].iloc[0], "area": "NL",
        "model_kind": "logistic_regression", "model_name": "logreg_NL_v1",
        "action_pnl": [1.5] * n, "action_sens_pnl": [0.5] * n})


def test_schema_7_scores_carry_the_model_values_and_schema_6_does_not():
    """A model value appears only in a schema-7 row: the frozen file the row
    cites carries the model blocks from schema 7 on, never before."""
    d = _day("2026-12-15", "2026-12-16 10:49", n=4)
    ms = _model_scores_for(d)

    old = _collect(d, model_scores=ms).iloc[0]
    assert pd.isna(old["logistic_regression_always_trades_value"])
    assert pd.isna(old["logistic_regression_sens_value"])

    new = _collect(d.assign(schema_version=7), model_scores=ms).iloc[0]
    assert abs(new["logistic_regression_always_trades_value"] - 6.0) < 1e-9
    assert abs(new["logistic_regression_sens_value"] - 2.0) < 1e-9


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}")
    print("\nall checks passed")
