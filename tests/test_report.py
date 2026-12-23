"""Tests for the daily e-mail report: reading the run from the log."""

import os
import sys
from datetime import date

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import src.report as R  # noqa: E402

DAY = date(2026, 12, 17)
LINES = [
    "2026-12-17T10:40:12Z slot 10:40Z ERROR src.ingest: A44 HTTP 599 (...)",
    "2026-12-17T10:50:51Z slot 10:40Z INFO tradinglab: publish forecast: 20 written, 927 already identical, 0 skipped as empty, 0 refused",
    "2026-12-17T10:52:25Z slot 10:40Z INFO tradinglab: site_push: pushed 38fa3cc — 2853 files in data/",
]


def test_the_push_is_measured_against_the_gate_of_tomorrow():
    margin, line = R.push_margin(LINES, DAY)
    assert abs(margin - (7 + 35 / 60)) < 1e-6, margin       # 11:00:00 - 10:52:25
    assert "before the gate 11:00 UTC" in line, line


def test_a_missing_push_is_said_so():
    margin, line = R.push_margin(LINES[:2], DAY)
    assert margin is None and "NOT FOUND" in line


def test_forecasts_written_is_read_from_the_publish_line():
    assert R.forecasts_written(LINES) == 20
    assert R.forecasts_written(LINES[:1]) is None


def test_the_run_is_selected_by_date_and_slot(tmp_path):
    log = tmp_path / "workflow.log"
    log.write_text("\n".join(LINES + [
        "2026-12-17T14:00:05Z slot 14:00Z INFO tradinglab: catchup line",
        "2026-12-16T10:52:25Z slot 10:40Z INFO tradinglab: yesterday",
    ]) + "\n")
    got = R.run_lines(log, DAY)
    assert got == LINES


def test_decisions_tell_full_partial_refused_and_missing(tmp_path):
    """What was decided, not how many files were written: a refusal is a
    published file too, so a file count says nothing about decisions."""
    import src.config as cfg
    csv = (
        "zone,delivery_day,strategy,model,knownby_ts,ptu,ptu_buy,ptu_sell,ptu_zero,ptu_no_action,data_through,skip_reason,schema_version,methodology_version,source_file\n"
        "NL,2026-12-21,trailing_bias,,x,96,0,0,0,96,x,input_incomplete:2026-12-19:DA,7,4,\n"
        "RO,2026-12-21,trailing_bias,,x,96,2,2,0,92,x,hour_incomplete:2026-12-19:DA,7,4,\n"
        "EE,2026-12-21,trailing_bias,,x,96,40,56,0,0,x,,7,4,\n"
        "EE,2026-12-21,logistic_regression_sens,m,x,96,0,90,6,0,x,,7,4,\n"
        "SI,2026-12-20,trailing_bias,,x,96,40,56,0,0,x,,7,4,\n")
    (tmp_path / "forecasts-latest.csv").write_text(csv)
    areas = cfg.SETTINGS["areas"]
    cfg.SETTINGS["areas"] = ["NL", "RO", "EE", "SI"]
    try:
        d = R.decisions(tmp_path, date(2026, 12, 21))
    finally:
        cfg.SETTINGS["areas"] = areas
    assert d["full"] == [("EE", "")]
    assert d["refused"] == [("NL", "day-ahead 12-19")]
    assert d["partial"] == [("RO", "4/96   day-ahead 12-19")]
    assert d["missing"] == [("SI", "no forecast file for the day")]


def test_the_first_push_is_the_one_measured():
    """The decisions go in the first push; the second carries the scores."""
    lines = LINES + ["2026-12-17T10:55:40Z slot 10:40Z INFO tradinglab: "
                     "site_push: pushed abc1234 — 2860 files in data/"]
    margin, line = R.push_margin(lines, DAY)
    assert "10:52:25" in line, line


def test_sending_is_retried_and_the_last_failure_raises(monkeypatch):
    """A failed send is retried; the third failure is logged and raised."""
    import socket
    calls = []

    def failing_send(subject, body):
        calls.append(1)
        if len(calls) < 3:
            raise socket.gaierror(-5, "No address associated with hostname")

    monkeypatch.setattr(R, "send", failing_send)
    monkeypatch.setattr(R, "build", lambda day: ("s", "b"))
    monkeypatch.setattr(R.time, "sleep", lambda s: None)
    monkeypatch.setattr(R, "setup_logging", lambda: _Log())
    monkeypatch.setattr("sys.argv", ["report"])
    R.main()
    assert len(calls) == 3, "succeeded on the third attempt"

    calls.clear()

    def always_failing(subject, body):
        calls.append(1)
        raise socket.gaierror(-5, "No address associated with hostname")

    monkeypatch.setattr(R, "send", always_failing)
    try:
        R.main()
    except OSError:
        pass
    else:
        raise AssertionError("the last failure must raise")
    assert len(calls) == 3


class _Log:
    def info(self, *a, **k):
        pass

    def warning(self, *a, **k):
        pass

    def error(self, *a, **k):
        pass
