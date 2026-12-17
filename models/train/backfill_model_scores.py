"""
One-off: score the model decisions for scoring passes that ran BEFORE
score_models() existed (2026-12-17).

For every zone with a model table and every scoring pass in scores.parquet that
graded a delivery day on or after SINCE, the matrix is rebuilt as it stood at
that pass and score_models() is run at that instant, with writing. The result is
the same as if score_models() had run inside each of those passes. Running it
twice changes nothing: the tables are de-duplicated on
(area, knownby_ts, delivery_ts).

Runs on the server, before the 10:40 UTC run:
    cd /home/ptl/trading-lab-benchmark-core && uv run python -m models.train.backfill_model_scores
"""

import os

import pandas as pd

import src.workflow_compute as wc
from src.workflow import setup_logging

SINCE = pd.Timestamp("2026-12-12")     # first delivery day to backfill
PERSIST = True

log = setup_logging()
scores = pd.read_parquet(wc.SCORES)
areas = sorted(scores["area"].unique())

for area in areas:
    has_model = False
    for kind in wc.MODEL_KINDS:
        if os.path.exists(wc.model_path(kind, area)):
            has_model = True
    if not has_model:
        continue

    a = scores[scores["area"] == area].copy()
    a["day"] = wc.market_day(a["delivery_ts"], area)
    a = a[a["day"] >= SINCE]
    passes = sorted(a["knownby_ts"].unique())
    log.info("backfill %s: %d scoring pass(es) since %s", area, len(passes), SINCE.date())

    for knownby in passes:
        days = set(a.loc[a["knownby_ts"] == knownby, "day"])
        m = wc._matrix_as_of(knownby, area, log)
        m = m.assign(day=wc.market_day(m["delivery_ts"], area))
        todo = m[m["day"].isin(days)]
        wc.score_models(todo, knownby, area, log, PERSIST)

log.info("backfill: done")
