"""
The Portfolio files of the v1 interface (schema 7, 2026-12-17):

    outputs/v1/portfolio-daily.csv     one row per delivery day, zone, strategy
    outputs/v1/portfolio-monthly.csv   one row per month, zone, strategy

Only the Portfolio zones (settings `portfolio.zones`) and only delivery days
from `portfolio.start_day` to `portfolio.end_day`. Each file also carries a
row `zone = ALL` per day (or month) and strategy: the sum over the zones that
were scored, with `zones` saying how many.

Like the rest of v1, this computes nothing new. The trailing-bias value is the
daily row of <zone>_scores.csv; the model values are sums of the model score
tables (data/processed/models/scores), which score() writes in the same pass.
Rebuilt on every run, so moving `portfolio.start_day` recomputes everything,
the running total included.

Run (from repo root): it is part of
    uv run python -m src.summary
"""

import os

import pandas as pd

import src.config as cfg
from src.publish import MODEL_STRATEGIES, STRATEGY_TRAILING_BIAS
from src.workflow_compute import (MODEL_KINDS, final_ts, market_day,
                                  model_score_path)

DECIMALS = 4

# Which columns of a model score table carry which decision.
SCORE_OF = {"action": ("action_pnl", "filled_action"),
            "action_sens": ("action_sens_pnl", "filled_action_sens")}

DAILY_COLS = ["delivery_day", "zone", "strategy", "model", "value",
              "value_cumulative", "ptu", "ptu_traded", "zones", "pass",
              "knownby_ts", "source_file"]
MONTHLY_COLS = ["month", "zone", "strategy", "model", "status",
                "days_in_month", "days_scored", "value", "value_cumulative",
                "zones", "knownby_ts"]

DAILY_COLUMNS = {
    "delivery_day": "The delivery day in the zone's own market time, ISO date.",
    "zone": "Bidding zone code; or ALL: the sum over the Portfolio zones "
            "scored that day; or a group name (extractable, repeatable): the "
            "sum over the zones of that group.",
    "strategy": "trailing_bias, logistic_regression_always_trades or "
                "logistic_regression_sens.",
    "model": "The model that issued the decisions; empty for trailing_bias "
             "and for ALL.",
    "value": "Profit of the strategy over the delivery day, EUR per MW of "
             "trading capacity. Bids with a price limit that the auction did "
             "not fill earn 0.",
    "value_cumulative": "Running total of value since the Portfolio start day.",
    "ptu": "15-minute periods the day was scored on.",
    "ptu_traded": "15-minute periods with a position (buy or sell) after the "
                  "auction.",
    "zones": "For ALL: how many zones are in the sum. 1 for a zone row.",
    "pass": "as-known or as-final; for ALL, as-final only when every zone is.",
    "knownby_ts": "The instant the row was computed.",
    "source_file": "The frozen score document of the same pass; empty for ALL.",
}
MONTHLY_COLUMNS = {
    "month": "Calendar month of the delivery days, YYYY-MM.",
    "zone": "Bidding zone code; or ALL, or a group name (extractable, "
            "repeatable): the sum over all Portfolio zones or over the zones "
            "of the group.",
    "status": "final once every day of the month has its as-final pass; "
              "open while the month is running.",
    "days_in_month": "Calendar days in the month.",
    "days_scored": "Delivery days with a row in portfolio-daily.csv.",
    "value": "Sum of the daily values of the month.",
    "value_cumulative": "Running total since the Portfolio start day, at the "
                        "end of the month.",
    "zones": "For ALL: how many zones have at least one day in the month.",
}


def _pass_name(knownby, day) -> str:
    if knownby >= final_ts(day, cfg.final_day_of_month()):
        return "as-final"
    return "as-known"


def _trailing_bias_rows(rows: pd.DataFrame, zones: list, start, end) -> pd.DataFrame:
    """The trailing-bias daily rows of <zone>_scores.csv, as Portfolio rows."""
    r = rows[rows["zone"].isin(zones)].copy()
    day = pd.to_datetime(r["delivery_day"])
    r = r[(day >= start) & (day <= end)]
    out = pd.DataFrame({
        "delivery_day": pd.to_datetime(r["delivery_day"]),
        "zone": r["zone"],
        "strategy": STRATEGY_TRAILING_BIAS,
        "model": "",
        "value": r["trailing_bias_value"],
        "ptu": r["ptu"],
        "ptu_traded": r["ptu_with_action"],
        "pass": r["pass"],
        "knownby_ts": r["knownby_ts"],
        "source_file": r["source_file"],
    })
    return out


def _model_rows(zones: list, start, end, tb: pd.DataFrame) -> pd.DataFrame:
    """
    Model rows from the model score tables: per zone and delivery day, the
    newest scoring pass, summed. source_file is the trailing-bias score file of
    the same zone and day.
    """
    files = tb.set_index(["zone", "delivery_day"])["source_file"]
    out = []
    for kind in MODEL_KINDS:
        for zone in zones:
            path = model_score_path(kind, zone)
            if not os.path.exists(path):
                continue
            s = pd.read_parquet(path)
            s["day"] = market_day(s["delivery_ts"], zone)
            s = s[(s["day"] >= start) & (s["day"] <= end)]
            newest = s.groupby("day")["knownby_ts"].transform("max")
            s = s[s["knownby_ts"] == newest]
            for day, g in s.groupby("day"):
                knownby = g["knownby_ts"].iloc[0]
                key = (zone, day)
                source = files[key] if key in files.index else ""
                for col, strategy in MODEL_STRATEGIES[kind]:
                    pnl_col, filled_col = SCORE_OF[col]
                    filled = g[filled_col]
                    traded = int(((filled == 1) | (filled == -1)).fillna(False).sum())
                    out.append({
                        "delivery_day": day,
                        "zone": zone,
                        "strategy": strategy,
                        "model": str(g["model_name"].iloc[-1]),
                        "value": g[pnl_col].sum(min_count=1),
                        "ptu": len(g),
                        "ptu_traded": traded,
                        "pass": _pass_name(knownby, day),
                        "knownby_ts": knownby,
                        "source_file": source,
                    })
    return pd.DataFrame(out)


def _all_rows(z: pd.DataFrame, name: str = "ALL") -> pd.DataFrame:
    """zone = `name`: per delivery day and strategy, the sum over the zones of
    `z` — all Portfolio zones for ALL, one group's zones for a group row."""
    out = []
    for (day, strategy), g in z.groupby(["delivery_day", "strategy"]):
        all_final = bool((g["pass"] == "as-final").all())
        out.append({
            "delivery_day": day,
            "zone": name,
            "strategy": strategy,
            "model": "",
            "value": g["value"].sum(min_count=1),
            "ptu": int(g["ptu"].sum()),
            "ptu_traded": int(g["ptu_traded"].sum()),
            "zones": int(g["zone"].nunique()),
            "pass": "as-final" if all_final else "as-known",
            "knownby_ts": g["knownby_ts"].max(),
            "source_file": "",
        })
    return pd.DataFrame(out)


def daily(rows: pd.DataFrame) -> pd.DataFrame:
    """portfolio-daily: zone rows, then ALL rows, with the running total."""
    zones = cfg.portfolio_zones()
    start = pd.Timestamp(cfg.portfolio_start_day())
    end = pd.Timestamp(cfg.portfolio_end_day())

    tb = _trailing_bias_rows(rows, zones, start, end)
    models = _model_rows(zones, start, end, tb)
    z = pd.concat([tb, models], ignore_index=True)
    if z.empty:
        return pd.DataFrame(columns=DAILY_COLS)
    z["zones"] = 1
    sums = [_all_rows(z)]
    for name, members in cfg.portfolio_groups().items():
        part = z[z["zone"].isin(members)]
        if not part.empty:
            sums.append(_all_rows(part, name))
    d = pd.concat([z] + sums, ignore_index=True)

    d = d.sort_values(["zone", "strategy", "delivery_day"]).reset_index(drop=True)
    filled = d["value"].fillna(0.0)
    d["value_cumulative"] = filled.groupby([d["zone"], d["strategy"]]).cumsum()
    d = d.sort_values(["delivery_day", "zone", "strategy"]).reset_index(drop=True)
    return d[DAILY_COLS]


def monthly(d: pd.DataFrame) -> pd.DataFrame:
    """portfolio-monthly: the sums of the daily rows, per month."""
    if d.empty:
        return pd.DataFrame(columns=MONTHLY_COLS)
    r = d.copy()
    r["month"] = r["delivery_day"].dt.to_period("M")
    out = []
    for (month, zone, strategy), g in r.groupby(["month", "zone", "strategy"]):
        g = g.sort_values("delivery_day")
        all_final = bool((g["pass"] == "as-final").all())
        if zone == "ALL" or zone in cfg.portfolio_groups():
            zones = int(g["zones"].max())
        else:
            zones = 1
        out.append({
            "month": month,
            "zone": zone,
            "strategy": strategy,
            "model": str(g["model"].iloc[-1]),
            "status": "final" if all_final else "open",
            "days_in_month": int(month.days_in_month),
            "days_scored": int(len(g)),
            "value": g["value"].sum(min_count=1),
            "value_cumulative": g["value_cumulative"].iloc[-1],
            "zones": zones,
            "knownby_ts": g["knownby_ts"].max(),
        })
    return pd.DataFrame(out, columns=MONTHLY_COLS)


def _num(v) -> str:
    if pd.isna(v):
        return ""
    return f"{float(v):.{DECIMALS}f}"


def _ts(t) -> str:
    if pd.isna(t):
        return ""
    return pd.Timestamp(t).strftime("%Y-%m-%dT%H:%M:%SZ")


def _day(t) -> str:
    return f"{pd.Timestamp(t):%Y-%m-%d}"


def csv_daily(d: pd.DataFrame) -> str:
    out = d.copy()
    out["delivery_day"] = out["delivery_day"].map(_day)
    out["value"] = out["value"].map(_num)
    out["value_cumulative"] = out["value_cumulative"].map(_num)
    out["knownby_ts"] = out["knownby_ts"].map(_ts)
    return out[DAILY_COLS].to_csv(index=False, lineterminator="\n")


def csv_monthly(m: pd.DataFrame) -> str:
    out = m.copy()
    out["month"] = out["month"].map(str)
    out["value"] = out["value"].map(_num)
    out["value_cumulative"] = out["value_cumulative"].map(_num)
    out["knownby_ts"] = out["knownby_ts"].map(_ts)
    return out[MONTHLY_COLS].to_csv(index=False, lineterminator="\n")
