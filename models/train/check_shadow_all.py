"""
Manual check of every logistic regression in SHADOW, one summary row per zone.

The same check as check_shadow_logreg.py, for all zones that settings.json
puts in the shadow: replay the model at the instants the service decided
(expected: 0 slots differ), then what the regression earned on the settled
days, with and without the sensitivity threshold, next to trailing bias.

Run on the server:
    cd /home/ptl/trading-lab-benchmark-core && uv run python -m models.train.check_shadow_all

A zone whose shadow file holds more than one model (EE: v1, then v2) is
replayed with the last model only, so its days of the earlier model show as
"differ"; the PnL columns use what the service really decided.
"""
import json

import numpy as np
import pandas as pd

import src.benchmarks_core as C
import src.workflow_compute as wc
from src.workflow import ROOT
from models.features import build_matrix, outcome
from models.actions import filled_action
from models.logreg import decide
from models.model_utils import load_model

kind = "logistic_regression"
tol = 1e-12

settings_file = ROOT / "settings.json"
settings_text = settings_file.read_text()
settings = json.loads(settings_text)

areas = []
for area_name, zone in settings["zones"].items():
    models_cfg = zone.get("models", {})
    spec = models_cfg.get(kind)
    if spec is None:
        continue
    if spec.get("mode") != "shadow":
        continue
    areas.append(area_name)

scores = pd.read_parquet(wc.SCORES)

rows = []
for area in areas:
    shadow_file = wc.shadow_path(kind, area)
    shadow = pd.read_parquet(shadow_file)
    model_name = shadow["model_name"].iloc[-1]
    meta, scaler, model = load_model(model_name)
    features = meta["features"]
    sensitivity = float(meta["sensitivity"])
    step = meta["step"]
    n_lags = int(meta["n_lags"])

    # Replay
    knownby_unique = shadow["knownby_ts"].unique()
    knownby_list = sorted(knownby_unique)
    matrix = build_matrix(area, knownby_list, n_lags, True, step)
    plain = decide(matrix, model, features, None)
    sens = decide(matrix, model, features, sensitivity)
    replay = plain[["knownby_ts", "delivery_ts", "p_buy", "action"]].copy()
    replay["action_sens"] = sens["action"]
    replay = replay.rename(columns={"p_buy": "re_p_buy", "action": "re_action",
                                    "action_sens": "re_action_sens"})

    pub = shadow[["knownby_ts", "delivery_ts", "p_buy", "action", "action_sens"]]
    x = pub.merge(replay, how="inner", on=["knownby_ts", "delivery_ts"])

    both_na = x["action"].isna() & x["re_action"].isna()
    same_action = (x["action"] == x["re_action"]).fillna(False)
    x["same_action"] = same_action | both_na
    both_na_sens = x["action_sens"].isna() & x["re_action_sens"].isna()
    same_action_sens = (x["action_sens"] == x["re_action_sens"]).fillna(False)
    x["same_action_sens"] = same_action_sens | both_na_sens
    p_pub = x["p_buy"].to_numpy(dtype="float64", na_value=np.nan)
    p_re = x["re_p_buy"].to_numpy(dtype="float64", na_value=np.nan)
    d_p = np.abs(p_pub - p_re)
    both_nan_p = np.isnan(p_pub) & np.isnan(p_re)
    x["same_p"] = (d_p <= tol) | both_nan_p
    x["match"] = x["same_action"] & x["same_action_sens"] & x["same_p"]
    n_differ = int((~x["match"]).sum())

    # What it earned, on settled slots
    out = outcome(area, step)
    y = shadow.merge(out, how="inner", on=["area", "delivery_ts"])
    buy_limit = meta.get("da_buy_limit")
    sell_limit = meta.get("da_sell_limit")
    y["filled"] = filled_action(y["action"], y["price_da"], buy_limit, sell_limit)
    y["filled_sens"] = filled_action(y["action_sens"], y["price_da"], buy_limit, sell_limit)
    y["pnl_lr"] = C.action_pnl(y["filled"], y["always_buy"], y["always_sell"])
    y["pnl_lr_sens"] = C.action_pnl(y["filled_sens"], y["always_buy"], y["always_sell"])

    tb = scores[scores["area"] == area].sort_values("knownby_ts")
    tb = tb.drop_duplicates("delivery_ts", keep="last")[["delivery_ts", "action_pnl"]]
    tb = tb.rename(columns={"action_pnl": "pnl_tb"})
    y = y.merge(tb, how="left", on="delivery_ts")

    # Only slots that trailing bias has scored too, so the three columns compare
    y = y[y["pnl_tb"].notna()]
    delivery_utc = y["delivery_ts"].dt.tz_convert("UTC")
    first_day = delivery_utc.min().date()
    last_day = delivery_utc.max().date()

    rows.append({"area": area,
                 "model": model_name,
                 "slots": len(x),
                 "differ": n_differ,
                 "from": first_day,
                 "to": last_day,
                 "pnl_lr": y["pnl_lr"].sum(),
                 "pnl_lr_sens": y["pnl_lr_sens"].sum(),
                 "pnl_tb": y["pnl_tb"].sum(),
                 "ideal": y["ideal"].sum()})

summary = pd.DataFrame(rows)
summary["lr_share"] = summary["pnl_lr"] / summary["ideal"]
summary["lr_sens_share"] = summary["pnl_lr_sens"] / summary["ideal"]
summary["tb_share"] = summary["pnl_tb"] / summary["ideal"]

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)
print(summary.round(2).to_string(index=False))

total = summary[["pnl_lr", "pnl_lr_sens", "pnl_tb", "ideal"]].sum()
print()
print(total.round(2).to_string())
