"""
Logistic regression: check a saved model on the matrix. PLACEHOLDER.
Uses models.logreg.decide — the same function the live forecast calls.
"""
from datetime import datetime, UTC

import src.benchmarks_core as C
from models.features import backtest_matrix, outcome
from models.logreg import decide
from models.model_utils import load_model
from models.actions import filled_action

model_name = "logreg_AT_v1"
start = datetime(2026, 1, 1, tzinfo=UTC)
end = datetime(2026, 11, 30, 23, 45, tzinfo=UTC)

meta, scaler, model = load_model(model_name)
areas = meta["areas"]
step = meta["step"]
n_lags = meta["n_lags"]
sensitivity = meta["sensitivity"]
da_buy_limit = meta["da_buy_limit"]
da_sell_limit = meta["da_sell_limit"]

m = backtest_matrix(areas, start, end, n_lags, step)
x = decide(m, model, meta["features"], sensitivity=sensitivity)
out = outcome(areas, step)
x = x.merge(out, how="left", on=["area", "delivery_ts"])

x["action_filled"] = filled_action(x["action"], x["price_da"], da_buy_limit, da_sell_limit)
x["action_pnl"] = C.action_pnl(x["action_filled"], x["always_buy"], x["always_sell"])

x['year'] = x['delivery_ts'].dt.year
x['month'] = x['delivery_ts'].dt.month
print(x.groupby(["area", "year", "month"])[["action_pnl", "ideal", "devil"]].sum())
