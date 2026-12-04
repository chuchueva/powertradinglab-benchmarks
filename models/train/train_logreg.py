"""
Logistic regression: train.
"""
from datetime import datetime, UTC

from models.features import CALENDAR_COLUMNS, backtest_matrix, lag_columns, outcome
from models.actions import to_action, filled_action
import src.benchmarks_core as C
import pandas as pd

import numpy as np
np.random.seed(123)

from sklearn.linear_model import LogisticRegression
from models.model_utils import save_model

model_name = "logreg_AT_v1"
print(f"Model {model_name} is training.")

train_price_max = 600
train_price_min = 0

da_buy_limit = 400
da_sell_limit = 0

areas = ["AT"]
n_lags = 3
step = "15min"
start = datetime(2025, 10, 1, tzinfo=UTC)
end = datetime(2026, 11, 30, 23, 45, tzinfo=UTC)

matrix = backtest_matrix(areas, start, end, n_lags, step)
out = outcome(areas, step)
dd = matrix.merge(out, how="left", on=["area", "delivery_ts"])

dd["spike"] = ((dd["price_da"] > train_price_max) | (dd["price_da"] < train_price_min) |
               (dd["price_im_buy"] > train_price_max) | (dd["price_im_sell"] < train_price_min))
dd["y"] = (dd["always_buy"] > dd["always_sell"]).astype(int)
features = lag_columns(n_lags) + CALENDAR_COLUMNS + ([f"area_{a}" for a in areas] if len(areas) > 1 else [])
dd = dd.dropna(subset=features + ["always_buy", "always_sell"]).reset_index(drop=True)

feature_list = [
'trail_bias',
      # 'trail_diff',
# 'price_da_d1_negative',
# 'price_da_d1_x_negative',
# 'event_picasso',
#       'event_picasso_x_trail_bias',
# 'always_buy_d1',
# 'price_da_d2_d1_diff',
      'price_da_d1',
# 'always_buy_d2',
#       'price_da_d2',
# 'always_buy_d3',
      'price_da_d3',
# 'price_da_d3_d2_diff',
# 'hour_utc',
      'hour_local',
# 'quarter_of_hour',
'weekday_local',
      # 'month_local',
      # 'is_weekend',
# 'is_holiday'
]
#  Shuffle
# idx  = list(dd.index)
# np.random.shuffle(idx)
# idx_train = idx[:int(len(idx) * 0.999)]
# idx_test = idx[int(len(idx) * 0.999):]

split = datetime(2026, 7, 1, tzinfo=UTC)
idx_train = list(dd.index[dd["delivery_ts"] < split])
idx_test = list(dd.index[dd["delivery_ts"] >= split])

# Full sets
dd_train = dd.loc[idx_train, feature_list].to_numpy(float)
y_train = dd.loc[idx_train, "y"].to_numpy(int)
dd_test = dd.loc[idx_test, feature_list].to_numpy(float)
y_test = dd.loc[idx_test, "y"].to_numpy(float)
buy_train = dd.loc[idx_train, "always_buy"].to_numpy(float)
sell_train = dd.loc[idx_train, "always_sell"].to_numpy(float)
buy_test = dd.loc[idx_test, "always_buy"].to_numpy(float)
sell_test = dd.loc[idx_test, "always_sell"].to_numpy(float)
price_da_test = dd.loc[idx_test, "price_da"].to_numpy(float)
price_da_train = dd.loc[idx_train, "price_da"].to_numpy(float)

# Remove spikes
train_rows = dd.loc[idx_train]
train_rows = train_rows[~train_rows["spike"]]
dd_train_clean = train_rows[feature_list].to_numpy(float)
y_train_clean = train_rows["y"].to_numpy(int)
buy_train_clean = train_rows["always_buy"].to_numpy(float)
sell_train_clean = train_rows["always_sell"].to_numpy(float)

tb_train = dd.loc[idx_train, "trail_bias"].to_numpy(float)
tb_test = dd.loc[idx_test, "trail_bias"].to_numpy(float)

# Train on cleaned from spikes
stake_train_percentile = 98
stake_train = np.abs(buy_train - sell_train)
stake_train = np.minimum(stake_train, np.percentile(stake_train, stake_train_percentile))
clf = LogisticRegression(max_iter=10000)
clf.fit(dd_train, y_train, sample_weight=stake_train)

# Output
y_model_train = clf.predict_proba(dd_train)[:,1]
y_model_test = clf.predict_proba(dd_test)[:,1]
y_model_train_int = (y_model_train > 0.5).astype(int)
y_model_test_int = (y_model_test > 0.5).astype(int)

# Assess
corr_train = (y_model_train_int == y_train).astype(int)
corr_test = (y_model_test_int == y_test).astype(int)
corr_tb_train = (tb_train == y_train).astype(int)
corr_tb_test = (tb_test == y_test).astype(int)

# PnL
action_train = to_action(y_model_train)
action_test = to_action(y_model_test)
tb_action_train = to_action(tb_train)
tb_action_test = to_action(tb_test)

# Already filtered
filled_train = filled_action(action_train, price_da_train, da_buy_limit, da_sell_limit)
pnl_train = C.action_pnl(filled_train, buy_train, sell_train)

filled_test = filled_action(action_test, price_da_test, da_buy_limit, da_sell_limit)
pnl_test = C.action_pnl(filled_test, buy_test, sell_test)

tb_filled_train = filled_action(tb_action_train, price_da_train, da_buy_limit, da_sell_limit)
pnl_tb_train = C.action_pnl(tb_filled_train, buy_train, sell_train)

filled_tb_test = filled_action(tb_action_test, price_da_test, da_buy_limit, da_sell_limit)
pnl_tb_test = C.action_pnl(filled_tb_test, buy_test, sell_test)

print(f'train_price_max {train_price_max}, train_price_min {train_price_min}, da_buy_limit {da_buy_limit}, da_sell_limit {da_sell_limit}')

print(f"Train {len(dd_train)} rows, match {np.mean(corr_train):.4f}, PnL {np.sum(pnl_train):.0f}, "
      f"TB PnL {np.sum(pnl_tb_train):.0f}, TB match {np.mean(corr_tb_train):.4f} \n"
      f"Test {len(dd_test)} rows, match {np.mean(corr_test):.4f}, PnL {np.sum(pnl_test):.0f}, "
      f"TB PnL {np.sum(pnl_tb_test):.0f}, TB match {np.mean(corr_tb_test):.4f}  \n")

for sens in np.arange(0.01, 0.2, 0.01):
      action_train_sens = to_action(y_model_train, sensitivity=sens)
      action_test_sens = to_action(y_model_test, sensitivity=sens)
      filled_train_sens = filled_action(action_train_sens, price_da_train, da_buy_limit, da_sell_limit)
      filled_test_sens = filled_action(action_test_sens, price_da_test, da_buy_limit, da_sell_limit)
      pnl_train_sens = C.action_pnl(filled_train_sens, buy_train, sell_train)
      pnl_test_sens = C.action_pnl(filled_test_sens, buy_test, sell_test)
      sh_train = (sum(action_train_sens.isin([-1,1])) / len(action_train_sens))
      sh_test = (sum(action_test_sens.isin([-1,1])) / len(action_test_sens))

      print(f"Sens {sens:.2f}, share train {sh_train:.2f}, share test {sh_test:.2f} "
            f"PnL train {np.sum(pnl_train_sens):.0f}, PnL test {np.sum(pnl_test_sens):.0f}")


coef = clf.coef_[0]
intercept = clf.intercept_[0]
std_train = dd.loc[idx_train, feature_list].std().to_numpy()
coef_table = pd.DataFrame({"feature": feature_list, "coef": coef, "std": std_train})
coef_table["coef_x_std"] = coef_table["coef"] * coef_table["std"]
coef_table["abs_effect"] = coef_table["coef_x_std"].abs()
coef_table = coef_table.sort_values("abs_effect", ascending=False)
print(intercept)
print(coef_table.to_string(index=False))

# Save model
coefficients = dict(zip(feature_list, clf.coef_[0].tolist()))
intercept = float(clf.intercept_[0])
meta = dict(areas=areas,
            step=step,
            da_buy_limit=da_buy_limit,
            da_sell_limit=da_sell_limit,
            train_price_max=train_price_max,
            train_price_min=train_price_min,
            n_lags=3,
            start=start,
            end=end,
            weights="stake = |always_buy - always_sell|",
            sensitivity=0.03,
            sensitivity_rule="drop approx 30% least confident on training")
save_model(model_name, feature_list, meta, coefficients={"intercept": intercept, "coefficients": coefficients})

n_spike_train = int(dd.loc[idx_train, "spike"].sum())
print(f"Num of spikes {n_spike_train}")

spike_train = dd.loc[idx_train, "spike"].to_numpy(bool)
print("Train TB on spikes", np.sum(pnl_tb_train[spike_train]), "TB on the rest", np.sum(pnl_tb_train[~spike_train]))
print("Train LR on spikes", np.sum(pnl_train[spike_train]), "LR on the rest", np.sum(pnl_train[~spike_train]))
spike_test = dd.loc[idx_test, "spike"].to_numpy(bool)
print("Test LR rest", np.sum(pnl_test[~spike_test]), "TB rest", np.sum(pnl_tb_test[~spike_test]))

spike_rows = dd.loc[idx_train].copy()
spike_rows["lr_action"] = filled_train
spike_rows["lr_pnl"] = pnl_train
spike_rows = spike_rows[spike_rows["spike"]]
spike_rows["spike_up"] = spike_rows["price_im_buy"] > train_price_max
by_side = spike_rows.groupby(["spike_up", "lr_action"])["lr_pnl"].agg(["size", "sum"])
print(by_side)

# spike = ((dd["price_da"] > train_price_max) | (dd["price_da"] < train_price_min) |
#          (dd["price_im_buy"] > train_price_max) | (dd["price_im_sell"] < train_price_min))
# dd["spike"] = spike.fillna(False).astype(bool)
# spike_rows = dd[dd["spike"]]

# cols = ["price_da", "price_im_buy", "price_im_sell"]
# q = [0.001, 0.005, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.995, 0.999]
# price_q = dd[cols].quantile(q)
# print(price_q.round(1))

# print(f"Always sell: train {np.sum(sell_train):.0f}, test {np.sum(sell_test):.0f}, "
#       f"stake train percentile {stake_train_percentile}")
