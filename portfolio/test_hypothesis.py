"""
Hypothesis test: one zone, logistic regression vs Trailing Bias.
Flat script, step by step. Run from the repository root.
"""
import json
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
np.random.seed(123)

zone = "HR"
data = "data/processed"

# market time zone of the zone, from settings.json in the repository root
with open("settings.json") as f:
    settings = json.load(f)
tz = settings["zones"][zone]["tz"]
print(f"Zone {zone}, market time zone {tz}")

block = 7                 # days in one bootstrap block
n_boot = 10_000           # bootstrap repetitions
alpha = 0.05
min_days = 10 * block     # fewer days: no decision (ten one-week blocks)

# ---------------------------------------------------------------------------
# Step 1. Trailing Bias and Extractable Value per quarter-hour
# ---------------------------------------------------------------------------
tb = pd.read_parquet(f"{data}/results/scores.parquet",
                     columns=["delivery_ts", "knownby_ts", "area", "action_pnl", "ideal"])
tb = tb[tb["area"] == zone]
# a quarter-hour may be scored several times (passes): keep the latest
tb = tb.sort_values("knownby_ts").drop_duplicates("delivery_ts", keep="last")
tb = tb.rename(columns={"action_pnl": "pnl_tb", "ideal": "ev"})
print(f"Trailing Bias rows: {len(tb)}")

# ---------------------------------------------------------------------------
# Step 2. Logistic regression per quarter-hour
# ---------------------------------------------------------------------------
lr = pd.read_parquet(f"{data}/models/scores/logistic_regression_{zone}.parquet",
                     columns=["delivery_ts", "knownby_ts", "action_pnl", "action_sens_pnl"])
lr = lr.sort_values("knownby_ts").drop_duplicates("delivery_ts", keep="last")
lr = lr.rename(columns={"action_pnl": "pnl_lr", "action_sens_pnl": "pnl_lr_sens"})
print(f"Regression rows: {len(lr)}")

# ---------------------------------------------------------------------------
# Step 3. Common set: quarter-hours where every strategy has a decision
#         (NA dropped; 0 of the sensitive variant stays as profit 0)
# ---------------------------------------------------------------------------
qh = tb[["delivery_ts", "pnl_tb", "ev"]].merge(
    lr[["delivery_ts", "pnl_lr", "pnl_lr_sens"]], on="delivery_ts", how="inner")
qh = qh.dropna(subset=["pnl_tb", "ev", "pnl_lr", "pnl_lr_sens"]).reset_index(drop=True)
print(f"Common quarter-hours: {len(qh)}")

# ---------------------------------------------------------------------------
# Step 4. Daily sums by market delivery day of the zone
#         (delivery_ts is UTC; it is converted to the zone's market time)
# ---------------------------------------------------------------------------
qh["day"] = qh["delivery_ts"].dt.tz_convert(tz).dt.date
day = qh.groupby("day")[["pnl_tb", "pnl_lr", "pnl_lr_sens", "ev"]].sum()
n_days = len(day)
print(f"Days: {n_days}, {day.index.min()} .. {day.index.max()}")
if n_days < min_days:
    print(f"WARNING: fewer than {min_days} days - the numbers show the calculation, not a result.")

# ---------------------------------------------------------------------------
# Step 5. Choose the comparison
#         ("pnl_lr", "pnl_tb")       (2) always-trade vs (1) Trailing Bias
#         ("pnl_lr_sens", "pnl_tb")  (3) sensitive vs (1) Trailing Bias
#         ("pnl_lr_sens", "pnl_lr")  (3) sensitive vs (2) always-trade
# ---------------------------------------------------------------------------
model, ref = "pnl_lr", "pnl_tb"
print(f"\nComparison: {model} vs {ref}")

# ---------------------------------------------------------------------------
# Step 6. Normalised gain over the whole period
#         G = (sum P_model - sum P_ref) / sum EV
# ---------------------------------------------------------------------------
sum_model = day[model].sum()
sum_ref = day[ref].sum()
sum_ev = day["ev"].sum()
G = (sum_model - sum_ref) / sum_ev
print(f"sum model {sum_model:.1f}, sum reference {sum_ref:.1f}, sum EV {sum_ev:.1f}")
print(f"G = {G:.4f}")

# ---------------------------------------------------------------------------
# Step 7. Test A (as in Hagemann 2013): OLS of the daily difference on a
#         constant, Newey-West standard errors.
#         H0: mean d <= 0, H1: mean d > 0 (one-sided)
# ---------------------------------------------------------------------------
d = (day[model] - day[ref]).to_numpy(float)
lags = int(np.floor(4 * (n_days / 100) ** (2 / 9)))

# by hand, same result as statsmodels HAC
mean_d = d.mean()
u = d - mean_d
lags = int(np.floor(4 * (n_days / 100) ** (2 / 9)))
gamma = [np.sum(u[j:] * u[:n_days - j]) / n_days for j in range(lags + 1)]
S = gamma[0] + 2 * sum((1 - j / (lags + 1)) * gamma[j] for j in range(1, lags + 1))
se_d = np.sqrt(S / n_days)
t_d = mean_d / se_d
p_d = 1 - stats.norm.cdf(t_d)

print(f"Test A: mean daily d {mean_d:.1f} EUR, Newey-West SE {se_d:.1f} (lags {lags}), "
      f"t {t_d:.2f}, one-sided p {p_d:.3f}")

# ---------------------------------------------------------------------------
# Step 8. Test B: moving block bootstrap of days -> 95% interval for G
# ---------------------------------------------------------------------------
x = day[[model, ref, "ev"]].to_numpy(float)
b = min(block, n_days)
starts = np.arange(n_days - b + 1)
k = int(np.ceil(n_days / b))
g_boot = np.empty(n_boot)
for i in range(n_boot):
    chosen = np.random.choice(starts, k)
    idx = np.concatenate([np.arange(s, s + b) for s in chosen])[:n_days]
    s = x[idx].sum(axis=0)
    g_boot[i] = (s[0] - s[1]) / s[2]
g_lo, g_hi = np.quantile(g_boot, [alpha / 2, 1 - alpha / 2])
print(f"Test B: 95% interval for G [{g_lo:.4f}, {g_hi:.4f}]")

# ---------------------------------------------------------------------------
# Step 9. Decision: holds in the zone if the lower bound of the interval > 0
# ---------------------------------------------------------------------------
if n_days < min_days:
    print(f"Holds in the zone: not decided (fewer than {min_days} days)")
else:
    print(f"Holds in the zone: {'Yes' if g_lo > 0 else 'No'}")
