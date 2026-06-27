import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

DATA_PATH = Path("data/processed/kerala_tn_features_mvp.csv")

OUT_METRICS = Path("outputs/metrics")
OUT_PREDS = Path("outputs/predictions")
OUT_MODELS = Path("models")

OUT_METRICS.mkdir(parents=True, exist_ok=True)
OUT_PREDS.mkdir(parents=True, exist_ok=True)
OUT_MODELS.mkdir(parents=True, exist_ok=True)

FEATURE_COLS = [
    "rainfall",
    "tmax",
    "tmin",
    "temp_range",
    "temp_mean",
    "month_sin",
    "month_cos",
    "is_monsoon",
    "lat_norm",
    "lon_norm",
    "rain_lag_1",
    "rain_lag_3",
    "rain_lag_7",
    "rain_roll_mean_7",
]

TARGETS = {
    "t1": "target_rainfall_t1",
    "t3": "target_rainfall_t3",
    "t7": "target_rainfall_t7",
}

MAX_TRAIN_ROWS = 200_000


def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def skill_score(y_true, y_pred, baseline_pred):
    model_rmse = rmse(y_true, y_pred)
    base_rmse = rmse(y_true, baseline_pred)

    if base_rmse == 0:
        return 0.0

    return float(1 - (model_rmse / base_rmse))


df = pd.read_csv(DATA_PATH)
df["date"] = pd.to_datetime(df["date"])

train_df = df[df["date"].dt.year <= 2022].copy()
test_df = df[df["date"].dt.year >= 2024].copy()

if len(train_df) > MAX_TRAIN_ROWS:
    train_df = train_df.sample(MAX_TRAIN_ROWS, random_state=42)

print("Train:", train_df.shape)
print("Test:", test_df.shape)

metrics = {}
pred_df = test_df[["date", "region", "lat", "lon", "rainfall", "tmax", "tmin"]].copy()

for horizon, target_col in TARGETS.items():
    print("\nTraining light baseline for:", horizon)

    X_train = train_df[FEATURE_COLS]
    y_train = train_df[target_col]

    X_test = test_df[FEATURE_COLS]
    y_test = test_df[target_col]

    model = ExtraTreesRegressor(
        n_estimators=30,
        max_depth=12,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=1
    )

    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    persistence = test_df["rainfall"].values

    metrics[horizon] = {
        "mae": float(mean_absolute_error(y_test, preds)),
        "rmse": rmse(y_test, preds),
        "r2": float(r2_score(y_test, preds)),
        "skill_score_vs_persistence": skill_score(y_test.values, preds, persistence)
    }

    print(metrics[horizon])

    pred_df[f"actual_{horizon}"] = y_test.values
    pred_df[f"predicted_{horizon}"] = preds

    joblib.dump(model, OUT_MODELS / f"baseline_extratrees_{horizon}.pkl")

pred_df["flood_risk_index"] = np.clip(
    pred_df["predicted_t1"] * 0.5
    + pred_df["predicted_t3"] * 0.3
    + pred_df["predicted_t7"] * 0.2,
    0,
    100
)

pred_df["drought_risk_index"] = np.clip(
    100
    - pred_df["predicted_t7"] * 8
    + np.maximum(0, pred_df["tmax"] - 35) * 8,
    0,
    100
)

pred_df.to_csv(OUT_PREDS / "baseline_predictions.csv", index=False)

with open(OUT_METRICS / "baseline_metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

print("\nSaved predictions and metrics.")