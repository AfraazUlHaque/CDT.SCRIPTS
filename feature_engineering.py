import numpy as np
import pandas as pd
from pathlib import Path

INPUT = Path("data/processed/kerala_tn_climate_gis_clean.csv")
OUTPUT = Path("data/processed/kerala_tn_features_mvp.csv")

df = pd.read_csv(INPUT)
df["date"] = pd.to_datetime(df["date"])

df = df.sort_values(["region", "lat", "lon", "date"])

group_cols = ["region", "lat", "lon"]

# -----------------------------
# Basic features
# -----------------------------

df["rainfall"] = df["rainfall"].clip(lower=0)

df["temp_range"] = df["tmax"] - df["tmin"]
df["temp_mean"] = (df["tmax"] + df["tmin"]) / 2

# -----------------------------
# Time features
# -----------------------------

df["month"] = df["date"].dt.month
df["dayofyear"] = df["date"].dt.dayofyear

df["is_monsoon"] = df["month"].isin([6, 7, 8, 9]).astype(int)

df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

# -----------------------------
# Spatial features
# -----------------------------

df["lat_norm"] = (df["lat"] - df["lat"].min()) / (df["lat"].max() - df["lat"].min())
df["lon_norm"] = (df["lon"] - df["lon"].min()) / (df["lon"].max() - df["lon"].min())

# -----------------------------
# Lag features
# -----------------------------

for lag in [1, 3, 7]:
    df[f"rain_lag_{lag}"] = df.groupby(group_cols)["rainfall"].shift(lag)

# -----------------------------
# Rolling feature
# -----------------------------

df["rain_roll_mean_7"] = (
    df.groupby(group_cols)["rainfall"]
    .transform(lambda x: x.shift(1).rolling(7).mean())
)

# -----------------------------
# Forecast targets
# -----------------------------

df["target_rainfall_t1"] = df.groupby(group_cols)["rainfall"].shift(-1)
df["target_rainfall_t3"] = df.groupby(group_cols)["rainfall"].shift(-3)
df["target_rainfall_t7"] = df.groupby(group_cols)["rainfall"].shift(-7)

# -----------------------------
# Risk labels for dashboard
# -----------------------------

df["flood_risk_label"] = (
    (df["target_rainfall_t1"] >= 100) |
    (df["target_rainfall_t3"] >= 150) |
    (df["target_rainfall_t7"] >= 200)
).astype(int)

df["drought_risk_label"] = (
    (df["rain_roll_mean_7"] < 2) &
    (df["tmax"] >= 35)
).astype(int)

# -----------------------------
# Final cleanup
# -----------------------------

before = len(df)
df = df.dropna().reset_index(drop=True)
after = len(df)

print("Rows removed:", before - after)

df.to_csv(OUTPUT, index=False)

print("Saved:", OUTPUT)
print("Shape:", df.shape)
print(df.head())
print(df.columns.tolist())