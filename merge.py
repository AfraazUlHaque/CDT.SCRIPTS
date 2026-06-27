import pandas as pd
import numpy as np
from pathlib import Path

GIS_DIR = Path("data/intermediate/gis_masked")
OUT_DIR = Path("data/processed")
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT = OUT_DIR / "kerala_tn_climate_gis_clean.csv"


def nearest_temp_value(row, temp_df, col):
    same_date = temp_df[temp_df["date"] == row["date"]]

    if same_date.empty:
        return np.nan

    dist = (
        (same_date["lat"] - row["lat"]) ** 2
        + (same_date["lon"] - row["lon"]) ** 2
    )

    idx = dist.idxmin()
    return same_date.loc[idx, col]


def process_year(year):
    print(f"\nProcessing {year}")

    rain = pd.read_parquet(GIS_DIR / f"rainfall_gis_{year}.parquet")
    tmax = pd.read_parquet(GIS_DIR / f"tmax_gis_{year}.parquet")
    tmin = pd.read_parquet(GIS_DIR / f"tmin_gis_{year}.parquet")

    rain["date"] = pd.to_datetime(rain["date"])
    tmax["date"] = pd.to_datetime(tmax["date"])
    tmin["date"] = pd.to_datetime(tmin["date"])

    rain = rain.dropna(subset=["rainfall"]).copy()

    # Clean ranges
    rain.loc[(rain["rainfall"] < 0) | (rain["rainfall"] > 1500), "rainfall"] = np.nan
    tmax.loc[(tmax["tmax"] < -10) | (tmax["tmax"] > 60), "tmax"] = np.nan
    tmin.loc[(tmin["tmin"] < -20) | (tmin["tmin"] > 50), "tmin"] = np.nan

    rain = rain.dropna(subset=["rainfall"])
    tmax = tmax.dropna(subset=["tmax"])
    tmin = tmin.dropna(subset=["tmin"])

    # Fast nearest mapping by date + region
    out_rows = []

    for (date, region), group in rain.groupby(["date", "region"]):
        tmax_sub = tmax[(tmax["date"] == date) & (tmax["region"] == region)]
        tmin_sub = tmin[(tmin["date"] == date) & (tmin["region"] == region)]

        group = group.copy()

        if not tmax_sub.empty:
            temp_points = tmax_sub[["lat", "lon", "tmax"]].to_numpy()
            vals = []

            for _, r in group.iterrows():
                d = (temp_points[:, 0] - r["lat"]) ** 2 + (temp_points[:, 1] - r["lon"]) ** 2
                vals.append(temp_points[np.argmin(d), 2])

            group["tmax"] = vals
        else:
            group["tmax"] = np.nan

        if not tmin_sub.empty:
            temp_points = tmin_sub[["lat", "lon", "tmin"]].to_numpy()
            vals = []

            for _, r in group.iterrows():
                d = (temp_points[:, 0] - r["lat"]) ** 2 + (temp_points[:, 1] - r["lon"]) ** 2
                vals.append(temp_points[np.argmin(d), 2])

            group["tmin"] = vals
        else:
            group["tmin"] = np.nan

        out_rows.append(group)

    merged = pd.concat(out_rows, ignore_index=True)

    wrong = merged["tmax"] < merged["tmin"]
    merged.loc[wrong, ["tmax", "tmin"]] = np.nan

    print(merged.shape)
    print(merged.isna().sum())

    return merged


all_years = []

for year in range(2015, 2026):
    all_years.append(process_year(year))

df = pd.concat(all_years, ignore_index=True)

df = df.sort_values(["region", "lat", "lon", "date"])

group_cols = ["region", "lat", "lon"]

for col in ["rainfall", "tmax", "tmin"]:
    df[col] = (
        df.groupby(group_cols)[col]
        .transform(lambda x: x.interpolate(limit_direction="both"))
    )

before = len(df)
df = df.dropna().reset_index(drop=True)
after = len(df)

print("\nRows removed after cleaning:", before - after)

df.to_csv(OUTPUT, index=False)

print("\nSaved:", OUTPUT)
print(df.head())
print(df.shape)
print(df.isna().sum())
print(df.groupby("region").size())