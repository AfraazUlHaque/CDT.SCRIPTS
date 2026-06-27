import pandas as pd
import numpy as np
from pathlib import Path

INPUT = Path("data/processed/kerala_tn_climate_2015_2025.csv")
OUTPUT = Path("data/processed/kerala_tn_clean.csv")

df = pd.read_csv(INPUT)

print("=" * 60)
print("INITIAL DATASET")
print("=" * 60)
print(df.shape)

df["date"] = pd.to_datetime(df["date"])

# ------------------------------------------------
# Remove duplicate rows
# ------------------------------------------------

duplicates = df.duplicated().sum()
print(f"Duplicate Rows : {duplicates}")

df = df.drop_duplicates()

# ------------------------------------------------
# Missing Values
# ------------------------------------------------

print("\nMissing Values")
print(df.isna().sum())

# ------------------------------------------------
# Replace IMD Missing Values
# ------------------------------------------------

df.replace(-999, np.nan, inplace=True)
df.replace(99.9, np.nan, inplace=True)

# ------------------------------------------------
# Rainfall Cleaning
# ------------------------------------------------

df.loc[df["rainfall"] < 0, "rainfall"] = np.nan
df.loc[df["rainfall"] > 1500, "rainfall"] = np.nan

# ------------------------------------------------
# Temperature Cleaning
# ------------------------------------------------

df.loc[df["tmax"] > 60, "tmax"] = np.nan
df.loc[df["tmax"] < -10, "tmax"] = np.nan

df.loc[df["tmin"] > 50, "tmin"] = np.nan
df.loc[df["tmin"] < -20, "tmin"] = np.nan

# Tmax should always exceed Tmin
wrong = df["tmax"] < df["tmin"]
print(f"\nRows where Tmax < Tmin : {wrong.sum()}")

df.loc[wrong, ["tmax", "tmin"]] = np.nan

# ------------------------------------------------
# Interpolation
# ------------------------------------------------

group_cols = ["region", "lat", "lon"]

for col in ["rainfall", "tmax", "tmin"]:

    df[col] = (
        df.groupby(group_cols)[col]
        .transform(
            lambda x:
            x.interpolate(limit_direction="both")
        )
    )

# ------------------------------------------------
# Remove remaining NaNs
# ------------------------------------------------

before = len(df)

df = df.dropna()

after = len(df)

print(f"\nRows removed : {before-after}")

# ------------------------------------------------
# Date Sorting
# ------------------------------------------------

df = df.sort_values(
    ["region", "lat", "lon", "date"]
)

# ------------------------------------------------
# Final Save
# ------------------------------------------------

df.to_csv(OUTPUT, index=False)

print("=" * 60)
print("FINAL DATASET")
print("=" * 60)

print(df.shape)

print(df.head())

print("\n" + "="*60)
print("RAINFALL ANALYSIS")
print("="*60)

print(df["rainfall"].describe())

print("\nUnique Regions")
print(df["region"].value_counts())

print("\nUnique Latitudes")
print(df.groupby("region")["lat"].nunique())

print("\nUnique Longitudes")
print(df.groupby("region")["lon"].nunique())

print("\nSample Records")
print(df.head(20))

print("\nSaved :", OUTPUT)