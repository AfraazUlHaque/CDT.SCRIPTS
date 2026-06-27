import pandas as pd
from pathlib import Path

INPUT = Path("data/processed/kerala_tn_climate_gis_2015_2025.csv")
REPORT = Path("data/processed/validation_report.txt")

df = pd.read_csv(INPUT)
df["date"] = pd.to_datetime(df["date"])

lines = []

def log(x):
    print(x)
    lines.append(str(x))

log("=" * 70)
log("GIS CLEAN DATASET VALIDATION REPORT")
log("=" * 70)

log(f"\nShape: {df.shape}")

log("\nColumns:")
log(df.columns.tolist())

log("\nMissing values:")
log(df.isna().sum())

log("\nDuplicate rows:")
log(df.duplicated().sum())

log("\nDuplicate date-lat-lon-region:")
log(df.duplicated(subset=["date", "lat", "lon", "region"]).sum())

log("\nRegion counts:")
log(df["region"].value_counts())

log("\nUnique lat per region:")
log(df.groupby("region")["lat"].nunique())

log("\nUnique lon per region:")
log(df.groupby("region")["lon"].nunique())

log("\nDate range:")
log(f"{df['date'].min()} to {df['date'].max()}")

log("\nRainfall description:")
log(df["rainfall"].describe())

log("\nTmax description:")
log(df["tmax"].describe())

log("\nTmin description:")
log(df["tmin"].describe())

log("\nRainfall max rows:")
log(df.sort_values("rainfall", ascending=False).head(10))

REPORT.write_text("\n".join(lines), encoding="utf-8")

print("\nSaved report:", REPORT)