import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

DATA = Path("data/processed/kerala_tn_climate_gis_clean.csv")

OUT = Path("outputs/eda")
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA)

df["date"] = pd.to_datetime(df["date"])

print("="*70)
print("DATASET")
print("="*70)

print(df.shape)
print(df.head())

print("\nMissing")
print(df.isna().sum())

print("\nDuplicates")
print(df.duplicated().sum())

print("\nDescribe")
print(df.describe())

##################################################
# Rainfall Distribution
##################################################

plt.figure(figsize=(8,5))
plt.hist(df["rainfall"], bins=50)
plt.title("Rainfall Distribution")
plt.xlabel("Rainfall (mm)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig(OUT/"rainfall_distribution.png")
plt.close()

##################################################
# Tmax Distribution
##################################################

plt.figure(figsize=(8,5))
plt.hist(df["tmax"], bins=40)
plt.title("Maximum Temperature")
plt.tight_layout()
plt.savefig(OUT/"tmax_distribution.png")
plt.close()

##################################################
# Tmin Distribution
##################################################

plt.figure(figsize=(8,5))
plt.hist(df["tmin"], bins=40)
plt.title("Minimum Temperature")
plt.tight_layout()
plt.savefig(OUT/"tmin_distribution.png")
plt.close()

##################################################
# Monthly Rainfall
##################################################

monthly = (
    df.groupby(df.date.dt.month)["rainfall"]
    .mean()
)

plt.figure(figsize=(10,5))
monthly.plot(marker="o")
plt.grid()
plt.title("Average Monthly Rainfall")
plt.savefig(OUT/"monthly_rainfall.png")
plt.close()

##################################################
# Monthly Temperature
##################################################

monthly = (
    df.groupby(df.date.dt.month)["tmax"]
    .mean()
)

plt.figure(figsize=(10,5))
monthly.plot(marker="o")
plt.grid()
plt.title("Average Monthly Tmax")
plt.savefig(OUT/"monthly_tmax.png")
plt.close()

##################################################
# Region Comparison
##################################################

region = (
    df.groupby("region")
    [["rainfall","tmax","tmin"]]
    .mean()
)

print(region)

region.to_csv(
    OUT/"region_summary.csv"
)

##################################################
# Correlation
##################################################

corr = df[
    ["rainfall","tmax","tmin"]
].corr()

print(corr)

plt.figure(figsize=(5,5))
plt.imshow(corr)

plt.xticks(range(3),corr.columns)
plt.yticks(range(3),corr.columns)

for i in range(3):
    for j in range(3):
        plt.text(j,i,
                 round(corr.iloc[i,j],2),
                 ha="center")

plt.colorbar()

plt.tight_layout()
plt.savefig(
    OUT/"correlation.png"
)

plt.close()

##################################################
# Rainfall Trend
##################################################

daily = (
    df.groupby("date")
    ["rainfall"]
    .mean()
)

plt.figure(figsize=(12,5))
daily.plot()
plt.grid()

plt.title("Daily Rainfall Trend")

plt.savefig(
    OUT/"daily_rainfall.png"
)

plt.close()

##################################################
# Temperature Trend
##################################################

daily = (
    df.groupby("date")
    ["tmax"]
    .mean()
)

plt.figure(figsize=(12,5))
daily.plot()
plt.grid()

plt.title("Daily Tmax Trend")

plt.savefig(
    OUT/"daily_tmax.png"
)

plt.close()

print("="*70)
print("EDA COMPLETE")
print("="*70)