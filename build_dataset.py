import numpy as np
import pandas as pd
from pathlib import Path

RAIN_DIR = Path("data/raw/rainfall")
TMAX_DIR = Path("data/raw/tmax")
TMIN_DIR = Path("data/raw/tmin")

OUT_DIR = Path("data/processed")
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_FILE = OUT_DIR / "kerala_tn_climate_2015_2025.csv"

RAIN_LAT = np.arange(6.5, 38.75, 0.25)
RAIN_LON = np.arange(66.5, 100.25, 0.25)

TEMP_LAT = np.arange(7.5, 38.5, 1.0)
TEMP_LON = np.arange(67.5, 98.5, 1.0)

REGION_BOUNDS = {
    "Kerala": {
        "lat_min": 8.0,
        "lat_max": 13.0,
        "lon_min": 74.0,
        "lon_max": 77.8,
    },
    "Tamil Nadu": {
        "lat_min": 8.0,
        "lat_max": 13.8,
        "lon_min": 77.0,
        "lon_max": 80.5,
    },
}


def is_leap(year):
    return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)


def get_region(lat, lon):
    for region, b in REGION_BOUNDS.items():
        if (
            b["lat_min"] <= lat <= b["lat_max"]
            and b["lon_min"] <= lon <= b["lon_max"]
        ):
            return region
    return None


def read_rainfall(file_path, year):
    days = 366 if is_leap(year) else 365

    data = np.fromfile(file_path, dtype=np.float32)

    expected = days * 129 * 135

    print(f"\nRainfall file: {file_path.name}")
    print("Raw values:", data.size)
    print("Expected:", expected)

    if data.size != expected:
        raise ValueError(
            f"Rainfall size mismatch for {file_path}. Got {data.size}, expected {expected}"
        )

    data = data.reshape(days, 129, 135)

    data[data == -999] = np.nan
    data[data < 0] = np.nan
    data[data > 1500] = np.nan

    data = data[:, ::-1, :]

    print("Rainfall shape:", data.shape)
    print("Rainfall min:", np.nanmin(data))
    print("Rainfall max:", np.nanmax(data))
    print("Rainfall NaN:", np.isnan(data).sum())

    return data


def read_temperature(file_path, year):
    days = 366 if is_leap(year) else 365

    data = np.fromfile(file_path, dtype=np.float32)

    expected = days * 31 * 31

    print(f"\nTemperature file: {file_path.name}")
    print("Raw values:", data.size)
    print("Expected:", expected)

    if data.size != expected:
        raise ValueError(
            f"Temperature size mismatch for {file_path}. Got {data.size}, expected {expected}"
        )

    data = data.reshape(days, 31, 31)

    data[data == 99.9] = np.nan
    data[data > 60] = np.nan
    data[data < -20] = np.nan

    data = data[:, ::-1, :]

    print("Temperature shape:", data.shape)
    print("Temperature min:", np.nanmin(data))
    print("Temperature max:", np.nanmax(data))
    print("Temperature NaN:", np.isnan(data).sum())

    return data


def extract_rainfall_df(data, year):
    dates = pd.date_range(f"{year}-01-01", periods=data.shape[0])

    records = []

    lats = RAIN_LAT[::-1]
    lons = RAIN_LON

    region_counter = {
        "Kerala": 0,
        "Tamil Nadu": 0,
    }

    nan_counter = {
        "Kerala": 0,
        "Tamil Nadu": 0,
    }

    for d_idx, date in enumerate(dates):
        for i, lat in enumerate(lats):
            for j, lon in enumerate(lons):
                region = get_region(lat, lon)

                if region is None:
                    continue

                val = data[d_idx, i, j]

                region_counter[region] += 1

                if np.isnan(val):
                    nan_counter[region] += 1

                records.append({
                    "date": date,
                    "lat": round(float(lat), 3),
                    "lon": round(float(lon), 3),
                    "region": region,
                    "rainfall": val,
                })

    df = pd.DataFrame(records)

    print("\nRainfall extracted rows:", len(df))
    print("Region rows:", region_counter)
    print("Region NaNs:", nan_counter)
    print("Rainfall missing %:", df["rainfall"].isna().mean() * 100)

    return df


def extract_temperature_df(data, year, col_name):
    dates = pd.date_range(f"{year}-01-01", periods=data.shape[0])

    records = []

    lats = TEMP_LAT[::-1]
    lons = TEMP_LON

    for d_idx, date in enumerate(dates):
        for i, lat in enumerate(lats):
            for j, lon in enumerate(lons):
                region = get_region(lat, lon)

                if region is None:
                    continue

                records.append({
                    "date": date,
                    "lat": round(float(lat), 3),
                    "lon": round(float(lon), 3),
                    "region": region,
                    col_name: data[d_idx, i, j],
                })

    df = pd.DataFrame(records)

    print(f"\n{col_name} extracted rows:", len(df))
    print(df.isna().sum())

    return df


def find_file(folder, patterns):
    for pattern in patterns:
        files = list(folder.glob(pattern))
        if files:
            return files[0]
    return None


def find_rain_file(year):
    return find_file(
        RAIN_DIR,
        [
            f"Rainfall_ind{year}_rfp25.grd",
            f"Rainfall_ind{year}_rfp25.GRD",
            f"*{year}*rfp25*.grd",
            f"*{year}*rfp25*.GRD",
        ],
    )


def find_tmax_file(year):
    return find_file(
        TMAX_DIR,
        [
            f"Maxtemp_MaxT_{year}.GRD",
            f"Maxtemp_MaxT_{year}.grd",
            f"*MaxT*{year}*.GRD",
            f"*MaxT*{year}*.grd",
            f"*{year}*.GRD",
            f"*{year}*.grd",
        ],
    )


def find_tmin_file(year):
    return find_file(
        TMIN_DIR,
        [
            f"Mintemp_MinT_{year}.GRD",
            f"Mintemp_MinT_{year}.grd",
            f"*MinT*{year}*.GRD",
            f"*MinT*{year}*.grd",
            f"*{year}*.GRD",
            f"*{year}*.grd",
        ],
    )


all_years = []

for year in range(2015, 2026):
    print("\n" + "=" * 70)
    print(f"PROCESSING YEAR {year}")
    print("=" * 70)

    rain_file = find_rain_file(year)
    tmax_file = find_tmax_file(year)
    tmin_file = find_tmin_file(year)

    print("Rain file:", rain_file)
    print("Tmax file:", tmax_file)
    print("Tmin file:", tmin_file)

    if rain_file is None:
        print(f"Skipping {year}: rainfall file missing")
        continue

    rain_arr = read_rainfall(rain_file, year)
    rain_df = extract_rainfall_df(rain_arr, year)

    merged = rain_df.copy()

    if tmax_file is not None:
        tmax_arr = read_temperature(tmax_file, year)
        tmax_df = extract_temperature_df(tmax_arr, year, "tmax")

        tmax_region = (
            tmax_df
            .groupby(["date", "region"], as_index=False)["tmax"]
            .mean()
        )

        merged = merged.merge(
            tmax_region,
            on=["date", "region"],
            how="left"
        )
    else:
        merged["tmax"] = np.nan

    if tmin_file is not None:
        tmin_arr = read_temperature(tmin_file, year)
        tmin_df = extract_temperature_df(tmin_arr, year, "tmin")

        tmin_region = (
            tmin_df
            .groupby(["date", "region"], as_index=False)["tmin"]
            .mean()
        )

        merged = merged.merge(
            tmin_region,
            on=["date", "region"],
            how="left"
        )
    else:
        merged["tmin"] = np.nan

    print("\nMerged yearly shape:", merged.shape)
    print("Merged missing values:")
    print(merged.isna().sum())

    all_years.append(merged)


if not all_years:
    raise RuntimeError("No yearly data was processed.")

final_df = pd.concat(all_years, ignore_index=True)

final_df["date"] = pd.to_datetime(final_df["date"])
final_df = final_df.sort_values(["region", "lat", "lon", "date"])

print("\n" + "=" * 70)
print("FINAL RAW MERGED DATASET")
print("=" * 70)
print("Shape:", final_df.shape)
print("\nMissing values:")
print(final_df.isna().sum())

print("\nRainfall NaN by region:")
print(
    final_df.groupby("region")["rainfall"]
    .apply(lambda x: x.isna().sum())
)

print("\nRainfall NaN percentage by region:")
print(
    final_df.groupby("region")["rainfall"]
    .apply(lambda x: x.isna().mean() * 100)
)

print("\nUnique lat count:")
print(final_df.groupby("region")["lat"].nunique())

print("\nUnique lon count:")
print(final_df.groupby("region")["lon"].nunique())

print("\nSample:")
print(final_df.head(20))

final_df.to_csv(OUT_FILE, index=False)

print("\nSaved:", OUT_FILE)