import numpy as np
import pandas as pd
from pathlib import Path

RAW_DIR = Path("data/raw")
OUT_DIR = Path("data/intermediate/streamed")
OUT_DIR.mkdir(parents=True, exist_ok=True)

RAIN_DIR = RAW_DIR / "rainfall"
TMAX_DIR = RAW_DIR / "tmax"
TMIN_DIR = RAW_DIR / "tmin"

RAIN_ROWS = 129
RAIN_COLS = 135

TEMP_ROWS = 31
TEMP_COLS = 31

RAIN_LAT = np.arange(6.5, 38.75, 0.25)
RAIN_LON = np.arange(66.5, 100.25, 0.25)

TEMP_LAT = np.arange(7.5, 38.5, 1.0)
TEMP_LON = np.arange(67.5, 98.5, 1.0)

BBOX = {
    "lat_min": 7.0,
    "lat_max": 14.5,
    "lon_min": 73.5,
    "lon_max": 81.5,
}


def is_leap(year):
    return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)


def find_file(folder, patterns):
    for pattern in patterns:
        files = list(folder.glob(pattern))
        if files:
            return files[0]
    return None


def get_year_dates(year):
    days = 366 if is_leap(year) else 365
    return pd.date_range(f"{year}-01-01", periods=days)


def bbox_indices(lats, lons):
    lat_idx = np.where(
        (lats >= BBOX["lat_min"]) &
        (lats <= BBOX["lat_max"])
    )[0]

    lon_idx = np.where(
        (lons >= BBOX["lon_min"]) &
        (lons <= BBOX["lon_max"])
    )[0]

    return lat_idx, lon_idx


def read_year_array(file_path, year, rows, cols):
    days = 366 if is_leap(year) else 365
    arr = np.fromfile(file_path, dtype=np.float32)

    expected = days * rows * cols

    print(f"Reading: {file_path.name}")
    print("Values:", arr.size, "Expected:", expected)

    if arr.size != expected:
        raise ValueError(
            f"Size mismatch in {file_path}. Got {arr.size}, expected {expected}"
        )

    arr = arr.reshape(days, rows, cols)
    arr = arr[:, ::-1, :]

    return arr


def extract_bbox_daily(arr, dates, lats, lons, lat_idx, lon_idx, value_col, missing_type):
    records = []

    for d_idx, date in enumerate(dates):
        grid = arr[d_idx]

        for i in lat_idx:
            lat = lats[i]

            for j in lon_idx:
                lon = lons[j]
                val = grid[i, j]

                if missing_type == "rain":
                    if val == -999 or val < 0 or val > 1500:
                        val = np.nan

                elif missing_type == "temp":
                    if val == 99.9 or val > 60 or val < -20:
                        val = np.nan

                records.append([
                    date,
                    round(float(lat), 3),
                    round(float(lon), 3),
                    float(val) if not np.isnan(val) else np.nan
                ])

    return pd.DataFrame(
        records,
        columns=["date", "lat", "lon", value_col]
    )


def process_rainfall(year):
    file_path = find_file(
        RAIN_DIR,
        [
            f"Rainfall_ind{year}_rfp25.grd",
            f"Rainfall_ind{year}_rfp25.GRD",
            f"*{year}*rfp25*.grd",
            f"*{year}*rfp25*.GRD",
        ]
    )

    if file_path is None:
        print(f"Rainfall missing for {year}")
        return

    lats = RAIN_LAT[::-1]
    lons = RAIN_LON

    lat_idx, lon_idx = bbox_indices(lats, lons)

    arr = read_year_array(
        file_path,
        year,
        RAIN_ROWS,
        RAIN_COLS
    )

    dates = get_year_dates(year)

    df = extract_bbox_daily(
        arr,
        dates,
        lats,
        lons,
        lat_idx,
        lon_idx,
        "rainfall",
        "rain"
    )

    out_path = OUT_DIR / f"rainfall_bbox_{year}.parquet"
    df.to_parquet(out_path, index=False)

    print("Saved:", out_path)
    print(df.shape)
    print(df.isna().sum())


def process_temperature(year, folder, value_col):
    patterns = []

    if value_col == "tmax":
        patterns = [
            f"Maxtemp_MaxT_{year}.GRD",
            f"Maxtemp_MaxT_{year}.grd",
            f"*MaxT*{year}*.GRD",
            f"*MaxT*{year}*.grd",
            f"*{year}*.GRD",
            f"*{year}*.grd",
        ]

    elif value_col == "tmin":
        patterns = [
            f"Mintemp_MinT_{year}.GRD",
            f"Mintemp_MinT_{year}.grd",
            f"*MinT*{year}*.GRD",
            f"*MinT*{year}*.grd",
            f"*{year}*.GRD",
            f"*{year}*.grd",
        ]

    file_path = find_file(folder, patterns)

    if file_path is None:
        print(f"{value_col} missing for {year}")
        return

    lats = TEMP_LAT[::-1]
    lons = TEMP_LON

    lat_idx, lon_idx = bbox_indices(lats, lons)

    arr = read_year_array(
        file_path,
        year,
        TEMP_ROWS,
        TEMP_COLS
    )

    dates = get_year_dates(year)

    df = extract_bbox_daily(
        arr,
        dates,
        lats,
        lons,
        lat_idx,
        lon_idx,
        value_col,
        "temp"
    )

    out_path = OUT_DIR / f"{value_col}_bbox_{year}.parquet"
    df.to_parquet(out_path, index=False)

    print("Saved:", out_path)
    print(df.shape)
    print(df.isna().sum())


def main():
    print("=" * 70)
    print("01 STREAM READER STARTED")
    print("=" * 70)

    for year in range(2015, 2026):
        print("\n" + "=" * 70)
        print(f"YEAR {year}")
        print("=" * 70)

        process_rainfall(year)
        process_temperature(year, TMAX_DIR, "tmax")
        process_temperature(year, TMIN_DIR, "tmin")

    print("\nDONE: Streamed bbox files saved to data/intermediate/streamed")


if __name__ == "__main__":
    main()