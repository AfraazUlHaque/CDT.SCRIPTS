import pandas as pd
import geopandas as gpd
from pathlib import Path

IN_DIR = Path("data/intermediate/streamed")
OUT_DIR = Path("data/intermediate/gis_masked")
OUT_DIR.mkdir(parents=True, exist_ok=True)

SHAPE_PATH = Path("data/shapefiles/geoBoundaries-IND-ADM1.shp")
TARGET_STATES = ["Kerala", "Tamil Nadu"]


def load_state_boundaries():
    states = gpd.read_file(SHAPE_PATH)

    if "shapeISO" not in states.columns:
        raise ValueError(f"shapeISO column not found. Columns: {states.columns}")

    states = states[states["shapeISO"].isin(["IN-KL", "IN-TN"])].copy()

    iso_to_region = {
        "IN-KL": "Kerala",
        "IN-TN": "Tamil Nadu"
    }

    states["region"] = states["shapeISO"].map(iso_to_region)

    states = states[["region", "geometry"]]
    states = states.to_crs("EPSG:4326")

    print("Loaded states:")
    print(states["region"].value_counts())

    return states

def apply_gis_mask(df, states):
    gdf = gpd.GeoDataFrame(
        df,
        geometry=gpd.points_from_xy(df["lon"], df["lat"]),
        crs="EPSG:4326"
    )

    masked = gpd.sjoin(
        gdf,
        states,
        how="inner",
        predicate="within"
    )

    masked = masked.drop(columns=["geometry", "index_right"])

    return pd.DataFrame(masked)


def mask_file(input_path, output_path, states):
    print(f"\nMasking: {input_path.name}")

    df = pd.read_parquet(input_path)

    print("Before:", df.shape)

    masked = apply_gis_mask(df, states)

    print("After:", masked.shape)

    if "region" in masked.columns:
        print(masked["region"].value_counts())

    print("Missing:")
    print(masked.isna().sum())

    masked.to_parquet(output_path, index=False)

    print("Saved:", output_path)


def main():
    print("=" * 70)
    print("02 GIS MASK STARTED")
    print("=" * 70)

    states = load_state_boundaries()

    for year in range(2015, 2026):
        print("\n" + "=" * 70)
        print(f"YEAR {year}")
        print("=" * 70)

        for var in ["rainfall", "tmax", "tmin"]:
            input_path = IN_DIR / f"{var}_bbox_{year}.parquet"
            output_path = OUT_DIR / f"{var}_gis_{year}.parquet"

            if not input_path.exists():
                print("Missing:", input_path)
                continue

            mask_file(input_path, output_path, states)

    print("\nDONE: GIS masked files saved to data/intermediate/gis_masked")


if __name__ == "__main__":
    main()