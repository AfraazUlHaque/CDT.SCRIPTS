import numpy as np
import pandas as pd
import torch
from pathlib import Path
from sklearn.neighbors import NearestNeighbors

INPUT = Path("data/processed/kerala_tn_features_mvp.csv")
OUT_DIR = Path("data/processed/graphs")
OUT_DIR.mkdir(parents=True, exist_ok=True)

GRAPH_PATH = OUT_DIR / "climate_graphs_weighted.pt"

FEATURE_COLS = [
    "rainfall", "tmax", "tmin", "temp_range", "temp_mean",
    "month_sin", "month_cos", "is_monsoon",
    "lat_norm", "lon_norm",
    "rain_lag_1", "rain_lag_3", "rain_lag_7",
    "rain_roll_mean_7",
]

TARGET_COLS = [
    "target_rainfall_t1",
    "target_rainfall_t3",
    "target_rainfall_t7",
]

K_NEIGHBORS = 4


def build_weighted_edges(coords, k=4):
    nbrs = NearestNeighbors(n_neighbors=k + 1).fit(coords)
    distances, indices = nbrs.kneighbors(coords)

    edges = []
    weights = []

    for src, neighbors in enumerate(indices):
        for n_idx, dst in enumerate(neighbors[1:]):
            dist = distances[src][n_idx + 1]

            weight = np.exp(-dist * 5)

            edges.append([src, dst])
            weights.append(weight)

            edges.append([dst, src])
            weights.append(weight)

    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    edge_weight = torch.tensor(weights, dtype=torch.float)

    return edge_index, edge_weight


def main():
    df = pd.read_csv(INPUT)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["date", "region", "lat", "lon"])

    first_date = df["date"].min()
    base = df[df["date"] == first_date].copy()
    base = base.sort_values(["region", "lat", "lon"]).reset_index(drop=True)

    coords = base[["lat_norm", "lon_norm"]].values

    edge_index, edge_weight = build_weighted_edges(coords, K_NEIGHBORS)

    print("Nodes per graph:", len(base))
    print("Edges:", edge_index.shape)
    print("Edge weights:", edge_weight.shape)

    graphs = []
    dates = sorted(df["date"].unique())

    for idx, date in enumerate(dates):
        day_df = df[df["date"] == date].copy()
        day_df = day_df.sort_values(["region", "lat", "lon"]).reset_index(drop=True)

        if len(day_df) != len(base):
            continue

        x = torch.tensor(day_df[FEATURE_COLS].values, dtype=torch.float)
        y = torch.tensor(day_df[TARGET_COLS].values, dtype=torch.float)

        meta = {
            "date": str(pd.to_datetime(date).date()),
            "regions": day_df["region"].tolist(),
            "lat": day_df["lat"].tolist(),
            "lon": day_df["lon"].tolist(),
        }

        graphs.append({
            "x": x,
            "edge_index": edge_index,
            "edge_weight": edge_weight,
            "y": y,
            "meta": meta,
        })

        if idx % 200 == 0:
            print(f"Processed {idx}/{len(dates)} dates")

    torch.save(
        {
            "graphs": graphs,
            "feature_cols": FEATURE_COLS,
            "target_cols": TARGET_COLS,
        },
        GRAPH_PATH
    )

    print("\nSaved:", GRAPH_PATH)
    print("Total graphs:", len(graphs))


if __name__ == "__main__":
    main()