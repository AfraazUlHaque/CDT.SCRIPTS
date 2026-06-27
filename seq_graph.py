import torch
from pathlib import Path

GRAPH_PATH = Path("data/processed/graphs/climate_graphs_weighted.pt")
OUT_PATH = Path("data/processed/graphs/climate_sequence_graphs.pt")

SEQ_LEN = 7

raw = torch.load(GRAPH_PATH, map_location="cpu")

graphs = raw["graphs"]
feature_cols = raw["feature_cols"]
target_cols = raw["target_cols"]

sequence_graphs = []

for i in range(SEQ_LEN, len(graphs)):
    past_graphs = graphs[i - SEQ_LEN:i]
    target_graph = graphs[i]

    x_seq = torch.stack([g["x"] for g in past_graphs], dim=0)

    sequence_graphs.append({
        "x_seq": x_seq,                       # [7, nodes, features]
        "edge_index": target_graph["edge_index"],
        "edge_weight": target_graph["edge_weight"],
        "y": target_graph["y"],               # [nodes, 3]
        "meta": target_graph["meta"],
    })

    if i % 200 == 0:
        print(f"Processed {i}/{len(graphs)}")

torch.save(
    {
        "graphs": sequence_graphs,
        "feature_cols": feature_cols,
        "target_cols": target_cols,
        "seq_len": SEQ_LEN,
    },
    OUT_PATH
)

print("Saved:", OUT_PATH)
print("Total sequence graphs:", len(sequence_graphs))
print("Input shape example:", sequence_graphs[0]["x_seq"].shape)