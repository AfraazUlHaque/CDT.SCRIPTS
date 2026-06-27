import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler

GRAPH_PATH = Path("data/processed/graphs/climate_sequence_graphs.pt")

OUT_MODELS = Path("models")
OUT_METRICS = Path("outputs/metrics")
OUT_PREDS = Path("outputs/predictions")

OUT_MODELS.mkdir(parents=True, exist_ok=True)
OUT_METRICS.mkdir(parents=True, exist_ok=True)
OUT_PREDS.mkdir(parents=True, exist_ok=True)

DEVICE = "cpu"
EPOCHS = 50
LR = 0.001
HIDDEN = 64
LSTM_HIDDEN = 64
DROPOUT = 0.15
PATIENCE = 8


class WeightedGCNLayer(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)

    def forward(self, x, edge_index, edge_weight):
        row, col = edge_index
        messages = x[col] * edge_weight.unsqueeze(1)

        agg = torch.zeros_like(x)
        agg.index_add_(0, row, messages)

        deg = torch.zeros(x.size(0), device=x.device)
        deg.index_add_(0, row, edge_weight)
        deg = deg.clamp(min=1e-6).unsqueeze(1)

        out = (x + agg) / (1 + deg)
        return self.linear(out)


class HybridLSTMGNN(nn.Module):
    def __init__(self, feature_dim, lstm_hidden, gnn_hidden, out_dim):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=feature_dim,
            hidden_size=lstm_hidden,
            batch_first=True
        )

        self.gcn1 = WeightedGCNLayer(lstm_hidden, gnn_hidden)
        self.gcn2 = WeightedGCNLayer(gnn_hidden, gnn_hidden)

        self.norm1 = nn.LayerNorm(gnn_hidden)
        self.norm2 = nn.LayerNorm(gnn_hidden)

        self.head = nn.Linear(gnn_hidden, out_dim)

    def forward(self, x_seq, edge_index, edge_weight):
        # x_seq: [seq_len, nodes, features]
        x_seq = x_seq.permute(1, 0, 2)  # [nodes, seq_len, features]

        _, (h, _) = self.lstm(x_seq)
        x = h[-1]  # [nodes, lstm_hidden]

        x = self.gcn1(x, edge_index, edge_weight)
        x = self.norm1(x)
        x = F.relu(x)
        x = F.dropout(x, p=DROPOUT, training=self.training)

        x = self.gcn2(x, edge_index, edge_weight)
        x = self.norm2(x)
        x = F.relu(x)

        return self.head(x)


def mae(y, p):
    return float(np.mean(np.abs(y - p)))


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def r2(y, p):
    ss_res = np.sum((y - p) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    return float(1 - ss_res / ss_tot)


def fit_scalers(train_graphs):
    x_all = torch.cat(
        [g["x_seq"].reshape(-1, g["x_seq"].shape[-1]) for g in train_graphs],
        dim=0
    ).numpy()

    y_all = torch.cat([g["y"] for g in train_graphs], dim=0).numpy()

    x_scaler = StandardScaler()
    y_scaler = StandardScaler()

    x_scaler.fit(x_all)
    y_scaler.fit(y_all)

    return x_scaler, y_scaler


def scale_graphs(graphs, x_scaler, y_scaler):
    scaled = []

    for g in graphs:
        seq_len, nodes, features = g["x_seq"].shape

        x_flat = g["x_seq"].reshape(-1, features).numpy()
        x_scaled = x_scaler.transform(x_flat)
        x_scaled = torch.tensor(
            x_scaled.reshape(seq_len, nodes, features),
            dtype=torch.float
        )

        y_scaled = y_scaler.transform(g["y"].numpy())

        scaled.append({
            "x_seq": x_scaled,
            "y": torch.tensor(y_scaled, dtype=torch.float),
            "edge_index": g["edge_index"],
            "edge_weight": g["edge_weight"],
            "meta": g["meta"],
        })

    return scaled


raw = torch.load(GRAPH_PATH, map_location="cpu")

graphs = raw["graphs"]
feature_cols = raw["feature_cols"]
target_cols = raw["target_cols"]

print("Sequence graphs:", len(graphs))
print("Features:", len(feature_cols))
print("Targets:", target_cols)

train_graphs_raw = graphs[:2913]
val_graphs_raw = graphs[2913:3278]
test_graphs_raw = graphs[3278:]

x_scaler, y_scaler = fit_scalers(train_graphs_raw)

joblib.dump(x_scaler, OUT_MODELS / "hybrid_x_scaler.pkl")
joblib.dump(y_scaler, OUT_MODELS / "hybrid_y_scaler.pkl")

train_graphs = scale_graphs(train_graphs_raw, x_scaler, y_scaler)
val_graphs = scale_graphs(val_graphs_raw, x_scaler, y_scaler)
test_graphs = scale_graphs(test_graphs_raw, x_scaler, y_scaler)

model = HybridLSTMGNN(
    feature_dim=len(feature_cols),
    lstm_hidden=LSTM_HIDDEN,
    gnn_hidden=HIDDEN,
    out_dim=len(target_cols)
).to(DEVICE)

optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
loss_fn = nn.SmoothL1Loss()

best_val = float("inf")
wait = 0

for epoch in range(1, EPOCHS + 1):
    model.train()
    train_losses = []

    for g in train_graphs:
        x_seq = g["x_seq"].to(DEVICE)
        y = g["y"].to(DEVICE)
        edge_index = g["edge_index"].to(DEVICE)
        edge_weight = g["edge_weight"].to(DEVICE)

        optimizer.zero_grad()
        pred = model(x_seq, edge_index, edge_weight)
        loss = loss_fn(pred, y)

        loss.backward()
        optimizer.step()

        train_losses.append(loss.item())

    model.eval()
    val_losses = []

    with torch.no_grad():
        for g in val_graphs:
            x_seq = g["x_seq"].to(DEVICE)
            y = g["y"].to(DEVICE)
            edge_index = g["edge_index"].to(DEVICE)
            edge_weight = g["edge_weight"].to(DEVICE)

            pred = model(x_seq, edge_index, edge_weight)
            val_losses.append(loss_fn(pred, y).item())

    train_loss = np.mean(train_losses)
    val_loss = np.mean(val_losses)

    print(f"Epoch {epoch:02d} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

    if val_loss < best_val:
        best_val = val_loss
        wait = 0
        torch.save(model.state_dict(), OUT_MODELS / "hybrid_lstm_gnn_best.pt")
    else:
        wait += 1

    if wait >= PATIENCE:
        print("Early stopping.")
        break


model.load_state_dict(
    torch.load(OUT_MODELS / "hybrid_lstm_gnn_best.pt", map_location=DEVICE)
)

model.eval()

actual_all = []
pred_all = []
rows = []

with torch.no_grad():
    for original_g, scaled_g in zip(test_graphs_raw, test_graphs):
        x_seq = scaled_g["x_seq"].to(DEVICE)
        edge_index = scaled_g["edge_index"].to(DEVICE)
        edge_weight = scaled_g["edge_weight"].to(DEVICE)

        pred_scaled = model(x_seq, edge_index, edge_weight).cpu().numpy()
        pred = y_scaler.inverse_transform(pred_scaled)
        pred = np.clip(pred, 0, None)

        actual = original_g["y"].numpy()

        actual_all.append(actual)
        pred_all.append(pred)

        meta = original_g["meta"]

        for i in range(pred.shape[0]):
            rows.append({
                "date": meta["date"],
                "region": meta["regions"][i],
                "lat": meta["lat"][i],
                "lon": meta["lon"][i],
                "actual_t1": actual[i, 0],
                "predicted_t1": pred[i, 0],
                "actual_t3": actual[i, 1],
                "predicted_t3": pred[i, 1],
                "actual_t7": actual[i, 2],
                "predicted_t7": pred[i, 2],
            })

actual_all = np.vstack(actual_all)
pred_all = np.vstack(pred_all)

metrics = {}

for i, h in enumerate(["t1", "t3", "t7"]):
    metrics[h] = {
        "mae": mae(actual_all[:, i], pred_all[:, i]),
        "rmse": rmse(actual_all[:, i], pred_all[:, i]),
        "r2": r2(actual_all[:, i], pred_all[:, i]),
    }

print("\nHybrid LSTM-GNN Metrics:")
print(metrics)

pred_df = pd.DataFrame(rows)

pred_df["flood_risk_index"] = np.clip(
    pred_df["predicted_t1"] * 0.5
    + pred_df["predicted_t3"] * 0.3
    + pred_df["predicted_t7"] * 0.2,
    0,
    100
)

pred_df["drought_risk_index"] = np.clip(
    100 - pred_df["predicted_t7"] * 8,
    0,
    100
)

pred_df.to_csv(OUT_PREDS / "hybrid_lstm_gnn_predictions.csv", index=False)

with open(OUT_METRICS / "hybrid_lstm_gnn_metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

print("\nSaved:")
print(OUT_MODELS / "hybrid_lstm_gnn_best.pt")
print(OUT_PREDS / "hybrid_lstm_gnn_predictions.csv")
print(OUT_METRICS / "hybrid_lstm_gnn_metrics.json")