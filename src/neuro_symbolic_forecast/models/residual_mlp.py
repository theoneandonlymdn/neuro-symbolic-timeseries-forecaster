from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Sequence, Dict, Any, Tuple, List

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

class ResidualDataset(Dataset):
    """
    Each record must contain:
      - "context_resampled"
      - "true_chunk"
      - "base_chunk" (decoded from tree-predicted symbol)
    Inputs X = concat(context_resampled, base_chunk), Target Y = true_chunk - base_chunk.
    """
    def __init__(self, records: Sequence[Dict[str, Any]]):
        X, Y = [], []
        for r in records:
            ctx = np.asarray(r["context_resampled"], dtype=np.float32).reshape(-1)
            y_t = np.asarray(r["true_chunk"], dtype=np.float32).reshape(-1)
            y_p = np.asarray(r["base_chunk"], dtype=np.float32).reshape(-1)
            X.append(np.concatenate([ctx, y_p], axis=0))
            Y.append(y_t - y_p)
        self.X = np.stack(X, axis=0)
        self.Y = np.stack(Y, axis=0)

    def __len__(self): return self.X.shape[0]
    def __getitem__(self, i):
        return torch.from_numpy(self.X[i]).float(), torch.from_numpy(self.Y[i]).float()

@dataclass
class ResidualMLPConfig:
    hidden: Tuple[int, ...] = (256, 128)
    dropout: float = 0.1
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 64
    epochs: int = 100
    seed: int = 42
    device: str | None = None
    in_dim: int | None = None
    out_dim: int | None = None

class ResidualMLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden=(256, 128), dropout=0.1):
        super().__init__()
        layers = []
        last = in_dim
        for h in hidden:
            layers += [nn.Linear(last, h), nn.ReLU(), nn.Dropout(dropout)]
            last = h
        layers += [nn.Linear(last, out_dim)]
        self.net = nn.Sequential(*layers)
    def forward(self, x): return self.net(x)

def train_residual_mlp(
    records: Sequence[Dict[str, Any]],
    cfg: ResidualMLPConfig,
    val_ratio: float = 0.2,
    plot: bool = True,
) -> Tuple[ResidualMLP, Dict[str, List[float]]]:
    torch.manual_seed(cfg.seed); np.random.seed(cfg.seed)

    tr_recs, va_recs = train_test_split(records, test_size=val_ratio, random_state=cfg.seed)
    tr_ds, va_ds = ResidualDataset(tr_recs), ResidualDataset(va_recs)

    tr_dl = DataLoader(tr_ds, batch_size=cfg.batch_size, shuffle=True)
    va_dl = DataLoader(va_ds, batch_size=cfg.batch_size, shuffle=False)

    in_dim, out_dim = tr_ds.X.shape[1], tr_ds.Y.shape[1]
    cfg.in_dim = in_dim
    cfg.out_dim = out_dim

    model = ResidualMLP(cfg.in_dim, cfg.out_dim, hidden=cfg.hidden, dropout=cfg.dropout)

    device = cfg.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    loss_fn = nn.MSELoss()

    best_val = float("inf")
    best_state = None
    history = {"train": [], "val": []}

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        tr_loss = 0.0
        for xb, yb in tr_dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            opt.step()
            tr_loss += loss.item() * xb.size(0)
        tr_loss /= len(tr_ds)

        model.eval()
        va_loss = 0.0
        with torch.no_grad():
            for xb, yb in va_dl:
                xb, yb = xb.to(device), yb.to(device)
                pred = model(xb)
                va_loss += loss_fn(pred, yb).item() * xb.size(0)
        va_loss /= len(va_ds)

        history["train"].append(tr_loss)
        history["val"].append(va_loss)

        if va_loss < best_val:
            best_val = va_loss
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

        print(f"Epoch {epoch:03d} | train MSE={tr_loss:.6f} | val MSE={va_loss:.6f}")

    if best_state is not None:
        model.load_state_dict(best_state)

    if plot:
        plt.figure(figsize=(7,4))
        plt.plot(history["train"], label="Train")
        plt.plot(history["val"], label="Val")
        plt.title("Residual MLP Loss"); plt.xlabel("Epoch"); plt.ylabel("MSE")
        plt.legend(); plt.grid(True, alpha=0.25); plt.tight_layout(); plt.show()

    return model, history

def save_residual_mlp(model: ResidualMLP, cfg: ResidualMLPConfig, path: str):
    data = {
        "state_dict": model.state_dict(),
        "config": asdict(cfg),
    }
    torch.save(data, path)

def load_residual_model(path: str) -> ResidualMLP:
    data = torch.load(path, map_location="cpu")
    cfg = ResidualMLPConfig(**data["config"])

    model = ResidualMLP(
        in_dim=cfg.in_dim,
        out_dim=cfg.out_dim,
        hidden=cfg.hidden,
        dropout=cfg.dropout
    )
    model.load_state_dict(data["state_dict"])
    model.eval()
    return model, cfg


@torch.no_grad()
def predict_boost_for_record(model: ResidualMLP, record: Dict[str, Any], device: str | None = None) -> np.ndarray:
    """Return boosted forecast = base_chunk + residual(model([context, base]))."""
    ctx = np.asarray(record["context_resampled"], dtype=np.float32).reshape(-1)
    yp  = np.asarray(record["base_chunk"], dtype=np.float32).reshape(-1)
    x = np.concatenate([ctx, yp], axis=0)
    dev = device or next(model.parameters()).device
    model.eval()
    y_resid = model(torch.from_numpy(x).unsqueeze(0).to(dev)).cpu().numpy().squeeze(0)
    return (yp + y_resid).astype(np.float32)
