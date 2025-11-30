from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Tuple, Optional, Dict, Any, Sequence
import os, json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, TensorDataset


@dataclass
class DataConfig:
    path: str                            
    column: str      
    smoothing_window: Optional[int] = None
    scaling: str = "standard"             # "standard" | "minmax" | "none"
    chunk_length: int
    stride: int                      # use chunk len for non overlapping chunks
    train_ratio: float = 0.7          
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    shuffle_within_split: bool = True
    seed: int = 42                  
    limit_rows: Optional[int] = None    


class Scaler:
    def __init__(self, kind: str = "standard"):
        self.kind = kind
        self.params: Dict[str, Any] = {}

    def fit(self, x: np.ndarray):
        if self.kind == "none":
            self.params = {}
        elif self.kind == "standard":
            self.params = {"mean": float(x.mean()), "std": float(x.std() + 1e-8)}
        elif self.kind == "minmax":
            self.params = {"min": float(x.min()), "max": float(x.max())}
        else:
            raise ValueError(f"Unknown scaling: {self.kind}")

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.kind == "none":
            return x
        if self.kind == "standard":
            return (x - self.params["mean"]) / self.params["std"]
        if self.kind == "minmax":
            denom = max(self.params["max"] - self.params["min"], 1e-8)
            return (x - self.params["min"]) / denom
        raise ValueError

    def inverse_transform(self, x: np.ndarray) -> np.ndarray:
        if self.kind == "none":
            return x
        if self.kind == "standard":
            return x * self.params["std"] + self.params["mean"]
        if self.kind == "minmax":
            return x * (self.params["max"] - self.params["min"]) + self.params["min"]
        raise ValueError

    def save(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump({"kind": self.kind, "params": self.params}, f)

    @classmethod
    def load(cls, path: str) -> "Scaler":
        with open(path, "r") as f:
            d = json.load(f)
        s = cls(d["kind"]); s.params = d["params"]; return s

# Base dataset

class BaseTimeSeriesData:
    """
    Subclasses implement load_raw() only.
    """
    def __init__(self, cfg: DataConfig, device: str = "cpu"):
        self.cfg = cfg
        self.device = device
        self.scaler = Scaler(cfg.scaling)

        # Filled after prepare
        self.series: np.ndarray | None = None
        self.train_idx: slice | None = None
        self.val_idx: slice | None = None
        self.test_idx: slice | None = None

    # override this in each dataset
    def load_raw(self) -> pd.DataFrame:
        raise NotImplementedError

    # ---- common pipeline ----
    def prepare(self) -> None:

        df = self.load_raw()
        if self.cfg.limit_rows:
            df = df.iloc[: self.cfg.limit_rows].copy()

        cols = [c.strip() for c in self.cfg.column.split(",")] if self.cfg.column else [df.columns[0]]
        df = df[cols].astype("float32")

        df = df.dropna(how="any")

        X = df.to_numpy()


        # optional smoothing
        if self.cfg.smoothing_window and self.cfg.smoothing_window > 1:
            X = pd.DataFrame(X).rolling(self.cfg.smoothing_window, min_periods=1, center=False).mean().to_numpy()

        T = len(X)
        n_train = int(T * self.cfg.train_ratio)
        n_val   = int(T * self.cfg.val_ratio)
        self.train_idx = slice(0, n_train)
        self.val_idx   = slice(n_train, n_train + n_val)
        self.test_idx  = slice(n_train + n_val, T)

        train_X = X[self.train_idx]
        self.scaler.fit(train_X)

        X_scaled = self.scaler.transform(X)

        self.series = X_scaled

    def _chunk(self, arr_2d: np.ndarray) -> np.ndarray:
        """
        non-overlap if stride == L; overlapping windows supported via stride.
        """
        L = self.cfg.chunk_length
        S = self.cfg.stride
        T, C = arr_2d.shape
        n = (T - L) // S + 1
        if n <= 0:
            return np.empty((0, C, L), dtype=np.float32)
        out = np.empty((n, C, L), dtype=np.float32)
        t = 0
        for i in range(n):
            out[i] = arr_2d[t:t+L].T
            t += S
        return out

    def make_splits(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        assert self.series is not None, "Call prepare() first."
        Xtr = self._chunk(self.series[self.train_idx])
        Xva = self._chunk(self.series[self.val_idx])
        Xte = self._chunk(self.series[self.test_idx])

        if self.cfg.shuffle_within_split:
            rng = np.random.default_rng(self.cfg.seed)
            for X in (Xtr, Xva, Xte):
                rng.shuffle(X, axis=0)
        return Xtr, Xva, Xte

    def make_dataloaders(self,
                         batch_size: int = 128,
                         drop_last: bool = True,
                         num_workers: int = 0) -> Tuple[DataLoader, DataLoader, DataLoader]:
        Xtr, Xva, Xte = self.make_splits()
        to_tensor = lambda x: torch.tensor(x, dtype=torch.float32)
        ds_tr = TensorDataset(to_tensor(Xtr))
        ds_va = TensorDataset(to_tensor(Xva))
        ds_te = TensorDataset(to_tensor(Xte))
        train_loader = DataLoader(ds_tr, batch_size=batch_size, shuffle=False, drop_last=drop_last, num_workers=num_workers)
        val_loader   = DataLoader(ds_va, batch_size=batch_size, shuffle=False, drop_last=False, num_workers=num_workers)
        test_loader  = DataLoader(ds_te, batch_size=batch_size, shuffle=False, drop_last=False, num_workers=num_workers)
        return train_loader, val_loader, test_loader

    def save_artifacts(self, dir_path: str):
        os.makedirs(dir_path, exist_ok=True)
        self.scaler.save(os.path.join(dir_path, "scaler.json"))
        with open(os.path.join(dir_path, "data_config.json"), "w") as f:
            json.dump(asdict(self.cfg), f, indent=2)

# Dataset-specific subclasses 

class TrafficVolumeData(BaseTimeSeriesData):
    """
    Metro Interstate Traffic Volume CSV
    """
    def load_raw(self) -> pd.DataFrame:
        df = pd.read_csv(self.cfg.path)
        return df

class EkgEegData(BaseTimeSeriesData):
    """
    Metro Interstate Traffic Volume CSV
    """
    def load_raw(self) -> pd.DataFrame:
        df = pd.read_csv(self.cfg.path)
        return df
    
class DatasetC(BaseTimeSeriesData):
    def load_raw(self) -> pd.DataFrame:
        raise NotImplementedError
