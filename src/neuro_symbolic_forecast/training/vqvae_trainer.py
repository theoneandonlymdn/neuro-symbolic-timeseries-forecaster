from __future__ import annotations
from typing import Dict, Optional, Iterable
import torch
from torch.utils.data import DataLoader
import numpy as np

from ..models import VQVAE_OneCodePerChunk

def _first_tensor(batch):
    if isinstance(batch, (list, tuple)):
        return batch[0]
    if isinstance(batch, dict):
        for k in ("x", "inputs", "signal", "data"):
            if k in batch:
                return batch[k]
        return next(iter(batch.values()))
    return batch

class EarlyStopping:
    def __init__(self, patience=50, delta=1e-4):
        self.patience = patience
        self.delta = delta
        self.best = np.inf
        self.count = 0
        self.stop = False

    def step(self, val):
        improved = val < (self.best - self.delta)
        if improved:
            self.best = val
            self.count = 0
        else:
            self.count += 1
            if self.count >= self.patience:
                self.stop = True
        return improved

@torch.no_grad()
def kmeans_init_codebook(model: VQVAE_OneCodePerChunk,
                         train_loader: DataLoader,
                         device="cuda",
                         max_batches: int = 50,
                         seed: int = 0):
    from sklearn.cluster import KMeans
    rng = np.random.RandomState(seed)
    model.to(device).eval()
    feats = []
    for i, batch in enumerate(train_loader):
        x = _first_tensor(batch).to(device)
        if x.dim() == 2:
            x = x.unsqueeze(1)
        z = model.encoder(x)                    
        z1 = model.global_pool(z).squeeze(-1) 
        feats.append(z1.detach().cpu())
        if i + 1 >= max_batches:
            break
    Z = torch.cat(feats, dim=0).numpy()
    K = model.codebook.embedding.num_embeddings
    kmeans = KMeans(n_clusters=K, n_init=10, random_state=rng)
    kmeans.fit(Z)
    centers = torch.from_numpy(kmeans.cluster_centers_).to(model.codebook.embedding.weight.device)
    model.codebook.embedding.weight.data.copy_(centers)

class VQVAETrainer:
    def __init__(self,
                 model: VQVAE_OneCodePerChunk,
                 device: str = "cuda",
                 lr: float = 1e-3,
                 grad_clip: Optional[float] = 1.0):
        self.model = model
        self.device = torch.device(device)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.grad_clip = grad_clip

    def _epoch(self, loader: DataLoader, train: bool = True) -> Dict[str, float]:
        m = self.model
        m.train(mode=train)
        total = {"recon": 0.0, "commit": 0.0, "codebook": 0.0, "loss": 0.0}
        usage_counts = None
        K = m.codebook.embedding.num_embeddings

        for batch in loader:
            x = _first_tensor(batch).to(self.device)
            if x.dim() == 2:
                x = x.unsqueeze(1)

            out = m.loss(x)
            loss, R, C, CB, indices = out["loss"], out["recon"], out["commit"], out["codebook"], out["indices"]

            if train:
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                if self.grad_clip:
                    torch.nn.utils.clip_grad_norm_(m.parameters(), self.grad_clip)
                self.opt.step()

            total["recon"] += float(R)
            total["commit"] += float(C)
            total["codebook"] += float(CB)
            total["loss"] += float(loss)

            counts = torch.bincount(indices.view(-1), minlength=K)
            usage_counts = counts if usage_counts is None else usage_counts + counts

        # epoch metrics
        for k in total:
            total[k] /= max(1, len(loader))
        usage = usage_counts.detach().cpu().float() if usage_counts is not None else torch.ones(K)
        p = usage / usage.sum().clamp_min(1.0)
        perplexity = float(torch.exp(-(p * (p + 1e-12).log()).sum()))
        n_used = int((usage > 0).sum())
        total["perplexity"] = perplexity
        total["used_codes"] = n_used
        return total

    def fit(self,
            train_loader: DataLoader,
            val_loader: DataLoader,
            epochs: int = 1000,
            early_stopper: Optional[EarlyStopping] = None,
            kmeans_warmstart: bool = True,
            kmeans_batches: int = 50,
            history: Optional[Dict[str, list]] = None):
        m = self.model.to(self.device)

        if kmeans_warmstart:
            kmeans_init_codebook(m, train_loader, device=self.device, max_batches=kmeans_batches)

        if history is not None:
            for k in ("train_loss","val_loss","recon","commit","codebook","perplexity","used_codes"):
                history.setdefault(k, [])

        best_sd, best_val = None, float("inf")
        if early_stopper is None:
            early_stopper = EarlyStopping(patience=75, delta=1e-5)

        for epoch in range(epochs):
            tr = self._epoch(train_loader, train=True)
            va = self._epoch(val_loader, train=False)

            if history is not None:
                history["train_loss"].append(tr["loss"])
                history["val_loss"].append(va["loss"])
                history["recon"].append(tr["recon"])
                history["commit"].append(tr["commit"])
                history["codebook"].append(tr["codebook"])
                history["perplexity"].append(tr["perplexity"])
                history["used_codes"].append(tr["used_codes"])

            print(
                f"Epoch {epoch:03d} | "
                f"train {tr['loss']:.4f} (R {tr['recon']:.4f} C {tr['commit']:.4f} CB {tr['codebook']:.4f}) | "
                f"val {va['loss']:.4f} | "
                f"PPL {tr['perplexity']:.1f} used {tr['used_codes']}"
            )

            improved = early_stopper.step(va["loss"])
            if improved:
                best_val = va["loss"]
                best_sd = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
            if early_stopper.stop:
                print(f"Early stopping at {epoch} (best val {best_val:.6f})")
                break

        if best_sd is not None:
            m.load_state_dict(best_sd)
        return m
