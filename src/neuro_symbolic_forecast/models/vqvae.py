from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Dict, Any, Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class VQEmbeddingV3(nn.Module):
    def __init__(self, n_codes, code_dim):
        super().__init__()
        self.embedding = nn.Embedding(n_codes, code_dim)
        nn.init.uniform_(self.embedding.weight, -1.0, 1.0)

    def forward(self, z_e):  # z_e: (B, 1, D)
        B, T, D = z_e.shape
        z_flat = z_e.reshape(-1, D)
        dists = torch.cdist(z_flat.unsqueeze(1), self.embedding.weight.unsqueeze(0)).squeeze(1)
        indices = torch.argmin(dists, dim=1)
        z_q = self.embedding(indices).view(B, T, D) 
        z_q_st = z_e + (z_q - z_e).detach()              # straight-through
        return z_q_st, indices.view(B, T), z_q

def _make_flexible_encoder(in_ch: int, latent_dim: int, chunk_length: int):
    min_feat_len = 8
    max_down = 3

    n_down, L = 0, chunk_length
    while n_down < max_down and (L // 2) >= min_feat_len:
        n_down += 1
        L //= 2

    layers = []
    c = in_ch
    channels = [128, 256, 512][:max(1, n_down + 1)]
    layers += [nn.Conv1d(c, channels[0], kernel_size=5, stride=1, padding=2), nn.ReLU(inplace=True)]
    c = channels[0]
    for i in range(n_down):
        layers += [nn.Conv1d(c, channels[min(i+1, len(channels)-1)], kernel_size=4, stride=2, padding=1),
                   nn.ReLU(inplace=True)]
        c = channels[min(i+1, len(channels)-1)]
    layers += [
        nn.Conv1d(c, max(256, channels[-1]), kernel_size=3, stride=1, padding=1), nn.ReLU(inplace=True),
        nn.Conv1d(max(256, channels[-1]), latent_dim, kernel_size=3, stride=1, padding=1), nn.ReLU(inplace=True),
    ]
    return nn.Sequential(*layers)

class DecoderMLP(nn.Module):
    def __init__(self, latent_dim: int, out_ch: int, chunk_length: int):
        super().__init__()
        self.out_ch = out_ch
        self.chunk_length = chunk_length
        self.mlp = nn.Sequential(
            nn.Linear(latent_dim, 4*latent_dim), nn.GELU(),
            nn.Linear(4*latent_dim, out_ch*chunk_length),
        )

    def forward(self, z):
        z = z.squeeze(-1) 
        x = self.mlp(z)
        return x.view(-1, self.out_ch, self.chunk_length)


@dataclass
class VQVAEConfig:
    input_channels: int = 1
    chunk_length: int = 50
    latent_dim: int = 256
    num_codes: int = 64
    beta: float = 0.20          # commitment weight
    diversity_w: float = 0.02   # usage/diversity penalty
    temp: float = 0.5           # softmax temp for diversity

class VQVAE_OneCodePerChunk(nn.Module):
    """
    High-level VQ-VAE with one code per fixed-length chunk.
    """
    def __init__(self, cfg: VQVAEConfig):
        super().__init__()
        self.cfg = cfg
        c = cfg.input_channels
        L = cfg.chunk_length
        D = cfg.latent_dim
        K = cfg.num_codes

        self.encoder = _make_flexible_encoder(c, D, L)
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.codebook = VQEmbeddingV3(K, D)
        self.decoder = DecoderMLP(D, c, L)

    def forward(self, x: torch.Tensor):
        B, C, L = x.shape
        assert L == self.cfg.chunk_length, f"Expected length {self.cfg.chunk_length}, got {L}"
        z = self.encoder(x)  
        z1 = self.global_pool(z) 
        z_e = z1.transpose(1, 2)
        z_q_st, indices, z_q = self.codebook(z_e)
        x_hat = self.decoder(z_q_st.transpose(1, 2))
        return x_hat, z_e, z_q, indices

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        self.eval()
        _, _, _, indices = self.forward(x)
        return indices.squeeze(1)  # (B,)

    @torch.no_grad()
    def decode_from_codes(self, code_indices: torch.Tensor) -> torch.Tensor:
        self.eval()
        e = self.codebook.embedding(code_indices.view(-1)) 
        z_q = e.view(-1, 1, e.size(-1))
        x_hat = self.decoder(z_q.transpose(1, 2))
        return x_hat

    @torch.no_grad()
    def get_code_prototypes(self, batch_size: int = 256) -> torch.Tensor:
        self.eval()
        device = next(self.parameters()).device
        K = self.codebook.embedding.num_embeddings
        outs = []
        for start in range(0, K, batch_size):
            idx = torch.arange(start, min(start+batch_size, K), device=device, dtype=torch.long)
            outs.append(self.decode_from_codes(idx))
        return torch.cat(outs, dim=0)  # (K, C, L)

    # loss computation to make the trainer thinner
    def loss(self, x, beta=None, diversity_w=None, temp=None) -> Dict[str, torch.Tensor]:
        beta = self.cfg.beta if beta is None else beta
        diversity_w = self.cfg.diversity_w if diversity_w is None else diversity_w
        temp = self.cfg.temp if temp is None else temp

        x_hat, z_e, z_q, indices = self.forward(x)
        R  = F.mse_loss(x_hat, x)
        C  = F.mse_loss(z_e, z_q.detach()) * beta
        CB = F.mse_loss(z_q, z_e.detach())
        loss = R + C + CB

        # apply diversity penalty
        Dterm = x.new_tensor(0.0)
        if diversity_w > 0.0:
            D = z_e.size(-1)
            z = z_e.reshape(-1, D)
            e = self.codebook.embedding.weight  
            d2 = torch.cdist(z, e, p=2).pow(2)
            probs = torch.softmax(-d2 / temp, dim=1)
            p_avg = probs.mean(dim=0)
            uni = torch.full_like(p_avg, 1.0 / p_avg.numel())
            kl = (p_avg * (p_avg.clamp_min(1e-9) / uni).log()).sum()
            Dterm = diversity_w * kl
            loss = loss + Dterm

        return {
            "loss": loss,
            "recon": R,
            "commit": C,
            "codebook": CB,
            "indices": indices
        }

    def save(self, path: str):
        import json, os
        os.makedirs(path, exist_ok=True)
        torch.save(self.state_dict(), f"{path}/weights.pt")
        with open(f"{path}/config.json", "w") as f:
            json.dump(asdict(self.cfg), f)

    @classmethod
    def load(cls, path: str, map_location: Optional[str | torch.device] = None) -> "VQVAE_OneCodePerChunk":
        import json
        with open(f"{path}/config.json", "r") as f:
            cfg = VQVAEConfig(**json.load(f))
        model = cls(cfg)
        sd = torch.load(f"{path}/weights.pt", map_location=map_location)
        model.load_state_dict(sd)
        return model
