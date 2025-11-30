from __future__ import annotations
import numpy as np, torch
from typing import Sequence

@torch.no_grad()
def symbolize_series(model, series_1d, chunk_length, stride=None, device="cuda", batch_size=256):
    model.eval()
    if stride is None:
        stride = chunk_length

    chunks = []
    for i in range(0, len(series_1d) - chunk_length + 1, stride):
        chunk = series_1d[i:i+chunk_length]
        chunks.append(chunk)

    if len(chunks) == 0:
        return []

    X = torch.tensor(np.array(chunks), dtype=torch.float32, device=device).unsqueeze(1)

    symbols = []
    with torch.no_grad():
        for start in range(0, X.size(0), batch_size):
            xb = X[start:start+batch_size]
            _, _, _, idx = model(xb)
            symbols.extend(idx.squeeze(1).cpu().numpy().tolist())

    return symbols


def make_symbol_windows(symbols: Sequence[int], window_size: int):
    X, y = [], []
    for i in range(len(symbols) - window_size):
        X.append(symbols[i:i+window_size])
        y.append(symbols[i+window_size])
    return X, y

@torch.no_grad()
def decode_symbols_to_chunks(model, ids: Sequence[int],
                             batch_size: int = 256, device: str = "cuda") -> list[np.ndarray]:
    e = model.codebook.embedding
    ids = torch.as_tensor(ids, dtype=torch.long, device=device)
    outs: list[np.ndarray] = []
    for s in range(0, ids.numel(), batch_size):
        z = e(ids[s:s+batch_size]).unsqueeze(-1)                # (B,D,1)
        x = model.decoder(z).squeeze(1).detach().cpu().numpy()  # (B,L)
        outs.extend([row for row in x])
    return outs
