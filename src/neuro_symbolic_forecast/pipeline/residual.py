from __future__ import annotations
from typing import Sequence, Dict, Any, List
import numpy as np
import pandas as pd

from .symbolize_series import symbolize_series, decode_symbols_to_chunks

def make_nonoverlapping_chunks(x: np.ndarray, L: int) -> List[np.ndarray]:
    n = len(x) // L
    return [x[i*L:(i+1)*L] for i in range(n)]

def build_residual_windows_one_step(
    raw_series: np.ndarray,
    symbolizer,
    tree,
    chunk_size: int,
    context_size: int,
    max_windows: int | None = 5000,
    device: str = "cuda",
) -> List[Dict[str, Any]]:
    """
    Creates training records for residual learning:
    """
    x = np.asarray(raw_series, dtype=np.float32)
    raw_chunks = make_nonoverlapping_chunks(x, chunk_size)
    if len(raw_chunks) < (context_size + 1):
        raise ValueError(f"Need at least {context_size+1} chunks; only have {len(raw_chunks)}.")

    syms = symbolize_series(symbolizer, x, chunk_length=chunk_size, stride=chunk_size, device=device)
    if len(syms) != len(raw_chunks):
        raise ValueError("Symbol count must match chunk count; check chunk_size/stride.")

    # tree feature columns
    feat_cols = [f"s{i+1}" for i in range(context_size)]

    records: List[Dict[str, Any]] = []
    for t in range(context_size, len(syms)):
        ctx_syms = syms[t-context_size:t]     # last K
        true_sym = syms[t]

        # predict next symbol with the trained tree
        pred_sym = tree.predict_symbol(ctx_syms)

        # decode and get true
        base_chunk = decode_symbols_to_chunks(symbolizer, [pred_sym], device=device)[0]
        true_chunk = raw_chunks[t]

        context_flat = np.concatenate(raw_chunks[t-context_size:t], axis=0)  # (K*L,)

        records.append({
            "context_resampled": context_flat,
            "context_syms": ctx_syms,
            "future_sym_true": true_sym,
            "future_sym_pred": pred_sym,
            "true_chunk": true_chunk,
            "base_chunk": base_chunk
        })

        if max_windows is not None and len(records) >= max_windows:
            break

    return records
