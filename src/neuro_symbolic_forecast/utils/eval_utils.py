import numpy as np
import torch

from neuro_symbolic_forecast.models.vqvae import VQVAE_OneCodePerChunk
from neuro_symbolic_forecast.models.tree_predictor import TreePredictor
from neuro_symbolic_forecast.pipeline.symbolize_series import symbolize_series, decode_symbols_to_chunks
from neuro_symbolic_forecast.models.residual_mlp import predict_boost_for_record


def make_windows_raw(series: np.ndarray, chunk_size: int, context_chunks: int, stride: int = None):
    """
    Returns list of (context_raw, future_raw) pairs.
    """
    L, K = chunk_size, context_chunks
    stride = L if stride is None else stride
    series = np.asarray(series, dtype=float)
    out = []
    for end in range(K*L, len(series) - L + 1, stride):
        ctx = series[end - K*L:end]
        fut = series[end:end+L]
        out.append((ctx, fut))
    return out


def forecast_symbolic(symbolizer: VQVAE_OneCodePerChunk, tree: TreePredictor, ctx_raw: np.ndarray, device) -> np.ndarray:
    """One-chunk forecast using tree on top of VQ-VAE symbols"""
    L = symbolizer.cfg.chunk_length
    K = tree.cfg.window_size
    assert ctx_raw.shape[0] >= K*L
    # symbolize last K chunks
    ctx_syms = symbolize_series(symbolizer, ctx_raw[-K*L:], L, stride=L, device=device)
    pred_sym = tree.predict_symbol(ctx_syms)
    return np.concatenate(decode_symbols_to_chunks(symbolizer, [pred_sym], device=device))

def forecast_boosted(symbolizer: VQVAE_OneCodePerChunk, tree: TreePredictor, residual_mlp, ctx_raw: np.ndarray, device) -> np.ndarray:
    """Tree forecast and residual MLP """
    L = symbolizer.cfg.chunk_length
    K = tree.cfg.window_size
    base = forecast_symbolic(symbolizer, tree, ctx_raw, device)

    record = {
        "context_resampled": ctx_raw[-K*L:],
        "base_chunk": base,
        "true_chunk": base,
    }
    return predict_boost_for_record(residual_mlp, record, device=device)


def forecast_seasonal_naive(full_series: np.ndarray, t_end: int, horizon: int, season: int) -> np.ndarray:
    if t_end - season < 0 or (t_end - season + horizon) > len(full_series):
        return None
    return full_series[t_end - season : t_end - season + horizon].astype(float)


def forecast_raw_mlp(mlp, ctx_raw: np.ndarray, device) -> np.ndarray:
    mlp.eval()
    x = torch.from_numpy(ctx_raw.astype(np.float32).ravel()).unsqueeze(0).to(device)

    model_device = next(mlp.parameters()).device
    x = x.to(model_device)
    
    with torch.no_grad():
        y = mlp(x).cpu().numpy().squeeze(0)
    return y