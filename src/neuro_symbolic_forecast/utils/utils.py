import numpy as np
import random
import torch

from ..pipeline import symbolize_series, decode_symbols_to_chunks


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@torch.no_grad()
def evaluate_avg_loss(model, loader, device="cuda"):
    model.eval().to(device)
    tot, n = 0.0, 0
    for (x,) in loader:
        x = x.to(device)
        out = model.loss(x)
        tot += float(out["loss"])
        n += 1
    return tot / max(1, n)



def sample_record_at(test_raw, split_idx, symbolizer, tree, device):
    # Build one record like in residual windows
    K = tree.cfg.window_size
    L = symbolizer.cfg.chunk_length

    start = split_idx - K*L
    end   = start + (K+1)*L
    if start < 0 or end > len(test_raw): return None
    ctx = test_raw[start:start+K*L]
    future = test_raw[start+K*L:end]

    ctx_syms = symbolize_series(symbolizer, ctx, L, stride=L, device=device)
    pred_sym = tree.predict_symbol(ctx_syms)
    base     = np.concatenate(decode_symbols_to_chunks(symbolizer, [pred_sym], device=device))

    true = future

    return {
        "context_resampled": ctx,
        "context_syms": ctx_syms,
        "future_sym_true": None,
        "future_sym_pred": pred_sym,
        "true_chunk": true,
        "base_chunk": base
    }


def mae(a, b): 
    a, b = np.asarray(a), np.asarray(b)
    return float(np.mean(np.abs(a - b)))

def mae_2(a, b): a, b = np.asarray(a), np.asarray(b); return float(np.abs(a-b).mean())

def rmse(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.sqrt(np.mean((a - b)**2)))