# src/visualize/series.py
import numpy as np, matplotlib.pyplot as plt
#from pipeline.symbolize_series import symbolize_series, decode_symbols_to_chunks
from ..pipeline import symbolize_series, decode_symbols_to_chunks

def panel_context_predict_true(raw_series, model, tree, split_idx, context_symbols, predict_symbols, chunk_size, out_png=None, device="cuda"):
    L, K, N = chunk_size, context_symbols, predict_symbols
    start = split_idx - K*L
    if start < 0 or split_idx + N*L > len(raw_series): return False

    context = raw_series[start:split_idx]
    future  = raw_series[split_idx:split_idx+N*L]

    ctx_syms = symbolize_series(model, context, L, stride=L, device=device)
    fut_syms = symbolize_series(model, future,  L, stride=L, device=device)

    pred_syms = []
    cur = list(ctx_syms)
    for _ in range(N):
        pred_syms.append(tree.predict_symbol(cur[-K:]))
        cur.append(pred_syms[-1])

    ctx_rec  = np.concatenate(decode_symbols_to_chunks(model, ctx_syms, device=device))
    pred_rec = np.concatenate(decode_symbols_to_chunks(model, pred_syms, device=device))
    true_rec = np.concatenate(decode_symbols_to_chunks(model, fut_syms, device=device))

    xs = np.arange(0, K*L+N*L)
    plt.figure(figsize=(12,4.2))
    plt.plot(xs, np.concatenate([context, future]), color="k", lw=1, alpha=0.8, label="Original Signal (window)")
    plt.plot(np.arange(0, K*L), ctx_rec,  color="purple", lw=1.5, label="Reconstruction (Context)")
    plt.plot(np.arange(K*L, K*L+N*L), pred_rec, color="red", lw=2, label="Reconstruction (Predicted)")
    plt.plot(np.arange(K*L, K*L+N*L), true_rec, color="green", lw=2, ls="--", label="Reconstruction (True Future)")
    for v in range(0, K*L+N*L, L): plt.axvline(v, color="#00bcd4", lw=0.6, ls=":", alpha=0.4)
    plt.axvline(K*L, color="gray", lw=1.2, ls="--", alpha=0.9, label="Prediction Start")
    plt.title(f"Split @ {split_idx} | context={K} | predict={N} | chunk_size={L}")
    plt.xlabel("Samples"); plt.ylabel("Signal"); plt.legend(); plt.tight_layout()
    if out_png: plt.savefig(out_png); plt.close()
    return True
