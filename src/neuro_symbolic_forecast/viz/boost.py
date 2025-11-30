# src/visualize/boost.py
from __future__ import annotations
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import matplotlib.pyplot as plt
from typing import Dict, Any
from ..models.residual_mlp import predict_boost_for_record
from ..utils.utils import mae

def plot_symbolic_vs_boost(record: Dict[str, Any], model, title_prefix="Residual-Boosted Forecast",
                           save_path: str | None = None, show: bool = True, fill_alpha: float = 0.18):
    ctx = np.asarray(record["context_resampled"], dtype=float).reshape(-1)
    y_true = np.asarray(record["true_chunk"], dtype=float).reshape(-1)
    y_sym  = np.asarray(record["base_chunk"], dtype=float).reshape(-1)

    y_boost = predict_boost_for_record(model, record)

    C, H = ctx.shape[0], y_sym.shape[0]
    xs_ctx = np.arange(C)
    xs_fut = np.arange(C, C+H)

    mae_sym   = mae(y_true, y_sym)
    mae_boost = mae(y_true, y_boost)

    plt.figure(figsize=(14,5.5))
    plt.plot(xs_ctx, ctx, label="Context (Real)", lw=1.2)
    plt.plot(xs_fut, y_true, "--", label="True Future (Real)", lw=1.2)
    plt.plot(xs_fut, y_sym,  label="Symbolic Forecast", lw=1.2)
    plt.plot(xs_fut, y_boost, label="Symbolic + Residual (Boosted)", lw=1.6)
    plt.fill_between(xs_fut, y_sym, y_boost, alpha=fill_alpha, label="Residual Correction Area")
    plt.axvline(C, ls="--", c="gray", lw=1.0, label="Forecast Start")
    plt.title(f"{title_prefix} | horizon={H} | MAE sym={mae_sym:.4f}, MAE boost={mae_boost:.4f}")
    plt.xlabel("Time (samples)"); plt.ylabel("Value"); plt.grid(True, alpha=0.25); plt.legend(); plt.tight_layout()
    if save_path: plt.savefig(save_path, dpi=150, bbox_inches="tight")
    if show: plt.show()


def plot_correction_distribution_seaborn(df: pd.DataFrame,
                                         delta_col: str = "delta",
                                         big_corr_mask_col: str | None = "big_correction",
                                         bins: int = 40,
                                         title: str = "Correction magnitude distribution",
                                         save_path: str | None = None,
                                         show: bool = True):
    """
    Seaborn-based histogram + KDE density plot for correction magnitudes.
    """
    deltas = df[delta_col].values

    sns.set_theme(style="whitegrid")

    plt.figure(figsize=(8, 4))

    # Histogram + KDE (density curve)
    sns.histplot(
        deltas,
        bins=bins,
        kde=True,
        #color="#8ecae6",       # light pastel blue
        #edgecolor="#219ebc",   # slightly darker blue
        alpha=0.8
    )

    plt.title(title, fontsize=13, weight="bold")
    plt.xlabel("Correction magnitude (mean |boost - symbolic|)")
    plt.ylabel("Number forecasts / Density")

    # threshold line if available
    if big_corr_mask_col and big_corr_mask_col in df.columns:
        big_mask = df[big_corr_mask_col].astype(bool).values
        if big_mask.any():
            thr = float(deltas[big_mask].min())
            plt.axvline(
                thr,
                color="#ff6b6b",          
                linestyle="--",
                linewidth=1.6,
                label=f"big_correction threshold ≈ {thr:.3f}"
            )
            plt.legend()

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()

    plt.close()



def plot_symbolic_vs_boost_scatter(df: pd.DataFrame,
                                   mae_sym_col: str = "mae_sym",
                                   mae_boost_col: str = "mae_boost",
                                   title: str = "Symbolic vs boosted MAE per window",
                                   save_path: str | None = None,
                                   show: bool = True):
    """
    Scatter plot of per-window MAE symnolic vs MAE residual.
    """
    x = df[mae_sym_col].values
    y = df[mae_boost_col].values

    plt.figure(figsize=(5, 5))
    plt.scatter(x, y, alpha=0.4, s=12)
    lim_min = 0.0
    lim_max = max(x.max(), y.max()) * 1.05
    plt.plot([lim_min, lim_max], [lim_min, lim_max], "k--", linewidth=1.0, label="y = x")

    plt.xlim(lim_min, lim_max)
    plt.ylim(lim_min, lim_max)
    plt.xlabel("MAE (symbolic)")
    plt.ylabel("MAE (boosted)")
    plt.title(title)
    plt.grid(True, alpha=0.2)
    plt.legend(loc="upper left")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close()


def plot_boosting_effect_map(
    records,
    symbolizer,
    tree,
    residual_mlp,
    device="cuda",
    figsize=(10, 6),
    title="Boosting Effect Map (boost MAE − symbolic MAE)",
    save_path=None,
    show=True
):
    """
    Heatmap: rows = windows, columns = horizon steps
    Values = MAE_boost - MAE_sym  (negative = boosted better)
    """

    H = len(records[0]["true_chunk"])

    diff_matrix = []

    # Function to compute boosted forecast
    def predict_boost_for_record(rec):
        ctx = np.asarray(rec["context_resampled"], dtype=np.float32).reshape(-1)
        yp  = np.asarray(rec["base_chunk"], dtype=np.float32).reshape(-1)
        x = np.concatenate([ctx, yp], axis=0)
        dev = device or next(residual_mlp.parameters()).device

        with torch.no_grad():
            resid = residual_mlp(torch.from_numpy(x).unsqueeze(0).to(dev)).cpu().numpy().squeeze()
        return yp + resid

    for rec in records:
        y_true = np.asarray(rec["true_chunk"], dtype=np.float32)
        y_sym  = np.asarray(rec["base_chunk"], dtype=np.float32)
        y_boost = predict_boost_for_record(rec)

        e_sym   = np.abs(y_true - y_sym)
        e_boost = np.abs(y_true - y_boost)

        diff = e_boost - e_sym 
        diff_matrix.append(diff)

    diff_matrix = np.stack(diff_matrix, axis=0) 

    plt.figure(figsize=figsize)
    vmax = np.percentile(np.abs(diff_matrix), 95)  # symmetric range
    plt.imshow(diff_matrix, cmap="bwr", aspect="auto", vmin=-vmax, vmax=vmax)

    plt.colorbar(label="boost MAE − symbolic MAE")
    plt.xlabel("Forecast step")
    plt.ylabel("Forecast window index")
    plt.title(title)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()

    return diff_matrix
