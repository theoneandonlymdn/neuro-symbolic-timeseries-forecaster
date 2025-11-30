import numpy as np
import pandas as pd

from ..models.residual_mlp import predict_boost_for_record

def calculate_boost_vs_symolic(
    records,
    residual_model,
):
    rows = []

    for rec in records:
        ctx     = np.asarray(rec["context_resampled"], dtype=np.float32).ravel()
        y_true  = np.asarray(rec["true_chunk"],        dtype=np.float32).ravel()
        y_sym   = np.asarray(rec["base_chunk"],        dtype=np.float32).ravel()

        y_boost = predict_boost_for_record(residual_model, rec)
        mae_sym   = float(np.mean(np.abs(y_true - y_sym)))
        mae_boost = float(np.mean(np.abs(y_true - y_boost)))

        assert y_true.shape == y_sym.shape == y_boost.shape

        delta     = float(np.mean(np.abs(y_boost - y_sym)))

        rows.append({
            "delta": delta,
            "pred_sym": str(y_sym),
            "pred_boost": str(y_boost),
            "pred_true": str(y_true),
            "mae_sym": mae_sym,
            "mae_boost": mae_boost
        })

    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError("No records to analyze.")

    return df


def analyze_boost_interpretability_quantile(
    records,
    residual_model,
    delta_quantile: float = 0.80, 
    mae_quantile: float = 0.50,
    eps: float = 1e-6,
):
    """
        Aggregate interpretability statistics.
    """
    rows = []

    for rec in records:
        ctx     = np.asarray(rec["context_resampled"], dtype=np.float32).ravel()
        y_true  = np.asarray(rec["true_chunk"],        dtype=np.float32).ravel()
        y_sym   = np.asarray(rec["base_chunk"],        dtype=np.float32).ravel()

        y_boost = predict_boost_for_record(residual_model, rec)

        assert y_true.shape == y_sym.shape == y_boost.shape

        mae_sym   = float(np.mean(np.abs(y_true - y_sym)))
        mae_boost = float(np.mean(np.abs(y_true - y_boost)))
        delta     = float(np.mean(np.abs(y_boost - y_sym)))  # correction size

        rows.append({
            "mae_sym": mae_sym,
            "mae_boost": mae_boost,
            "delta": delta,
        })

    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError("No records to analyze.")

    delta_thr = float(df["delta"].quantile(delta_quantile))
    mae_thr   = float(df["mae_boost"].quantile(mae_quantile))

    df["big_correction"] = df["delta"] > delta_thr
    df["sym_good"]       = df["mae_sym"] <= mae_thr

    df["sym_sufficient"] = df["mae_sym"] <= df["mae_boost"] + eps
    df["boost_improves"] = df["mae_boost"] + eps < df["mae_sym"]

    # summary stats
    summary = {
        "n_windows": int(len(df)),

        "delta_threshold": delta_thr,
        "mae_sym_good_threshold": mae_thr,

        "median_delta": float(df["delta"].median()),
        "median_mae_sym": float(df["mae_sym"].median()),
        "median_mae_boost": float(df["mae_boost"].median()),

        "frac_sym_good":       float(df["sym_good"].mean()),
        "frac_big_correction": float(df["big_correction"].mean()),
        "frac_sym_sufficient": float(df["sym_sufficient"].mean()),
        "frac_boost_improves": float(df["boost_improves"].mean()),
        "frac_sym_better_than_boost": float((df["mae_sym"] + eps < df["mae_boost"]).mean()),
    }

    return df, summary
