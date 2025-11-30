# src/pipeline/search.py
from __future__ import annotations
from dataclasses import dataclass
from itertools import product
from typing import Sequence, Iterable, Dict, Any

import numpy as np
import pandas as pd

#from models.tree_predictor import TreePredictor, TreeConfig
#from pipeline.symbolize_series import make_symbol_windows, decode_symbols_to_chunks
from ..models.tree_predictor import TreeConfig, TreePredictor
from ..pipeline import make_symbol_windows, decode_symbols_to_chunks

def mae(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.abs(a - b).mean())

def _temporal_folds(n: int, n_folds: int = 5, val_ratio: float = 0.2):
    """
    Generate rolling/blocked temporal folds.
    For each fold: train = [0 : val_start), val = [val_start : val_end)
    The validation block size is fixed to floor(n * val_ratio),
    and we slide the end across the series.
    """
    val_size = max(1, int(n * val_ratio))
    if val_size >= n:
        # fall back to a single split
        yield (slice(0, n - val_size), slice(n - val_size, n))
        return

    # place n_folds validation windows ending between [val_size, n]
    # ensure unique ends and sufficient train size
    ends = np.linspace(val_size, n, num=n_folds, endpoint=True, dtype=int)
    used = set()
    for end in ends:
        if end in used: 
            continue
        used.add(end)
        start = end - val_size
        if start <= 0:
            continue  # need some training data
        yield (slice(0, start), slice(start, end))

@dataclass
class SearchResult:
    best_overall: Dict[str, Any]                  # includes mean/std, model, params
    best_by_window: Dict[int, Dict[str, Any]]     # window_size -> best dict (mean/std + model)
    table: pd.DataFrame                           # all rows with means/stds

def search_best_decision_tree(
    model_vq,
    symbols: Sequence[int],
    window_sizes: Iterable[int] | int,
    depth_grid: Iterable[int] = (4, 6, 8, 10, 12),
    leaf_grid: Iterable[int] = (1, 2, 5),
    n_folds: int = 5,
    val_ratio: float = 0.2,
    metric: str = "mae",                 # "mae" to minimize, or "acc" to maximize
    device: str = "cuda",
) -> SearchResult:
    """
    Hyperparameter search over DecisionTree including window_size,
    evaluated with multiple temporal folds. Selects the best by mean(metric).

    Returns:
      - best_overall: dict with params, mean/std metrics, and the trained TreePredictor
      - best_by_window: winners per window size
      - table: DataFrame of all configs with mean/std metrics
    """
    if isinstance(window_sizes, int):
        window_sizes = [window_sizes]

    all_rows = []
    best_overall: Dict[str, Any] | None = None
    best_by_window: Dict[int, Dict[str, Any]] = {}

    for W in window_sizes:
        X, y = make_symbol_windows(symbols, W)
        n = len(X)
        if n < 10:
            # not enough samples for folds
            continue

        best_w: Dict[str, Any] | None = None

        for d, leaf in product(depth_grid, leaf_grid):
            fold_maes, fold_accs = [], []
            last_tp = None

            # run multiple temporal folds
            for tr_slice, va_slice in _temporal_folds(n, n_folds=n_folds, val_ratio=val_ratio):
                Xtr, ytr = X[tr_slice], y[tr_slice]
                Xva, yva = X[va_slice], y[va_slice]

                tp = TreePredictor(TreeConfig(max_depth=d, min_samples_leaf=leaf, window_size=W))
                tp.fit(Xtr, ytr)

                yhat = tp.predict_symbols(Xva)
                acc_val = float(np.mean(np.array(yhat) == np.array(yva)))

                # MAE by decoding symbols to chunks
                true_chunks = decode_symbols_to_chunks(model_vq, yva, device=device)
                pred_chunks = decode_symbols_to_chunks(model_vq, yhat, device=device)
                fold_mae = float(np.mean([mae(t, p) for t, p in zip(true_chunks, pred_chunks)]))

                fold_maes.append(fold_mae)
                fold_accs.append(acc_val)
                last_tp = tp 

            if not fold_maes:
                continue

            mean_mae = float(np.mean(fold_maes)); std_mae = float(np.std(fold_maes))
            mean_acc = float(np.mean(fold_accs)); std_acc = float(np.std(fold_accs))

            row = {
                "window": W,
                "max_depth": d,
                "min_leaf": leaf,
                "val_mae_mean": mean_mae,
                "val_mae_std": std_mae,
                "val_acc_mean": mean_acc,
                "val_acc_std": std_acc,
            }
            all_rows.append(row)

            def better(new, cur):
                if cur is None: return True
                return (new["val_mae_mean"] < cur["val_mae_mean"]) if metric == "mae" else (new["val_acc_mean"] > cur["val_acc_mean"])

            if better(row, best_w):
                best_w = {**row, "model": last_tp}

        if best_w is not None:
            best_by_window[W] = best_w
            # update overall best
            if best_overall is None:
                best_overall = best_w
            else:
                if metric == "mae":
                    if best_w["val_mae_mean"] < best_overall["val_mae_mean"]:
                        best_overall = best_w
                else:
                    if best_w["val_acc_mean"] > best_overall["val_acc_mean"]:
                        best_overall = best_w

    table = pd.DataFrame(all_rows)
    if not table.empty:
        key = "val_mae_mean" if metric == "mae" else "val_acc_mean"
        table = table.sort_values(key, ascending=(metric == "mae")).reset_index(drop=True)

    return SearchResult(best_overall=best_overall, best_by_window=best_by_window, table=table)
