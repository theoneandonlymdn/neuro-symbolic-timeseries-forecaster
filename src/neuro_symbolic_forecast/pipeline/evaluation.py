import pandas as pd
import numpy as np

from typing import Dict

from neuro_symbolic_forecast.utils.utils import mae, rmse
from neuro_symbolic_forecast.utils.eval_utils import forecast_boosted, forecast_symbolic, forecast_seasonal_naive, forecast_raw_mlp
from neuro_symbolic_forecast.models.vqvae import VQVAE_OneCodePerChunk
from neuro_symbolic_forecast.models.tree_predictor import TreePredictor



def evaluate_all_models(
    test_series: np.ndarray,
    full_series: np.ndarray,
    split_idx: int,
    symbolizer: VQVAE_OneCodePerChunk,
    tree: TreePredictor,
    residual_mlp,
    mlp_model,
    arima,
    nbeats,
    season_period: int,
    step: int = None
) -> pd.DataFrame:
    L = symbolizer.cfg.chunk_length
    W = tree.cfg.window_size
    step = L if step is None else step

    rows = []

    # ARIMA online update: start with model fitted on train; update with observed test points as we move
    observed_buffer = []

    for t in range(W*L, len(test_series) - L + 1, step):
        ctx = test_series[t - W*L : t]
        fut = test_series[t : t + L]

        ## update ARIMA with the last step's truth (online), then forecast next L
        if arima.model is not None and len(observed_buffer) > 0:
            arima.update_until(np.asarray(observed_buffer, dtype=float))
            observed_buffer.clear()

        preds: Dict[str, np.ndarray] = {}

        # symbolic
        preds["symbolic"] = forecast_symbolic(symbolizer, tree, ctx)

        # boosted
        preds["boosted"] = forecast_boosted(symbolizer, tree, residual_mlp, ctx)

        # seasonal naive
        t_end_global = split_idx + t
        sn = forecast_seasonal_naive(full_series, t_end_global, L, season=season_period)
        preds["seasonal_naive"] = sn

        # ARIMA
        ar = arima.predict_from_context(ctx, horizon=L) if arima.model is not None else None
        preds["arima"] = ar

        # NBEATS
        nb = nbeats.predict_from_context(ctx) if nbeats.model is not None else None
        preds["nbeats"] = nb

        # raw MLP
        try:
            preds["mlp_raw"] = forecast_raw_mlp(mlp_model, ctx)
        except Exception:
            preds["mlp_raw"] = None

        # compute metrics
        for name, yhat in preds.items():
            if yhat is None or len(yhat) != L:
                continue
            rows.append({
                "model": name,
                "t": t,
                "mae": mae(fut, yhat),
                "rmse": rmse(fut, yhat),
            })

        # append ground-truth L points for ARIMA updater
        observed_buffer.extend(fut.tolist())

    df = pd.DataFrame(rows)
    return df
