# =============================================================================
# OpenGasGrid RESEARCH SOFTWARE - MODULE INFORMATION
# File: evaluation.py
# Module role: Prediction metrics, split-level evaluation, and aggregate result tables.
# Top-level functions: compute_metrics, build_predictions_frame
# Classes: None
# Class methods: None
#
# Authors: Marco Quantschnig, Yannick Werner, Sonja Wogrin, Thomas Klatzer
# Institution: Graz University of Technology (TU Graz)
# Institute: Institute of Electricity Economics and Energy Innovation
# Software category: Academic research software
# Version: 1.0
# Revision date: 2026-10-26
# Python compatibility: Python 3.10 or newer
# =============================================================================
"""evaluation.py — Metric computation and result aggregation."""
from __future__ import annotations


import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score


# ---------------------------------------------------------------------------
# Per-prediction metrics
# ---------------------------------------------------------------------------

def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    method: str,
    split_id: int,
    seed: int,
    extra: dict | None = None,
) -> dict:
    """Compute MAE, MAPE, RMSE, R² for a single split/method.

    MAPE is computed only on samples where y_true > 0.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    mae  = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    r2   = float(r2_score(y_true, y_pred))

    mask = y_true > 0
    if mask.sum() > 0:
        mape = float(
            mean_absolute_percentage_error(y_true[mask], y_pred[mask]) * 100.0
        )
    else:
        mape = np.nan

    row = {
        "Split":        split_id,
        "Seed":         seed,
        "Method":       method,
        "MAE_mm":       round(mae,  2),
        "MAPE_percent": round(mape, 2) if not np.isnan(mape) else np.nan,
        "RMSE_mm":      round(rmse, 2),
        "R2_score":     round(r2,   4),
    }
    if extra:
        row.update(extra)
    return row


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------



# ---------------------------------------------------------------------------
# Prediction collection
# ---------------------------------------------------------------------------

def build_predictions_frame(
    test_gdf,
    split_id: int,
    seed: int,
    method_results: list[dict],
) -> pd.DataFrame:
    """Collect true diameters + all method predictions into a wide DataFrame."""
    base = pd.DataFrame({
        "Split":        split_id,
        "Seed":         seed,
        "feature_id":   test_gdf.index,
        "true_diameter": test_gdf["diameter_mm"].to_numpy(dtype=float),
        "size":         test_gdf["size"].fillna("unknown").astype(str).to_numpy() if "size" in test_gdf.columns else "unknown",
        "country_start": test_gdf["country_start"].fillna("unknown").astype(str).to_numpy() if "country_start" in test_gdf.columns else "unknown",
    })

    for res in method_results:
        name = res["method"]
        preds = np.asarray(res["predictions"], dtype=float)
        base[f"pred_{name}"] = preds
        base[f"err_{name}"]  = np.abs(preds - base["true_diameter"].to_numpy())

    return base.reset_index(drop=True)
