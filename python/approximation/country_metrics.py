# =============================================================================
# OpenGasGrid RESEARCH SOFTWARE - MODULE INFORMATION
# File: country_metrics.py
# Module role: Per-country evaluation of cross-validation predictions, used to
#   compare the country-undersampled strategies with the stratified strategy.
# Top-level functions: country_metric_tables
# Classes: None
# Class methods: None
#
# Authors: Marco Quantschnig, Yannick Werner, Sonja Wogrin, Thomas Klatzer
# Institution: Graz University of Technology (TU Graz)
# Institute: Institute of Electricity Economics and Energy Innovation
# Software category: Academic research software
# Version: 1.0
# Revision date: 2026-12-03
# Python compatibility: Python 3.10 or newer
# =============================================================================
"""Per-country metrics for the method-comparison cross-validation strategies.

All strategies share the same test folds, so every known pipeline is
predicted exactly once per strategy. Metrics are computed in two ways:

* pooled over all test folds (one prediction per pipeline), and
* per fold, to compare each strategy with the reference strategy on the same
  test pipelines (paired differences).

Network-weighted metrics weight each country's MAE by its share of the
pipelines without a known diameter, i.e. the pipelines the model is used for.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from cross_validation import normalize_country_codes

EXACT_MATCH_TOLERANCE_MM = 1e-3


def _country_errors(frame: pd.DataFrame) -> pd.DataFrame:
    """MAE, accuracy and count per country for one set of predictions."""
    return frame.groupby("country", sort=False).agg(
        n=("abs_error", "size"),
        mae=("abs_error", "mean"),
        accuracy=("exact", "mean"),
    )


def _metric_values(
    frame: pd.DataFrame,
    largest_country: str,
    network_counts: pd.Series,
) -> dict[str, float]:
    """All summary metrics for one strategy (pooled or one fold)."""
    per_country = _country_errors(frame)
    weights = network_counts.reindex(per_country.index).fillna(0.0)
    network_mae = (
        float((per_country["mae"] * weights).sum() / weights.sum())
        if weights.sum() > 0 else np.nan
    )
    largest = frame["country"] == largest_country
    return {
        "MAE (mm)": float(frame["abs_error"].mean()),
        "Country-averaged MAE (mm)": float(per_country["mae"].mean()),
        "Network-weighted MAE (mm)": network_mae,
        f"MAE {largest_country} (mm)": (
            float(frame.loc[largest, "abs_error"].mean()) if largest.any() else np.nan
        ),
        f"MAE without {largest_country} (mm)": (
            float(frame.loc[~largest, "abs_error"].mean()) if (~largest).any() else np.nan
        ),
        "Accuracy (%)": float(frame["exact"].mean() * 100.0),
    }


def country_metric_tables(
    predictions: pd.DataFrame,
    method: str,
    modes: tuple[str, ...] | list[str],
    reference_mode: str,
    unknown_country_counts: pd.Series | None,
    mode_names: dict[str, str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Build the per-country summary, the country table and a predictions frame.

    Returns ``(summary, country_table, predictions_long, info)``:

    * ``summary``: one row per strategy and metric with the pooled value, the
      pooled difference to ``reference_mode`` and the paired per-fold
      difference (mean, std, number of folds better than the reference).
    * ``country_table``: one row per country with known and unknown pipeline
      counts, network weight and MAE / accuracy per strategy.
    * ``predictions_long``: one row per strategy and test pipeline.
    * ``info``: largest country and the share of unknown pipelines covered by
      countries with known test pipelines.
    """
    mode_names = mode_names or {}
    pred_col = f"pred_{method}"
    empty = (pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), {})
    if predictions.empty or pred_col not in predictions.columns:
        return empty

    frame = predictions[predictions["Evaluation_Mode"].isin(modes)].copy()
    frame = frame.dropna(subset=[pred_col, "true_diameter"])
    if frame.empty or reference_mode not in set(frame["Evaluation_Mode"]):
        return empty
    frame["country"] = normalize_country_codes(frame["country_start"]).to_numpy()
    frame["predicted_diameter"] = frame[pred_col].astype(float)
    frame["abs_error"] = (frame["predicted_diameter"] - frame["true_diameter"]).abs()
    frame["exact"] = frame["abs_error"] < EXACT_MATCH_TOLERANCE_MM

    reference = frame[frame["Evaluation_Mode"] == reference_mode]
    # Most known pipelines first; ties in alphabetical order, so the row order
    # does not depend on hash order.
    known_counts = (
        reference["country"].value_counts()
        .sort_index()
        .sort_values(ascending=False, kind="stable")
    )
    largest_country = str(known_counts.index[0])

    if unknown_country_counts is None:
        unknown_counts = pd.Series(dtype=float)
    else:
        unknown_counts = pd.Series(unknown_country_counts, dtype=float)
        unknown_counts.index = normalize_country_codes(
            pd.Series(unknown_counts.index)
        ).to_numpy()
        unknown_counts = unknown_counts.groupby(level=0).sum()
    total_unknown = float(unknown_counts.sum())
    covered_unknown = float(unknown_counts.reindex(known_counts.index).fillna(0).sum())

    present_modes = [mode for mode in modes if mode in set(frame["Evaluation_Mode"])]
    pooled = {
        mode: _metric_values(
            frame[frame["Evaluation_Mode"] == mode], largest_country, unknown_counts
        )
        for mode in present_modes
    }
    per_fold = {
        mode: {
            split: _metric_values(group, largest_country, unknown_counts)
            for split, group in frame[frame["Evaluation_Mode"] == mode].groupby("Split")
        }
        for mode in present_modes
    }

    summary_rows = []
    for mode in present_modes:
        for metric, value in pooled[mode].items():
            higher_is_better = metric.startswith("Accuracy")
            diffs = []
            for split, ref_values in per_fold[reference_mode].items():
                if split in per_fold[mode]:
                    diffs.append(per_fold[mode][split][metric] - ref_values[metric])
            diffs = np.asarray([d for d in diffs if np.isfinite(d)], dtype=float)
            better = (diffs > 0) if higher_is_better else (diffs < 0)
            is_reference = mode == reference_mode
            summary_rows.append({
                "Strategy": mode_names.get(mode, mode),
                "Metric": metric,
                "Pooled value": round(value, 3) if np.isfinite(value) else np.nan,
                "Difference vs reference": (
                    np.nan if is_reference or not np.isfinite(value)
                    else round(value - pooled[reference_mode][metric], 3)
                ),
                "Fold difference (mean)": (
                    np.nan if is_reference or diffs.size == 0 else round(float(diffs.mean()), 3)
                ),
                "Fold difference (std)": (
                    np.nan if is_reference or diffs.size < 2
                    else round(float(diffs.std(ddof=1)), 3)
                ),
                "Folds better than reference": (
                    "" if is_reference or diffs.size == 0
                    else f"{int(better.sum())}/{diffs.size}"
                ),
            })
    summary = pd.DataFrame(summary_rows)

    country_table = pd.DataFrame({
        "Country": known_counts.index,
        "Known pipelines": known_counts.to_numpy(dtype=int),
    })
    country_table["Unknown pipelines"] = (
        unknown_counts.reindex(country_table["Country"]).fillna(0).to_numpy(dtype=int)
    )
    country_table["Network weight (%)"] = (
        (country_table["Unknown pipelines"] / covered_unknown * 100.0).round(2)
        if covered_unknown > 0 else np.nan
    )
    for mode in present_modes:
        per_country = _country_errors(frame[frame["Evaluation_Mode"] == mode])
        name = mode_names.get(mode, mode)
        country_table[f"MAE {name} (mm)"] = (
            per_country["mae"].reindex(country_table["Country"]).round(2).to_numpy()
        )
    for mode in present_modes:
        if mode == reference_mode:
            continue
        name = mode_names.get(mode, mode)
        ref_name = mode_names.get(reference_mode, reference_mode)
        country_table[f"MAE change {name} vs {ref_name} (mm)"] = (
            country_table[f"MAE {name} (mm)"] - country_table[f"MAE {ref_name} (mm)"]
        ).round(2)
    for mode in present_modes:
        per_country = _country_errors(frame[frame["Evaluation_Mode"] == mode])
        name = mode_names.get(mode, mode)
        country_table[f"Accuracy {name} (%)"] = (
            (per_country["accuracy"] * 100.0).reindex(country_table["Country"]).round(1).to_numpy()
        )

    predictions_long = frame[[
        "Evaluation_Mode", "Split", "Seed", "feature_id", "country", "size",
        "true_diameter", "predicted_diameter", "abs_error",
    ]].rename(columns={"country": "country_start"}).reset_index(drop=True)

    info = {
        "largest_country": largest_country,
        "unknown_total": int(total_unknown),
        "unknown_covered_share": (
            covered_unknown / total_unknown if total_unknown > 0 else np.nan
        ),
    }
    return summary, country_table, predictions_long, info
