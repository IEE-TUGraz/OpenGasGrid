# =============================================================================
# OpenGasGrid RESEARCH SOFTWARE - MODULE INFORMATION
# File: approximation.py
# Module role: Statistics of the diameter approximation: cross-validation
#   metrics, true-vs-predicted density, information levels and diameter
#   distribution of the production model, and the method comparison.
# Top-level functions: metric_rows, information_level_rows, density_rows,
#                      diameter_distribution_rows, method_comparison_rows,
#                      write_method_comparison_workbook,
#                      write_production_statistics, write_method_comparison
# Classes: None
# Class methods: None
#
# Authors: Marco Quantschnig, Yannick Werner, Sonja Wogrin, Thomas Klatzer
# Institution: Graz University of Technology (TU Graz)
# Institute: Institute of Electricity Economics and Energy Innovation
# Software category: Academic research software
# Version: 1.0
# Revision date: 2026-12-02
# Python compatibility: Python 3.10 or newer
# =============================================================================
"""Statistics files of the diameter approximation.

The tables are built from the in-memory results of ``main.py`` (cross-
validation rows and predictions, network predictions), so they are written
during the approximation run:

* ``write_production_statistics``: ``cl_mae_mape_accuracy_per_size.csv``,
  ``cl_true_vs_predicted_density.csv``, ``cl_information_levels.csv`` and
  ``diam_dist_comparison_thisDataset.csv``
* ``write_method_comparison``: the files in ``Method_Comparison/``

Settings of the approximation (main cross-validation label, information
levels, strategies) are passed in by the caller; this module does not read
``python/approximation/config.py``.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from .feature_descriptions import describe_feature


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------

def _primary_evaluation_rows(
    data: pd.DataFrame, mode: str | None = None, preferred_mode: str | None = None
) -> pd.DataFrame:
    """Select one evaluation mode.

    Without ``mode``, ``preferred_mode`` (the main cross-validation label) is
    used if present, otherwise the shared stratified folds.
    """
    if "Evaluation_Mode" not in data.columns:
        return data
    if mode is not None:
        return data[data["Evaluation_Mode"].astype(str) == mode]
    modes = set(data["Evaluation_Mode"].dropna().astype(str))
    selected_mode = (
        preferred_mode
        if preferred_mode in modes
        else "Stratified K-Fold"
    )
    return data[data["Evaluation_Mode"].astype(str) == selected_mode]


def metric_rows(
    predictions: pd.DataFrame, method: str, mode: str | None = None,
    preferred_mode: str | None = None,
) -> pd.DataFrame:
    """Return fold metrics in the exact template column layout."""
    pred_col = f"pred_{method}"
    if pred_col not in predictions.columns:
        return pd.DataFrame(columns=["metric", "group", "Split", "value", "n"])
    data = _primary_evaluation_rows(predictions.copy(), mode, preferred_mode)
    rows = []
    groups = [("All", data)] + [
        (f"Size {size}", data[data["size"].astype(str).str.upper() == size])
        for size in ("S", "M", "L")
    ]
    for group_name, group in groups:
        for split, split_df in group.groupby("Split"):
            valid = split_df[["true_diameter", pred_col]].dropna()
            if valid.empty:
                continue
            true = valid["true_diameter"].to_numpy(dtype=float)
            pred = valid[pred_col].to_numpy(dtype=float)
            residual = pred - true
            denominator = float(np.sum((true - true.mean()) ** 2))
            metrics = {
                "MAE_mm": float(np.mean(np.abs(residual))),
                "MAPE_percent": float(np.mean(np.abs(residual) / true) * 100.0),
                "Accuracy_percent": float(np.mean(np.isclose(pred, true)) * 100.0),
                "R2_score": (1.0 - float(np.sum(residual ** 2)) / denominator
                             if denominator > 0 else np.nan),
            }
            for metric, value in metrics.items():
                rows.append({"metric": metric, "group": group_name,
                             "Split": split, "value": value, "n": len(valid)})
    return pd.DataFrame(rows, columns=["metric", "group", "Split", "value", "n"])


def information_level_rows(
    per_split: pd.DataFrame,
    masked_rows: list[dict],
    unknown_levels: pd.Series | None,
    method: str,
    mode: str,
    level_labels: dict[int, str],
    level_name,
) -> pd.DataFrame:
    """Cross-validation metrics by information level and for approximated pipelines.

    Level (1) is the ordinary cross-validation; levels (2)-(4) hide the test
    pipelines' neighbour information step by step. Each level also reports the
    number and share of approximated pipelines at that level. level_labels
    maps the internal levels to their descriptions, and level_name returns the
    output name of an internal level (e.g. 0 -> "(1)").
    """
    columns = [
        "Information_Level", "Description", "Approximated_Elements",
        "Approximated_Share_percent", "MAE_mm_mean", "MAE_mm_std",
        "MAPE_percent_mean", "MAPE_percent_std", "R2_mean", "R2_std",
        "Accuracy_percent_mean", "Accuracy_percent_std",
    ]
    masked = pd.DataFrame(masked_rows)
    if masked.empty or per_split.empty:
        return pd.DataFrame(columns=columns)
    plain = per_split[
        (per_split["Method"] == method) & (per_split["Evaluation_Mode"] == mode)
    ].assign(Information_Level=0)
    masked = masked[(masked["Method"] == method) & (masked["Evaluation_Mode"] == mode)]
    folds = pd.concat([plain, masked], ignore_index=True)
    folds["Accuracy_percent"] = folds["Accuracy"].astype(float) * 100.0

    counts = (
        unknown_levels.value_counts() if unknown_levels is not None else pd.Series(dtype=int)
    )
    total_unknown = int(counts.sum())
    rows = []
    for level in sorted(level_labels):
        fold = folds[folds["Information_Level"] == level]
        if fold.empty:
            continue
        count = int(counts.get(level, 0))
        rows.append({
            "Information_Level": level_name(level),
            "Description": level_labels[level],
            "Approximated_Elements": count,
            "Approximated_Share_percent": 100.0 * count / total_unknown if total_unknown else np.nan,
            "MAE_mm_mean": fold["MAE_mm"].mean(), "MAE_mm_std": fold["MAE_mm"].std(),
            "MAPE_percent_mean": fold["MAPE_percent"].mean(),
            "MAPE_percent_std": fold["MAPE_percent"].std(),
            "R2_mean": fold["R2_score"].mean(), "R2_std": fold["R2_score"].std(),
            "Accuracy_percent_mean": fold["Accuracy_percent"].mean(),
            "Accuracy_percent_std": fold["Accuracy_percent"].std(),
        })
    return pd.DataFrame(rows, columns=columns).round(3)


def density_rows(predictions: pd.DataFrame, per_split: pd.DataFrame,
                 method: str, bin_width_mm: float | None = None,
                 mode: str | None = None,
                 preferred_mode: str | None = None) -> pd.DataFrame:
    """Return true/predicted density data in the exact template layout."""
    pred_col = f"pred_{method}"
    columns = [
        "true_diameter", "predicted_diameter", "frequency", "mean_abs_error",
        "mean_residual", "local_point_density", "marker_size", "colour_scale",
        "colour_cap", "marker", "plot_mae_mm", "plot_mape_percent",
        "plot_r2_density", "plot_accuracy_percent",
    ]
    if pred_col not in predictions.columns:
        return pd.DataFrame(columns=columns)
    data = _primary_evaluation_rows(predictions.copy(), mode, preferred_mode)
    data = data[["true_diameter", pred_col]].dropna().rename(
        columns={pred_col: "predicted_diameter"}
    )
    if bin_width_mm:
        for field in ("true_diameter", "predicted_diameter"):
            data[field] = np.round(data[field] / bin_width_mm) * bin_width_mm
    data["residual"] = data["predicted_diameter"] - data["true_diameter"]
    data["abs_error"] = data["residual"].abs()
    grouped = data.groupby(["true_diameter", "predicted_diameter"], as_index=False).agg(
        frequency=("predicted_diameter", "size"),
        mean_abs_error=("abs_error", "mean"),
        mean_residual=("residual", "mean"),
    )
    cap = max(float(grouped["frequency"].max()), 1.0) if not grouped.empty else 1.0
    grouped["local_point_density"] = grouped["frequency"].astype(float)
    grouped["marker_size"] = 18.0 + 72.0 * np.sqrt(
        np.clip(grouped["local_point_density"], 1.0, cap) / cap
    )
    selected_split_metrics = _primary_evaluation_rows(
        per_split.copy(), mode, preferred_mode
    )
    if "Method" in selected_split_metrics.columns:
        selected_split_metrics = selected_split_metrics[
            selected_split_metrics["Method"].astype(str) == method
        ]
    def metric_mean(column: str) -> float:
        if column not in selected_split_metrics.columns:
            return float("nan")
        return float(pd.to_numeric(
            selected_split_metrics[column], errors="coerce"
        ).mean())

    means = pd.Series({
        "MAE_mm": metric_mean("MAE_mm"),
        "MAPE_percent": metric_mean("MAPE_percent"),
        "R2_score": metric_mean("R2_score"),
    })
    grouped["colour_scale"] = "linear_white_yellow_orange_red_violet"
    grouped["colour_cap"] = cap
    grouped["marker"] = "scatter_points"
    grouped["plot_mae_mm"] = means.get("MAE_mm", np.nan)
    grouped["plot_mape_percent"] = means.get("MAPE_percent", np.nan)
    grouped["plot_r2_density"] = means.get("R2_score", np.nan)
    accuracy = metric_mean("Accuracy")
    if not np.isnan(accuracy) and accuracy <= 1.0:
        accuracy *= 100.0
    grouped["plot_accuracy_percent"] = accuracy
    return grouped[columns].sort_values(
        ["local_point_density", "true_diameter", "predicted_diameter"]
    ).reset_index(drop=True)


def diameter_distribution_rows(known_gdf, unknown_gdf, predictions) -> pd.DataFrame:
    """Compare available and approximated diameters by count and length."""
    columns = ["bin_left_mm", "bin_right_mm", "bin_mid_mm", "avail_units",
               "approx_units", "total_units", "avail_length", "approx_length", "total_length"]
    known_d = pd.to_numeric(known_gdf["diameter_mm"], errors="coerce")
    approx_d = pd.Series(np.asarray(predictions, dtype=float))
    combined = pd.concat([known_d.dropna().reset_index(drop=True), approx_d.dropna()])
    if combined.empty:
        return pd.DataFrame(columns=columns)
    left = np.floor(combined.min() / 50.0) * 50.0
    right = np.ceil(combined.max() / 50.0) * 50.0 + 50.0
    edges = np.arange(left, right + 0.1, 50.0)
    known_lengths = pd.to_numeric(
        known_gdf.get("length_km", pd.Series(0.0, index=known_gdf.index)),
        errors="coerce",
    ).fillna(0.0).reset_index(drop=True)
    approx_lengths = pd.to_numeric(
        unknown_gdf.get("length_km", pd.Series(0.0, index=unknown_gdf.index)),
        errors="coerce",
    ).fillna(0.0).reset_index(drop=True)
    rows = []
    for lo, hi in zip(edges, edges[1:]):
        last = hi == edges[-1]
        known_mask = (known_d.reset_index(drop=True) >= lo) & (
            known_d.reset_index(drop=True) <= hi if last else known_d.reset_index(drop=True) < hi)
        approx_mask = (approx_d >= lo) & (approx_d <= hi if last else approx_d < hi)
        avail_units, approx_units = int(known_mask.sum()), int(approx_mask.sum())
        avail_length = float(known_lengths[known_mask].sum())
        approx_length = float(approx_lengths[approx_mask].sum())
        rows.append({"bin_left_mm": lo, "bin_right_mm": hi, "bin_mid_mm": (lo + hi) / 2,
                     "avail_units": avail_units, "approx_units": approx_units,
                     "total_units": avail_units + approx_units,
                     "avail_length": avail_length, "approx_length": approx_length,
                     "total_length": avail_length + approx_length})
    return pd.DataFrame(rows, columns=columns)


def method_comparison_rows(per_split: pd.DataFrame) -> pd.DataFrame:
    """Aggregate all methods in the exact method-comparison template layout."""
    columns = ["Split_Mode", "Method", "N_splits"]
    for metric in ("MAE_mm", "MAPE_percent", "R2", "Accuracy_percent"):
        columns.extend([f"{metric}_mean", f"{metric}_std", f"{metric}_min", f"{metric}_max"])
    rows = []
    for (mode, method), group in per_split.groupby(
        ["Evaluation_Mode", "Method"], dropna=False, sort=False
    ):
        row = {"Split_Mode": mode, "Method": method, "N_splits": int(len(group))}
        source_columns = {"MAE_mm": "MAE_mm", "MAPE_percent": "MAPE_percent",
                          "R2": "R2_score", "Accuracy_percent": "Accuracy"}
        for output_metric, source in source_columns.items():
            values = pd.to_numeric(group.get(source), errors="coerce").dropna() if source in group else pd.Series(dtype=float)
            if output_metric == "Accuracy_percent" and not values.empty and values.max() <= 1.0:
                values = values * 100.0
            for suffix, value in (("mean", values.mean()), ("std", values.std()),
                                  ("min", values.min()), ("max", values.max())):
                if values.empty:
                    formatted_value = np.nan
                elif output_metric in ("MAE_mm", "MAPE_percent"):
                    formatted_value = round(float(value), 6 if suffix == "std" else (3 if suffix == "mean" else 2))
                elif output_metric == "R2":
                    formatted_value = round(float(value), 6 if suffix == "std" else (5 if suffix == "mean" else 4))
                else:
                    formatted_value = round(float(value), 6)
                row[f"{output_metric}_{suffix}"] = formatted_value
        rows.append(row)
    return pd.DataFrame(rows, columns=columns)


# ---------------------------------------------------------------------------
# Method-comparison workbook
# ---------------------------------------------------------------------------

def _style_header_row(sheet, row):
    """Apply the shared blue table-header style."""
    for cell in sheet[row]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="5B9BD5")


def _aggregate_cv_importances(frame):
    """Mean/std importance per feature across all folds of one mode.

    Features missing in a fold count as zero importance for that fold.
    """
    if frame.empty:
        return []
    pivot = frame.pivot_table(
        index="Feature", columns="Split", values="Importance", aggfunc="mean"
    ).fillna(0.0)
    mean = pivot.mean(axis=1)
    std = pivot.std(axis=1, ddof=1).fillna(0.0)
    total = float(mean.sum())
    weight = mean / total if total > 0 else mean
    ordered = sorted(mean.index, key=lambda feature: (-mean[feature], feature))
    return [
        [rank, feature, float(mean[feature]), float(std[feature]),
         float(weight[feature]), int(pivot.shape[1]), describe_feature(feature)]
        for rank, feature in enumerate(ordered, start=1)
    ]


def _append_table(sheet, table, first_width=32, other_width=18):
    """Append a DataFrame with a styled header row below the current content."""
    sheet.append(list(table.columns))
    header_row = sheet.max_row
    for values in table.itertuples(index=False):
        sheet.append([None if pd.isna(value) else value for value in values])
    _style_header_row(sheet, header_row)
    sheet.freeze_panes = f"B{header_row + 1}"
    sheet.auto_filter.ref = (
        f"A{header_row}:{get_column_letter(len(table.columns))}{sheet.max_row}"
    )
    sheet.column_dimensions["A"].width = first_width
    for index in range(2, len(table.columns) + 1):
        sheet.column_dimensions[get_column_letter(index)].width = other_width


def _write_country_sheets(workbook, country_summary, country_table, country_info,
                          feature_method):
    """Add the per-country comparison of the cross-validation strategies."""
    info = country_info or {}
    largest = info.get("largest_country", "n/a")
    covered = info.get("unknown_covered_share")
    covered_text = f"{covered:.1%}" if isinstance(covered, float) and covered == covered else "n/a"

    sheet = workbook.create_sheet("Country Summary")
    for row in (
        ["Per-country comparison of cross-validation strategies", feature_method],
        ["Reference strategy", "Stratified"],
        ["Pooled value", "Over all test folds; every known pipeline is predicted once per strategy"],
        ["Country-averaged MAE", "MAE per country_start, then the unweighted mean over countries"],
        ["Network-weighted MAE", "MAE per country weighted by the country's pipelines without a known diameter"],
        ["Unknown pipelines covered", f"{covered_text} of {info.get('unknown_total', 'n/a')} lie in countries with known test pipelines"],
        ["Largest country", f"{largest} (most known pipelines)"],
        ["Fold difference", "Strategy minus reference on the same test fold; negative MAE difference = better"],
        [],
    ):
        sheet.append(row)
    sheet["A1"].font = Font(bold=True)
    sheet.column_dimensions["B"].width = 30
    _append_table(sheet, country_summary, first_width=30, other_width=24)
    sheet.column_dimensions["B"].width = 30

    sheet = workbook.create_sheet("Country Metrics")
    _append_table(sheet, country_table, first_width=14, other_width=20)


def write_method_comparison_workbook(
    output_path,
    method_comparison,
    feat_imp_rows,
    cv_sheet_names,
    feature_method,
    country_summary=None,
    country_table=None,
    country_info=None,
):
    """Write method metrics, country metrics and CV feature importances to Excel.

    One sheet holds the method-comparison metrics. If given, two sheets hold
    the per-country comparison of the strategies for ``feature_method``.
    Each cross-validation strategy in ``cv_sheet_names`` (evaluation mode ->
    sheet name) gets a sheet with the fold-averaged feature importances of
    ``feature_method``. The workbook is rewritten entirely.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    workbook = Workbook()
    workbook.remove(workbook.active)

    sheet = workbook.create_sheet("Method Comparison")
    sheet.append(list(method_comparison.columns))
    for values in method_comparison.itertuples(index=False):
        sheet.append([None if pd.isna(value) else value for value in values])
    _style_header_row(sheet, 1)
    sheet.freeze_panes = "A2"
    sheet.column_dimensions["A"].width = 32
    sheet.column_dimensions["B"].width = 29
    for index in range(3, len(method_comparison.columns) + 1):
        sheet.column_dimensions[get_column_letter(index)].width = 18

    if country_summary is not None and not country_summary.empty:
        _write_country_sheets(
            workbook, country_summary, country_table, country_info, feature_method
        )

    frame = pd.DataFrame(feat_imp_rows)
    required = {"Evaluation_Mode", "Method", "Split", "Feature", "Importance"}
    if not frame.empty and required.issubset(frame.columns):
        frame["Importance"] = pd.to_numeric(frame["Importance"], errors="coerce")
        frame = frame.dropna(subset=["Importance"])
        frame = frame[frame["Method"] == feature_method]
    else:
        frame = pd.DataFrame(columns=sorted(required))

    for mode, sheet_name in cv_sheet_names.items():
        mode_frame = frame[frame["Evaluation_Mode"] == mode]
        sheet = workbook.create_sheet(sheet_name)
        sheet.append(["Cross-validation feature importance", feature_method])
        sheet.append(["Evaluation mode", mode])
        sheet.append(["Aggregation", "Mean and standard deviation of impurity-based importance across folds"])
        sheet.append(["Scope", "All encoded model features, including zero importance"])
        sheet.append(["Status", "Fitted" if not mode_frame.empty else "No feature weights recorded for this mode"])
        header_row = sheet.max_row + 1
        sheet.append(["Rank", "Feature", "Importance (mean)", "Importance (std)",
                      "Weight (%)", "N_folds", "Description"])
        for row in _aggregate_cv_importances(mode_frame):
            sheet.append(row)
            sheet.cell(sheet.max_row, 3).number_format = "0.000000"
            sheet.cell(sheet.max_row, 4).number_format = "0.000000"
            sheet.cell(sheet.max_row, 5).number_format = "0.00%"
            sheet.cell(sheet.max_row, 7).alignment = Alignment(wrap_text=True, vertical="top")
        _style_header_row(sheet, header_row)
        sheet.freeze_panes = f"C{header_row + 1}"
        sheet.auto_filter.ref = f"A{header_row}:G{sheet.max_row}"
        for column, width in {"A": 38, "B": 40, "C": 18, "D": 18, "E": 12,
                              "F": 10, "G": 95}.items():
            sheet.column_dimensions[column].width = width

    workbook.save(output_path)
    workbook.close()


# ---------------------------------------------------------------------------
# Writers
# ---------------------------------------------------------------------------


def write_production_statistics(
    output_dir,
    results: dict,
    known_gdf,
    unknown_gdf,
    network_preds,
    method: str,
    main_cv_label: str,
    level_labels: dict[int, str],
    level_name,
) -> None:
    """Write the statistics of the production diameter model.

    results is the dictionary returned by ``run_evaluation`` (keys
    per_split_rows, predictions_dfs, masked_rows, unknown_levels).
    known_gdf holds the pipelines with a known diameter, unknown_gdf the
    approximated pipelines, and network_preds their predicted diameters.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    per_split_df = pd.DataFrame(results["per_split_rows"])
    pred_df_all = pd.concat(results["predictions_dfs"], ignore_index=True) \
        if results["predictions_dfs"] else pd.DataFrame()

    metric_rows(pred_df_all, method, preferred_mode=main_cv_label).to_csv(
        output_dir / "cl_mae_mape_accuracy_per_size.csv", index=False)
    density_rows(
        pred_df_all, per_split_df, method, preferred_mode=main_cv_label
    ).to_csv(output_dir / "cl_true_vs_predicted_density.csv", index=False)
    diameter_distribution_rows(known_gdf, unknown_gdf, network_preds).to_csv(
        output_dir / "diam_dist_comparison_thisDataset.csv", index=False)
    levels_df = information_level_rows(
        per_split_df, results.get("masked_rows", []),
        results.get("unknown_levels"), method, main_cv_label,
        level_labels, level_name,
    )
    if not levels_df.empty:
        levels_df.to_csv(output_dir / "cl_information_levels.csv", index=False)


def write_method_comparison(
    output_dir,
    results: dict,
    method: str,
    cv_modes,
    cv_sheet_names: dict[str, str],
    level_labels: dict[int, str],
    level_name,
    country_tables=None,
) -> None:
    """Write the method-comparison files.

    The per-size metrics, density and information levels cover only
    ``method``, once per cross-validation strategy in ``cv_modes`` (leading
    Evaluation_Mode column). ``method_comparison.csv`` keeps every method for
    every strategy. country_tables is the tuple (country_summary,
    country_table, predictions_long, country_info) returned by
    ``country_metric_tables``.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    per_split_df = pd.DataFrame(results["per_split_rows"])
    pred_df_all = pd.concat(results["predictions_dfs"], ignore_index=True) \
        if results["predictions_dfs"] else pd.DataFrame()

    def per_mode(build) -> pd.DataFrame:
        frames = [build(mode).assign(Evaluation_Mode=mode) for mode in cv_modes]
        combined = pd.concat(frames, ignore_index=True)
        return combined[["Evaluation_Mode"] + [
            column for column in combined.columns if column != "Evaluation_Mode"
        ]]

    per_mode(
        lambda mode: metric_rows(pred_df_all, method, mode=mode)
    ).to_csv(
        output_dir / "extraTrees_classifier_fe_mae_mape_r2_accuracy_per_size.csv",
        index=False)
    per_mode(
        lambda mode: density_rows(pred_df_all, per_split_df, method, mode=mode)
    ).to_csv(
        output_dir / "extraTrees_classifier_fe_true_vs_predicted_density.csv",
        index=False)
    levels_df = per_mode(
        lambda mode: information_level_rows(
            per_split_df, results.get("masked_rows", []),
            results.get("unknown_levels"), method, mode,
            level_labels, level_name)
    )
    if not levels_df.empty:
        levels_df.to_csv(
            output_dir / "extraTrees_classifier_fe_information_levels.csv",
            index=False)
    method_comparison_df = method_comparison_rows(per_split_df)
    method_comparison_df.to_csv(output_dir / "method_comparison.csv", index=False)

    country_summary, country_table, predictions_long, country_info = (
        country_tables or (pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), {})
    )
    if not predictions_long.empty:
        predictions_long.to_csv(
            output_dir / "extraTrees_classifier_fe_cv_predictions.csv",
            index=False)
    workbook_path = output_dir / "method_comparison.xlsx"
    try:
        write_method_comparison_workbook(
            workbook_path, method_comparison_df, results["feat_imp"],
            cv_sheet_names, method,
            country_summary=country_summary,
            country_table=country_table,
            country_info=country_info,
        )
        print(f"  Method comparison workbook saved: {workbook_path}")
    except PermissionError:
        warnings.warn(
            f"Could not write {workbook_path}; close it in Excel and rerun. "
            "method_comparison.csv was written."
        )
