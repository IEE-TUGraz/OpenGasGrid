# =============================================================================
# OpenGasGrid RESEARCH SOFTWARE - MODULE INFORMATION
# File: main.py
# Module role: Production entry point for pipeline-diameter approximation and result generation.
# Top-level functions: _print_header, _print_section, _size_series, _kfold_splits,
#                      compute_target_size_distribution, run_evaluation,
#                      run_full_network_prediction, save_outputs,
#                      run_method_comparison_cli, main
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
"""main.py - Entry point for pipeline_diameter_method_comparison.

Run with:
    python main.py

Outputs include the final network, curated plot data, pressure reports, and
selected diagrams.
"""
from __future__ import annotations

import os
import sys
import warnings
os.environ.setdefault(
    "PYTHONWARNINGS",
    "ignore:`sklearn.utils.parallel.delayed` should be used with:UserWarning",
)
warnings.filterwarnings(
    "ignore",
    message="`sklearn.utils.parallel.delayed` should be used with",
    category=UserWarning,
)
import time
import traceback
import warnings

import geopandas as gpd
import numpy as np
import pandas as pd

import config
from country_metrics import country_metric_tables
from cross_validation import (
    make_kfold_splits,
    normalize_country_codes,
    undersample_train_by_country,
)
from data_loading import (
    load_allowed_diameters,
    load_geojson,
    load_geojson_full,
    snap_known_diameters_to_allowed,
    summarise_dataset,
)
from evaluation import build_predictions_frame, compute_metrics
from feature_engineering import FeatureBuilder, compute_topology_features, compute_pipeline_chains, compute_parallel_pipelines
from models import (
    ALL_METHODS,
    predict_full_network,
)
from pressure_workflow import COLUMNS, run_pressure_approximation
from matching.final_layer_schema import PROVENANCE_LABELS
from dataset_statistics.approximation import (
    write_method_comparison,
    write_production_statistics,
)
from dataset_statistics.dataset_workbook import write_feature_statistics

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _print_header(text: str) -> None:
    """Print the main console heading for an approximation run."""
    line = "=" * 70
    print(f"\n{line}\n  {text}\n{line}")


def _print_section(text: str) -> None:
    """Print a clearly separated workflow section heading."""
    print(f"\n--- {text} ---")


# ---------------------------------------------------------------------------
# Main evaluation loop
# ---------------------------------------------------------------------------

def _size_series(gdf: gpd.GeoDataFrame) -> pd.Series:
    """Return the normalized pipeline size-class series."""
    if "size" not in gdf.columns:
        return pd.Series(["unknown"] * len(gdf), index=gdf.index, dtype=str)
    return gdf["size"].fillna("unknown").astype(str)


def _kfold_splits(
    gdf: gpd.GeoDataFrame,
    n_splits: int,
    random_state: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Compatibility wrapper around the shared CV partition function."""
    return make_kfold_splits(
        gdf,
        n_splits=n_splits,
        random_state=random_state,
    )


def compute_target_size_distribution(full_gdf: gpd.GeoDataFrame) -> dict[str, float]:
    """Target S/M/L distribution from all segments that will be predicted/kept."""
    shares = _size_series(full_gdf).value_counts(normalize=True)
    return {str(size): float(share) for size, share in shares.items()}


def run_evaluation(
    gdf: gpd.GeoDataFrame,
    allowed_diameters: np.ndarray,
    methods: list[tuple[str, object]] | None = None,
    comparison_splits: bool = False,
    network_gdf: gpd.GeoDataFrame | None = None,
) -> dict:
    """Run the selected method over all configured folds. Returns collected results.

    With ``network_gdf`` (the full network from ``load_geojson_full``) and
    ``config.CV_FULL_NETWORK_GRAPH``, the graph, corridors, and parallel
    groups are built from the full network, as in the full-network
    prediction. ``gdf`` must then be the known-diameter rows of that file;
    its rows are re-indexed to their full-network positions. The result also
    contains the information levels of the pipelines without known diameter.
    """
    selected_methods = ALL_METHODS if methods is None else methods
    graph_gdf = gdf
    unknown_gdf = None
    if network_gdf is not None and config.CV_FULL_NETWORK_GRAPH:
        known_index = network_gdf.index[network_gdf["diameter_known"].to_numpy()]
        if len(known_index) == len(gdf):
            gdf = gdf.set_axis(known_index)
            graph_gdf = network_gdf
            unknown_gdf = network_gdf[~network_gdf["diameter_known"]]
        else:
            warnings.warn(
                f"Known rows differ between loaders ({len(gdf)} vs "
                f"{len(known_index)}); cross-validation uses the known-only graph."
            )
    graph_label = "full network" if graph_gdf is not gdf else "known pipelines only"
    _print_header(f"COMPUTING TOPOLOGY FEATURES (once, {graph_label})")
    t0 = time.time()
    topology_df, G = compute_topology_features(graph_gdf)
    chain_df    = compute_pipeline_chains(graph_gdf, G)
    parallel_df = compute_parallel_pipelines(graph_gdf, topology_df)
    n_chains    = int((chain_df["chain_id"] >= 0).sum())
    n_par       = int((parallel_df["parallel_group_id"] >= 0).sum())
    n_par_grp   = int(parallel_df["parallel_group_id"].nunique()) - (1 if -1 in parallel_df["parallel_group_id"].values else 0)
    print(f"  Topology computed in {time.time() - t0:.1f}s - "
          f"{len(topology_df.columns)} features, {len(gdf)} segments, "
          f"{n_chains} in chains, {n_par} in {n_par_grp} parallel groups")

    # Information levels of the pipelines that will be approximated, i.e.
    # which known diameters are nearby when all known pipelines are used.
    unknown_levels = None
    if unknown_gdf is not None and len(unknown_gdf):
        order = list(gdf.index) + list(unknown_gdf.index)
        level_fb = FeatureBuilder(
            gdf, unknown_gdf, topology_df.loc[order], G,
            chain_df.loc[order], parallel_df.loc[order],
        )
        unknown_levels = level_fb.information_levels(unknown_gdf)
        print("  Pipelines without known diameter by information level:")
        for level, count in unknown_levels.value_counts().sort_index().items():
            print(f"    {config.information_level_name(level)} "
                  f"{config.INFORMATION_LEVEL_LABELS[level]}: "
                  f"{count} ({100.0 * count / len(unknown_levels):.1f}%)")

    all_per_split_rows:  list[dict] = []
    all_masked_rows:     list[dict] = []  # metrics with hidden neighbour information
    all_predictions_dfs: list[pd.DataFrame] = []
    all_best_params:     list[dict] = []
    all_feat_imp:        list[dict] = []
    all_network_splits:  list[dict] = []  # all-split data for mean network plot

    n_folds = config.MAIN_CV_FOLDS
    folds = _kfold_splits(gdf, n_splits=n_folds, random_state=42)
    print(
        f"  {n_folds}-fold partition verified: all {len(gdf)} elements "
        "occur exactly once in the test folds."
    )

    evaluation_splits: list[
        tuple[str, int, int, int, np.ndarray, np.ndarray]
    ] = []
    evaluation_splits.extend(
        (
            "Stratified K-Fold" if comparison_splits else config.MAIN_CV_LABEL,
            fold_id,
            1,
            seed,
            train_idx,
            test_idx,
        )
        for fold_id, ((train_idx, test_idx), seed) in enumerate(
            zip(folds, config.SEEDS),
            start=1,
        )
    )
    if comparison_splits:
        if not config.COUNTRY_UNDERSAMPLE_ENABLED:
            print("  Country undersampling disabled: stratified folds only.")
        for cap_factor in config.COUNTRY_UNDERSAMPLE_ACTIVE_FACTORS:
            label = config.country_undersample_label(cap_factor)
            print(
                f"  Country-undersampled training folds (cap = "
                f"{cap_factor:g} x median rows per country_start):"
            )
            undersampled_folds = undersample_train_by_country(
                gdf,
                folds,
                cap_factor=cap_factor,
                random_state=42,
            )
            evaluation_splits.extend(
                (label, fold_id, 1, seed, train_idx, test_idx)
                for fold_id, ((train_idx, test_idx), seed) in enumerate(
                    zip(undersampled_folds, config.SEEDS),
                    start=1,
                )
            )
        if config.COUNTRY_UNDERSAMPLE_ACTIVE_FACTORS:
            print(
                "  Country-undersampled partitions verified: test folds identical to "
                "the stratified partition."
            )

    for evaluation_mode, split_id, repeat, seed, train_idx, test_idx in evaluation_splits:
        _print_header(
            f"{evaluation_mode} | K-FOLD {split_id}/{n_folds} | MODEL SEED {seed} "
            f"(~90% TRAIN, ~10% TEST)"
        )

        train_gdf = gdf.iloc[train_idx]
        test_gdf = gdf.iloc[test_idx]

        train_gdf = train_gdf.reset_index(drop=False)  # keep original index
        test_gdf  = test_gdf.reset_index(drop=False)

        # Align topology features to train/test indices
        topo_tr = topology_df.loc[train_gdf["index"]] if "index" in train_gdf.columns else topology_df.iloc[:len(train_gdf)]
        topo_te = topology_df.loc[test_gdf["index"]]  if "index" in test_gdf.columns  else topology_df.iloc[:len(test_gdf)]
        topo_split = pd.concat([topo_tr, topo_te])

        # Align chain features the same way
        chain_tr = chain_df.loc[train_gdf["index"]] if "index" in train_gdf.columns else chain_df.iloc[:len(train_gdf)]
        chain_te = chain_df.loc[test_gdf["index"]]  if "index" in test_gdf.columns  else chain_df.iloc[:len(test_gdf)]
        chain_split = pd.concat([chain_tr, chain_te])

        # Align parallel features the same way
        par_tr = parallel_df.loc[train_gdf["index"]] if "index" in train_gdf.columns else parallel_df.iloc[:len(train_gdf)]
        par_te = parallel_df.loc[test_gdf["index"]]  if "index" in test_gdf.columns  else parallel_df.iloc[:len(test_gdf)]
        par_split = pd.concat([par_tr, par_te])

        # Reset for FeatureBuilder
        train_gdf = train_gdf.set_index("index") if "index" in train_gdf.columns else train_gdf
        test_gdf  = test_gdf.set_index("index")  if "index" in test_gdf.columns  else test_gdf

        fb = FeatureBuilder(train_gdf, test_gdf, topo_split, G, chain_split, par_split)

        y_test = test_gdf["diameter_mm"].to_numpy(dtype=float)

        split_method_results: list[dict] = []

        for method_name, method_fn in selected_methods:
            reported_method_name = method_name
            _print_section(reported_method_name)
            t_start = time.time()
            try:
                res = method_fn(
                    train_gdf=train_gdf,
                    test_gdf=test_gdf,
                    fb=fb,
                    allowed_diameters=allowed_diameters,
                    seed=seed,
                )
                preds = np.asarray(res["predictions"], dtype=float)
                res["method"] = reported_method_name

                extra: dict = {
                    "Evaluation_Mode": evaluation_mode,
                    "Repeat": repeat,
                }
                if "accuracy" in res:
                    extra["Accuracy"] = round(float(res["accuracy"]), 4)
                if "n_classes" in res:
                    extra["N_Classes"] = res["n_classes"]

                row = compute_metrics(
                    y_test, preds, reported_method_name, split_id, seed, extra
                )
                all_per_split_rows.append(row)
                split_method_results.append(res)

                for level, masked in res.get("masked_predictions", {}).items():
                    all_masked_rows.append(compute_metrics(
                        y_test, masked, reported_method_name, split_id, seed, {
                            "Evaluation_Mode": evaluation_mode,
                            "Repeat": repeat,
                            "Information_Level": level,
                            "Accuracy": round(float(np.mean(np.abs(masked - y_test) < 1e-3)), 4),
                        },
                    ))

                # Best params
                if res.get("best_params"):
                    all_best_params.append({
                        "Evaluation_Mode": evaluation_mode,
                        "Repeat": repeat,
                        "Split": split_id, "Seed": seed, "Method": reported_method_name,
                        **{str(k): str(v) for k, v in res["best_params"].items()},
                    })

                # Feature importance
                if res.get("feature_importances"):
                    for feat, imp in res["feature_importances"]:
                        all_feat_imp.append({
                            "Split": split_id, "Seed": seed,
                            "Evaluation_Mode": evaluation_mode,
                            "Repeat": repeat,
                            "Method": reported_method_name, "Feature": feat, "Importance": imp,
                        })

                elapsed = time.time() - t_start
                print(f"  MAE={row['MAE_mm']:.1f} mm  "
                      f"MAPE={row['MAPE_percent']:.1f}%  "
                      f"RMSE={row['RMSE_mm']:.1f} mm  "
                      f"R²={row['R2_score']:.4f}  [{elapsed:.1f}s]")

            except Exception as exc:
                warnings.warn(
                    f"[{reported_method_name}] failed on split {split_id}: {exc}"
                )
                traceback.print_exc()

        # Collect predictions
        pred_df = build_predictions_frame(test_gdf, split_id, seed, split_method_results)
        pred_df.insert(0, "Evaluation_Mode", evaluation_mode)
        pred_df.insert(1, "Repeat", repeat)
        all_predictions_dfs.append(pred_df)

        # Accumulate best-method test results across all splits for the mean network plot
        best_res = next(
            (r for r in split_method_results
             if r["method"] == "ExtraTrees Classifier + FE"),
            None,
        )
        if best_res and evaluation_mode in (config.MAIN_CV_LABEL, "Stratified K-Fold"):
            all_network_splits.append({
                "feature_ids":    test_gdf.index.to_numpy(),
                "true_diameters": test_gdf["diameter_mm"].to_numpy(dtype=float),
                "preds":          np.asarray(best_res["predictions"], dtype=float),
            })

    return {
        "per_split_rows":    all_per_split_rows,
        "predictions_dfs":   all_predictions_dfs,
        "best_params":       all_best_params,
        "feat_imp":          all_feat_imp,
        "network_all_splits": all_network_splits,
        "chain_df":           chain_df,
        "parallel_df":        parallel_df,
        "masked_rows":        all_masked_rows,
        "unknown_levels":     unknown_levels,
    }


def _write_combined_network_layer(full_gdf: gpd.GeoDataFrame) -> None:
    """Write the jointly approximated pipeline network with canonical fields."""
    full_gdf = full_gdf.copy()
    if "diameter_mm" in full_gdf.columns:
        full_gdf["diameter"] = full_gdf["diameter_mm"]
        full_gdf = full_gdf.drop(columns=["diameter_mm"])
    if "diameter" in full_gdf.columns:
        full_gdf["diameter"] = pd.to_numeric(
            full_gdf["diameter"], errors="coerce"
        ).round(0).astype("Int64")
    if "length_km" in full_gdf.columns:
        if "length" in full_gdf.columns:
            full_gdf["length"] = full_gdf["length"].combine_first(full_gdf["length_km"])
        else:
            full_gdf["length"] = full_gdf["length_km"]
        full_gdf = full_gdf.drop(columns=["length_km"])
    if "length" in full_gdf.columns:
        full_gdf["length"] = pd.to_numeric(full_gdf["length"], errors="coerce").round(3)
    for internal, public in (
        ("pressure_bar", "pressure_upper"),
        ("pressure_min_bar", "pressure_lower"),
    ):
        if internal in full_gdf.columns:
            full_gdf[public] = full_gdf[internal]
            full_gdf = full_gdf.drop(columns=[internal])
    for public, aliases in (
        ("element_provenance", ("source", "Source")),
        ("diameter_provenance", ("diameter_source",)),
        ("pressure_upper_provenance", ("pressure_source",)),
    ):
        for alias in aliases:
            if alias not in full_gdf.columns:
                continue
            if public in full_gdf.columns:
                current = full_gdf[public].replace(r"^\s*$", pd.NA, regex=True)
                fallback = full_gdf[alias].replace(r"^\s*$", pd.NA, regex=True)
                full_gdf[public] = current.combine_first(fallback)
            else:
                full_gdf[public] = full_gdf[alias]
            full_gdf = full_gdf.drop(columns=[alias])
    for column in (
        "element_provenance",
        "diameter_provenance",
        "pressure_upper_provenance",
        "pressure_lower_provenance",
    ):
        if column in full_gdf.columns:
            full_gdf[column] = full_gdf[column].replace(PROVENANCE_LABELS)
    if "element_provenance" not in full_gdf.columns:
        full_gdf["element_provenance"] = "ENTSOG"
    else:
        full_gdf["element_provenance"] = (
            full_gdf["element_provenance"]
            .replace(r"^\s*$", "ENTSOG", regex=True)
            .fillna("ENTSOG")
        )
    full_gdf = full_gdf.drop(
        columns=["diameter_known", "diameter_mm_predicted"],
        errors="ignore",
    )
    for endpoint in ("start", "end"):
        original = f"_original_node_{endpoint}"
        target = f"node_{endpoint}"
        if original in full_gdf.columns:
            full_gdf[target] = full_gdf[original]
            full_gdf = full_gdf.drop(columns=[original])
    full_gdf = full_gdf.drop(columns=["_network_layer"], errors="ignore")
    ordered_columns = [
        column for column in COLUMNS["PIPE"] if column in full_gdf.columns
    ]
    full_gdf = full_gdf[ordered_columns]
    path = config.OUTPUT_FULL_NETWORK
    path.parent.mkdir(parents=True, exist_ok=True)
    full_gdf.to_file(str(path), driver="GeoJSON")
    print(f"  Combined network layer: {path} ({len(full_gdf)} elements)")


def run_full_network_prediction(
    full_gdf: gpd.GeoDataFrame,
    known_gdf: gpd.GeoDataFrame,
    allowed: np.ndarray,
) -> tuple[gpd.GeoDataFrame, np.ndarray]:
    """Train best method on all known segments, predict all unknown ones.

    Returns (unknown_gdf, predictions_array).
    """
    _print_header("FULL-NETWORK PREDICTION (best method - all known -> all unknown)")

    # Keep original indices so topo lookup is consistent with FeatureBuilder expectations
    known_mask   = full_gdf["diameter_known"]
    known_full   = full_gdf[known_mask].copy()   # original index preserved
    unknown_full = full_gdf[~known_mask].copy()  # original index preserved

    print(f"  Known segments:   {len(known_full)}")
    print(f"  Unknown segments: {len(unknown_full)}")

    if len(unknown_full) == 0:
        write_feature_statistics(
            config.OUTPUT_DIR / "Dataset_Statistics.xlsx", [],
            "ExtraTrees Classifier + FE",
        )
        print("  No unknown segments - writing full-network GeoJSON with known segments only.")
        known_out = known_full.reset_index(drop=True).copy()
        known_out["diameter_mm_predicted"] = known_out["diameter_mm"]
        if "diameter_provenance" not in known_out.columns:
            known_out["diameter_provenance"] = None
        full_out_gdf = gpd.GeoDataFrame(known_out, geometry="geometry", crs=full_gdf.crs)
        _write_combined_network_layer(full_out_gdf)
        return unknown_full.reset_index(drop=True), np.array([], dtype=float)

    # Compute topology on the full network so features are available for both splits
    _print_section("Computing topology on full network")
    topo_full, G_full = compute_topology_features(full_gdf)
    chain_full    = compute_pipeline_chains(full_gdf, G_full)
    parallel_full = compute_parallel_pipelines(full_gdf, topo_full)

    # Use original indices for topo alignment — must match df.index in FeatureBuilder
    topo_known   = topo_full.loc[known_full.index]
    topo_unknown = topo_full.loc[unknown_full.index]
    topo_combined = pd.concat([topo_known, topo_unknown])

    chain_known   = chain_full.loc[known_full.index]
    chain_unknown = chain_full.loc[unknown_full.index]
    chain_combined = pd.concat([chain_known, chain_unknown])

    par_known   = parallel_full.loc[known_full.index]
    par_unknown = parallel_full.loc[unknown_full.index]
    par_combined = pd.concat([par_known, par_unknown])

    # Pass GDFs with original indices; FeatureBuilder uses df.index for topo lookups
    fb = FeatureBuilder(known_full, unknown_full, topo_combined, G_full, chain_combined, par_combined)

    print("  Full-network model: ExtraTrees Classifier + FE")
    print("  Size bounds: S <600 mm, M 600 to <900 mm, L >=900 mm")

    t0 = time.time()
    feature_importances = []
    preds = predict_full_network(
        known_gdf=known_full,
        unknown_gdf=unknown_full,
        fb=fb,
        allowed_diameters=allowed,
        seed=config.NETWORK_PLOT_SEED,
        feature_importances=feature_importances,
    )
    statistics_path = config.OUTPUT_DIR / "Dataset_Statistics.xlsx"
    write_feature_statistics(
        statistics_path, feature_importances,
        "ExtraTrees Classifier + FE" if len(allowed) else "ExtraTrees Regressor + FE",
    )
    print(f"  Full-network feature weights saved: {statistics_path}")
    print(f"  Predicted {len(preds)} unknown segments in {time.time() - t0:.1f}s")
    print(f"  Predicted diameter range: {preds.min():.0f}-{preds.max():.0f} mm")

    # Reset index for output
    unknown_reset = unknown_full.reset_index(drop=True).copy()
    unknown_reset["diameter_mm_predicted"] = preds

    # Save full-network GeoJSON (known with original diameters + unknown with predictions)
    known_out = known_full.reset_index(drop=True).copy()
    known_out["diameter_mm_predicted"] = known_out["diameter_mm"]
    if "diameter_provenance" not in known_out.columns:
        known_out["diameter_provenance"] = None

    unknown_out = unknown_reset.copy()
    unknown_out["diameter_mm"] = unknown_out["diameter_mm_predicted"]
    unknown_out["diameter_provenance"] = "Approximated"

    full_out = pd.concat(
        [known_out, unknown_out], ignore_index=True
    )
    full_out_gdf = gpd.GeoDataFrame(full_out, geometry="geometry", crs=full_gdf.crs)

    _write_combined_network_layer(full_out_gdf)

    return unknown_reset, preds


# ---------------------------------------------------------------------------
# Statistics outputs
# ---------------------------------------------------------------------------

PRODUCTION_METHOD = "ExtraTrees Classifier + FE"
COMPARISON_REPORT_METHOD = "ExtraTrees Classifier + FE"
COMPARISON_CV_MODES = (
    "Stratified K-Fold",
    *config.COUNTRY_UNDERSAMPLE_LABELS,
)
# Sheet names for the cross-validation strategies of the method comparison.
CV_SHEET_NAMES = {
    "Stratified K-Fold": "Stratified",
    **{
        config.country_undersample_label(factor): f"Undersampled {factor:g}x median"
        for factor in config.COUNTRY_UNDERSAMPLE_ACTIVE_FACTORS
    },
}


def save_outputs(
    results: dict,
    gdf: gpd.GeoDataFrame,
    unknown_gdf: gpd.GeoDataFrame | None = None,
    network_preds: np.ndarray | None = None,
    full_gdf: gpd.GeoDataFrame | None = None,
    unknown_country_counts: pd.Series | None = None,
) -> None:
    """Write the statistics files of a production or method-comparison run.

    With ``unknown_gdf`` and ``network_preds`` the production statistics are
    written, otherwise the method comparison (see
    ``python/dataset_statistics/approximation.py``). ``unknown_country_counts``
    (pipelines without a known diameter per country_start) weights the
    network-weighted MAE of the comparison run.
    """
    if unknown_gdf is not None and network_preds is not None:
        write_production_statistics(
            config.OUTPUT_DIR, results, gdf, unknown_gdf, network_preds,
            PRODUCTION_METHOD, config.MAIN_CV_LABEL,
            config.INFORMATION_LEVEL_LABELS, config.information_level_name,
        )
        return

    # Per-country comparison of the strategies (production method only).
    pred_df_all = pd.concat(results["predictions_dfs"], ignore_index=True) \
        if results["predictions_dfs"] else pd.DataFrame()
    country_tables = country_metric_tables(
        pred_df_all,
        COMPARISON_REPORT_METHOD,
        COMPARISON_CV_MODES,
        reference_mode="Stratified K-Fold",
        unknown_country_counts=unknown_country_counts,
        mode_names=CV_SHEET_NAMES,
    )
    write_method_comparison(
        config.OUTPUT_DIR, results, COMPARISON_REPORT_METHOD,
        COMPARISON_CV_MODES, CV_SHEET_NAMES,
        config.INFORMATION_LEVEL_LABELS, config.information_level_name,
        country_tables=country_tables,
    )


# ---------------------------------------------------------------------------
# Method comparison experiment
# ---------------------------------------------------------------------------

def run_method_comparison_cli() -> None:
    """Evaluate all configured methods and write comparison statistics only."""
    _print_header("PIPELINE DIAMETER METHOD COMPARISON")
    _print_section("Loading known-diameter data")
    gdf = load_geojson(config.INPUT_GEOJSON)
    allowed = load_allowed_diameters(
        config.ALLOWED_DIAM_FILE,
        train_diameters=gdf["diameter_mm"].to_numpy(dtype=float),
    )
    gdf = snap_known_diameters_to_allowed(gdf, allowed)
    summarise_dataset(gdf)
    print(f"  Allowed diameters ({len(allowed)}): {allowed.tolist()}")

    # Comparison mode intentionally stops after cross-validation. It does not
    # alter the full network or execute pressure approximation.
    methods_by_name = dict(ALL_METHODS)
    comparison_methods = [
        ("Mean Global", methods_by_name["Global Mean"]),
        ("Median Global", methods_by_name["Global Median"]),
        ("Mean Per Size Class", methods_by_name["Mean by Size"]),
        ("Median Per Size Class", methods_by_name["Median by Size"]),
        ("ExtraTrees Global No FE", methods_by_name["ExtraTrees Regressor"]),
        ("ExtraTrees Global With FE", methods_by_name["ExtraTrees Regressor + FE"]),
        ("ExtraTrees Classifier No FE", methods_by_name["ExtraTrees Classifier"]),
        ("ExtraTrees Classifier + FE", methods_by_name["ExtraTrees Classifier + FE"]),
    ]
    if not config.ET_REGRESSORS_ENABLED:
        comparison_methods = [
            method for method in comparison_methods
            if method[0] not in ("ExtraTrees Global No FE", "ExtraTrees Global With FE")
        ]
        print("  ExtraTrees regressors disabled (config.ET_REGRESSORS_ENABLED = False).")
    # The full network supplies the graph for cross-validation and, per
    # country, the pipelines without a known diameter that weight the
    # network-weighted MAE; the full network itself is not modified.
    full_gdf = load_geojson_full(config.INPUT_GEOJSON)
    full_gdf = snap_known_diameters_to_allowed(full_gdf, allowed)
    results = run_evaluation(
        gdf,
        allowed,
        methods=comparison_methods,
        comparison_splits=True,
        network_gdf=full_gdf,
    )
    unknown_country_counts = normalize_country_codes(
        full_gdf.loc[~full_gdf["diameter_known"], "country_start"]
        if "country_start" in full_gdf.columns
        else pd.Series(dtype=object)
    ).value_counts()
    save_outputs(results, gdf, unknown_country_counts=unknown_country_counts)
    _print_header("METHOD COMPARISON DONE")
    print(f"  Output directory: {config.OUTPUT_DIR}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """Run the module's command-line entry point."""
    _print_header("PIPELINE DIAMETER METHOD COMPARISON")

    # Load data — known segments only (for evaluation)
    _print_section("Loading data")
    gdf = load_geojson(config.INPUT_GEOJSON)

    # Load allowed diameters
    allowed = load_allowed_diameters(
        config.ALLOWED_DIAM_FILE,
        train_diameters=gdf["diameter_mm"].to_numpy(dtype=float),
    )
    gdf = snap_known_diameters_to_allowed(gdf, allowed)
    summarise_dataset(gdf)
    print(f"  Allowed diameters ({len(allowed)}): {allowed.tolist()}")

    # Load full network (known + unknown) for network-level prediction
    full_gdf = load_geojson_full(config.INPUT_GEOJSON)
    full_gdf = snap_known_diameters_to_allowed(full_gdf, allowed)
    target_size_distribution = compute_target_size_distribution(full_gdf)
    print("  Target size distribution from full network:")
    for size, share in sorted(target_size_distribution.items()):
        print(f"    {size}: {share:.1%}")

    # The normal workflow evaluates only the production model.  The dedicated
    # --comparison-only GUI action remains responsible for all-method runs.
    production_methods = [
        method for method in ALL_METHODS
        if method[0] == "ExtraTrees Classifier + FE"
    ]
    if len(production_methods) != 1:
        raise RuntimeError("ExtraTrees Classifier + FE is not uniquely configured")
    results = run_evaluation(
        gdf, allowed, methods=production_methods, network_gdf=full_gdf,
    )

    # Predict full network using best method (trained on all known segments)
    unknown_gdf, network_preds = run_full_network_prediction(
        full_gdf,
        gdf,
        allowed,
    )

    # Save outputs and diagrams
    save_outputs(
        results,
        gdf,
        unknown_gdf=unknown_gdf,
        network_preds=network_preds,
        full_gdf=full_gdf,
    )

    # Approximate pipeline/node pressures and write the final enriched dataset.
    run_pressure_approximation()

    _print_header("DONE")
    print(f"  Output directory: {config.OUTPUT_DIR}")


if __name__ == "__main__":
    if "--comparison-only" in sys.argv:
        run_method_comparison_cli()
    else:
        main()
