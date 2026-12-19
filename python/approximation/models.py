# =============================================================================
# OpenGasGrid RESEARCH SOFTWARE - MODULE INFORMATION
# File: models.py
# Module role: Implementation of the approved baseline and ExtraTrees regression/classification methods.
# Top-level functions: _augmented_training_set, _has_known_targets,
#                      _size_allowed_class_indices, _enforce_size_class_bounds, _diameter_classes,
#                      _result, _make_extratrees, _predict_bounded_diameters,
#                      _tuned_extratrees_params, method_global_mean, method_global_median,
#                      method_mean_by_size, method_median_by_size,
#                      method_extratrees_regressor, method_extratrees_regressor_fe,
#                      method_extratrees_classifier, method_extratrees_classifier_fe,
#                      predict_full_network
# Classes: None
# Class methods: None
#
# Authors: Marco Quantschnig, Yannick Werner, Sonja Wogrin, Thomas Klatzer
# Institution: Graz University of Technology (TU Graz)
# Institute: Institute of Electricity Economics and Energy Innovation
# Software category: Academic research software
# Version: 1.0
# Revision date: 2026-11-21
# Python compatibility: Python 3.10 or newer
# =============================================================================
"""Implement the supported pipeline-diameter comparison methods.

Every method follows a common result contract containing its display name,
model family, feature set, predictions, parameters, and optional feature
importance. Classifiers additionally return exact-class accuracy. The four
ExtraTrees comparison methods tune their hyperparameters by an inner
cross-validation within the training set (see ``_tuned_extratrees_params``).
Models with engineered features are trained on the training rows plus a copy
with all neighbour information hidden (``_augmented_training_set``).
"""
from __future__ import annotations

import itertools
import warnings
from typing import Any

import geopandas as gpd
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.model_selection import KFold, StratifiedKFold

from config import (
    ET_MAX_FEATURES, ET_MIN_SAMPLES_LEAF, ET_N_ESTIMATORS,
    ET_PARAM_GRID, ET_TUNING_ENABLED, ET_TUNING_FOLDS,
    NEIGHBOR_MASK_AUGMENTATION, NEIGHBOR_MASK_EVALUATION,
    SIZE_PREFERRED,
)
from feature_engineering import FeatureBuilder

MASKED_INFORMATION_LEVELS: tuple[int, ...] = (1, 2, 3)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _augmented_training_set(
    fb: FeatureBuilder,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Append a copy of the training rows with all neighbour information hidden.

    Without this copy the model only sees pipelines with known neighbours,
    although most pipelines to be approximated have none. Disabled by
    ``config.NEIGHBOR_MASK_AUGMENTATION``.
    """
    if not NEIGHBOR_MASK_AUGMENTATION:
        return X_tr, y_tr
    X_masked = fb.masked_engineered_features(fb.train, level=3)
    return np.vstack([X_tr, X_masked]), np.concatenate([y_tr, y_tr])


def _has_known_targets(gdf: gpd.GeoDataFrame) -> bool:
    """True when every row has a known diameter (cross-validation test set)."""
    if "diameter_mm" not in gdf.columns or len(gdf) == 0:
        return False
    values = gdf["diameter_mm"].to_numpy(dtype=float)
    return bool(np.all(np.isfinite(values) & (values > 0)))


def _size_allowed_class_indices(allowed_diameters: np.ndarray, size: str) -> np.ndarray:
    """Return permitted target-class indices for one size class."""
    if size not in SIZE_PREFERRED:
        return np.arange(len(allowed_diameters), dtype=int)
    lower, upper = SIZE_PREFERRED[size]
    mask = np.ones(len(allowed_diameters), dtype=bool)
    if lower is not None:
        mask &= allowed_diameters >= float(lower)
    if upper is not None:
        mask &= allowed_diameters < float(upper)
    idx = np.where(mask)[0]
    return idx if len(idx) else np.arange(len(allowed_diameters), dtype=int)


def _enforce_size_class_bounds(
    pred_cls: np.ndarray,
    sizes: np.ndarray,
    allowed_diameters: np.ndarray,
) -> np.ndarray:
    """Restrict predictions to diameter classes allowed by pipeline size."""
    bounded = np.asarray(pred_cls, dtype=int).copy()
    for size in np.unique(sizes):
        size_key = str(size)
        allowed_idx = _size_allowed_class_indices(allowed_diameters, size_key)
        mask = sizes == size
        if not mask.any() or len(allowed_idx) == len(allowed_diameters):
            continue
        pred_mm = allowed_diameters[np.clip(bounded[mask], 0, len(allowed_diameters) - 1)]
        allowed_mm = allowed_diameters[allowed_idx]
        nearest_local = np.array(
            [allowed_idx[int(np.argmin(np.abs(allowed_mm - value)))] for value in pred_mm],
            dtype=int,
        )
        bounded[mask] = nearest_local
    return bounded


def _diameter_classes(diameters: np.ndarray, allowed_diameters: np.ndarray) -> np.ndarray:
    """Return sorted numeric diameter classes from a fitted estimator."""
    return np.array(
        [int(np.argmin(np.abs(allowed_diameters - d))) for d in diameters],
        dtype=int,
    )


def _result(
    method: str,
    family: str,
    feature_set: str,
    predictions: np.ndarray,
    best_params: dict | None = None,
    feat_imp: list[tuple[str, float]] | None = None,
) -> dict:
    """Package predictions and optional feature metadata consistently."""
    return {
        "method": method,
        "model_family": family,
        "feature_set": feature_set,
        "predictions": predictions,
        "best_params": best_params,
        "feature_importances": feat_imp,
    }


def _make_extratrees(
    classifier: bool,
    params: dict,
    n_estimators: int,
    seed: int,
):
    """Create an ExtraTrees classifier or regressor with the given parameters."""
    estimator = ExtraTreesClassifier if classifier else ExtraTreesRegressor
    return estimator(
        n_estimators=n_estimators,
        random_state=seed,
        n_jobs=-1,
        **params,
    )


def _predict_bounded_diameters(
    model,
    X: np.ndarray,
    gdf: gpd.GeoDataFrame,
    allowed_diameters: np.ndarray,
) -> np.ndarray:
    """Predict diameter classes, enforce size bounds, and map them to mm."""
    pred_cls = model.predict(X).astype(int)
    sizes = (
        gdf["size"].fillna("M").astype(str).to_numpy()
        if "size" in gdf.columns
        else np.array(["M"] * len(gdf))
    )
    pred_cls = _enforce_size_class_bounds(pred_cls, sizes, allowed_diameters)
    return allowed_diameters[np.clip(pred_cls, 0, len(allowed_diameters) - 1)]


def _tuned_extratrees_params(
    train_gdf: gpd.GeoDataFrame,
    fb: FeatureBuilder,
    engineered: bool,
    classifier: bool,
    allowed_diameters: np.ndarray | None,
    seed: int,
) -> tuple[dict, dict]:
    """Select ExtraTrees hyperparameters by inner CV within the training set.

    Every combination of ``ET_PARAM_GRID`` is scored by the validation MAE in
    mm over a stratified ``ET_TUNING_FOLDS``-fold split of ``train_gdf``
    (stratified by diameter class), using ``ET_N_ESTIMATORS`` trees.
    Parameters outside the grid keep the config defaults. For engineered
    features, a fresh FeatureBuilder is created per inner fold so that
    target-derived features of validation rows only use diameters of the
    inner fitting rows. Test data of the outer split is never touched.

    Returns the selected parameters and a dict describing the search.
    """
    defaults = {"max_features": ET_MAX_FEATURES, "min_samples_leaf": ET_MIN_SAMPLES_LEAF}
    keys = list(ET_PARAM_GRID)
    combos = [
        {**defaults, **dict(zip(keys, values))}
        for values in itertools.product(*ET_PARAM_GRID.values())
    ]
    if not ET_TUNING_ENABLED or len(combos) <= 1:
        return (combos[0] if combos else defaults), {"tuning": "disabled"}

    allowed = np.asarray(allowed_diameters if allowed_diameters is not None else [], dtype=float)
    if classifier and len(allowed) == 0:
        raise ValueError("Classifier tuning requires allowed diameter classes.")
    y_mm = train_gdf["diameter_mm"].to_numpy(dtype=float)
    labels = _diameter_classes(y_mm, allowed) if len(allowed) else np.round(y_mm).astype(int)
    n_folds = min(ET_TUNING_FOLDS, len(train_gdf))
    if n_folds < 2:
        return defaults, {"tuning": "skipped (too few training rows)"}

    try:
        with warnings.catch_warnings():
            # Rare diameter classes cannot appear in every inner fold.
            warnings.simplefilter("ignore", UserWarning)
            splits = list(
                StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
                .split(np.zeros(len(labels)), labels)
            )
    except ValueError:
        splits = list(
            KFold(n_splits=n_folds, shuffle=True, random_state=seed)
            .split(np.zeros(len(labels)))
        )

    X_basic = None if engineered else fb.basic_features()[0]
    abs_errors = np.zeros(len(combos), dtype=float)
    for fit_idx, val_idx in splits:
        val_gdf = train_gdf.iloc[val_idx]
        if engineered:
            inner_fb = FeatureBuilder(
                train_gdf.iloc[fit_idx], val_gdf, fb.topo, fb.G,
                fb.chain_df, fb.parallel_df,
            )
            X_fit, X_val = inner_fb.engineered_features()
            fit_targets = labels[fit_idx] if classifier else y_mm[fit_idx]
            X_fit, fit_targets = _augmented_training_set(inner_fb, X_fit, fit_targets)
        else:
            X_fit, X_val = X_basic[fit_idx], X_basic[val_idx]
            fit_targets = labels[fit_idx] if classifier else y_mm[fit_idx]
        for index, params in enumerate(combos):
            model = _make_extratrees(classifier, params, ET_N_ESTIMATORS, seed)
            model.fit(X_fit, fit_targets)
            if classifier:
                predictions = _predict_bounded_diameters(model, X_val, val_gdf, allowed)
            else:
                predictions = model.predict(X_val)
            abs_errors[index] += float(np.abs(predictions - y_mm[val_idx]).sum())

    cv_mae = abs_errors / len(y_mm)
    best = int(np.argmin(cv_mae))
    print(
        "  Tuned: "
        + ", ".join(f"{key}={combos[best][key]}" for key in keys)
        + f" (inner {n_folds}-fold MAE {cv_mae[best]:.1f} mm, "
        f"{len(combos)} combinations)"
    )
    return combos[best], {
        "tuning_folds": n_folds,
        "tuning_cv_mae_mm": round(float(cv_mae[best]), 3),
    }


# ---------------------------------------------------------------------------
# Method implementations
# ---------------------------------------------------------------------------

def method_global_mean(
    train_gdf: gpd.GeoDataFrame,
    test_gdf: gpd.GeoDataFrame,
    **_kwargs,
) -> dict:
    """Run the global mean prediction method."""
    mean_val = float(train_gdf["diameter_mm"].mean())
    preds = np.full(len(test_gdf), mean_val, dtype=float)
    return _result("Global Mean", "Baseline", "None", preds)


def method_global_median(
    train_gdf: gpd.GeoDataFrame,
    test_gdf: gpd.GeoDataFrame,
    **_kwargs,
) -> dict:
    """Run the global median prediction method."""
    median_val = float(train_gdf["diameter_mm"].median())
    preds = np.full(len(test_gdf), median_val, dtype=float)
    return _result("Global Median", "Baseline", "None", preds)


def method_mean_by_size(
    train_gdf: gpd.GeoDataFrame,
    test_gdf: gpd.GeoDataFrame,
    **_kwargs,
) -> dict:
    """Predict the training mean of each size class with a global fallback."""
    global_mean = float(train_gdf["diameter_mm"].mean())
    if "size" not in train_gdf.columns or "size" not in test_gdf.columns:
        return method_global_mean(train_gdf, test_gdf)

    size_means = train_gdf.groupby("size")["diameter_mm"].mean()
    predictions = (
        test_gdf["size"]
        .map(lambda size: size_means.get(size, global_mean))
        .fillna(global_mean)
        .to_numpy(dtype=float)
    )
    return _result("Mean by Size", "Baseline", "Basic", predictions)


def method_median_by_size(
    train_gdf: gpd.GeoDataFrame,
    test_gdf: gpd.GeoDataFrame,
    **_kwargs,
) -> dict:
    """Predict the training median of each size class with a global fallback."""
    global_median = float(train_gdf["diameter_mm"].median())
    if "size" not in train_gdf.columns or "size" not in test_gdf.columns:
        return method_global_median(train_gdf, test_gdf)

    size_medians = train_gdf.groupby("size")["diameter_mm"].median()
    predictions = (
        test_gdf["size"]
        .map(lambda size: size_medians.get(size, global_median))
        .fillna(global_median)
        .to_numpy(dtype=float)
    )
    return _result("Median by Size", "Baseline", "Basic", predictions)


def method_extratrees_regressor(
    train_gdf: gpd.GeoDataFrame,
    test_gdf: gpd.GeoDataFrame,
    fb: FeatureBuilder,
    seed: int = 42,
    allowed_diameters: np.ndarray | None = None,
    **_kwargs,
) -> dict:
    """Fit a tuned ExtraTrees regressor using only the basic feature set."""
    X_tr, X_te = fb.basic_features()
    y_tr = train_gdf["diameter_mm"].to_numpy(dtype=float)
    params, tuning = _tuned_extratrees_params(
        train_gdf, fb, engineered=False, classifier=False,
        allowed_diameters=allowed_diameters, seed=seed,
    )

    model = _make_extratrees(False, params, ET_N_ESTIMATORS, seed)
    model.fit(X_tr, y_tr)
    preds = model.predict(X_te).astype(float)

    return _result(
        "ExtraTrees Regressor",
        "ExtraTrees Regressor",
        "Basic",
        preds,
        best_params={"n_estimators": ET_N_ESTIMATORS, **params, **tuning},
    )


def method_extratrees_regressor_fe(
    train_gdf: gpd.GeoDataFrame,
    test_gdf: gpd.GeoDataFrame,
    fb: FeatureBuilder,
    seed: int = 42,
    allowed_diameters: np.ndarray | None = None,
    **_kwargs,
) -> dict:
    """Fit a tuned ExtraTrees regressor using engineered network features."""
    X_tr, X_te = fb.engineered_features()
    y_tr = train_gdf["diameter_mm"].to_numpy(dtype=float)
    params, tuning = _tuned_extratrees_params(
        train_gdf, fb, engineered=True, classifier=False,
        allowed_diameters=allowed_diameters, seed=seed,
    )

    model = _make_extratrees(False, params, ET_N_ESTIMATORS, seed)
    model.fit(*_augmented_training_set(fb, X_tr, y_tr))
    preds = model.predict(X_te).astype(float)
    feature_names = fb.engineered_feature_names()
    if len(feature_names) != X_tr.shape[1]:
        feature_names = [f"feature_{index}" for index in range(X_tr.shape[1])]

    return _result(
        "ExtraTrees Regressor + FE",
        "ExtraTrees Regressor",
        "Engineered",
        preds,
        best_params={"n_estimators": ET_N_ESTIMATORS, **params, **tuning},
        feat_imp=[
            (feature_names[index], float(importance))
            for index, importance in enumerate(model.feature_importances_)
        ],
    )


def method_extratrees_classifier(
    train_gdf: gpd.GeoDataFrame,
    test_gdf: gpd.GeoDataFrame,
    fb: FeatureBuilder,
    allowed_diameters: np.ndarray,
    seed: int = 42,
    **_kwargs,
) -> dict:
    """Fit a tuned ExtraTrees classifier using only the basic feature set."""
    if len(allowed_diameters) == 0:
        raise ValueError("ExtraTrees Classifier requires allowed diameter classes.")

    X_tr, X_te = fb.basic_features()
    y_cls = _diameter_classes(
        train_gdf["diameter_mm"].to_numpy(dtype=float),
        allowed_diameters,
    )
    params, tuning = _tuned_extratrees_params(
        train_gdf, fb, engineered=False, classifier=True,
        allowed_diameters=allowed_diameters, seed=seed,
    )
    model = _make_extratrees(True, params, ET_N_ESTIMATORS, seed)
    model.fit(X_tr, y_cls)
    predictions = _predict_bounded_diameters(model, X_te, test_gdf, allowed_diameters)
    result = _result(
        "ExtraTrees Classifier",
        "ExtraTrees Classifier",
        "Basic",
        predictions.astype(float),
        best_params={
            "n_estimators": ET_N_ESTIMATORS,
            **params,
            **tuning,
            "n_allowed_classes": len(allowed_diameters),
        },
    )
    result["accuracy"] = float(
        np.mean(
            np.abs(
                predictions
                - test_gdf["diameter_mm"].to_numpy(dtype=float)
            )
            < 1e-3
        )
    )
    result["n_classes"] = len(allowed_diameters)
    return result


def method_extratrees_classifier_fe(
    train_gdf: gpd.GeoDataFrame,
    test_gdf: gpd.GeoDataFrame,
    fb: FeatureBuilder,
    allowed_diameters: np.ndarray,
    seed: int = 42,
    method_label: str = "ExtraTrees Classifier + FE",
    **_kwargs,
) -> dict:
    """Tuned global ExtraTrees DN classifier with engineered features and size bounds."""
    if len(allowed_diameters) == 0:
        raise ValueError("ExtraTrees Classifier + FE requires allowed diameter classes.")

    X_tr, X_te = fb.engineered_features()
    y_cls = _diameter_classes(
        train_gdf["diameter_mm"].to_numpy(dtype=float),
        allowed_diameters,
    )
    params, tuning = _tuned_extratrees_params(
        train_gdf, fb, engineered=True, classifier=True,
        allowed_diameters=allowed_diameters, seed=seed,
    )
    clf = _make_extratrees(True, params, ET_N_ESTIMATORS, seed)
    clf.fit(*_augmented_training_set(fb, X_tr, y_cls))
    preds = _predict_bounded_diameters(clf, X_te, test_gdf, allowed_diameters)

    # Cross-validation only: predictions with the test pipelines' neighbour
    # information hidden step by step (see config.NEIGHBOR_MASK_EVALUATION).
    masked_predictions: dict[int, np.ndarray] = {}
    if NEIGHBOR_MASK_EVALUATION and _has_known_targets(test_gdf):
        for level in MASKED_INFORMATION_LEVELS:
            masked_predictions[level] = _predict_bounded_diameters(
                clf, fb.masked_engineered_features(test_gdf, level),
                test_gdf, allowed_diameters,
            ).astype(float)

    feature_names = fb.engineered_feature_names()
    if len(feature_names) != X_tr.shape[1]:
        feature_names = [f"feature_{idx}" for idx in range(X_tr.shape[1])]
    result = _result(
        method_label,
        "ExtraTrees Classifier",
        "Engineered",
        preds.astype(float),
        best_params={
            "n_estimators": ET_N_ESTIMATORS,
            **params,
            **tuning,
            "n_allowed_classes": len(allowed_diameters),
            "size_class_bounds_enforced": True,
            "n_features": int(X_tr.shape[1]),
        },
        feat_imp=[
            (feature_names[idx], float(importance))
            for idx, importance in enumerate(clf.feature_importances_)
        ],
    )
    result["accuracy"] = (
        float(np.mean(np.abs(
            preds - test_gdf["diameter_mm"].to_numpy(dtype=float)
        ) < 1e-3))
        if "diameter_mm" in test_gdf.columns
        else np.nan
    )
    result["n_classes"] = len(allowed_diameters)
    result["size_bounds"] = {k: v for k, v in SIZE_PREFERRED.items()}
    result["best_params"]["neighbor_mask_augmentation"] = NEIGHBOR_MASK_AUGMENTATION
    if masked_predictions:
        result["masked_predictions"] = masked_predictions
    return result


def method_three_extratrees_classifier_fe(
    train_gdf: gpd.GeoDataFrame,
    test_gdf: gpd.GeoDataFrame,
    fb: FeatureBuilder,
    allowed_diameters: np.ndarray,
    seed: int = 42,
    **_kwargs,
) -> dict:
    """Fit three independent FE classifiers, one for each S/M/L size class."""
    if len(allowed_diameters) == 0:
        raise ValueError("Three ExtraTrees classifiers require allowed diameter classes.")
    if "size" not in train_gdf.columns or "size" not in test_gdf.columns:
        raise ValueError("Size-specific ExtraTrees classifiers require the size column.")

    X_tr, X_te = fb.engineered_features()
    train_sizes = train_gdf["size"].fillna("M").astype(str).str.upper().to_numpy()
    test_sizes = test_gdf["size"].fillna("M").astype(str).str.upper().to_numpy()
    y_cls = _diameter_classes(
        train_gdf["diameter_mm"].to_numpy(dtype=float), allowed_diameters
    )
    X_tr, y_cls = _augmented_training_set(fb, X_tr, y_cls)
    train_sizes = np.resize(train_sizes, len(y_cls))  # masked copy keeps the sizes
    pred_cls = np.full(len(test_gdf), -1, dtype=int)
    importances = np.zeros(X_tr.shape[1], dtype=float)
    fitted_sizes: dict[str, dict] = {}
    total_training_rows = 0

    for size_index, size_value in enumerate(("S", "M", "L")):
        train_mask = train_sizes == size_value
        test_mask = test_sizes == size_value
        n_train, n_test = int(train_mask.sum()), int(test_mask.sum())
        if n_test == 0:
            fitted_sizes[size_value] = {"training_rows": n_train, "test_rows": 0}
            continue
        if n_train == 0:
            raise ValueError(f"No training elements available for Size {size_value}.")
        classifier = ExtraTreesClassifier(
            n_estimators=ET_N_ESTIMATORS,
            max_features=ET_MAX_FEATURES,
            min_samples_leaf=ET_MIN_SAMPLES_LEAF,
            random_state=seed + size_index,
            n_jobs=-1,
        )
        classifier.fit(X_tr[train_mask], y_cls[train_mask])
        local_predictions = classifier.predict(X_te[test_mask]).astype(int)
        local_predictions = _enforce_size_class_bounds(
            local_predictions,
            np.full(n_test, size_value),
            allowed_diameters,
        )
        pred_cls[test_mask] = local_predictions
        importances += classifier.feature_importances_ * n_train
        total_training_rows += n_train
        fitted_sizes[size_value] = {
            "training_rows": n_train,
            "test_rows": n_test,
            "learned_classes": int(len(classifier.classes_)),
        }

    if np.any(pred_cls < 0):
        unknown_sizes = sorted(set(test_sizes[pred_cls < 0]))
        raise ValueError(f"Unsupported test size classes: {unknown_sizes}")
    if total_training_rows:
        importances /= total_training_rows
    predictions = allowed_diameters[np.clip(pred_cls, 0, len(allowed_diameters) - 1)]
    feature_names = fb.engineered_feature_names()
    if len(feature_names) != X_tr.shape[1]:
        feature_names = [f"feature_{idx}" for idx in range(X_tr.shape[1])]
    result = _result(
        "3 ExtraTrees Classifier + FE (one per Size)",
        "ExtraTrees Classifier",
        "Engineered / separate by Size",
        predictions.astype(float),
        best_params={
            "models": 3,
            "n_estimators_per_model": ET_N_ESTIMATORS,
            "max_features": ET_MAX_FEATURES,
            "min_samples_leaf": ET_MIN_SAMPLES_LEAF,
            "n_features": int(X_tr.shape[1]),
            "size_models": fitted_sizes,
        },
        feat_imp=list(zip(feature_names, importances.astype(float))),
    )
    result["accuracy"] = float(np.mean(np.abs(
        predictions - test_gdf["diameter_mm"].to_numpy(dtype=float)
    ) < 1e-3))
    result["n_classes"] = len(allowed_diameters)
    return result


def predict_full_network(
    known_gdf: gpd.GeoDataFrame,
    unknown_gdf: gpd.GeoDataFrame,
    fb: "FeatureBuilder",
    allowed_diameters: np.ndarray,
    seed: int = 42,
    feature_importances: list[tuple[str, float]] | None = None,
) -> np.ndarray:
    """Train ExtraTrees Classifier + FE on all known pipeline segments.

    Parameters
    ----------
    known_gdf : GeoDataFrame with valid ``diameter_mm``
    unknown_gdf : GeoDataFrame with NaN ``diameter_mm``
    fb : FeatureBuilder built from (known_gdf, unknown_gdf, full_topology)
    allowed_diameters : sorted array of allowed diameter classes
    seed : random state
    feature_importances : optional output list for the fitted full-network model

    Returns
    -------
    np.ndarray of predicted diameters for each row in unknown_gdf
    """
    if feature_importances is not None:
        feature_importances.clear()
    if len(unknown_gdf) == 0:
        return np.array([], dtype=float)

    if len(allowed_diameters) == 0:
        warnings.warn("No allowed diameters — using continuous regression for full-network prediction.")
        X_tr, X_te = fb.engineered_features()
        y_tr = known_gdf["diameter_mm"].to_numpy(dtype=float)
        params, _ = _tuned_extratrees_params(
            known_gdf, fb, engineered=True, classifier=False,
            allowed_diameters=allowed_diameters, seed=seed,
        )
        clf = _make_extratrees(False, params, ET_N_ESTIMATORS, seed)
        clf.fit(X_tr, y_tr)
        if feature_importances is not None:
            feature_importances.extend(zip(
                fb.engineered_feature_names(), clf.feature_importances_.astype(float)
            ))
        return clf.predict(X_te).astype(float)

    result = method_extratrees_classifier_fe(
        train_gdf=known_gdf,
        test_gdf=unknown_gdf,
        fb=fb,
        allowed_diameters=allowed_diameters,
        seed=seed,
    )
    if feature_importances is not None:
        feature_importances.extend(result["feature_importances"])
    return np.asarray(result["predictions"], dtype=float)

# ---------------------------------------------------------------------------
# Method registry
# ---------------------------------------------------------------------------

ALL_METHODS: list[tuple[str, Any]] = [
    ("Global Median", method_global_median),
    ("Global Mean", method_global_mean),
    ("Median by Size", method_median_by_size),
    ("Mean by Size", method_mean_by_size),
    ("ExtraTrees Regressor", method_extratrees_regressor),
    ("ExtraTrees Regressor + FE", method_extratrees_regressor_fe),
    ("ExtraTrees Classifier", method_extratrees_classifier),
    ("ExtraTrees Classifier + FE", method_extratrees_classifier_fe),
    ("3 ExtraTrees Classifier + FE (one per Size)", method_three_extratrees_classifier_fe),
]
