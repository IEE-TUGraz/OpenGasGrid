# =============================================================================
# OpenGasGrid RESEARCH SOFTWARE - MODULE INFORMATION
# File: cross_validation.py
# Module role: Reusable stratified and country-undersampled
#   cross-validation partitioning utilities.
# Top-level functions: normalize_country_codes, make_kfold_splits,
#   undersample_train_by_country
# Classes: None
# Class methods: None
#
# Authors: Marco Quantschnig, Yannick Werner, Sonja Wogrin, Thomas Klatzer
# Institution: Graz University of Technology (TU Graz)
# Institute: Institute of Electricity Economics and Energy Innovation
# Software category: Academic research software
# Version: 1.0
# Revision date: 2026-11-18
# Python compatibility: Python 3.10 or newer
# =============================================================================
"""Shared cross-validation partitions for approximation workflows."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

MISSING_COUNTRY_VALUES = ("", "N.A", "NAN", "UNKNOWN", "<NA>")


def normalize_country_codes(values) -> pd.Series:
    """Strip country codes and map missing or placeholder values to ``unknown``."""
    raw = pd.Series(values).astype("string").str.strip()
    return raw.mask(raw.str.upper().isin(MISSING_COUNTRY_VALUES)).fillna("unknown").astype(object)


def make_kfold_splits(
    data,
    n_splits: int,
    random_state: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Create deterministic stratified folds and verify one-time test coverage.

    Stratification uses the snapped ``diameter_mm`` target classes. Main
    workflow and method comparison call this same function, which guarantees
    identical positional train/test indices when their input row order matches.
    """
    n_rows = len(data)
    if n_splits < 2:
        raise ValueError("K-fold cross-validation requires at least 2 folds.")
    if n_rows < n_splits:
        raise ValueError(
            f"K-fold cross-validation requires at least {n_splits} elements; "
            f"only {n_rows} are available."
        )

    if "diameter_mm" not in data.columns:
        raise ValueError("Stratified K-fold requires a diameter_mm column.")
    labels = pd.to_numeric(data["diameter_mm"], errors="coerce")
    if labels.isna().any():
        raise ValueError("Stratified K-fold requires non-missing diameter_mm values.")
    min_class_count = int(labels.value_counts().min())
    if min_class_count < n_splits:
        warnings.warn(
            f"The rarest diameter class has {min_class_count} samples for "
            f"{n_splits} stratified folds; some test folds cannot contain "
            "that class.",
            stacklevel=2,
        )
    splitter = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )
    splits = list(splitter.split(np.arange(n_rows), labels.to_numpy()))

    _verify_test_coverage(splits, n_rows)
    return splits


def _verify_test_coverage(
    splits: list[tuple[np.ndarray, np.ndarray]],
    n_rows: int,
) -> None:
    """Raise if any element is not tested exactly once across all folds."""
    test_indices = np.concatenate([test_idx for _, test_idx in splits])
    counts = np.bincount(test_indices, minlength=n_rows)
    if len(test_indices) != n_rows or not np.all(counts == 1):
        raise RuntimeError(
            "Invalid K-fold partition: every element must occur in exactly one test fold."
        )


def _sample_country_rows(
    positions: np.ndarray,
    labels: np.ndarray,
    cap: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw ``cap`` positions, preserving the diameter-class proportions.

    Classes are allocated proportionally by largest remainder. Every class
    keeps at least one sample whenever the cap allows it, so rare diameters
    of an over-represented country are not removed from training.
    """
    classes, class_counts = np.unique(labels, return_counts=True)
    if len(classes) <= cap:
        quota = np.ones(len(classes), dtype=int)
        remaining = cap - len(classes)
        spare = class_counts - quota
        if remaining > 0 and spare.sum() > 0:
            exact = remaining * spare / spare.sum()
            extra = np.floor(exact).astype(int)
            leftover = remaining - int(extra.sum())
            order = np.argsort(-(exact - extra), kind="stable")
            extra[order[:leftover]] += 1
            quota += np.minimum(extra, spare)
    else:
        # More classes than slots: keep one sample of the most frequent classes.
        quota = np.zeros(len(classes), dtype=int)
        quota[np.argsort(-class_counts, kind="stable")[:cap]] = 1

    selected = [
        rng.choice(positions[labels == cls], size=int(n), replace=False)
        for cls, n in zip(classes, quota)
        if n > 0
    ]
    return np.sort(np.concatenate(selected)) if selected else np.array([], dtype=int)


def undersample_train_by_country(
    data,
    splits: list[tuple[np.ndarray, np.ndarray]],
    cap_factor: float = 2.0,
    random_state: int = 42,
    group_col: str = "country_start",
    verbose: bool = True,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Undersample high-volume countries in every training fold.

    Test folds are returned unchanged, so every element is still tested
    exactly once and results stay comparable with the source partition. In
    each training fold the per-country cap is
    ``ceil(cap_factor * median(rows per country))``; countries above the cap
    are reduced to it with diameter-stratified sampling. Missing country
    values form their own ``unknown`` group.
    """
    if cap_factor <= 0:
        raise ValueError("cap_factor must be positive.")
    if group_col not in data.columns:
        raise ValueError(f"Country undersampling requires a {group_col} column.")

    groups = normalize_country_codes(data[group_col]).to_numpy(dtype=object)
    diameters = pd.to_numeric(data["diameter_mm"], errors="coerce").fillna(-1).to_numpy()

    balanced: list[tuple[np.ndarray, np.ndarray]] = []
    for fold_id, (train_idx, test_idx) in enumerate(splits, start=1):
        rng = np.random.default_rng(random_state + fold_id)
        train_groups = groups[train_idx]
        countries, country_counts = np.unique(train_groups, return_counts=True)
        cap = max(1, int(np.ceil(cap_factor * np.median(country_counts))))

        kept_parts = []
        reduced = []
        for country, count in zip(countries, country_counts):
            positions = train_idx[train_groups == country]
            if count <= cap:
                kept_parts.append(positions)
                continue
            kept_parts.append(
                _sample_country_rows(positions, diameters[positions], cap, rng)
            )
            reduced.append(f"{country} {count}->{cap}")

        new_train_idx = np.sort(np.concatenate(kept_parts))
        balanced.append((new_train_idx, test_idx))
        if verbose:
            print(
                f"  Fold {fold_id}: country cap {cap}, train "
                f"{len(train_idx)}->{len(new_train_idx)}"
                + (f" ({', '.join(reduced)})" if reduced else "")
            )

    _verify_test_coverage(balanced, len(data))
    return balanced
