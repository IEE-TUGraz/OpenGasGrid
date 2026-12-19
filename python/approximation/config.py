# =============================================================================
# OpenGasGrid RESEARCH SOFTWARE - MODULE INFORMATION
# File: config.py
# Module role: Central paths, model settings, feature definitions, and reproducibility parameters.
# Top-level functions: None
# Classes: None
# Class methods: None
#
# Authors: Marco Quantschnig, Yannick Werner, Sonja Wogrin, Thomas Klatzer
# Institution: Graz University of Technology (TU Graz)
# Institute: Institute of Electricity Economics and Energy Innovation
# Software category: Academic research software
# Version: 1.0
# Revision date: 2026-12-18
# Python compatibility: Python 3.10 or newer
# =============================================================================
"""config.py — Central configuration for pipeline_diameter_method_comparison."""
from __future__ import annotations
import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT_DIR   = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT_DIR.parent.parent
INPUT_DIR  = PROJECT_ROOT / "input" / "initial"
OUTPUT_ROOT = PROJECT_ROOT / "output"
STATS_ROOT = PROJECT_ROOT / "statistics"

MATCHING_OUTPUT_DIR = Path(
    os.environ.get("DATASET_MATCHING_DIR", OUTPUT_ROOT / "OpenGasGrid_raw")
)
APPROXIMATION_OUTPUT_DIR = Path(
    os.environ.get("DATASET_APPROXIMATION_DIR", OUTPUT_ROOT / "OpenGasGrid_approximated")
)
OUTPUT_DIR = Path(
    os.environ.get(
        "DATASET_APPROXIMATION_STATS_DIR",
        STATS_ROOT,
    )
)

INPUT_GEOJSON       = MATCHING_OUTPUT_DIR / "pipelines.geojson"
INPUT_NODES_GEOJSON = MATCHING_OUTPUT_DIR / "nodes.geojson"
PRESSURE_EXCEL_FILE = INPUT_DIR / "manual_input" / "pressure_mapping.xlsx"
PRESSURE_COUNTRY_BOUNDARIES = INPUT_DIR / "regions" / "pressure_regions.geojson"
ALLOWED_DIAM_FILE   = INPUT_DIR / "manual_input" / "candidate_diameters.xlsx"

OUTPUT_FULL_NETWORK  = APPROXIMATION_OUTPUT_DIR / "pipelines.geojson"

# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
SEEDS: list[int] = [
    42, 123, 2024, 7, 99, 17, 256, 512, 1337, 314,
    888, 101, 2025, 13, 77, 999, 31, 8, 404, 2000,
]
MAIN_CV_FOLDS: int = 10
MAIN_CV_LABEL: str = "10-Fold 90/10"
# Country-undersampled comparison folds: in each training fold, countries
# (by country_start) with more than factor x the median per-country row count
# are randomly reduced to that cap (diameter-stratified). The method comparison
# runs one strategy per factor; test folds equal the stratified folds.
# COUNTRY_UNDERSAMPLE_ENABLED = False skips all undersampled strategies, so the
# method comparison evaluates the stratified folds only.
COUNTRY_UNDERSAMPLE_ENABLED: bool = False
COUNTRY_UNDERSAMPLE_CAP_FACTORS: tuple[float, ...] = (2.0, 10.0, 50.0)


def country_undersample_label(cap_factor: float) -> str:
    """Evaluation-mode label of the country-undersampled strategy."""
    return f"Country-Undersampled K-Fold ({cap_factor:g}x median)"


# Cap factors that are actually evaluated (empty when undersampling is off).
COUNTRY_UNDERSAMPLE_ACTIVE_FACTORS: tuple[float, ...] = (
    COUNTRY_UNDERSAMPLE_CAP_FACTORS if COUNTRY_UNDERSAMPLE_ENABLED else ()
)
COUNTRY_UNDERSAMPLE_LABELS: tuple[str, ...] = tuple(
    country_undersample_label(factor) for factor in COUNTRY_UNDERSAMPLE_ACTIVE_FACTORS
)
# ---------------------------------------------------------------------------
# Neighbour information
# ---------------------------------------------------------------------------
# Almost every pipeline with a known diameter is connected to another one,
# whereas most pipelines that are approximated are not. The settings below
# make training and evaluation reflect that situation.
#
# Cross-validation builds the network graph, corridors, and parallel groups
# from the full network (known and unknown pipelines), as the full-network
# prediction does. False uses the known pipelines only.
CV_FULL_NETWORK_GRAPH: bool = True
# Every FE model is trained on all training rows plus a copy of them in which
# all neighbour information is hidden: 1-hop and 2-hop neighbour diameters and
# corridor/parallel-group diameter statistics.
NEIGHBOR_MASK_AUGMENTATION: bool = True
# The cross-validation additionally evaluates the ExtraTrees Classifier + FE
# with the neighbour information of the test pipelines hidden step by step
# (information levels (2)-(4)) and reports how many of the pipelines that are
# actually approximated fall into each information level.
NEIGHBOR_MASK_EVALUATION: bool = True
# Descriptions of the information levels. Internally the levels are 0-3;
# output tables and console messages number them (1)-(4).
INFORMATION_LEVEL_LABELS: dict[int, str] = {
    0: "Directly connected arc",
    1: "One intermediate connecting arc",
    2: "Pipeline route or parallel group arc",
    3: "None of the above",
}


def information_level_name(level: int) -> str:
    """Output name of an internal information level, e.g. 0 -> "(1)"."""
    return f"({int(level) + 1})"

# Size preferred diameter ranges (lower bound inclusive, upper bound exclusive)
SIZE_PREFERRED: dict[str, tuple[float | None, float | None]] = {
    "S": (None, 600.0),
    "M": (600.0, 900.0),
    "L": (900.0, None),
}

# ---------------------------------------------------------------------------
# Method comparison
# ---------------------------------------------------------------------------
# Include the ExtraTrees regressors (without and with feature engineering) in
# the method comparison. False evaluates the statistical estimators and the
# ExtraTrees classifiers only.
ET_REGRESSORS_ENABLED: bool = False

# ---------------------------------------------------------------------------
# Shared ExtraTrees settings for regressor and classifier variants
# ---------------------------------------------------------------------------
ET_N_ESTIMATORS: int = 1000
# Defaults, used when tuning is disabled and by the per-size classifier.
ET_MAX_FEATURES: str = "sqrt"
ET_MIN_SAMPLES_LEAF: int = 1

# ---------------------------------------------------------------------------
# ExtraTrees hyperparameter tuning (all four ExtraTrees comparison methods)
# ---------------------------------------------------------------------------
# Inside every training set, a stratified ET_TUNING_FOLDS-fold cross-validation
# (90 % fitting / 10 % validation for 10 folds) scores each grid combination by
# validation MAE in mm. Engineered features are rebuilt per inner fold from the
# inner fitting rows only. Search and final refit on the full training set both
# use ET_N_ESTIMATORS trees; parameters not in the grid keep the defaults above.
ET_TUNING_ENABLED: bool = False
ET_TUNING_FOLDS: int = 10
ET_PARAM_GRID: dict[str, list] = {
    "max_features": ["sqrt", 0.33, 0.5],
}

# ---------------------------------------------------------------------------
# Random seed of the full-network prediction
# ---------------------------------------------------------------------------
NETWORK_PLOT_SEED: int = 42
