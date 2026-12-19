# =============================================================================
# OpenGasGrid RESEARCH SOFTWARE - MODULE INFORMATION
# File: summary.py
# Module role: Values shown in the GUI after a run: layer counts and pipeline coverage
#   of a project, and the mean metrics of the production diameter model.
# Top-level functions: collect_dataset_statistics, read_approximation_metrics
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
"""Summaries read back from a finished project for the GUI (standard library only)."""

import csv
import json
import os

from .common import as_positive_number, percentage, pipeline_length_km


def collect_dataset_statistics(output_dir):
    """Collect layer counts and detailed pipeline coverage statistics."""
    layer_counts = []
    pipeline_features = None
    for path in sorted(
        (
            path for path in os.scandir(output_dir)
            if path.is_file() and path.name.lower().endswith(".geojson")
        ),
        key=lambda entry: entry.name.lower(),
    ):
        with open(path.path, "r", encoding="utf-8-sig") as handle:
            features = (json.load(handle).get("features") or [])
        layer_name = os.path.splitext(path.name)[0]
        layer_counts.append((layer_name, len(features)))
        if path.name.lower() == "pipelines.geojson":
            pipeline_features = features

    if pipeline_features is None:
        raise FileNotFoundError(
            f"pipelines.geojson not found in {output_dir}"
        )

    total_count = len(pipeline_features)
    lengths = [pipeline_length_km(feature) for feature in pipeline_features]
    total_length = sum(lengths)
    sizes = {}
    for size_name in ("S", "M", "L"):
        indices = [
            index for index, feature in enumerate(pipeline_features)
            if str((feature.get("properties") or {}).get("size") or "")
            .strip().upper() == size_name
        ]
        sizes[size_name] = {
            "count": len(indices),
            "length_km": sum(lengths[index] for index in indices),
        }

    attributes = {}
    for field in ("diameter", "pressure_upper", "pressure_lower"):
        indices = [
            index for index, feature in enumerate(pipeline_features)
            if as_positive_number(
                (feature.get("properties") or {}).get(field)
            ) is not None
        ]
        covered_length = sum(lengths[index] for index in indices)
        attributes[field] = {
            "count": len(indices),
            "count_pct": percentage(len(indices), total_count),
            "length_km": covered_length,
            "length_pct": percentage(covered_length, total_length),
        }

    provider_aliases = {
        "GEM": ("gem", "global energy monitor"),
        "OSM": ("osm", "openstreetmap", "open street map"),
        "INET": ("inet", "scigrid"),
        "ODRÉ": ("france distribution", "france - distribution", "odré"),
    }
    providers = {}
    source_fields = (
        "element_provenance", "diameter_provenance", "pressure_upper_provenance",
    )
    for provider, aliases in provider_aliases.items():
        indices = []
        for index, feature in enumerate(pipeline_features):
            properties = feature.get("properties") or {}
            source_text = " | ".join(
                str(properties.get(field) or "").lower()
                for field in source_fields
            )
            if any(alias in source_text for alias in aliases):
                indices.append(index)
        covered_length = sum(lengths[index] for index in indices)
        providers[provider] = {
            "count": len(indices),
            "count_pct": percentage(len(indices), total_count),
            "length_km": covered_length,
            "length_pct": percentage(covered_length, total_length),
        }

    return {
        "layers": layer_counts,
        "pipelines": {
            "count": total_count,
            "length_km": total_length,
            "sizes": sizes,
            "attributes": attributes,
            "providers": providers,
        },
    }


def read_approximation_metrics(project_root, project_name=None):
    """Read mean production-model metrics from the curated classifier CSV."""
    stats_dir = os.path.join(project_root, "statistics")
    if project_name:
        stats_dir = os.path.join(stats_dir, project_name)
    metrics_path = os.path.join(stats_dir, "cl_mae_mape_accuracy_per_size.csv")
    with open(metrics_path, newline="", encoding="utf-8-sig") as handle:
        records = list(csv.DictReader(handle))
    means = {}
    for metric in ("MAE_mm", "MAPE_percent", "R2_score", "Accuracy_percent"):
        values = [
            float(row["value"]) for row in records
            if row.get("group") == "All" and row.get("metric") == metric
            and row.get("value") not in {None, ""}
        ]
        if not values:
            raise ValueError(f"Missing {metric} in {metrics_path}")
        means[metric] = sum(values) / len(values)
    return {
        "method": "ExtraTrees Classifier + FE",
        "MAE": means["MAE_mm"],
        "MAPE": means["MAPE_percent"],
        "R2": means["R2_score"],
        "Accuracy": means["Accuracy_percent"],
    }
