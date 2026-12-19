# =============================================================================
# OpenGasGrid RESEARCH SOFTWARE - MODULE INFORMATION
# File: common.py
# Module role: Shared helpers for the statistics modules: lengths, shares,
#   published provenance labels, and the sources that count as available.
# Top-level functions: as_positive_number, pipeline_length_km,
#                      reported_pipeline_length_km, percentage, published_provenance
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
"""Shared helpers for the statistics modules (standard library only)."""

import math

try:
    from ..matching.final_layer_schema import OUTPUT_PROVENANCE_LABELS, PROVENANCE_LABELS
except ImportError:
    # Imported as top-level ``dataset_statistics`` with ``python/`` on sys.path.
    from matching.final_layer_schema import OUTPUT_PROVENANCE_LABELS, PROVENANCE_LABELS


# Diameters from these sources (assigned during data assignment) count as
# available; Approximated counts as approximated.
DIAMETER_AVAILABLE_SOURCES = (
    "Pipeline Research", "GEM", "OSM", "INET", "ODRÉ",
)
# Upper pressure limits from these sources (assigned during data assignment)
# count as available; Country-Specific and Approximated count as approximated.
PRESSURE_AVAILABLE_SOURCES = (
    "Pipeline Research", "GEM", "OSM", "INET", "Compressor Research",
)


def as_positive_number(value):
    """Return a positive finite float, or ``None`` for invalid input."""
    try:
        number = float(value)
        return number if math.isfinite(number) and number > 0 else None
    except (TypeError, ValueError):
        return None


def pipeline_length_km(feature):
    """Return the stored pipeline length, falling back to GeoJSON geometry."""
    properties = feature.get("properties") or {}
    stored = (
        as_positive_number(properties.get("length"))
        or as_positive_number(properties.get("length_km"))
    )
    if stored is not None:
        return stored

    geometry = feature.get("geometry") or {}
    coordinates = geometry.get("coordinates") or []
    lines = coordinates if geometry.get("type") == "MultiLineString" else [coordinates]
    total = 0.0
    for line in lines:
        for left, right in zip(line, line[1:]):
            try:
                lon1, lat1 = math.radians(left[0]), math.radians(left[1])
                lon2, lat2 = math.radians(right[0]), math.radians(right[1])
            except (TypeError, ValueError, IndexError):
                continue
            dlon, dlat = lon2 - lon1, lat2 - lat1
            hav = (
                math.sin(dlat / 2.0) ** 2
                + math.cos(lat1) * math.cos(lat2)
                * math.sin(dlon / 2.0) ** 2
            )
            total += 6371.0088 * 2.0 * math.asin(min(1.0, math.sqrt(hav)))
    return total


def reported_pipeline_length_km(feature):
    """Return a pipeline's stored length property without measuring geometry."""
    properties = feature.get("properties") or {}
    return (
        as_positive_number(properties.get("length"))
        or as_positive_number(properties.get("length_km"))
        or 0.0
    )


def percentage(part, whole):
    """Calculate a percentage while handling an empty denominator safely."""
    return (100.0 * part / whole) if whole else 0.0


def published_provenance(value):
    """Return the published name of a provenance label (internal or published)."""
    text = str(value or "").strip()
    text = PROVENANCE_LABELS.get(text, text)
    return OUTPUT_PROVENANCE_LABELS.get(text, text)
