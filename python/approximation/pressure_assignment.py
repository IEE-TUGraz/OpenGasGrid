#!/usr/bin/env python3
# =============================================================================
# OpenGasGrid RESEARCH SOFTWARE - MODULE INFORMATION
# File: pressure_assignment.py
# Module role: Pressure inference, network segmentation, and pressure-boundary assignment utilities.
# Top-level functions: parse_args, read_geojson, write_geojson, write_approximation_report,
#                      write_pipeline_approximation_report, enforce_pressure_band_rule,
#                      write_pressure_band_report, line_segments, style_map_axis, plot_pressure_maps,
#                      number, load_pressure_ranges, normalized_country, add_neighbor, country_adjacency,
#                      geographic_distance_km, approximate_country_ranges, normalized_size,
#                      pressure_for_size, bounded_approximation, clamp_range_to_extremes,
#                      representative_point, is_cross_border, feature_id, ensure_unique_ids,
#                      process, main
# Classes: PressureRange, CountryApproximation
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
"""Infer missing pressure values and split pressure ranges at network nodes.

Input files remain unchanged; generated results are written to ``output`` by default.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean
from typing import Any, Iterable

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from openpyxl import load_workbook
from shapely.geometry import shape

python_dir = str(Path(__file__).resolve().parents[1])
if python_dir not in sys.path:
    sys.path.insert(0, python_dir)
from matching.final_layer_schema import COLUMNS, PROVENANCE_LABELS


LOW_SIZE = "S"
HIGH_SIZES = {"M", "L"}
DEFAULT_MAX_PRESSURE_BAND = 30.0
MIN_APPROXIMATION_PRESSURE = 6.0
MAX_APPROXIMATION_PRESSURE = 100.0
# GeoJSON files use GB as the country code for the United Kingdom.
COUNTRY_ALIASES = {"GB": "UK", "EL": "GR"}


@dataclass(frozen=True)
class PressureRange:
    """Store the lower, upper, and optional intermediate pressure limits."""
    minimum: float
    maximum: float
    intermediate: float | None


@dataclass(frozen=True)
class CountryApproximation:
    """Record an approximated country pressure range and its provenance."""
    country: str
    pressure: PressureRange
    reference_countries: tuple[str, ...]
    method: str
    graph_distance: int | None


def parse_args() -> argparse.Namespace:
    """Parse and return command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", type=Path, default=Path("input/initial/topology/nodes.geojson"))
    parser.add_argument("--pipelines", type=Path, default=Path("input/initial/topology/pipelines.geojson"))
    parser.add_argument(
        "--excel", type=Path, default=Path("input/initial/manual_input/pressure_mapping.xlsx")
    )
    parser.add_argument("--sheet", default="selected", help="Name or 1-based index")
    parser.add_argument(
        "--country-boundaries",
        type=Path,
        default=Path("input/initial/regions/pressure_regions.geojson"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("output"))
    parser.add_argument(
        "--max-pressure-band",
        type=float,
        default=DEFAULT_MAX_PRESSURE_BAND,
        help="For this pressure band width, a missing intermediate stage will be generated.",
    )
    return parser.parse_args()


def read_geojson(path: Path) -> dict[str, Any]:
    """Read a GeoJSON feature collection from disk."""
    with path.open("r", encoding="utf-8-sig") as handle:
        data = json.load(handle)
    if data.get("type") != "FeatureCollection" or not isinstance(data.get("features"), list):
        raise ValueError(f"{path} is not a GeoJSON FeatureCollection")
    return data


def write_geojson(path: Path, data: dict[str, Any]) -> None:
    """Write a GeoJSON feature collection to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def normalize_diameter_for_geojson_output(layer: dict[str, Any]) -> None:
    """Expose pipeline diameters as integer ``diameter`` values."""
    for feature in layer.get("features", []):
        properties = feature.setdefault("properties", {})
        if "diameter_mm" in properties:
            properties["diameter"] = properties["diameter_mm"]
            properties.pop("diameter_mm", None)
        diameter = properties.get("diameter")
        if diameter is not None:
            try:
                numeric_diameter = float(diameter)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid pipeline diameter {diameter!r} for feature "
                    f"{properties.get('id')!r}"
                ) from exc
            properties["diameter"] = (
                int(round(numeric_diameter))
                if math.isfinite(numeric_diameter)
                else None
            )
        properties.pop("diameter_mm_predicted", None)
        properties.pop("diameter_known", None)


def normalize_pipeline_length_for_geojson_output(layer: dict[str, Any]) -> None:
    """Expose pipeline lengths as rounded ``length`` values in kilometres."""
    for feature in layer.get("features", []):
        properties = feature.setdefault("properties", {})
        length = properties.get("length")
        if length is None:
            length = properties.get("length_km")
        if length is not None:
            try:
                numeric_length = float(length)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid pipeline length {length!r} for feature "
                    f"{properties.get('id')!r}"
                ) from exc
            properties["length"] = (
                round(numeric_length, 3) if math.isfinite(numeric_length) else None
            )
        properties.pop("length_km", None)


def normalize_pipeline_pressures_for_processing(layer: dict[str, Any]) -> None:
    """Use internal pressure names while processing pipeline intervals."""
    for feature in layer.get("features", []):
        properties = feature.setdefault("properties", {})
        for internal, public, legacy in (
            ("pressure_bar", "pressure_upper", "Pressure"),
            ("pressure_min_bar", "pressure_lower", "Pressure_min"),
        ):
            value = properties.get(public)
            if value is None:
                value = properties.get(internal)
            if value is None:
                value = properties.get(legacy)
            if value is not None:
                properties[internal] = value
            properties.pop(public, None)
            properties.pop(legacy, None)


def normalize_pipeline_pressures_for_geojson_output(
    layer: dict[str, Any],
) -> None:
    """Expose pipeline pressure bounds as ``pressure_upper``/``pressure_lower``."""
    for feature in layer.get("features", []):
        properties = feature.setdefault("properties", {})
        for internal, public in (
            ("pressure_bar", "pressure_upper"),
            ("pressure_min_bar", "pressure_lower"),
        ):
            if internal in properties:
                properties[public] = properties.pop(internal)
            else:
                properties.pop(public, None)


def normalize_pipeline_provenance_for_geojson_output(
    layer: dict[str, Any],
) -> None:
    """Expose pipeline source metadata with the canonical provenance names."""
    for feature in layer.get("features", []):
        properties = feature.setdefault("properties", {})
        for public, aliases in (
            ("element_provenance", ("source", "Source")),
            ("diameter_provenance", ("diameter_source",)),
            ("pressure_upper_provenance", ("pressure_source",)),
        ):
            value = properties.get(public)
            if value is None or (
                isinstance(value, str) and not value.strip()
            ):
                for alias in aliases:
                    alias_value = properties.get(alias)
                    if alias_value is not None and not (
                        isinstance(alias_value, str) and not alias_value.strip()
                    ):
                        properties[public] = alias_value
                        break
            for alias in aliases:
                properties.pop(alias, None)
        for field in (
            "element_provenance",
            "diameter_provenance",
            "pressure_upper_provenance",
            "pressure_lower_provenance",
        ):
            provenance = properties.get(field)
            if isinstance(provenance, str):
                properties[field] = PROVENANCE_LABELS.get(provenance, provenance)
        provenance = properties.get("element_provenance")
        if provenance is None or (
            isinstance(provenance, str) and not provenance.strip()
        ):
            properties["element_provenance"] = "ENTSOG"


def assign_valve_regions_from_nodes(
    valves: dict[str, Any],
    nodes: dict[str, Any],
    stations: dict[str, Any] | None = None,
) -> None:
    """Set country and NUTS-3 attributes from each valve endpoint.

    Endpoints are looked up in ``nodes`` and, for valves that start at a
    compressor station (``CS_``), in the optional ``stations`` layer.
    """
    regions_by_node = {
        str(feature.get("properties", {}).get("id")): (
            feature.get("properties", {}).get("country"),
            feature.get("properties", {}).get("nuts3"),
        )
        for layer in (stations or {}, nodes)
        for feature in layer.get("features", [])
        if feature.get("properties", {}).get("id") is not None
    }
    for feature in valves.get("features", []):
        properties = feature.setdefault("properties", {})
        properties.pop("country", None)
        properties.pop("nuts3", None)
        for endpoint, suffix in (("node_start", "start"), ("node_end", "end")):
            node_id = properties.get(endpoint)
            regions = regions_by_node.get(str(node_id)) if node_id is not None else None
            for attribute, value in zip(
                (f"country_{suffix}", f"nuts3_{suffix}"),
                regions or (None, None),
            ):
                properties[attribute] = (
                    value
                    if value is not None and str(value).strip()
                    else "N.A"
                )


PRESSURE_PROVENANCE_PRIORITY = (
    "Pipeline Research", "GEM", "OSM", "INET",
    "Compressor Research", "Country-Specific", "Approximated",
)


def assign_lower_pressure_provenance(
    nodes: dict[str, Any],
    pipelines: dict[str, Any],
    excel_countries: set[str],
) -> Counter:
    """Set ``pressure_lower_provenance`` of pipelines and nodes.

    ``process`` records where each lower bound came from. An existing
    (researched) pipeline value keeps its provenance (default ``Manual
    Research``); a bound from the band of a country listed in the Excel file
    is ``Country-Specific``; bounds from approximated country ranges or the
    global fallback are ``Approximated``. A node takes the highest-priority
    provenance among its incident pipeline ends. Internal fields are removed.
    """
    counts: Counter = Counter()
    pipeline_props_by_id: dict[str, dict[str, Any]] = {}

    def label(tag: str | None, pipeline_props: dict[str, Any] | None) -> str | None:
        if tag is None:
            return None
        if tag == "researched":
            existing = (pipeline_props or {}).get("pressure_lower_provenance")
            if isinstance(existing, str) and existing.strip():
                return PROVENANCE_LABELS.get(existing.strip(), existing.strip())
            return "Pipeline Research"
        kind, _, country = tag.partition(":")
        if kind == "country" and country in excel_countries:
            return "Country-Specific"
        return "Approximated"

    for feature in pipelines.get("features", []):
        properties = feature.setdefault("properties", {})
        pipeline_props_by_id[str(properties.get("id"))] = properties
    resolved: dict[str, str | None] = {}
    for pipeline_id, properties in pipeline_props_by_id.items():
        tag = properties.pop("_pressure_lower_source", None)
        has_lower = properties.get("pressure_min_bar", properties.get("pressure_lower")) is not None
        resolved[pipeline_id] = label(tag, properties) if has_lower else None
    for pipeline_id, properties in pipeline_props_by_id.items():
        properties["pressure_lower_provenance"] = resolved[pipeline_id]
        if resolved[pipeline_id] is not None:
            counts["pipelines"] += 1

    rank = {name: index for index, name in enumerate(PRESSURE_PROVENANCE_PRIORITY)}
    for feature in nodes.get("features", []):
        properties = feature.setdefault("properties", {})
        sources = properties.pop("_pressure_lower_sources", None) or []
        if properties.get("pressure_lower") is None:
            properties["pressure_lower_provenance"] = None
            continue
        labels = [
            resolved.get(str(pipeline_id))
            if tag == "researched"
            else label(tag, None)
            for pipeline_id, tag in sources
        ]
        labels = [item for item in labels if item]
        properties["pressure_lower_provenance"] = (
            min(labels, key=lambda item: rank.get(item, len(rank)))
            if labels
            else "Approximated"
        )
        counts["nodes"] += 1
    return counts


def assign_valve_years_from_pipelines(
    valves: dict[str, Any],
    pipelines: dict[str, Any],
) -> None:
    """Set valve years from the pipelines incident to either valve endpoint.

    ``year_start`` is the highest start year and ``year_end`` the highest end
    year of those pipelines (defaults 0 and 9999 without any pipeline).
    """
    years_by_node: dict[str, list[tuple[int, int]]] = defaultdict(list)

    def year(value: Any, default: int) -> int:
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            return default
        return int(round(numeric)) if math.isfinite(numeric) and numeric > 0 else default

    for feature in pipelines.get("features", []):
        properties = feature.get("properties", {})
        years = (
            year(properties.get("year_start"), 0),
            year(properties.get("year_end"), 9999),
        )
        for endpoint in ("node_start", "node_end"):
            node_id = properties.get(endpoint)
            if node_id is not None:
                years_by_node[str(node_id)].append(years)
    for feature in valves.get("features", []):
        properties = feature.setdefault("properties", {})
        years = [
            item
            for endpoint in ("node_start", "node_end")
            for item in years_by_node.get(str(properties.get(endpoint)), [])
        ]
        properties["year_start"] = max((item[0] for item in years), default=0)
        properties["year_end"] = max((item[1] for item in years), default=9999)


def normalize_valve_ids(
    valves: dict[str, Any],
    preserve_existing: bool = False,
) -> None:
    """Number control valves ``CV_1``, ``CV_2``, ... in output order.

    With ``preserve_existing`` (update mode), unique existing ``CV_<n>`` IDs
    are kept and all other valves receive the following free numbers.
    """
    features = valves.get("features", [])
    for feature in features:
        properties = feature.setdefault("properties", {})
        start_node = properties.get("node_start")
        if start_node is None or not str(start_node).strip():
            raise ValueError(
                f"Control valve is missing node_start: {properties.get('id')!r}"
            )
    kept: set[int] = set()
    if preserve_existing:
        for feature in features:
            match = re.fullmatch(r"CV_(\d+)", str(feature["properties"].get("id") or ""))
            if match and int(match.group(1)) not in kept:
                kept.add(int(match.group(1)))
                feature["properties"]["id"] = f"CV_{int(match.group(1))}"
            else:
                feature["properties"]["id"] = None
    next_number = max(kept, default=0)
    for feature in features:
        if feature["properties"].get("id") is None or not preserve_existing:
            next_number += 1
            feature["properties"]["id"] = f"CV_{next_number}"


def order_feature_properties(
    layer: dict[str, Any],
    ordered_columns: Iterable[str],
) -> None:
    """Keep only schema-defined properties and order them for output."""
    schema_fields = [column for column in ordered_columns if column != "geometry"]
    for feature in layer.get("features", []):
        properties = feature.setdefault("properties", {})
        feature["properties"] = {
            field: properties[field]
            for field in schema_fields
            if field in properties
        }


def write_approximation_report(path: Path, rows: list[CountryApproximation]) -> None:
    """Write approximation report output."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "country",
                "pressure_lower",
                "pressure_upper",
                "pressure_mid",
                "reference_countries",
                "method",
                "graph_distance",
            ]
        )
        for row in rows:
            writer.writerow(
                [
                    row.country,
                    row.pressure.minimum,
                    row.pressure.maximum,
                    row.pressure.intermediate,
                    ";".join(row.reference_countries),
                    row.method,
                    row.graph_distance,
                ]
            )


def write_pipeline_approximation_report(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write pipeline approximation report output."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["pipeline_id", "pressure_bar", "method", "references", "reason"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def enforce_pressure_band_rule(
    ranges: dict[str, PressureRange],
    sources: dict[str, str],
    maximum_band: float,
) -> tuple[dict[str, PressureRange], list[dict[str, Any]], set[str]]:
    """Enforce pressure band rule."""
    if maximum_band <= 0:
        raise ValueError("--max-pressure-band must be greater than zero")
    adjusted: dict[str, PressureRange] = {}
    report: list[dict[str, Any]] = []
    generated: set[str] = set()
    for country, pressure in sorted(ranges.items()):
        intermediate = pressure.intermediate
        action = "existing_intermediate" if intermediate is not None else "single_band"
        total_width = pressure.maximum - pressure.minimum
        if total_width > maximum_band:
            midpoint = round((pressure.minimum + pressure.maximum) / 2.0, 2)
            if intermediate is None:
                intermediate = midpoint
                generated.add(country)
                action = "generated_midpoint"
            elif sources[country] == "approximated" and (
                intermediate - pressure.minimum > maximum_band
                or pressure.maximum - intermediate > maximum_band
            ):
                intermediate = midpoint
                action = "recentered_approximated_midpoint"
        adjusted_pressure = PressureRange(pressure.minimum, pressure.maximum, intermediate)
        adjusted[country] = adjusted_pressure
        low_width = (
            adjusted_pressure.maximum - adjusted_pressure.minimum
            if intermediate is None
            else intermediate - adjusted_pressure.minimum
        )
        high_width = None if intermediate is None else adjusted_pressure.maximum - intermediate
        exceeds_after_split = low_width > maximum_band or (
            high_width is not None and high_width > maximum_band
        )
        report.append(
            {
                "country": country,
                "source": sources[country],
                "pressure_lower": pressure.minimum,
                "pressure_mid": intermediate,
                "pressure_upper": pressure.maximum,
                "low_band_width": round(low_width, 2),
                "high_band_width": "" if high_width is None else round(high_width, 2),
                "action": action,
                "exceeds_max_band_after_split": exceeds_after_split,
            }
        )
    return adjusted, report, generated


def write_pressure_band_report(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write pressure band report output."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "country",
        "source",
        "pressure_lower",
        "pressure_mid",
        "pressure_upper",
        "low_band_width",
        "high_band_width",
        "action",
        "exceeds_max_band_after_split",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def line_segments(feature: dict[str, Any]) -> list[list[list[float]]]:
    """Return all lines of a LineString/MultiLineString as segments."""
    geometry = feature.get("geometry") or {}
    coordinates = geometry.get("coordinates") or []
    geometry_type = geometry.get("type")
    if geometry_type == "LineString":
        return [coordinates] if len(coordinates) >= 2 else []
    if geometry_type == "MultiLineString":
        return [line for line in coordinates if len(line) >= 2]
    return []


def style_map_axis(axis: Any) -> None:
    """Execute style map axis."""
    axis.set_aspect("equal", adjustable="datalim")
    axis.set_xlabel("Longitude")
    axis.set_ylabel("Latitude")
    axis.grid(color="#dedede", linewidth=0.4, alpha=0.7)
    axis.set_facecolor("#f8f8f8")


def plot_pressure_maps(
    pipelines_collection: dict[str, Any], output_dir: Path, cap: float = 120.0
) -> None:
    """Create the pressure maps plot."""
    pipelines = pipelines_collection["features"]
    known_segments: list[list[list[float]]] = []
    known_pressures: list[float] = []
    missing_segments: list[list[list[float]]] = []

    for pipeline in pipelines:
        segments = line_segments(pipeline)
        properties = pipeline.get("properties", {})
        pressure = properties.get("pressure_upper")
        if pressure is None:
            pressure = properties.get("pressure_bar")
        if pressure is None:
            missing_segments.extend(segments)
        else:
            known_segments.extend(segments)
            known_pressures.extend([float(pressure)] * len(segments))

    output_dir.mkdir(parents=True, exist_ok=True)
    normalization = Normalize(vmin=0.0, vmax=cap, clip=True)

    figure, axis = plt.subplots(figsize=(14, 10), constrained_layout=True)
    if missing_segments:
        axis.add_collection(
            LineCollection(missing_segments, colors="#c8c8c8", linewidths=0.35, alpha=0.65)
        )
    colored_network = LineCollection(
        known_segments,
        cmap="turbo",
        norm=normalization,
        linewidths=0.9,
        alpha=0.95,
    )
    colored_network.set_array(known_pressures)
    axis.add_collection(colored_network)
    axis.autoscale()
    style_map_axis(axis)
    axis.set_title("Maximum operating pressure of pipelines")
    colorbar = figure.colorbar(
        colored_network,
        ax=axis,
        orientation="horizontal",
        fraction=0.055,
        pad=0.07,
        extend="max",
    )
    colorbar.set_label(f"pressure_bar [bar] (color scale capped at {cap:g} bar)")
    figure.savefig(output_dir / "pipeline_pressure_max.png", dpi=220, bbox_inches="tight")
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(14, 10), constrained_layout=True)
    if known_segments:
        axis.add_collection(
            LineCollection(known_segments, colors="#cfcfcf", linewidths=0.3, alpha=0.45)
        )
    if missing_segments:
        axis.add_collection(
            LineCollection(
                missing_segments,
                colors="#d7191c",
                linewidths=0.9,
                alpha=0.95,
                label="pressure_bar missing",
            )
        )
    axis.autoscale()
    style_map_axis(axis)
    axis.set_title("Pipelines without maximum operating pressure")
    if missing_segments:
        axis.legend(loc="lower left", frameon=True)
    figure.savefig(output_dir / "pipelines_missing_pressure.png", dpi=220, bbox_inches="tight")
    plt.close(figure)


def number(value: Any, label: str, country: str) -> float:
    """Convert a value to a finite floating-point number when possible."""
    if value is None or isinstance(value, bool):
        raise ValueError(f"Missing/invalid value for {label} in {country}")
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid value for {label} in {country}: {value!r}") from exc


def load_pressure_ranges(path: Path, sheet: str) -> dict[str, PressureRange]:
    """Load pressure ranges."""
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        if sheet.isdigit():
            index = int(sheet) - 1
            if index < 0 or index >= len(workbook.worksheets):
                raise ValueError(f"Excel sheet index out of bounds: {sheet}")
            worksheet = workbook.worksheets[index]
        else:
            if sheet not in workbook.sheetnames:
                raise ValueError(f"Excel sheet {sheet!r} not found")
            worksheet = workbook[sheet]

        rows = worksheet.iter_rows(values_only=True)
        header_row = next(rows, ())
        header_indices = {
            str(value).strip().lower(): index
            for index, value in enumerate(header_row)
            if value is not None and str(value).strip()
        }
        required_headers = (
            "country_code",
            "lower_limit_bar",
            "upper_limit_bar",
            "mid_set_bar",
        )
        missing_headers = [
            header for header in required_headers if header not in header_indices
        ]
        if missing_headers:
            raise ValueError(
                f"Missing pressure mapping header(s) in {worksheet.title!r}: "
                + ", ".join(missing_headers)
            )

        def row_value(row: tuple[Any, ...], header: str) -> Any:
            index = header_indices[header]
            return row[index] if index < len(row) else None

        result: dict[str, PressureRange] = {}
        for row_number, row in enumerate(rows, 2):
            country_raw = row_value(row, "country_code")
            minimum_raw = row_value(row, "lower_limit_bar")
            maximum_raw = row_value(row, "upper_limit_bar")
            intermediate_raw = row_value(row, "mid_set_bar")
            if country_raw is None or not str(country_raw).strip():
                continue
            country = str(country_raw).strip().upper()
            if country in result:
                raise ValueError(f"Duplicate country {country!r} in Excel row {row_number}")
            minimum = number(minimum_raw, "p_min", country)
            maximum = number(maximum_raw, "p_max", country)
            intermediate = (
                None
                if intermediate_raw is None or str(intermediate_raw).strip() == ""
                else number(intermediate_raw, "p_mid", country)
            )
            if minimum > maximum:
                raise ValueError(f"p_min > p_max for {country}")
            if intermediate is not None and not minimum <= intermediate <= maximum:
                raise ValueError(f"p_mid is not between p_min and p_max for {country}")
            result[country] = PressureRange(minimum, maximum, intermediate)
        return result
    finally:
        workbook.close()


def normalized_country(value: Any) -> str | None:
    """Return a normalized country identifier."""
    if value is None:
        return None
    country = str(value).strip().upper()
    if country in {"", "-", "-99", "??", "NONE", "NULL"}:
        return None
    return COUNTRY_ALIASES.get(country, country)


def add_neighbor(adjacency: dict[str, set[str]], country_a: str, country_b: str) -> None:
    """Execute add neighbor."""
    if country_a != country_b:
        adjacency[country_a].add(country_b)
        adjacency[country_b].add(country_a)


def country_adjacency(
    boundary_path: Path,
    nodes_collection: dict[str, Any],
    pipelines_collection: dict[str, Any],
) -> tuple[dict[str, set[str]], set[str], dict[str, tuple[float, float]]]:
    """Execute country adjacency."""
    boundaries = read_geojson(boundary_path)
    geometries: dict[str, Any] = {}
    for feature in boundaries["features"]:
        properties = feature.get("properties", {})
        country = normalized_country(properties.get("CNTR_CODE") or properties.get("NUTS_ID"))
        geometry = feature.get("geometry")
        if country and geometry:
            current = geometries.get(country)
            parsed = shape(geometry)
            geometries[country] = parsed if current is None else current.union(parsed)

    adjacency: dict[str, set[str]] = defaultdict(set)
    countries_with_geometry = sorted(geometries)
    # A small tolerance bridges boundary-generalization differences without
    # introducing adjacency between countries separated by sea.
    for index, country_a in enumerate(countries_with_geometry):
        geometry_a = geometries[country_a]
        for country_b in countries_with_geometry[index + 1 :]:
            geometry_b = geometries[country_b]
            if geometry_a.distance(geometry_b) <= 0.02:
                add_neighbor(adjacency, country_a, country_b)

    target_countries: set[str] = set()
    coordinate_sums: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0])
    for node in nodes_collection["features"]:
        country = normalized_country(node.get("properties", {}).get("country"))
        if country:
            target_countries.add(country)
            geometry = node.get("geometry") or {}
            coordinates = geometry.get("coordinates") or []
            if geometry.get("type") == "Point" and len(coordinates) >= 2:
                coordinate_sums[country][0] += float(coordinates[0])
                coordinate_sums[country][1] += float(coordinates[1])
                coordinate_sums[country][2] += 1
    for pipeline in pipelines_collection["features"]:
        properties = pipeline.get("properties", {})
        country_start = normalized_country(properties.get("country_start"))
        country_end = normalized_country(properties.get("country_end"))
        if country_start:
            target_countries.add(country_start)
        if country_end:
            target_countries.add(country_end)
        if country_start and country_end and country_start != country_end:
            add_neighbor(adjacency, country_start, country_end)
    centroids = {
        country: (values[0] / values[2], values[1] / values[2])
        for country, values in coordinate_sums.items()
        if values[2]
    }
    return adjacency, target_countries, centroids


def geographic_distance_km(point_a: tuple[float, float], point_b: tuple[float, float]) -> float:
    """Calculate the geographic distance between two coordinate pairs."""
    longitude_a, latitude_a = map(math.radians, point_a)
    longitude_b, latitude_b = map(math.radians, point_b)
    delta_longitude = longitude_b - longitude_a
    delta_latitude = latitude_b - latitude_a
    value = (
        math.sin(delta_latitude / 2) ** 2
        + math.cos(latitude_a) * math.cos(latitude_b) * math.sin(delta_longitude / 2) ** 2
    )
    return 6371.0 * 2.0 * math.atan2(math.sqrt(value), math.sqrt(1.0 - value))


def approximate_country_ranges(
    known_ranges: dict[str, PressureRange],
    adjacency: dict[str, set[str]],
    target_countries: set[str],
    country_centroids: dict[str, tuple[float, float]],
) -> list[CountryApproximation]:
    """Approximate country ranges."""
    approximations: list[CountryApproximation] = []
    known_countries = set(known_ranges)
    for target in sorted(target_countries - known_countries):
        queue = deque([(target, 0)])
        visited = {target}
        nearest_known: set[str] = set()
        nearest_distance: int | None = None
        while queue:
            country, distance = queue.popleft()
            if nearest_distance is not None and distance > nearest_distance:
                break
            if country in known_countries:
                nearest_known.add(country)
                nearest_distance = distance
                continue
            for neighbor in sorted(adjacency.get(country, ())):
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append((neighbor, distance + 1))
        if nearest_known and nearest_distance is not None:
            references = tuple(sorted(nearest_known))
            method = "neighbor_graph"
        elif target in country_centroids:
            candidates = sorted(
                (
                    (geographic_distance_km(country_centroids[target], country_centroids[country]), country)
                    for country in known_countries
                    if country in country_centroids
                )
            )
            references = tuple(country for _, country in candidates[:3])
            method = "nearest_geography"
            nearest_distance = None
        else:
            continue
        minimum = fmean(known_ranges[country].minimum for country in references)
        maximum = fmean(known_ranges[country].maximum for country in references)
        intermediate_values = [
            known_ranges[country].intermediate
            for country in references
            if known_ranges[country].intermediate is not None
        ]
        intermediate = fmean(intermediate_values) if intermediate_values else None
        if intermediate is not None and not minimum <= intermediate <= maximum:
            intermediate = None
        approximations.append(
            CountryApproximation(
                target,
                PressureRange(round(minimum, 2), round(maximum, 2), None if intermediate is None else round(intermediate, 2)),
                references,
                method,
                nearest_distance,
            )
        )
    return approximations


def normalized_size(feature: dict[str, Any]) -> str | None:
    """Return a normalized pipeline size class."""
    value = feature.get("properties", {}).get("size")
    return str(value).strip().upper() if value is not None else None


def pressure_for_size(pressure: PressureRange, size: str | None) -> float:
    """Execute pressure for size."""
    if pressure.intermediate is not None and size == LOW_SIZE:
        return pressure.intermediate
    return pressure.maximum


def bounded_approximation(value: float) -> float:
    """Execute bounded approximation."""
    return round(max(MIN_APPROXIMATION_PRESSURE, min(MAX_APPROXIMATION_PRESSURE, value)), 2)


def clamp_range_to_extremes(
    pressure: PressureRange, minimum_allowed: float, maximum_allowed: float
) -> tuple[PressureRange, bool]:
    """Execute clamp range to extremes."""
    minimum = max(minimum_allowed, pressure.minimum)
    maximum = min(maximum_allowed, pressure.maximum)
    if minimum > maximum:
        raise ValueError("Approximated pressure range lies outside the Excel limits")
    intermediate = pressure.intermediate
    if intermediate is not None and not minimum <= intermediate <= maximum:
        intermediate = None
    clamped = PressureRange(round(minimum, 2), round(maximum, 2), intermediate)
    return clamped, clamped != pressure


def representative_point(feature: dict[str, Any]) -> tuple[float, float] | None:
    """Return a representative coordinate for a feature geometry."""
    segments = line_segments(feature)
    coordinates = [point for segment in segments for point in segment]
    if not coordinates:
        return None
    return (
        fmean(float(point[0]) for point in coordinates),
        fmean(float(point[1]) for point in coordinates),
    )


def feature_id(feature: dict[str, Any], kind: str) -> str:
    """Return the canonical identifier of a GeoJSON feature."""
    value = feature.get("properties", {}).get("id")
    if value is None or not str(value).strip():
        raise ValueError(f"{kind}-feature without id")
    return str(value)


def ensure_unique_ids(features: Iterable[dict[str, Any]], kind: str) -> None:
    """Ensure that all features have unique identifiers."""
    ids = [feature_id(feature, kind) for feature in features]
    duplicates = [item for item, count in Counter(ids).items() if count > 1]
    if duplicates:
        raise ValueError(f"Duplicate {kind}-IDs: {duplicates[:10]}")


def process(
    nodes_collection: dict[str, Any],
    pipelines_collection: dict[str, Any],
    pressure_ranges: dict[str, PressureRange],
    transparent_node_pairs: list[tuple[str, str]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], Counter, list[dict[str, Any]]]:
    """
    Assign pipeline pressure intervals first, then derive node intervals.

    ``pressure_bar`` is the pipeline maximum. An existing ``pressure_min_bar``
    is authoritative; otherwise the minimum is derived from the country band
    containing that maximum. Nodes receive only values from incident
    pipelines. Distinct pipeline intervals receive separate logical nodes,
    even when the intervals overlap. Ordinary nodes are connected by valves;
    compressor ports are connected to their station by compressor lines in
    the pressure workflow.
    """
    nodes = copy.deepcopy(nodes_collection["features"])
    pipelines = copy.deepcopy(pipelines_collection["features"])
    normalize_pipeline_pressures_for_processing({"features": pipelines})
    ensure_unique_ids(nodes, "Node")
    ensure_unique_ids(pipelines, "Pipeline")
    stats: Counter = Counter()
    approximations: list[dict[str, Any]] = []

    nodes_by_id = {feature_id(node, "Node"): node for node in nodes}
    inferred_pipeline_country: dict[str, str] = {}
    transparent_node_pairs = transparent_node_pairs or []
    alias_parent: dict[str, str] = {}

    def alias_find(node_id: str) -> str:
        alias_parent.setdefault(node_id, node_id)
        if alias_parent[node_id] != node_id:
            alias_parent[node_id] = alias_find(alias_parent[node_id])
        return alias_parent[node_id]

    def alias_union(left: str, right: str) -> None:
        left_root, right_root = alias_find(left), alias_find(right)
        if left_root != right_root:
            alias_parent[right_root] = left_root

    for left, right in transparent_node_pairs:
        alias_union(str(left), str(right))

    def endpoint_country(pipeline: dict[str, Any], endpoint: str) -> str | None:
        props = pipeline.get("properties", {})
        country_field = "country_start" if endpoint == "node_start" else "country_end"
        country = normalized_country(props.get(country_field))
        if country:
            return country
        node_id = props.get(endpoint)
        node = nodes_by_id.get(str(node_id)) if node_id is not None else None
        if node is not None:
            country = normalized_country(node.get("properties", {}).get("country"))
            if country:
                return country
        other_field = "country_end" if endpoint == "node_start" else "country_start"
        return (
            normalized_country(props.get(other_field))
            or inferred_pipeline_country.get(feature_id(pipeline, "Pipeline"))
        )

    def maximum_for_country_size(country: str, size: str | None) -> float | None:
        pressure = pressure_ranges.get(country)
        if pressure is None:
            return None
        return bounded_approximation(pressure_for_size(pressure, size))

    def has_valid_minimum(pipeline: dict[str, Any], maximum: float) -> bool:
        """Return whether any country band yields a minimum below ``maximum``."""
        props = pipeline.get("properties", {})
        try:
            researched_minimum = float(props.get("pressure_min_bar"))
            if math.isfinite(researched_minimum) and researched_minimum >= 0:
                return True
        except (TypeError, ValueError):
            pass
        size = normalized_size(pipeline)
        for candidate_range in pressure_ranges.values():
            if candidate_range.intermediate is None:
                candidate_minimum = float(candidate_range.minimum)
            elif size == LOW_SIZE and maximum <= float(candidate_range.intermediate):
                candidate_minimum = float(candidate_range.minimum)
            elif size in HIGH_SIZES:
                candidate_minimum = float(candidate_range.intermediate)
            else:
                candidate_minimum = (
                    float(candidate_range.intermediate)
                    if maximum > float(candidate_range.intermediate)
                    else float(candidate_range.minimum)
                )
            if candidate_minimum < maximum:
                return True
        return False

    # 1) Complete all missing pipeline maxima from country/size information.
    for pipeline in pipelines:
        props = pipeline.setdefault("properties", {})
        if props.get("pressure_bar") is not None:
            try:
                props["pressure_bar"] = float(props["pressure_bar"])
            except (TypeError, ValueError):
                props["pressure_bar"] = None
        # An OSM maximum below every valid country band (no lower bound can
        # be derived) is discarded and approximated like a missing value.
        provenance = props.get("pressure_upper_provenance") or props.get("pressure_source")
        if (
            props.get("pressure_bar") is not None
            and str(provenance or "").strip().upper() == "OSM"
            and not has_valid_minimum(pipeline, float(props["pressure_bar"]))
        ):
            props["pressure_bar"] = None
            props.pop("pressure_upper_provenance", None)
            props.pop("pressure_source", None)
            stats["discarded_osm_pressure_below_country_bands"] += 1
        if props.get("pressure_bar") is not None:
            continue
        pipeline_id = feature_id(pipeline, "Pipeline")
        size = normalized_size(pipeline)
        countries = {
            country
            for endpoint in ("node_start", "node_end")
            if (country := endpoint_country(pipeline, endpoint))
        }
        candidates = [
            value
            for country in countries
            if (value := maximum_for_country_size(country, size)) is not None
        ]
        if not candidates:
            continue
        value = min(candidates) if len(countries) > 1 else candidates[0]
        props["pressure_bar"] = value
        approximations.append(
            {
                "pipeline_id": pipeline_id,
                "pressure_bar": value,
                "method": (
                    "cross_border_limiting_side"
                    if len(countries) > 1
                    else "country_size_rule"
                ),
                "references": ";".join(sorted(countries)),
                "reason": (
                    "S uses the lower-band maximum; M/L use the upper-band "
                    "maximum. Cross-border lines use the limiting side."
                ),
            }
        )
        stats["pressure_bar"] += 1

    # 2) Remaining maxima from nearest known pipelines in the original graph.
    pipeline_by_id = {
        feature_id(pipeline, "Pipeline"): pipeline for pipeline in pipelines
    }
    node_to_pipeline_ids: dict[str, set[str]] = defaultdict(set)
    for pipeline_id, pipeline in pipeline_by_id.items():
        for endpoint in ("node_start", "node_end"):
            node_id = pipeline["properties"].get(endpoint)
            if node_id is not None:
                node_to_pipeline_ids[alias_find(str(node_id))].add(pipeline_id)
    known_pressures = {
        pipeline_id: float(pipeline["properties"]["pressure_bar"])
        for pipeline_id, pipeline in pipeline_by_id.items()
        if pipeline["properties"].get("pressure_bar") is not None
    }

    # Infer a missing pipeline country from the nearest country-known
    # pipeline(s) in the unchanged network graph. This is needed not only for
    # upper-pressure approximation but also to select a valid pressure band
    # minimum for every pipeline.
    direct_countries: dict[str, set[str]] = {}
    for pipeline_id, pipeline in pipeline_by_id.items():
        countries = {
            country
            for field in ("country_start", "country_end")
            if (country := normalized_country(
                pipeline["properties"].get(field)
            )) in pressure_ranges
        }
        for endpoint in ("node_start", "node_end"):
            node_id = pipeline["properties"].get(endpoint)
            node = nodes_by_id.get(str(node_id)) if node_id is not None else None
            if node is not None:
                country = normalized_country(
                    node.get("properties", {}).get("country")
                )
                if country in pressure_ranges:
                    countries.add(country)
        direct_countries[pipeline_id] = countries

    for pipeline_id in pipeline_by_id:
        if direct_countries[pipeline_id]:
            continue
        queue = deque([(pipeline_id, 0)])
        visited = {pipeline_id}
        found: set[str] = set()
        found_distance: int | None = None
        while queue:
            current_id, distance = queue.popleft()
            if found_distance is not None and distance > found_distance:
                break
            if direct_countries[current_id]:
                found.update(direct_countries[current_id])
                found_distance = distance
                continue
            current = pipeline_by_id[current_id]
            for endpoint in ("node_start", "node_end"):
                node_id = current["properties"].get(endpoint)
                for neighbor_id in node_to_pipeline_ids.get(
                    alias_find(str(node_id)), ()
                ):
                    if neighbor_id not in visited:
                        visited.add(neighbor_id)
                        queue.append((neighbor_id, distance + 1))
        if found:
            inferred_pipeline_country[pipeline_id] = sorted(found)[0]
            stats["pipelines_pressure_range_from_network_country_reference"] += 1
    for pipeline_id, pipeline in pipeline_by_id.items():
        if pipeline["properties"].get("pressure_bar") is not None:
            continue
        queue = deque([(pipeline_id, 0)])
        visited = {pipeline_id}
        references: set[str] = set()
        reference_distance: int | None = None
        while queue:
            current_id, distance = queue.popleft()
            if reference_distance is not None and distance > reference_distance:
                break
            if current_id in known_pressures:
                references.add(current_id)
                reference_distance = distance
                continue
            for endpoint in ("node_start", "node_end"):
                node_id = pipeline_by_id[current_id]["properties"].get(endpoint)
                for neighbor_id in node_to_pipeline_ids.get(
                    alias_find(str(node_id)), ()
                ):
                    if neighbor_id not in visited:
                        visited.add(neighbor_id)
                        queue.append((neighbor_id, distance + 1))
        if not references:
            continue
        value = bounded_approximation(
            fmean(known_pressures[reference] for reference in references)
        )
        pipeline["properties"]["pressure_bar"] = value
        approximations.append(
            {
                "pipeline_id": pipeline_id,
                "pressure_bar": value,
                "method": "nearest_network_neighbors",
                "references": ";".join(sorted(references)),
                "reason": f"Nearest known pipelines at graph distance {reference_distance}.",
            }
        )
        stats["pressure_bar"] += 1

    # 3) Geographical fallback for isolated pipelines.
    known_geo = [
        (
            pipeline_id,
            representative_point(pipeline),
            float(pipeline["properties"]["pressure_bar"]),
        )
        for pipeline_id, pipeline in pipeline_by_id.items()
        if pipeline["properties"].get("pressure_bar") is not None
    ]
    known_geo = [item for item in known_geo if item[1] is not None]
    for pipeline_id, pipeline in pipeline_by_id.items():
        if pipeline["properties"].get("pressure_bar") is not None:
            continue
        point = representative_point(pipeline)
        if point is None or not known_geo:
            stats["pipelines_still_missing_pressure"] += 1
            continue
        nearest = sorted(
            (
                (geographic_distance_km(point, known_point), known_id, known_pressure)
                for known_id, known_point, known_pressure in known_geo
            ),
            key=lambda item: item[0],
        )[:3]
        value = bounded_approximation(fmean(item[2] for item in nearest))
        pipeline["properties"]["pressure_bar"] = value
        reference_pipeline = pipeline_by_id[nearest[0][1]]
        reference_country = (
            endpoint_country(reference_pipeline, "node_start")
            or endpoint_country(reference_pipeline, "node_end")
        )
        if reference_country:
            inferred_pipeline_country[pipeline_id] = reference_country
            stats["pipelines_pressure_range_from_geographic_country_reference"] += 1
        approximations.append(
            {
                "pipeline_id": pipeline_id,
                "pressure_bar": value,
                "method": "nearest_geographic_pipelines",
                "references": ";".join(item[1] for item in nearest),
                "reason": "Mean of the three geographically nearest known pipelines.",
            }
        )
        stats["pressure_bar"] += 1

    # Absolute fallback for invalid/empty geometries with no reachable
    # pressure-known pipeline. It guarantees a maximum so every pipeline can
    # receive an interval; country-specific/network/geographic methods above
    # always take precedence.
    for pipeline_id, pipeline in pipeline_by_id.items():
        if pipeline["properties"].get("pressure_bar") is not None:
            continue
        size = normalized_size(pipeline)
        candidates = [
            maximum_for_country_size(country, size)
            for country in sorted(pressure_ranges)
        ]
        candidates = [value for value in candidates if value is not None]
        if not candidates:
            continue
        value = bounded_approximation(fmean(candidates))
        pipeline["properties"]["pressure_bar"] = value
        approximations.append(
            {
                "pipeline_id": pipeline_id,
                "pressure_bar": value,
                "method": "global_country_size_fallback",
                "references": ";".join(sorted(pressure_ranges)),
                "reason": "Mean country/size maximum; no network or geographic reference available.",
            }
        )
        stats["pressure_bar"] += 1
        stats["global_pressure_bar_fallback"] += 1

    # Origin of each endpoint minimum: "researched" (existing pipeline value),
    # "country:<code>" (that country's band) or "fallback:<code>" (closest
    # band of any country). Converted to provenance labels by
    # ``assign_lower_pressure_provenance``.
    lower_sources: dict[tuple[str, str], str] = {}

    def pipeline_interval(
        pipeline: dict[str, Any],
        endpoint: str,
    ) -> tuple[float, float] | None:
        props = pipeline["properties"]
        maximum = props.get("pressure_bar")
        if maximum is None:
            return None
        maximum = float(maximum)
        source_key = (feature_id(pipeline, "Pipeline"), endpoint)
        researched_minimum = props.get("pressure_min_bar")
        if researched_minimum is not None:
            try:
                researched_minimum = float(researched_minimum)
            except (TypeError, ValueError):
                researched_minimum = None
        if (
            researched_minimum is not None
            and math.isfinite(researched_minimum)
            and researched_minimum >= 0
        ):
            lower_sources[source_key] = "researched"
            return researched_minimum, maximum
        size = normalized_size(pipeline)
        country = endpoint_country(pipeline, endpoint)
        pressure = pressure_ranges.get(country) if country else None
        source_tag = f"country:{country}"
        if pressure is None:
            # Last-resort guarantee for fully isolated/countryless pipelines:
            # choose the country range whose valid band is closest to the
            # already established pipeline maximum.
            candidates = []
            for candidate_country, candidate_range in pressure_ranges.items():
                if candidate_range.intermediate is None:
                    candidate_minimum = float(candidate_range.minimum)
                elif size == LOW_SIZE and maximum <= float(candidate_range.intermediate):
                    candidate_minimum = float(candidate_range.minimum)
                elif size in HIGH_SIZES:
                    candidate_minimum = float(candidate_range.intermediate)
                else:
                    candidate_minimum = (
                        float(candidate_range.intermediate)
                        if maximum > float(candidate_range.intermediate)
                        else float(candidate_range.minimum)
                    )
                if candidate_minimum < maximum:
                    distance = (
                        0.0
                        if candidate_minimum <= maximum <= float(candidate_range.maximum)
                        else min(
                            abs(maximum - candidate_minimum),
                            abs(maximum - float(candidate_range.maximum)),
                        )
                    )
                    candidates.append(
                        (distance, candidate_country, candidate_range)
                    )
            if not candidates:
                return None
            _, country, pressure = min(candidates, key=lambda item: (item[0], item[1]))
            inferred_pipeline_country[feature_id(pipeline, "Pipeline")] = country
            stats["pipelines_pressure_range_from_global_country_fallback"] += 1
            source_tag = f"fallback:{country}"
        if pressure.intermediate is None:
            minimum = float(pressure.minimum)
        elif size == LOW_SIZE and maximum <= float(pressure.intermediate):
            minimum = float(pressure.minimum)
        elif size in HIGH_SIZES:
            minimum = float(pressure.intermediate)
        else:
            minimum = (
                float(pressure.intermediate)
                if maximum > float(pressure.intermediate)
                else float(pressure.minimum)
            )
        if minimum >= maximum:
            fallback = float(pressure.minimum)
            if fallback < maximum:
                minimum = fallback
            else:
                # A trusted pipeline maximum can lie below the complete
                # country band (for example 36 bar versus Italy 50-75 bar).
                # Preserve that maximum and choose the closest valid lower
                # bound from the global country rules instead of aborting.
                valid_global_minima = []
                for candidate_country, candidate_range in pressure_ranges.items():
                    if candidate_range.intermediate is None:
                        candidate_minimum = float(candidate_range.minimum)
                    elif size == LOW_SIZE and maximum <= float(candidate_range.intermediate):
                        candidate_minimum = float(candidate_range.minimum)
                    elif size in HIGH_SIZES:
                        candidate_minimum = float(candidate_range.intermediate)
                    else:
                        candidate_minimum = (
                            float(candidate_range.intermediate)
                            if maximum > float(candidate_range.intermediate)
                            else float(candidate_range.minimum)
                        )
                    if candidate_minimum < maximum:
                        valid_global_minima.append(
                            (abs(maximum - candidate_minimum), candidate_country,
                             candidate_minimum)
                        )
                if not valid_global_minima:
                    return None
                _, fallback_country, minimum = min(
                    valid_global_minima, key=lambda item: (item[0], item[1])
                )
                inferred_pipeline_country[feature_id(pipeline, "Pipeline")] = (
                    fallback_country
                )
                stats["pipelines_pressure_range_from_global_country_fallback"] += 1
                source_tag = f"fallback:{fallback_country}"
        lower_sources[source_key] = source_tag
        return minimum, maximum

    # Store a pipeline-level minimum for the final output/audit. For a
    # cross-border line the more permissive (lower) endpoint minimum is used.
    endpoint_intervals: dict[tuple[str, str], tuple[float, float]] = {}
    for pipeline_id, pipeline in pipeline_by_id.items():
        minima = []
        for endpoint in ("node_start", "node_end"):
            interval = pipeline_interval(pipeline, endpoint)
            if interval is not None:
                endpoint_intervals[(pipeline_id, endpoint)] = interval
                minima.append((interval[0], lower_sources[(pipeline_id, endpoint)]))
        existing_minimum = pipeline["properties"].get("pressure_min_bar")
        try:
            has_existing_minimum = (
                existing_minimum is not None
                and math.isfinite(float(existing_minimum))
                and float(existing_minimum) >= 0
            )
        except (TypeError, ValueError):
            has_existing_minimum = False
        if has_existing_minimum:
            pipeline["properties"]["_pressure_lower_source"] = "researched"
        else:
            lowest = min(minima, key=lambda item: item[0]) if minima else None
            pipeline["properties"]["pressure_min_bar"] = (
                lowest[0] if lowest else None
            )
            pipeline["properties"]["_pressure_lower_source"] = (
                lowest[1] if lowest else None
            )
        # Like the upper limit, the lower limit is one value per pipeline:
        # both endpoints use the pipeline interval, so the two end nodes of a
        # cross-border line receive the same lower bound.
        arc_minimum = pipeline["properties"].get("pressure_min_bar")
        arc_source = pipeline["properties"].get("_pressure_lower_source")
        if arc_minimum is not None:
            for endpoint in ("node_start", "node_end"):
                key = (pipeline_id, endpoint)
                if key in endpoint_intervals:
                    endpoint_intervals[key] = (
                        float(arc_minimum), endpoint_intervals[key][1]
                    )
                    lower_sources[key] = arc_source

    invalid_pipeline_intervals = []
    for pipeline_id, pipeline in pipeline_by_id.items():
        props = pipeline["properties"]
        minimum = props.get("pressure_min_bar")
        maximum = props.get("pressure_bar")
        if minimum is None or maximum is None or float(minimum) >= float(maximum):
            invalid_pipeline_intervals.append(
                (pipeline_id, minimum, maximum)
            )
    if invalid_pipeline_intervals:
        raise ValueError(
            "Pipelines without a valid pressure interval: "
            f"{invalid_pipeline_intervals[:10]}"
        )

    # 4) Transfer pipeline intervals to nodes and split distinct ranges.
    incident: dict[str, list[tuple[dict[str, Any], str, tuple[float, float]]]] = (
        defaultdict(list)
    )
    for pipeline_id, pipeline in pipeline_by_id.items():
        for endpoint in ("node_start", "node_end"):
            node_id = pipeline["properties"].get(endpoint)
            interval = endpoint_intervals.get((pipeline_id, endpoint))
            if node_id is not None and interval is not None:
                incident[str(node_id)].append((pipeline, endpoint, interval))

    output_nodes: list[dict[str, Any]] = []
    valves: list[dict[str, Any]] = []
    existing_ids = set(nodes_by_id)
    for node in nodes:
        node_properties = node.setdefault("properties", {})
        node_properties.pop("pressure_min", None)
        node_properties.pop("pressure_max", None)
        node_id = feature_id(node, "Node")
        connected = incident.get(node_id, [])
        if not connected:
            output_nodes.append(node)
            continue

        ordered = sorted(connected, key=lambda item: (item[2][0], item[2][1]))

        # A physical junction may connect pipelines belonging to different
        # pressure regions. Even overlapping ranges must remain separate;
        # otherwise one pipeline's upper pressure can be reduced by another
        # region's lower maximum.
        groups_by_interval: dict[
            tuple[float, float],
            list[tuple[dict[str, Any], str, tuple[float, float]]],
        ] = {}
        for item in ordered:
            minimum, maximum = item[2]
            interval_key = (round(float(minimum), 8), round(float(maximum), 8))
            groups_by_interval.setdefault(interval_key, []).append(item)
        groups = [groups_by_interval[key] for key in sorted(groups_by_interval)]

        is_compressor = bool(re.fullmatch(r"C_\d+_[A-Z]+", node_id, re.IGNORECASE))
        split_nodes: list[dict[str, Any]] = []
        for group_index, group in enumerate(groups):
            split_node = node if group_index == 0 else copy.deepcopy(node)
            split_props = split_node.setdefault("properties", {})
            target_id = node_id
            if len(groups) > 1:
                # Always retain the original node ID for the first pressure
                # group. Pipelines for which no country interval can be
                # derived are absent from ``group`` and therefore keep their
                # original reference; renaming this first node used to leave
                # those pipelines dangling.
                if group_index == 0:
                    target_id = node_id
                elif os.environ.get("DATASET_PRESERVE_IDS") == "1":
                    target_id = f"{node_id}__pressure_{group_index + 1}"
                else:
                    suffix = chr(ord("a") + group_index)
                    target_id = f"{node_id}_{suffix}"
                if target_id in existing_ids:
                    if target_id != node_id:
                        raise ValueError(f"Generated node ID already exists: {target_id}")
                else:
                    existing_ids.add(target_id)
                split_props["id"] = target_id
            minima = [item[2][0] for item in group]
            maxima = [item[2][1] for item in group]
            # Ordinary and compressor nodes use one logical node per distinct
            # incident pressure interval. Compressor nodes differ only in the
            # connections added below: their split nodes remain compressor
            # ports, so they are linked to their station by compressor lines.
            split_props["pressure_lower"] = minima[0]
            split_props["pressure_upper"] = maxima[0]
            # Lower-bound origins of the incident pipeline ends, resolved to
            # pressure_lower_provenance by assign_lower_pressure_provenance.
            split_props["_pressure_lower_sources"] = [
                [feature_id(pipeline, "Pipeline"),
                 lower_sources[(feature_id(pipeline, "Pipeline"), endpoint)]]
                for pipeline, endpoint, _ in group
            ]
            for pipeline, endpoint, _ in group:
                pipeline["properties"][endpoint] = target_id
                if target_id != node_id:
                    stats["pipeline_references_changed"] += 1
            split_nodes.append(split_node)

        output_nodes.extend(split_nodes)
        if len(split_nodes) > 1:
            stats["nodes_split"] += 1
        if len(split_nodes) > 1 and not is_compressor:
            for index in range(len(split_nodes) - 1):
                start_id = feature_id(split_nodes[index], "Node")
                end_id = feature_id(split_nodes[index + 1], "Node")
                valves.append(
                    {
                        "type": "Feature",
                        "properties": {
                            "id": f"CV_{node_id}_{index + 1}",
                            "node_start": start_id,
                            "node_end": end_id,
                            "country": node.get("properties", {}).get("country"),
                        },
                        # A valve is a graph edge between two pressure-split
                        # nodes, so export it as a line layer.  Both logical
                        # nodes deliberately share the physical valve position;
                        # the resulting zero-length LineString preserves that
                        # position without inventing a geographic offset.
                        "geometry": {
                            "type": "LineString",
                            "coordinates": [
                                copy.deepcopy((node.get("geometry") or {}).get("coordinates")),
                                copy.deepcopy((node.get("geometry") or {}).get("coordinates")),
                            ],
                        },
                    }
                )

    output_node_ids = {feature_id(node, "Node") for node in output_nodes}
    for pipeline_id, pipeline in pipeline_by_id.items():
        for endpoint in ("node_start", "node_end"):
            reference = pipeline["properties"].get(endpoint)
            if reference is None or str(reference) not in output_node_ids:
                raise ValueError(
                    f"Invalid reference after pressure interval processing: "
                    f"{pipeline_id}.{endpoint}={reference!r}"
                )

    output_nodes_collection = copy.deepcopy(nodes_collection)
    output_nodes_collection["features"] = output_nodes
    output_pipelines_collection = copy.deepcopy(pipelines_collection)
    output_pipelines_collection["features"] = pipelines
    valves_collection = {
        "type": "FeatureCollection",
        "name": "controlvalves",
        "features": valves,
    }
    assign_valve_regions_from_nodes(valves_collection, output_nodes_collection)
    normalize_valve_ids(valves_collection)
    return (
        output_nodes_collection,
        output_pipelines_collection,
        valves_collection,
        stats,
        approximations,
    )


def main() -> None:
    """Run the module's command-line entry point."""
    args = parse_args()
    pressure_ranges = load_pressure_ranges(args.excel, str(args.sheet))
    excel_countries = set(pressure_ranges)
    excel_minimum = min(pressure.minimum for pressure in pressure_ranges.values())
    excel_maximum = max(pressure.maximum for pressure in pressure_ranges.values())
    nodes = read_geojson(args.nodes)
    pipelines = read_geojson(args.pipelines)
    normalize_pipeline_pressures_for_processing(pipelines)
    adjacency, target_countries, country_centroids = country_adjacency(
        args.country_boundaries, nodes, pipelines
    )
    approximations = approximate_country_ranges(
        pressure_ranges, adjacency, target_countries, country_centroids
    )
    bounded_country_approximations: list[CountryApproximation] = []
    for row in approximations:
        pressure = row.pressure
        method = row.method
        pressure, was_clamped = clamp_range_to_extremes(
            pressure, excel_minimum, excel_maximum
        )
        if was_clamped:
            method += "+clamped_to_excel_extremes"
        bounded_country_approximations.append(
            CountryApproximation(
                row.country,
                pressure,
                row.reference_countries,
                method,
                row.graph_distance,
            )
        )
    approximations = bounded_country_approximations
    pressure_ranges.update({row.country: row.pressure for row in approximations})
    sources = {country: "excel" for country in pressure_ranges}
    sources.update({row.country: "approximated" for row in approximations})
    pressure_ranges, pressure_band_report, generated_intermediates = enforce_pressure_band_rule(
        pressure_ranges, sources, args.max_pressure_band
    )
    # Keep the country approximation audit consistent with the effective ranges.
    approximations = [
        CountryApproximation(
            row.country,
            pressure_ranges[row.country],
            row.reference_countries,
            row.method,
            row.graph_distance,
        )
        for row in approximations
    ]
    output_nodes, output_pipelines, valves, stats, pipeline_approximations = process(
        nodes, pipelines, pressure_ranges
    )
    assign_lower_pressure_provenance(output_nodes, output_pipelines, excel_countries)

    write_geojson(args.output_dir / "nodes.geojson", output_nodes)
    normalize_diameter_for_geojson_output(output_pipelines)
    normalize_pipeline_length_for_geojson_output(output_pipelines)
    normalize_pipeline_pressures_for_geojson_output(output_pipelines)
    normalize_pipeline_provenance_for_geojson_output(output_pipelines)
    normalize_diameter_for_geojson_output(valves)
    normalize_valve_ids(valves)
    assign_valve_years_from_pipelines(valves, output_pipelines)
    order_feature_properties(output_pipelines, COLUMNS["PIPE"])
    order_feature_properties(valves, COLUMNS["VALVE"])
    write_geojson(args.output_dir / "pipelines.geojson", output_pipelines)
    write_geojson(args.output_dir / "controlvalves.geojson", valves)
    write_approximation_report(args.output_dir / "approximated_country_pressures.csv", approximations)
    write_pipeline_approximation_report(
        args.output_dir / "approximated_pipeline_pressures.csv", pipeline_approximations
    )
    write_pressure_band_report(
        args.output_dir / "pressure_band_rules.csv", pressure_band_report
    )
    plot_pressure_maps(output_pipelines, args.output_dir)

    print(f"Countries loaded from Excel: {len(pressure_ranges) - len(approximations)}")
    print(f"Countries with approximated ranges: {len(approximations)}")
    print(f"Automatically generated intermediate levels: {len(generated_intermediates)}")
    print(f"Excel-Range: {excel_minimum:g}-{excel_maximum:g} bar")
    print(f"Output directory: {args.output_dir.resolve()}")
    print("Plots: pipeline_pressure_max.png, pipelines_missing_pressure.png")
    for key in sorted(stats):
        print(f"{key}: {stats[key]}")


if __name__ == "__main__":
    main()
