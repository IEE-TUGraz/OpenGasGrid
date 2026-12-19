# =============================================================================
# OpenGasGrid RESEARCH SOFTWARE - MODULE INFORMATION
# File: pressure_workflow.py
# Module role: Integration of pressure assignment into production and update approximation workflows.
# Top-level functions: _normalise_source_label, _fill_missing_diameter_values, _is_missing_year,
#                      _normalise_year_properties, _cleanup_feature_properties, _point_coordinates,
#                      _assign_nearest_node_reference, _cleanup_sidecar_outputs,
#                      _infrastructure_node_pairs,
#                      _add_compressor_lines_for_pressure_split_nodes,
#                      _remove_redundant_update_valves,
#                      _convert_low_pressure_compressor_lines_to_valves,
#                      _renumber_final_node_ids, _source_from_pipeline_provider,
#                      _pressure_source_for_approximation, _normalise_source_tracking,
#                      run_pressure_approximation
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
"""Pressure assignment hook for the combined approximation workflow."""
from __future__ import annotations

import copy
import os
import re
import sys
from collections import Counter
from pathlib import Path

import config
import pressure_assignment as pa

python_dir = str(Path(__file__).resolve().parents[1])
if python_dir not in sys.path:
    sys.path.insert(0, python_dir)
from matching.final_layer_schema import COLUMNS


SOURCE_LABELS = {
    "pipeline research": "Pipeline Research",
    "compressor research": "Compressor Research",
    "osm": "OpenStreetMap",
    "open street map": "OpenStreetMap",
    "openstreetmap": "OpenStreetMap",
    "gem": "Global Energy Monitor",
    "global energy monitor": "Global Energy Monitor",
    "inet": "INET",
    "scigrid inet": "INET",
    "scigrid_gas": "INET",
    "scigrid gas": "INET",
    "france - distribution": "France Distribution Reconstruction",
    "france - distribution reconstruction": "France Distribution Reconstruction",
    "france distribution reconstruction": "France Distribution Reconstruction",
    "odré": "France Distribution Reconstruction",  # published label
    "odre": "France Distribution Reconstruction",
    "approximated": "Approximated",
    "country-specific": "Country-Specific",
    "country specific": "Country-Specific",
}

FINAL_PIPELINE_DROP_FIELDS = {
    "diameter_known",
    "diameter_mm_predicted",
}

SIDECAR_POINT_FILES = (
    "compressorstations.geojson",
    "shortpipes.geojson",
    "storages.geojson",
    "powerplants.geojson",
    "lngs.geojson",
    "productions.geojson",
)

# Edge layers whose endpoint references must follow every node merge/renumber,
# but which must not be processed as point assets.
SIDECAR_EDGE_FILES = (
    "compressorlines.geojson",
)
NODE_REFERENCE_SIDECAR_FILES = SIDECAR_POINT_FILES + SIDECAR_EDGE_FILES

NODE_REFERENCE_FIELDS = {
    "node",
    "node_id",
    "node_start",
    "node_end",
    "start_node",
    "end_node",
    "Start_Node",
    "End_Node",
}


def _normalise_source_label(value: object) -> str | None:
    """Normalize a source label to the canonical workflow vocabulary."""
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    return SOURCE_LABELS.get(text.lower())


def _fill_missing_diameter_values(pipelines: dict) -> int:
    """Use diameter predictions as final diameter values before pressure assignment."""
    filled = 0
    for feature in pipelines.get("features", []):
        properties = feature.get("properties", {})
        if properties.get("diameter_mm") is None and properties.get("diameter_mm_predicted") is not None:
            properties["diameter_mm"] = properties["diameter_mm_predicted"]
            filled += 1
    return filled


def _normalise_pipeline_diameter_names(pipelines: dict, *, output: bool = False) -> None:
    """Use diameter_mm internally and diameter in pipeline GeoJSON."""
    if not output:
        pa.normalize_pipeline_pressures_for_processing(pipelines)
    for feature in pipelines.get("features", []):
        properties = feature.setdefault("properties", {})
        if not output and "length" in properties:
            if properties.get("length") is not None or "length_km" not in properties:
                properties["length_km"] = properties["length"]
            properties.pop("length", None)
        if not output and "diameter" in properties:
            if properties.get("diameter") is not None or "diameter_mm" not in properties:
                properties["diameter_mm"] = properties["diameter"]
            properties.pop("diameter", None)
    if output:
        pa.normalize_diameter_for_geojson_output(pipelines)
        pa.normalize_pipeline_length_for_geojson_output(pipelines)
        pa.normalize_pipeline_pressures_for_geojson_output(pipelines)


def _is_missing_year(value: object, *, end_year: bool = False) -> bool:
    """Return whether a construction or retirement year is missing."""
    if value is None:
        return True
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"", "nan", "none", "null", "nat"}:
            return True
        value = text
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return True
    if numeric != numeric:
        return True
    return numeric <= 0 if end_year else numeric < 0


def _normalise_year_properties(properties: dict) -> None:
    """Normalize construction and retirement year fields in place."""
    if _is_missing_year(properties.get("year_start")):
        properties["year_start"] = 0
    else:
        properties["year_start"] = int(round(float(properties["year_start"])))

    if _is_missing_year(properties.get("year_end"), end_year=True):
        properties["year_end"] = 9999
    else:
        properties["year_end"] = int(round(float(properties["year_end"])))


def _cleanup_feature_properties(
    geojson_data: dict,
    drop_fields: set[str] | None = None,
    ensure_years: bool = True,
) -> int:
    """Remove internal fields and normalize final feature properties."""
    cleaned = 0
    drop_fields = drop_fields or set()
    for feature in geojson_data.get("features", []):
        properties = feature.setdefault("properties", {})
        for field in list(properties):
            if field in drop_fields or field.startswith("Unnamed"):
                properties.pop(field, None)
                cleaned += 1
        if ensure_years:
            _normalise_year_properties(properties)
    return cleaned


def _point_coordinates(feature: dict) -> tuple[float, float] | None:
    """Return valid point coordinates from a GeoJSON feature."""
    geometry = feature.get("geometry") or {}
    if geometry.get("type") != "Point":
        return None
    coords = geometry.get("coordinates") or []
    if len(coords) < 2:
        return None
    try:
        return float(coords[0]), float(coords[1])
    except (TypeError, ValueError):
        return None


def _assign_nearest_node_reference(point_data: dict, nodes_data: dict) -> int:
    """Attach an infrastructure feature to its nearest topology node."""
    node_points = []
    for feature in nodes_data.get("features", []):
        properties = feature.get("properties", {})
        node_id = properties.get("id")
        coords = _point_coordinates(feature)
        if node_id is not None and coords is not None:
            node_points.append((str(node_id), coords))
    if not node_points:
        return 0

    assigned = 0
    for feature in point_data.get("features", []):
        coords = _point_coordinates(feature)
        if coords is None:
            continue
        lon, lat = coords
        node_id, _ = min(
            node_points,
            key=lambda item: (item[1][0] - lon) ** 2 + (item[1][1] - lat) ** 2,
        )
        feature.setdefault("properties", {})["node"] = node_id
        assigned += 1
    return assigned


def _cleanup_sidecar_outputs(output_dir: Path, nodes_data: dict) -> None:
    """Remove obsolete sidecar layers from a completed project."""
    for filename in SIDECAR_POINT_FILES:
        path = output_dir / filename
        if not path.exists():
            continue
        data = pa.read_geojson(path)
        _cleanup_feature_properties(data)
        if filename == "shortpipes.geojson":
            # Short pipes carry no diameter (also removes legacy values).
            for feature in data.get("features", []):
                feature.setdefault("properties", {}).pop("diameter", None)
        if filename == "compressorstations.geojson":
            for feature in data.get("features", []):
                properties = feature.setdefault("properties", {})
                pressure = properties.get("pressure_upper")
                for alias in (
                    "pressure", "pressure_bar", "Pressure_bar", "Pressure"
                ):
                    if pressure is None or pressure != pressure or (
                        isinstance(pressure, str) and not pressure.strip()
                    ):
                        pressure = properties.get(alias)
                    properties.pop(alias, None)
                properties["pressure_upper"] = pressure
            compressor_columns = COLUMNS["COMP"]
            for feature in data.get("features", []):
                properties = feature.get("properties", {})
                feature["properties"] = {
                    column: properties[column]
                    for column in compressor_columns
                    if column in properties
                }
        assigned = 0
        if filename in {"storages.geojson", "powerplants.geojson", "lngs.geojson", "productions.geojson"}:
            assigned = _assign_nearest_node_reference(data, nodes_data)
        pa.write_geojson(path, data)
        if assigned:
            print(f"  Assigned nearest node references in {filename}: {assigned}")
    for filename in SIDECAR_EDGE_FILES:
        path = output_dir / filename
        if not path.exists():
            continue
        data = pa.read_geojson(path)
        # Compressor lines carry no diameter (also removes legacy values).
        for feature in data.get("features", []):
            feature.setdefault("properties", {}).pop("diameter", None)
        pa.write_geojson(path, data)


PRESSURE_FIELDS = {
    "pressure", "Pressure", "Pressure_bar", "Pressure_min",
    "pressure_bar", "pressure_min_bar",
    "pressure_lower", "pressure_upper", "pressure_source",
    "pressure_upper_provenance", "pressure_lower_provenance",
    "source_pressure",
}


def _clear_pressure_from_non_pipeline_layers(output_dir: Path, valves: dict) -> int:
    """Remove pressure attributes from all assets that are not normal pipes/nodes."""
    removed = 0
    for filename in SIDECAR_POINT_FILES + ("compressorlines.geojson",):
        path = output_dir / filename
        if not path.exists():
            continue
        data = pa.read_geojson(path)
        for feature in data.get("features", []):
            properties = feature.setdefault("properties", {})
            for field in PRESSURE_FIELDS:
                if field in properties:
                    # A researched compressor pressure is retained as the
                    # station's documented upper operating limit. It has
                    # already been inherited by otherwise-empty connected
                    # M/L pipelines during matching finalisation.
                    if (filename == "compressorstations.geojson"
                            and field in {
                                "pressure", "Pressure_bar", "pressure_upper",
                                "pressure_bar", "Pressure", "pressure_source",
                                "pressure_upper_provenance",
                            }):
                        continue
                    properties.pop(field, None)
                    removed += 1
        pa.write_geojson(path, data)
    for feature in valves.get("features", []):
        properties = feature.setdefault("properties", {})
        for field in PRESSURE_FIELDS:
            if field in properties:
                properties.pop(field, None)
                removed += 1
    return removed


def _transfer_node_pressure_ranges_to_pipelines(nodes_data: dict, *edge_layers: dict | None) -> int:
    """Fill missing pipeline pressure bounds from their endpoint ranges.

    A pressure already attached to a pipeline is source evidence (for example
    Pipeline Research) and must take precedence over the subsequently inferred
    node range.  Endpoint maxima are therefore only used for pipelines whose
    pressure is missing; the derived minimum remains useful as an additional
    lower bound.
    """
    nodes_by_id = {
        str(feature.get("properties", {}).get("id")): feature.get("properties", {})
        for feature in nodes_data.get("features", [])
    }
    updated = 0
    for layer in edge_layers:
        if layer is None:
            continue
        for feature in layer.get("features", []):
            properties = feature.setdefault("properties", {})
            endpoint_properties = [
                nodes_by_id.get(str(properties.get(field)))
                for field in ("node_start", "node_end")
            ]
            endpoint_properties = [item for item in endpoint_properties if item]
            minima = [item.get("pressure_lower") for item in endpoint_properties]
            maxima = [item.get("pressure_upper") for item in endpoint_properties]
            try:
                minima = [float(value) for value in minima if value is not None]
                maxima = [float(value) for value in maxima if value is not None]
            except (TypeError, ValueError):
                minima, maxima = [], []
            existing_minimum = properties.get("pressure_min_bar")
            try:
                has_existing_minimum = (
                    existing_minimum is not None
                    and float(existing_minimum) >= 0
                )
            except (TypeError, ValueError):
                has_existing_minimum = False
            if not has_existing_minimum:
                properties["pressure_min_bar"] = (
                    round(min(minima), 2) if minima else None
                )

            existing_pressure = properties.get("pressure_bar")
            try:
                has_existing_pressure = (
                    existing_pressure is not None
                    and float(existing_pressure) > 0
                )
            except (TypeError, ValueError):
                has_existing_pressure = False

            if not has_existing_pressure:
                properties["pressure_bar"] = round(max(maxima), 2) if maxima else None
            updated += 1
    return updated


def _infrastructure_node_pairs(output_dir: Path) -> list[tuple[str, str]]:
    """Return infrastructure layers and their node-reference fields."""
    pairs = []
    for filename in ("compressorlines.geojson", "compressorstations.geojson", "shortpipes.geojson", "controlvalves.geojson"):
        path = output_dir / filename
        if not path.exists():
            continue
        data = pa.read_geojson(path)
        for feature in data.get("features", []):
            properties = feature.get("properties", {})
            start = properties.get("node_start")
            end = properties.get("node_end")
            if start is not None and end is not None:
                pairs.append((str(start), str(end)))
    return pairs


def _add_compressor_lines_for_pressure_split_nodes(
    output_dir: Path,
    original_node_ids: set[str],
    nodes_data: dict,
    original_lines: dict,
) -> int:
    """Connect newly split compressor ports to their original stations."""
    compressor_node_ids = {
        node_id
        for node_id in original_node_ids
        if re.fullmatch(r"C_\d+_[A-Z]+", node_id, re.IGNORECASE)
    }
    compressor_nodes_by_normalized_id = {
        node_id.lower(): node_id for node_id in compressor_node_ids
    }
    new_compressor_nodes: dict[str, list[str]] = {}
    for feature in nodes_data.get("features", []):
        node_id = str(feature.get("properties", {}).get("id", ""))
        if node_id in original_node_ids:
            continue
        match = re.fullmatch(r"(C_\d+_[A-Z]+)_(.+)", node_id, re.IGNORECASE)
        if match:
            original_id = compressor_nodes_by_normalized_id.get(
                match.group(1).lower()
            )
            if original_id is not None:
                new_compressor_nodes.setdefault(original_id, []).append(node_id)

    if not new_compressor_nodes:
        return 0

    compressor_path = output_dir / "compressorstations.geojson"
    lines_path = output_dir / "compressorlines.geojson"
    if not compressor_path.exists() or not lines_path.exists():
        raise FileNotFoundError(
            "Cannot connect pressure-split compressor nodes: "
            "compressorstations.geojson or compressorlines.geojson is missing."
        )
    compressor_ids = {
        str(feature.get("properties", {}).get("id"))
        for feature in pa.read_geojson(compressor_path).get("features", [])
        if feature.get("properties", {}).get("id") is not None
    }

    source_lines: dict[str, list[dict]] = {}
    for feature in original_lines.get("features", []):
        properties = feature.get("properties", {})
        start = str(properties.get("node_start", ""))
        end = str(properties.get("node_end", ""))
        if start in original_node_ids and end in compressor_ids:
            source_lines.setdefault(start, []).append(feature)
        elif end in original_node_ids and start in compressor_ids:
            source_lines.setdefault(end, []).append(feature)

    missing_lines = sorted(
        original_id
        for original_id in new_compressor_nodes
        if not source_lines.get(original_id)
    )
    if missing_lines:
        raise ValueError(
            "Cannot connect pressure-split compressor nodes to their stations; "
            f"no matching compressor line found for {missing_lines[:10]}"
        )

    lines = pa.read_geojson(lines_path)
    existing_ids = {
        str(feature.get("properties", {}).get("id"))
        for feature in lines.get("features", [])
    }
    next_number = 1
    for line_id in existing_ids:
        match = re.fullmatch(r"CL_(\d+)", line_id)
        if match:
            next_number = max(next_number, int(match.group(1)) + 1)

    added = 0
    for original_id, split_ids in sorted(new_compressor_nodes.items()):
        for split_id in sorted(split_ids):
            for source in source_lines[original_id]:
                line = copy.deepcopy(source)
                properties = line.setdefault("properties", {})
                if str(properties.get("node_start")) == original_id:
                    properties["node_start"] = split_id
                elif str(properties.get("node_end")) == original_id:
                    properties["node_end"] = split_id
                else:
                    raise ValueError(
                        f"Compressor line {properties.get('id')!r} does not "
                        f"reference source node {original_id!r}"
                    )
                while f"CL_{next_number}" in existing_ids:
                    next_number += 1
                properties["id"] = f"CL_{next_number}"
                existing_ids.add(properties["id"])
                next_number += 1
                lines.setdefault("features", []).append(line)
                added += 1

    pa.write_geojson(lines_path, lines)
    return added


def _remove_redundant_update_valves(
    output_dir: Path,
    nodes_data: dict,
    pipelines_data: dict,
    generated_valves: dict,
    existing_valves: dict,
) -> dict:
    """Remove existing valves whose endpoint pressure intervals overlap."""
    nodes = nodes_data.get("features", [])
    nodes_by_id = {
        str(feature.get("properties", {}).get("id")): feature
        for feature in nodes
    }
    replacements: dict[str, str] = {}
    retained = []

    def resolved(node_id: str) -> str:
        while node_id in replacements:
            node_id = replacements[node_id]
        return node_id

    for valve in existing_valves.get("features", []):
        properties = valve.get("properties", {})
        start = resolved(str(properties.get("node_start")))
        end = resolved(str(properties.get("node_end")))
        start_node = nodes_by_id.get(start)
        end_node = nodes_by_id.get(end)
        if start_node is None or end_node is None:
            retained.append(valve)
            continue
        start_props = start_node.get("properties", {})
        end_props = end_node.get("properties", {})
        try:
            overlap_min = max(
                float(start_props["pressure_lower"]),
                float(end_props["pressure_lower"]),
            )
            overlap_max = min(
                float(start_props["pressure_upper"]),
                float(end_props["pressure_upper"]),
            )
        except (KeyError, TypeError, ValueError):
            retained.append(valve)
            continue
        if overlap_min >= overlap_max:
            retained.append(valve)
            continue
        # Keep the existing start-node ID; remove only the now redundant
        # second valve-side node and redirect every reference to the survivor.
        start_props["pressure_lower"] = overlap_min
        start_props["pressure_upper"] = overlap_max
        replacements[end] = start
        nodes_by_id.pop(end, None)

    if replacements:
        nodes_data["features"] = [
            feature for feature in nodes
            if str(feature.get("properties", {}).get("id")) in nodes_by_id
        ]

        def update(data: dict) -> None:
            for feature in data.get("features", []):
                properties = feature.get("properties", {})
                for field in NODE_REFERENCE_FIELDS:
                    value = properties.get(field)
                    if value is not None:
                        properties[field] = resolved(str(value))

        update(pipelines_data)
        update(generated_valves)
        update(existing_valves)
        for filename in NODE_REFERENCE_SIDECAR_FILES:
            path = output_dir / filename
            if not path.exists():
                continue
            data = pa.read_geojson(path)
            update(data)
            pa.write_geojson(path, data)

    retained_ids = {
        str(feature.get("properties", {}).get("id"))
        for feature in retained
    }
    combined = retained + [
        feature
        for feature in generated_valves.get("features", [])
        if str(feature.get("properties", {}).get("id")) not in retained_ids
    ]
    result = copy.deepcopy(existing_valves)
    result["features"] = combined
    if replacements:
        print(
            f"  Removed {len(replacements)} redundant valve(s) and merged "
            "their overlapping node pairs without renumbering IDs."
        )
    return result


def _convert_low_pressure_compressor_lines_to_valves(
    output_dir: Path,
    nodes_data: dict,
    valves_data: dict,
) -> int:
    """Replace an isolated low-pressure compressor radial with a valve.

    For every compressor centre, a port qualifies when its ``pressure_upper``
    is below or equal to ``pressure_lower`` at every other port.  The matching
    CompressorLine is removed and recreated as a valve directed from the
    compressor centre to the port node.
    """
    compressor_path = output_dir / "compressorstations.geojson"
    lines_path = output_dir / "compressorlines.geojson"
    if not compressor_path.exists() or not lines_path.exists():
        return 0

    compressors = pa.read_geojson(compressor_path)
    compressor_ids = {
        str(feature.get("properties", {}).get("id"))
        for feature in compressors.get("features", [])
        if feature.get("properties", {}).get("id") is not None
    }
    nodes_by_id = {
        str(feature.get("properties", {}).get("id")): feature
        for feature in nodes_data.get("features", [])
    }
    lines = pa.read_geojson(lines_path)
    radials: dict[str, list[tuple[dict, str]]] = {}
    for feature in lines.get("features", []):
        properties = feature.get("properties", {})
        start = str(properties.get("node_start"))
        end = str(properties.get("node_end"))
        if start in compressor_ids and end in nodes_by_id:
            radials.setdefault(start, []).append((feature, end))
        elif end in compressor_ids and start in nodes_by_id:
            radials.setdefault(end, []).append((feature, start))

    converted_feature_ids: set[int] = set()
    existing_valve_ids = {
        str(feature.get("properties", {}).get("id"))
        for feature in valves_data.get("features", [])
    }
    for centre_id, connections in radials.items():
        ranges = []
        for feature, port_id in connections:
            properties = nodes_by_id[port_id].get("properties", {})
            try:
                minimum = float(properties["pressure_lower"])
                maximum = float(properties["pressure_upper"])
            except (KeyError, TypeError, ValueError):
                continue
            ranges.append((feature, port_id, minimum, maximum))
        if len(ranges) < 2:
            continue

        for feature, port_id, _minimum, maximum in ranges:
            other_minima = [
                other_minimum
                for other_feature, _other_port, other_minimum, _other_maximum in ranges
                if other_feature is not feature
            ]
            if not other_minima or maximum > min(other_minima):
                continue

            geometry = copy.deepcopy(feature.get("geometry"))
            properties = feature.get("properties", {})
            if str(properties.get("node_end")) == centre_id:
                coordinates = (geometry or {}).get("coordinates")
                if isinstance(coordinates, list):
                    geometry["coordinates"] = list(reversed(coordinates))
            # The outlet port already contains the compressor ID and its
            # letter (C_XX_A/B/C/...), so it is the canonical valve suffix.
            base_valve_id = f"CV_{port_id}"
            valve_id = base_valve_id
            suffix = 2
            while valve_id in existing_valve_ids:
                valve_id = f"{base_valve_id}_{suffix}"
                suffix += 1
            existing_valve_ids.add(valve_id)
            port_properties = nodes_by_id[port_id].get("properties", {})
            valves_data.setdefault("features", []).append({
                "type": "Feature",
                "properties": {
                    "id": valve_id,
                    "node_start": centre_id,
                    "node_end": port_id,
                    "country": port_properties.get("country"),
                    "conversion_reason": "compressor_port_below_other_pressure_ranges",
                },
                "geometry": geometry,
            })
            converted_feature_ids.add(id(feature))

    if converted_feature_ids:
        lines["features"] = [
            feature for feature in lines.get("features", [])
            if id(feature) not in converted_feature_ids
        ]
        pa.write_geojson(lines_path, lines)
    return len(converted_feature_ids)


def _renumber_final_node_ids(
    output_dir: Path,
    nodes_data: dict,
    pipelines_data: dict,
    valves_data: dict,
) -> dict[str, str]:
    """
    Renumber every non-compressor node to ``N_1``, ``N_2``, ... .

    Only A/B node IDs that are actually referenced by the compressor layer are
    retained. All node references in pipelines, valves, and sidecar asset
    layers are rewritten through the same mapping.
    """
    compressor_path = output_dir / "compressorstations.geojson"
    compressor_data = (
        pa.read_geojson(compressor_path)
        if compressor_path.exists()
        else {"type": "FeatureCollection", "features": []}
    )
    compressor_ids = {
        str(feature.get("properties", {}).get("id"))
        for feature in compressor_data.get("features", [])
        if feature.get("properties", {}).get("id") is not None
    }
    preserved_compressor_nodes: set[str] = set()
    for feature in compressor_data.get("features", []):
        properties = feature.get("properties", {})
        for field in ("node_start", "node_end", "Start_Node", "End_Node"):
            value = properties.get(field)
            if value is not None:
                node_id = str(value)
                # Loop compressor sides continue beyond A/B (C/D, E/F,
                # ...). Every node referenced by a compressor asset is a
                # permanent compressor-side node and keeps its C_* ID.
                preserved_compressor_nodes.add(node_id)

    compressorline_path = output_dir / "compressorlines.geojson"
    if compressorline_path.exists():
        compressorline_data = pa.read_geojson(compressorline_path)
        for feature in compressorline_data.get("features", []):
            properties = feature.get("properties", {})
            start = str(properties.get("node_start"))
            end = str(properties.get("node_end"))
            if start in compressor_ids and end not in compressor_ids:
                preserved_compressor_nodes.add(end)
            elif end in compressor_ids and start not in compressor_ids:
                preserved_compressor_nodes.add(start)
    for feature in valves_data.get("features", []):
        properties = feature.get("properties", {})
        start = str(properties.get("node_start"))
        end = str(properties.get("node_end"))
        if start in compressor_ids and end not in compressor_ids:
            preserved_compressor_nodes.add(end)
        elif end in compressor_ids and start not in compressor_ids:
            preserved_compressor_nodes.add(start)

    node_features = nodes_data.get("features", [])
    old_ids = [
        str(feature.get("properties", {}).get("id"))
        for feature in node_features
        if feature.get("properties", {}).get("id") is not None
    ]
    if len(old_ids) != len(set(old_ids)):
        raise ValueError("Node IDs are not unique before final renumbering.")

    mapping: dict[str, str] = {}
    next_number = 1
    for old_id in old_ids:
        if old_id in preserved_compressor_nodes:
            mapping[old_id] = old_id
        else:
            mapping[old_id] = f"N_{next_number}"
            next_number += 1

    for feature in node_features:
        properties = feature.setdefault("properties", {})
        old_id = properties.get("id")
        if old_id is not None:
            properties["id"] = mapping[str(old_id)]

    def update_references(data: dict) -> int:
        changed = 0
        for feature in data.get("features", []):
            properties = feature.setdefault("properties", {})
            for field in NODE_REFERENCE_FIELDS:
                value = properties.get(field)
                if value is None:
                    continue
                replacement = mapping.get(str(value))
                if replacement is not None and replacement != str(value):
                    properties[field] = replacement
                    changed += 1
        return changed

    updated_references = update_references(pipelines_data)
    updated_references += update_references(valves_data)
    updated_references += update_references(compressor_data)
    if compressor_path.exists():
        pa.write_geojson(compressor_path, compressor_data)

    reference_sidecars = []
    for filename in NODE_REFERENCE_SIDECAR_FILES:
        if filename == "compressorstations.geojson":
            continue
        path = output_dir / filename
        if not path.exists():
            continue
        data = pa.read_geojson(path)
        updated_references += update_references(data)
        pa.write_geojson(path, data)
        if filename in SIDECAR_EDGE_FILES:
            reference_sidecars.append((filename, data))

    final_ids = {
        str(feature.get("properties", {}).get("id"))
        for feature in node_features
    } | compressor_ids
    dangling_references = []
    for layer_name, data in (
        ("pipelines", pipelines_data),
        ("valves", valves_data),
        ("compressors", compressor_data),
        *reference_sidecars,
    ):
        for feature in data.get("features", []):
            properties = feature.get("properties", {})
            feature_id = properties.get("id", "?")
            for field in NODE_REFERENCE_FIELDS:
                value = properties.get(field)
                if value is not None and str(value) not in final_ids:
                    dangling_references.append(
                        f"{layer_name}:{feature_id}.{field}={value}"
                    )
    if dangling_references:
        raise ValueError(
            "Invalid node references after final renumbering: "
            + ", ".join(dangling_references[:20])
        )

    print(
        "  Final node IDs renumbered: "
        f"{len(mapping) - len(preserved_compressor_nodes)} regular node(s), "
        f"{len(preserved_compressor_nodes)} compressor A/B node(s) retained, "
        f"{updated_references} reference(s) updated."
    )
    return mapping


def _source_from_pipeline_provider(properties: dict) -> str | None:
    """Map a pipeline provider to the canonical pressure source."""
    return (
        _normalise_source_label(
            properties.get("element_provenance") or properties.get("source")
        )
        or _normalise_source_label(properties.get("Source"))
    )


def _pressure_source_for_approximation(
    approximation: dict,
    excel_countries: set[str],
) -> str:
    """Choose the provenance label for an approximated pressure."""
    method = str(approximation.get("method") or "")
    references = {
        country
        for raw in str(approximation.get("references") or "").split(";")
        if (country := pa.normalized_country(raw))
    }
    if method in {"country_size_rule", "cross_border_limiting_side"} and references:
        if references.issubset(excel_countries):
            return "Country-Specific"
    return "Approximated"


def _normalise_source_tracking(
    nodes: dict,
    pipelines: dict,
    pipeline_approximations: list[dict],
    excel_countries: set[str],
) -> dict[str, int]:
    """Normalise final diameter/pressure source fields."""
    pressure_sources_by_id = {
        str(row.get("pipeline_id")): _pressure_source_for_approximation(row, excel_countries)
        for row in pipeline_approximations
        if row.get("pipeline_id") is not None
    }
    node_pressure_sources: dict[str, list[str]] = {}
    counts: Counter = Counter()

    for feature in pipelines.get("features", []):
        properties = feature.setdefault("properties", {})
        pipeline_id = str(properties.get("id"))

        if properties.get("diameter_mm") is not None:
            diameter_source = _normalise_source_label(
                properties.get("diameter_provenance")
                or properties.get("diameter_source")
            )
            if diameter_source is None:
                if properties.get("diameter_known") is False:
                    diameter_source = "Approximated"
                else:
                    diameter_source = _source_from_pipeline_provider(properties)
            if diameter_source is None and properties.get("diameter_mm_predicted") is not None:
                diameter_source = "Approximated"
            properties.pop("diameter_source", None)
            properties["diameter_provenance"] = diameter_source or "Approximated"
            counts["diameter_provenance"] += 1

        if properties.get("pressure_bar") is not None:
            pressure_source = pressure_sources_by_id.get(pipeline_id)
            if pressure_source is None:
                pressure_source = (
                    _normalise_source_label(
                        properties.get("pressure_upper_provenance")
                        or properties.get("pressure_source")
                    )
                    or _source_from_pipeline_provider(properties)
                )
            properties.pop("pressure_source", None)
            properties["pressure_upper_provenance"] = pressure_source or "Approximated"
            counts["pressure_upper_provenance"] += 1

            for endpoint in ("node_start", "node_end"):
                node_id = properties.get(endpoint)
                if node_id is not None:
                    node_pressure_sources.setdefault(str(node_id), []).append(
                        (
                            properties["pressure_bar"],
                            pa.PROVENANCE_LABELS.get(
                                properties["pressure_upper_provenance"],
                                properties["pressure_upper_provenance"],
                            ),
                        )
                    )

    # A node's upper pressure comes from its incident pipelines: it takes the
    # highest-priority provenance among the pipelines with the same upper
    # pressure (all incident pipelines if none matches).
    rank = {name: index for index, name in enumerate(pa.PRESSURE_PROVENANCE_PRIORITY)}
    for feature in nodes.get("features", []):
        properties = feature.setdefault("properties", {})
        properties.pop("source_pressure", None)
        node_upper = properties.get("pressure_upper")
        if node_upper is None:
            properties["pressure_upper_provenance"] = None
            continue
        connected = node_pressure_sources.get(str(properties.get("id")), [])
        labels = [
            label for value, label in connected
            if value is not None and abs(float(value) - float(node_upper)) < 1e-6
        ] or [label for _, label in connected]
        properties["pressure_upper_provenance"] = (
            min(labels, key=lambda item: rank.get(item, len(rank)))
            if labels
            else "Approximated"
        )
        counts["pressure_upper_provenance"] += 1

    lower_counts = pa.assign_lower_pressure_provenance(nodes, pipelines, excel_countries)
    counts["pipeline_pressure_lower_provenance"] = lower_counts["pipelines"]
    counts["node_pressure_lower_provenance"] = lower_counts["nodes"]
    return dict(counts)




def run_pressure_approximation(
    nodes_path: Path | None = None,
    pipelines_path: Path | None = None,
    output_dir: Path | None = None,
) -> Counter:
    """Fill missing node/pipeline pressures and write the final approximation output."""
    nodes_path = nodes_path or config.INPUT_NODES_GEOJSON
    pipelines_path = pipelines_path or config.OUTPUT_FULL_NETWORK
    output_dir = output_dir or config.APPROXIMATION_OUTPUT_DIR

    print("=" * 70)
    print("  PRESSURE APPROXIMATION")
    print("=" * 70)

    pressure_ranges = pa.load_pressure_ranges(config.PRESSURE_EXCEL_FILE, "selected")
    excel_countries = set(pressure_ranges)
    excel_minimum = min(pressure.minimum for pressure in pressure_ranges.values())
    excel_maximum = max(pressure.maximum for pressure in pressure_ranges.values())

    nodes = pa.read_geojson(nodes_path)
    pipelines = pa.read_geojson(pipelines_path)
    _normalise_pipeline_diameter_names(pipelines)
    filled_diameters = _fill_missing_diameter_values(pipelines)
    if filled_diameters:
        print(f"  Filled diameter_mm from diameter_mm_predicted: {filled_diameters}")

    adjacency, target_countries, country_centroids = pa.country_adjacency(
        config.PRESSURE_COUNTRY_BOUNDARIES,
        nodes,
        pipelines,
    )
    approximations = pa.approximate_country_ranges(
        pressure_ranges,
        adjacency,
        target_countries,
        country_centroids,
    )

    bounded_approximations = []
    for row in approximations:
        pressure, was_clamped = pa.clamp_range_to_extremes(
            row.pressure,
            excel_minimum,
            excel_maximum,
        )
        method = row.method + ("+clamped_to_excel_extremes" if was_clamped else "")
        bounded_approximations.append(
            pa.CountryApproximation(
                row.country,
                pressure,
                row.reference_countries,
                method,
                row.graph_distance,
            )
        )
    approximations = bounded_approximations

    pressure_ranges.update({row.country: row.pressure for row in approximations})
    sources = {country: "excel" for country in pressure_ranges}
    sources.update({row.country: "approximated" for row in approximations})
    pressure_ranges, pressure_band_report, generated_intermediates = pa.enforce_pressure_band_rule(
        pressure_ranges,
        sources,
        pa.DEFAULT_MAX_PRESSURE_BAND,
    )
    approximations = [
        pa.CountryApproximation(
            row.country,
            pressure_ranges[row.country],
            row.reference_countries,
            row.method,
            row.graph_distance,
        )
        for row in approximations
    ]

    update_mode = os.environ.get("DATASET_PRESERVE_IDS") == "1"
    existing_valves_path = output_dir / "controlvalves.geojson"
    existing_valves = (
        pa.read_geojson(existing_valves_path)
        if update_mode and existing_valves_path.exists()
        else {"type": "FeatureCollection", "name": "controlvalves", "features": []}
    )
    # Infrastructure edges are transparent topology links during pressure
    # propagation in both initial and update workflows. They never become
    # pressure-bearing pipelines themselves.
    transparent_pairs = _infrastructure_node_pairs(output_dir)
    original_node_ids = {
        str(feature.get("properties", {}).get("id"))
        for feature in nodes.get("features", [])
        if feature.get("properties", {}).get("id") is not None
    }
    compressorline_path = output_dir / "compressorlines.geojson"
    original_compressorlines = (
        pa.read_geojson(compressorline_path)
        if compressorline_path.exists()
        else {"type": "FeatureCollection", "name": "compressorlines", "features": []}
    )
    output_nodes, output_pipelines, valves, stats, pipeline_approximations = pa.process(
        nodes,
        pipelines,
        pressure_ranges,
        transparent_node_pairs=transparent_pairs,
    )
    if update_mode:
        valves = _remove_redundant_update_valves(
            output_dir,
            output_nodes,
            output_pipelines,
            valves,
            existing_valves,
        )
    converted_compressor_lines = _convert_low_pressure_compressor_lines_to_valves(
        output_dir,
        output_nodes,
        valves,
    )
    if converted_compressor_lines:
        stats["compressor_lines_converted_to_valves"] += converted_compressor_lines
        print(
            "  Converted isolated low-pressure compressor connection(s) "
            f"to valves: {converted_compressor_lines}"
        )
    added_compressor_lines = _add_compressor_lines_for_pressure_split_nodes(
        output_dir,
        original_node_ids,
        output_nodes,
        original_compressorlines,
    )
    if added_compressor_lines:
        stats["compressor_lines_added_for_pressure_split_nodes"] += (
            added_compressor_lines
        )
        print(
            "  Added compressor station connections for pressure-split "
            f"compressor nodes: {added_compressor_lines}"
        )
    # Valves carry no diameter. Remove it after merging update-mode valves as
    # well, so legacy or externally supplied values never reach the output.
    for valve in valves.get("features", []):
        valve.setdefault("properties", {}).pop("diameter", None)
    # Node intervals are already derived exclusively from incident pipeline
    # intervals inside ``pa.process``. Do not overwrite them with country-wide
    # maxima afterwards.
    source_counts = _normalise_source_tracking(
        output_nodes,
        output_pipelines,
        pipeline_approximations,
        excel_countries,
    )
    print(
        "  Source tracking: "
        f"{source_counts.get('diameter_provenance', 0)} pipeline diameters, "
        f"{source_counts.get('pressure_upper_provenance', 0)} upper pressures "
        "(pipelines and nodes), "
        f"{source_counts.get('pipeline_pressure_lower_provenance', 0)} pipeline and "
        f"{source_counts.get('node_pressure_lower_provenance', 0)} node lower pressures"
    )

    cleaned_pipeline_fields = _cleanup_feature_properties(
        output_pipelines,
        FINAL_PIPELINE_DROP_FIELDS,
    )
    _cleanup_feature_properties(output_nodes, ensure_years=False)
    if cleaned_pipeline_fields:
        print(f"  Removed final-only helper fields from pipelines: {cleaned_pipeline_fields}")

    if os.environ.get("DATASET_PRESERVE_IDS") == "1":
        print("  Update mode: preserving all existing feature and node IDs.")
    else:
        _renumber_final_node_ids(
            output_dir,
            output_nodes,
            output_pipelines,
            valves,
        )
    station_path = output_dir / "compressorstations.geojson"
    pa.assign_valve_regions_from_nodes(
        valves,
        output_nodes,
        pa.read_geojson(station_path) if station_path.exists() else None,
    )
    pa.normalize_valve_ids(valves, preserve_existing=update_mode)
    pa.assign_valve_years_from_pipelines(valves, output_pipelines)
    pressure_transfers = _transfer_node_pressure_ranges_to_pipelines(
        output_nodes, output_pipelines)
    cleared_asset_pressure = _clear_pressure_from_non_pipeline_layers(
        output_dir, valves)
    print(
        f"  Transferred node pressure ranges to {pressure_transfers} pipeline(s); "
        f"removed {cleared_asset_pressure} pressure field(s) from non-pipeline assets."
    )
    pa.write_geojson(output_dir / "nodes.geojson", output_nodes)
    _normalise_pipeline_diameter_names(output_pipelines, output=True)
    pa.normalize_pipeline_provenance_for_geojson_output(output_pipelines)
    pa.normalize_diameter_for_geojson_output(valves)
    pa.order_feature_properties(output_pipelines, COLUMNS["PIPE"])
    pa.order_feature_properties(valves, COLUMNS["VALVE"])
    pa.write_geojson(output_dir / "pipelines.geojson", output_pipelines)
    pa.write_geojson(output_dir / "controlvalves.geojson", valves)
    _cleanup_sidecar_outputs(output_dir, output_nodes)

    print(f"  Countries loaded from Excel: {len(pressure_ranges) - len(approximations)}")
    print(f"  Countries with approximated ranges: {len(approximations)}")
    print(f"  Automatically generated intermediate levels: {len(generated_intermediates)}")
    print(f"  Excel pressure extremes: {excel_minimum:g}-{excel_maximum:g} bar")
    print(f"  Output directory: {output_dir}")
    stat_labels = {
        "pipelines_pressure_range_from_network_country_reference":
            "Pipelines assigned a pressure range from a network country reference",
        "pipelines_pressure_range_from_geographic_country_reference":
            "Pipelines assigned a pressure range from a geographic country reference",
        "pipelines_pressure_range_from_global_country_fallback":
            "Pipelines assigned a pressure range from the global country fallback",
    }
    for key in sorted(stats):
        print(f"  {stat_labels.get(key, key)}: {stats[key]}")

    return stats
