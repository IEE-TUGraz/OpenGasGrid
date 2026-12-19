# =============================================================================
# OpenGasGrid RESEARCH SOFTWARE - MODULE INFORMATION
# File: update_dataset.py
# Module role: ID-preserving rematching and approximation workflow for existing dataset projects.
# Top-level functions: _read, _write, _missing, _source, _id_snapshot, _prepare_source_update,
#                      _transparent_pipeline_copy, _transfer_matched_attributes,
#                      _prepare_attributes_for_reapproximation,
#                      _restore_protected_attributes, _finalize_source_update, run, main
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
"""Re-match and approximate an existing, ID-stable dataset project."""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from python.matching.route_based_matching import gem_graph_match, osm_graph_match
from python.matching.preprocessing import parse_gem, parse_osm
from python.matching.input_preparation import prepare_inputs


SOURCE_ALIASES = {
    "pipeline research": "manual",
    "gem": "gem",
    "global energy monitor": "gem",
    "osm": "osm",
    "openstreetmap": "osm",
    "open street map": "osm",
    "scigrid": "scigrid",
    "scigrid_gas": "scigrid",
    "scigrid gas": "scigrid",
    "scigrid inet": "scigrid",
    "inet": "scigrid",
    "approximated": "approximated",
    "country-specific": "country",
    "country specific": "country",
}

SOURCE_PRIORITY = {
    "approximated": 0,
    "country": 1,
    "scigrid": 2,
    "osm": 3,
    "gem": 4,
    "manual": 5,
}

UPDATE_MODES = {"rematch-approximate", "approximate-only"}


def _read(path: Path) -> dict[str, Any]:
    """Read and validate a GeoJSON FeatureCollection."""
    with path.open("r", encoding="utf-8-sig") as handle:
        return json.load(handle)


def _write(path: Path, data: dict[str, Any]) -> None:
    """Write a GeoJSON FeatureCollection with stable formatting."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)


def _missing(value: Any) -> bool:
    """Return whether a source value is empty or null-like."""
    return value is None or (isinstance(value, str) and not value.strip())


def _source(value: Any) -> str:
    """Return the canonical source label for one attribute."""
    text = str(value or "").strip().lower()
    if not text:
        return "missing"
    return SOURCE_ALIASES.get(text, "other")


def _may_overwrite(existing_source: Any, provider: str) -> bool:
    """Return whether *provider* may replace an attribute with this provenance."""
    source_key = _source(existing_source)
    if source_key == "missing":
        return True
    existing_priority = SOURCE_PRIORITY.get(source_key)
    if existing_priority is None:
        # Any source outside the explicitly managed workflow is authoritative.
        return False
    return existing_priority <= SOURCE_PRIORITY[provider]


def _id_snapshot(folder: Path) -> dict[str, tuple[str, ...]]:
    """Capture stable IDs before an update step."""
    result = {}
    for path in sorted(folder.glob("*.geojson")):
        data = _read(path)
        result[path.name] = tuple(
            str(feature.get("properties", {}).get("id"))
            for feature in data.get("features", [])
        )
    return result


def _prepare_source_update(
    path: Path,
    provider: str,
) -> dict[str, dict[str, tuple[Any, Any]]]:
    """Prepare protected fields before rematching one provider."""
    data = _read(path)
    snapshots: dict[str, dict[str, tuple[Any, Any]]] = {}
    for feature in data.get("features", []):
        props = feature.setdefault("properties", {})
        feature_id = str(props.get("id"))
        snapshots[feature_id] = {}
        if _missing(props.get("element_provenance")):
            props["element_provenance"] = (
                props.get("source") or props.get("Source")
            )
        if _missing(props.get("Size")) and not _missing(props.get("size")):
            props["Size"] = props.get("size")
        for canonical, legacy, source_field, legacy_source in (
            ("diameter", "Diameter", "diameter_provenance", "diameter_source"),
            ("pressure_upper", "Pressure", "pressure_upper_provenance", "pressure_source"),
            ("pressure_lower", "Pressure_min", "pressure_lower_provenance", "pressure_source"),
        ):
            old_value = props.get(canonical)
            if _missing(old_value):
                fallback = {
                    "diameter": "diameter_mm",
                    "pressure_upper": "pressure_bar",
                    "pressure_lower": "pressure_min_bar",
                }[canonical]
                old_value = props.get(fallback)
            if _missing(old_value):
                old_value = props.get(legacy)
            if canonical == "diameter" and not _missing(old_value):
                props["diameter"] = old_value
                props.pop("diameter_mm", None)
            old_source = props.get(source_field) or props.get(legacy_source)
            snapshots[feature_id][canonical] = (old_value, old_source)
            if _may_overwrite(old_source, provider):
                props[legacy] = None
                props[legacy_source] = None
            else:
                props[legacy] = old_value
                props[legacy_source] = old_source
        # Protection is field-specific. The graph matcher's whole-feature
        # Pipeline Research guard must not block an independently eligible field.
        props["Source"] = ""
    _write(path, data)
    return snapshots


def _transparent_pipeline_copy(
    pipelines_path: Path,
    topology_folder: Path,
    destination: Path,
) -> None:
    """Create a temporary graph view with infrastructure endpoints unioned."""
    data = _read(pipelines_path)
    parent: dict[str, str] = {}

    def find(value: str) -> str:
        parent.setdefault(value, value)
        if parent[value] != value:
            parent[value] = find(parent[value])
        return parent[value]

    def union(left: str, right: str) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            # Deterministic representative independent of feature order.
            keep, replace = sorted((left_root, right_root))
            parent[replace] = keep

    for filename in ("compressorlines.geojson", "compressorstations.geojson", "shortpipes.geojson", "controlvalves.geojson"):
        path = topology_folder / filename
        if not path.exists():
            continue
        for feature in _read(path).get("features", []):
            props = feature.get("properties", {})
            start = props.get("node_start")
            end = props.get("node_end")
            if start is not None and end is not None:
                union(str(start), str(end))

    for feature in data.get("features", []):
        props = feature.get("properties", {})
        for field in ("node_start", "node_end", "Start_Node", "End_Node"):
            value = props.get(field)
            if value is not None:
                props[field] = find(str(value))
    _write(destination, data)


def _transfer_matched_attributes(
    matched_path: Path,
    target_path: Path,
    provider: str,
) -> None:
    """Transfer only canonical matched values while retaining the schema."""
    matched = _read(matched_path)
    target = _read(target_path)
    matched_by_id = {
        str(feature.get("properties", {}).get("id")): feature
        for feature in matched.get("features", [])
    }
    transferable = {
        "diameter",
        "diameter_raw",
        "element_provenance",
        "diameter_provenance",
        "pressure_upper_provenance",
        "pressure_lower_provenance",
        "diameter_source",
        "Source",
        "source",
        "pressure_upper",
        "pressure_lower",
        "pressure_bar",
        "pressure_min_bar",
        "pressure_source",
    }

    def metadata_value(properties: dict, field: str) -> Any:
        candidates = {
            "name": (
                ("PipelineName", "SegmentName")
                if provider == "gem"
                else ("name", "official_name")
            ),
            "year_start": (
                ("Year", "year_start")
                if provider == "gem"
                else ("start_date", "year_start")
            ),
            "year_end": ("year_end", "end_date", "EndYear", "End Year"),
        }[field]
        for candidate in candidates:
            value = properties.get(candidate)
            if _missing(value):
                continue
            if field.startswith("year_"):
                match = re.search(r"(?:18|19|20|21)\d{2}", str(value))
                if match:
                    return int(match.group(0))
                continue
            return value
        return None

    def metadata_missing(field: str, value: Any) -> bool:
        if _missing(value):
            return True
        if field == "year_start":
            try:
                return float(value) <= 0
            except (TypeError, ValueError):
                return True
        if field == "year_end":
            try:
                return float(value) >= 9999 or float(value) <= 0
            except (TypeError, ValueError):
                return True
        return False
    for feature in target.get("features", []):
        props = feature.setdefault("properties", {})
        matched_feature = matched_by_id.get(str(props.get("id")))
        if matched_feature is None:
            raise ValueError(f"Matched pipeline ID disappeared: {props.get('id')}")
        matched_properties = matched_feature.get("properties", {})
        matched_diameter = matched_properties.get("diameter")
        if _missing(matched_diameter):
            matched_diameter = matched_properties.get("diameter_mm")
        if "diameter" in props or not _missing(matched_diameter):
            props["diameter"] = matched_diameter
        props.pop("diameter_mm", None)
        matched_upper = matched_properties.get(
            "pressure_upper", matched_properties.get("pressure_bar")
        )
        matched_lower = matched_properties.get(
            "pressure_lower", matched_properties.get("pressure_min_bar")
        )
        if "pressure_upper" in props or not _missing(matched_upper):
            props["pressure_upper"] = matched_upper
        if "pressure_lower" in props or not _missing(matched_lower):
            props["pressure_lower"] = matched_lower
        props.pop("pressure_bar", None)
        props.pop("pressure_min_bar", None)
        for key in transferable:
            if key in matched_properties and key not in {
                "pressure_bar", "pressure_min_bar"
            }:
                props[key] = matched_properties[key]
        for public, aliases in (
            ("element_provenance", ("source", "Source")),
            ("diameter_provenance", ("diameter_source",)),
            ("pressure_upper_provenance", ("pressure_source",)),
        ):
            for alias in aliases:
                if not _missing(matched_properties.get(alias)):
                    props[public] = matched_properties[alias]
                    break
            for alias in aliases:
                props.pop(alias, None)
        target_source = _source(
            props.get("element_provenance") or props.get("source")
        )
        target_priority = SOURCE_PRIORITY.get(target_source)
        provider_priority = SOURCE_PRIORITY[provider]
        may_refresh_metadata = (
            target_source == provider
            or (
                target_priority is not None
                and target_priority < provider_priority
            )
        )
        for key in ("name", "year_start", "year_end"):
            # Never expand the target schema. Custom/additional properties are
            # retained exactly as supplied by the update project.
            if key not in props:
                continue
            value = metadata_value(matched_properties, key)
            if value is None:
                continue
            if metadata_missing(key, props.get(key)) or may_refresh_metadata:
                props[key] = value
    _write(target_path, target)


def _prepare_attributes_for_reapproximation(
    path: Path,
) -> dict[str, dict[str, tuple[Any, Any]]]:
    """Clear only attributes that the approximation priority may replace."""
    data = _read(path)
    snapshots: dict[str, dict[str, tuple[Any, Any]]] = {}
    reset = {"diameter": 0, "pressure_upper": 0, "pressure_lower": 0}
    for feature in data.get("features", []):
        props = feature.setdefault("properties", {})
        feature_id = str(props.get("id"))
        snapshots[feature_id] = {}
        for value_field, legacy, source_field, legacy_source in (
            ("diameter", None, "diameter_provenance", "diameter_source"),
            ("pressure_upper", "Pressure", "pressure_upper_provenance", "pressure_source"),
            ("pressure_lower", "Pressure_min", "pressure_lower_provenance", "pressure_source"),
        ):
            old_value = props.get(value_field)
            if value_field == "diameter" and _missing(old_value):
                old_value = props.get("diameter_mm")
            if value_field == "pressure_upper" and _missing(old_value):
                old_value = props.get("pressure_bar")
            if value_field == "pressure_lower" and _missing(old_value):
                old_value = props.get("pressure_min_bar")
            if value_field == "diameter":
                if not _missing(old_value):
                    props["diameter"] = old_value
                props.pop("diameter_mm", None)
            if value_field in {"pressure_upper", "pressure_lower"}:
                props.pop(
                    "pressure_bar" if value_field == "pressure_upper" else "pressure_min_bar",
                    None,
                )
            old_source = props.get(source_field) or props.get(legacy_source)
            snapshots[feature_id][value_field] = (old_value, old_source)
            if not _may_overwrite(old_source, "approximated"):
                continue
            if not _missing(old_value):
                reset[value_field] += 1
            props[value_field] = None
            if value_field == "diameter":
                props.pop("diameter_mm", None)
                props["diameter_mm_predicted"] = None
            if legacy is not None:
                props[legacy] = None
            props[source_field] = "Approximated"
            props[legacy_source] = "Approximated"
    _write(path, data)
    print(
        "Approximation priority filter: "
        f"{reset['diameter']} diameter value(s) and "
        f"{reset['pressure_upper']} upper and "
        f"{reset['pressure_lower']} lower pressure value(s) marked for replacement."
    )
    return snapshots


def _restore_protected_attributes(
    path: Path,
    snapshots: dict[str, dict[str, tuple[Any, Any]]],
) -> None:
    """Defensively restore values whose sources outrank approximation."""
    data = _read(path)
    restored = 0
    for feature in data.get("features", []):
        props = feature.setdefault("properties", {})
        original = snapshots.get(str(props.get("id")), {})
        for value_field, source_field in (
            ("diameter", "diameter_provenance"),
            ("pressure_upper", "pressure_upper_provenance"),
            ("pressure_lower", "pressure_lower_provenance"),
        ):
            if value_field not in original:
                continue
            old_value, old_source = original[value_field]
            if _may_overwrite(old_source, "approximated"):
                continue
            if props.get(value_field) != old_value or props.get(source_field) != old_source:
                restored += 1
            props[value_field] = old_value
            props[source_field] = old_source
    _write(path, data)
    print(f"Approximation priority filter: restored {restored} protected attribute(s).")


def _finalize_source_update(
    path: Path,
    provider: str,
    snapshots: dict[str, dict[str, tuple[Any, Any]]],
) -> None:
    """Restore protected values and normalize rematched fields."""
    data = _read(path)
    expected_source = provider
    display_source = "Global Energy Monitor" if provider == "gem" else "OpenStreetMap"
    for feature in data.get("features", []):
        props = feature.setdefault("properties", {})
        feature_id = str(props.get("id"))
        original = snapshots[feature_id]
        for canonical, legacy, source_field, legacy_source, internal in (
            ("diameter", "Diameter", "diameter_provenance", "diameter_source", None),
            ("pressure_upper", "Pressure", "pressure_upper_provenance", "pressure_source", "pressure_bar"),
            ("pressure_lower", "Pressure_min", "pressure_lower_provenance", "pressure_source", "pressure_min_bar"),
        ):
            old_value, old_source = original[canonical]
            new_value = props.get(legacy)
            if _missing(new_value) and internal:
                new_value = props.get(internal)
            matched_source = (
                props.get(source_field)
                or props.get(legacy_source)
                or props.get("Source")
            )
            if _source(matched_source) == expected_source and not _missing(new_value):
                props[canonical] = new_value
                props[source_field] = display_source
                props["element_provenance"] = display_source
            else:
                props[canonical] = old_value
                props[source_field] = old_source
            props.pop(legacy, None)
            props.pop(legacy_source, None)
        props.pop("Source", None)
        props.pop("source", None)
        props.pop("Size", None)
        props.pop("diameter_mm", None)
        props.pop("pressure_bar", None)
        props.pop("pressure_min_bar", None)
    _write(path, data)


def run(project_dir: Path, matching_dir: Path, approximation_dir: Path,
        temporal: Path, mode: str = "rematch-approximate") -> tuple[Path, Path]:
    """Execute the dataset update workflow."""
    if mode not in UPDATE_MODES:
        raise ValueError(f"Unsupported update mode: {mode}")
    project_dir = project_dir.resolve()
    required = ("pipelines.geojson", "nodes.geojson", "compressorstations.geojson")
    missing = [name for name in required if not (project_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(
            "Update project is missing: " + ", ".join(missing)
        )

    original_ids = _id_snapshot(project_dir)
    matching_dir = matching_dir.resolve()
    approximation_dir = approximation_dir.resolve()
    temporal = temporal.resolve()
    for output_dir in (matching_dir, approximation_dir):
        if output_dir.exists():
            shutil.rmtree(output_dir)
    matching_dir.mkdir(parents=True, exist_ok=True)
    approximation_dir.mkdir(parents=True, exist_ok=True)
    for source in project_dir.glob("*.geojson"):
        shutil.copy2(source, matching_dir / source.name)
        shutil.copy2(source, approximation_dir / source.name)

    pipelines_path = matching_dir / "pipelines.geojson"
    nodes_path = matching_dir / "nodes.geojson"
    temporal.mkdir(parents=True, exist_ok=True)
    gem_parsed = temporal / "GEM_parsed.geojson"
    osm_parsed = temporal / "OSM_parsed.geojson"
    initial_input = ROOT / "input" / "initial"
    if mode == "rematch-approximate":
        print("Update mode: re-match GEM/OSM, then re-approximate.")
        prepare_inputs(initial_input, ["gem_pipelines", "osm"])
        parse_gem(str(initial_input / "prepared" / "GEM_pipelines.geojson"), str(gem_parsed))
        gem_working = temporal / "pipelines_for_GEM.geojson"
        _transparent_pipeline_copy(pipelines_path, matching_dir, gem_working)
        gem_snapshot = _prepare_source_update(gem_working, "gem")
        gem_graph_match(
            ENTSOG=str(gem_working), GEM=str(gem_parsed), Output=str(gem_working),
            Attribute="ALL", nodes_path=str(nodes_path),
            diagnostics_path=str(temporal / "GEM_match_diagnostics.geojson"),
        )
        _finalize_source_update(gem_working, "gem", gem_snapshot)
        _transfer_matched_attributes(gem_working, pipelines_path, "gem")

        parse_osm(str(initial_input / "prepared" / "OSM_pipelines.geojson"), str(osm_parsed))
        osm_working = temporal / "pipelines_for_OSM.geojson"
        _transparent_pipeline_copy(pipelines_path, matching_dir, osm_working)
        osm_snapshot = _prepare_source_update(osm_working, "osm")
        osm_graph_match(
            ENTSOG=str(osm_working), OSM=str(osm_parsed), Output=str(osm_working),
            Attribute="ALL", nodes_path=str(nodes_path),
            diagnostics_path=str(temporal / "OSM_match_diagnostics.geojson"),
            chained_path=str(temporal / "OSM_chained.geojson"),
        )
        _finalize_source_update(osm_working, "osm", osm_snapshot)
        _transfer_matched_attributes(osm_working, pipelines_path, "osm")
    else:
        print("Update mode: skip matching and re-approximate only.")

    approximation_snapshot = _prepare_attributes_for_reapproximation(pipelines_path)

    # Copy the newly matched pipelines into the approximation input/output.
    shutil.copy2(pipelines_path, approximation_dir / "pipelines.geojson")
    after_matching_ids = _id_snapshot(matching_dir)
    for filename, ids in original_ids.items():
        if filename in after_matching_ids and after_matching_ids[filename] != ids:
            raise ValueError(f"IDs changed during update matching: {filename}")

    env = os.environ.copy()
    env.update(
        {
            "DATASET_MATCHING_DIR": str(matching_dir),
            "DATASET_APPROXIMATION_DIR": str(approximation_dir),
            "DATASET_APPROXIMATION_STATS_DIR": str(approximation_dir),
            "DATASET_PRESERVE_IDS": "1",
            "PYTHONUNBUFFERED": "1",
            "PYTHONUTF8": "1",
        }
    )
    subprocess.run(
        [sys.executable, "-u", "main.py"],
        cwd=ROOT / "python" / "approximation",
        env=env,
        check=True,
    )
    _restore_protected_attributes(
        approximation_dir / "pipelines.geojson", approximation_snapshot
    )
    final_ids = _id_snapshot(approximation_dir)
    for filename in ("pipelines.geojson", "compressorstations.geojson", "shortpipes.geojson"):
        if filename not in original_ids or filename not in final_ids:
            continue
        if set(final_ids[filename]) != set(original_ids[filename]):
            raise ValueError(
                f"Existing IDs changed during update approximation: {filename}"
            )
    return matching_dir, approximation_dir


def main() -> None:
    """Run the module's command-line entry point."""
    parser = argparse.ArgumentParser()
    parser.add_argument("project_dir", type=Path)
    parser.add_argument("--matching-output", required=True, type=Path)
    parser.add_argument("--approximation-output", required=True, type=Path)
    parser.add_argument("--temporal-dir", required=True, type=Path)
    parser.add_argument(
        "--mode", choices=sorted(UPDATE_MODES), default="rematch-approximate"
    )
    args = parser.parse_args()
    try:
        matching, approximation = run(
            args.project_dir, args.matching_output,
            args.approximation_output, args.temporal_dir, args.mode,
        )
        print(f"Raw project completed: {matching}")
        print(f"Approximated project completed: {approximation}")
    finally:
        temporal = args.temporal_dir.resolve()
        if temporal.exists():
            shutil.rmtree(temporal)
            print(f"Temporary update files removed: {temporal}")


if __name__ == "__main__":
    main()
