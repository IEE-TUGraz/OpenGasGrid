"""Non-destructive integration of the France distribution matching stage."""
from __future__ import annotations

import json
import subprocess
import sys
from collections import deque
from pathlib import Path


def _missing(value):
    """Return whether a source value is empty or null-like."""
    return value is None or (isinstance(value, str) and not value.strip())


def _property(props, *names):
    """Read a property independent of workflow-stage casing/underscores."""
    normalized = {
        str(key).replace("_", "").lower(): value
        for key, value in props.items()
    }
    for name in names:
        key = name.replace("_", "").lower()
        if key in normalized:
            return normalized[key]
    return None


def _existing_key(props, *names):
    """Return the first existing property key from a list of aliases."""
    wanted = {name.replace("_", "").lower() for name in names}
    for key in props:
        if str(key).replace("_", "").lower() in wanted:
            return key
    return None


def _fill_property(props, value, preferred_name, *aliases):
    """Set a value only when all equivalent pre-/post-final fields are empty."""
    names = (preferred_name,) + aliases
    if not _missing(_property(props, *names)) or _missing(value):
        return False
    props[_existing_key(props, *names) or preferred_name] = value
    return True


def _is_france(value):
    """Return whether a feature belongs to France."""
    return str(value or "").strip().upper() in {"FR", "FRA", "FRANCE"}


def france_distribution_match(pipelines_path, nodes_path, france_dir, temporal_dir,
                              cancel_fn=None, log_fn=None):
    """Fill only missing diameters on pipelines touching a French node."""
    cancel_fn = cancel_fn or (lambda: False)
    log_fn = log_fn or (lambda message: None)
    pipelines_path, nodes_path = Path(pipelines_path), Path(nodes_path)
    france_dir, temporal_dir = Path(france_dir), Path(temporal_dir)
    prepared_dir = france_dir / "input" / "initial" / "prepared"
    manual_input_dir = france_dir / "input" / "initial" / "manual_input"
    matching_script = france_dir / "python" / "matching" / "france_size_transfer.py"
    with nodes_path.open(encoding="utf-8") as handle:
        nodes = json.load(handle)
    with pipelines_path.open(encoding="utf-8") as handle:
        pipelines = json.load(handle)

    french_nodes = set()
    for feature in nodes.get("features", []):
        props = feature.get("properties") or {}
        if _is_france(_property(props, "country")):
            node_id = _property(props, "id", "node_id", "id_node")
            if node_id is not None:
                french_nodes.add(str(node_id))

    selected = []
    for index, feature in enumerate(pipelines.get("features", [])):
        props = feature.get("properties") or {}
        start = _property(props, "node_start", "start_node")
        end = _property(props, "node_end", "end_node")
        start_country = _property(props, "country_start", "start_country")
        end_country = _property(props, "country_end", "end_country")
        touches_france = (
            str(start) in french_nodes or str(end) in french_nodes
            or _is_france(start_country) or _is_france(end_country)
        )
        if touches_france:
            copied = dict(feature)
            copied["properties"] = dict(props, __france_workflow_index=index)
            selected.append(copied)
    if not selected:
        log_fn("  No pipelines with a French start/end node found - step skipped.")
        return {"eligible": 0, "updated": 0}

    temporal_dir.mkdir(parents=True, exist_ok=True)
    source_path = temporal_dir / "France_input_pipelines.geojson"
    result_path = temporal_dir / "France_reconstructed_pipelines.geojson"
    output_dir = temporal_dir / "France_Matching"
    source_data = dict(pipelines, features=selected)
    with source_path.open("w", encoding="utf-8") as handle:
        json.dump(source_data, handle, ensure_ascii=False, separators=(",", ":"))

    log_fn(
        f"  France distribution matching: processing {len(selected)} eligible "
        "pipelines..."
    )

    command = [sys.executable, "-u", str(matching_script),
        "--source", str(source_path),
        "--target", str(prepared_dir / "ODRE_pipelines.geojson"),
        "--output", str(output_dir / "france_pipelines_with_size.geojson"),
        "--statistics", str(output_dir / "matching_statistics.json"),
        "--plot", str(output_dir / "matching_results.png"),
        "--unmatched-plot", str(output_dir / "unmatched_size_elements.png"),
        "--diameter-distribution", str(prepared_dir / "ODRE_department_distributions.csv"),
        "--allowed-diameters", str(manual_input_dir / "candidate_diameters.xlsx"),
        "--diameter-report", str(output_dir / "department_diameter_target_actual.xlsx"),
        "--diameter-map", str(output_dir / "pipeline_diameter_map.png"),
        "--department-distribution-plots", str(output_dir / "department_diameter_target_actual_plots.pdf"),
        "--size-topology-output", str(result_path),
        "--size-diameter-coverage-plot", str(output_dir / "input_size_diameter_coverage.png"),
        "--size-diameter-color-plot", str(output_dir / "input_size_diameter_color_map.png")]
    process = subprocess.Popen(command, cwd=str(france_dir), stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    diagnostic_tail = deque(maxlen=12)
    for line in iter(process.stdout.readline, ""):
        if cancel_fn():
            process.terminate()
            raise RuntimeError("France distribution matching cancelled")
        if line.strip():
            # The standalone reconstruction script emits route-by-route
            # progress, plot paths, and a complete pretty-printed statistics
            # document. Keep the GUI log consistent with the other matchers
            # while retaining a short tail for actionable failure details.
            diagnostic_tail.append(line.rstrip())
    if process.wait():
        details = "\n".join(diagnostic_tail)
        raise RuntimeError(
            "France distribution matching failed."
            + (f"\nLast subprocess output:\n{details}" if details else "")
        )

    with result_path.open(encoding="utf-8") as handle:
        reconstructed = json.load(handle)
    tso_path = prepared_dir / "ODRE_pipelines.geojson"
    with tso_path.open(encoding="utf-8") as handle:
        tso_features = json.load(handle).get("features", [])
    updated = 0
    for feature in reconstructed.get("features", []):
        props = feature.get("properties") or {}
        index, diameter = props.get("__france_workflow_index"), props.get("diameter_mm")
        if isinstance(index, int) and 0 <= index < len(pipelines["features"]):
            target = pipelines["features"][index].setdefault("properties", {})
            if _fill_property(target, diameter, "Diameter", "diameter_mm"):
                source_key = (
                    _existing_key(target, "diameter_provenance")
                    or "diameter_provenance"
                )
                target[source_key] = "France Distribution Reconstruction"
                tso_index = props.get("diameter_tso_feature_index")
                if isinstance(tso_index, int) and 0 <= tso_index < len(tso_features):
                    tso_props = tso_features[tso_index].get("properties") or {}
                    department = tso_props.get("department")
                    operator = tso_props.get("operator")
                    _fill_property(target, department, "Name", "name")
                    _fill_property(target, operator, "Operator", "operator")
                updated += 1
    with pipelines_path.open("w", encoding="utf-8") as handle:
        json.dump(pipelines, handle, ensure_ascii=False, separators=(",", ":"))
    log_fn(f"  France distribution: {updated} of {len(selected)} eligible pipelines enriched.")
    return {"eligible": len(selected), "updated": updated}
