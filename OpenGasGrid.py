# -*- coding: utf-8 -*-
# =============================================================================
# OpenGasGrid RESEARCH SOFTWARE - MODULE INFORMATION
# File: OpenGasGrid.py
# Module role: Desktop interface and orchestration layer for dataset creation, matching, updating, and approximation.
# Top-level functions: _candidate_python_executables, _python_can_import_required_packages,
#                      _select_python_executable, _add_conda_dll_paths, _is_noisy_approximation_line,
#                      main
# Classes: WorkflowEngine, DatasetGUI
# Class methods: WorkflowEngine.__init__, WorkflowEngine._import_functions, WorkflowEngine.run,
#                DatasetGUI.__init__, DatasetGUI._ensure_directories, DatasetGUI._log,
#                DatasetGUI._build_ui, DatasetGUI._set_running_controls,
#                DatasetGUI._show_dataset_statistics, DatasetGUI._show_approximation_metrics,
#                DatasetGUI._start_dataset_creation, DatasetGUI._validate,
#                DatasetGUI._start_approximation, DatasetGUI._start_method_comparison,
#                DatasetGUI._start_dataset_update, DatasetGUI._dataset_update_thread,
#                DatasetGUI._workflow_thread, DatasetGUI._method_comparison_thread,
#                DatasetGUI._approximation_thread, DatasetGUI._reset_controls, DatasetGUI.on_closing
#
# Authors: Marco Quantschnig, Yannick Werner, Sonja Wogrin, Thomas Klatzer
# Institution: Graz University of Technology (TU Graz)
# Institute: Institute of Electricity Economics and Energy Innovation
# Software category: Academic research software
# Version: 1.0
# Revision date: 2026-12-18
# Python compatibility: Python 3.10 or newer
# =============================================================================
"""Desktop interface for creating, updating, and approximating pipeline datasets."""

import os
import sys

# Fix PROJ database path for pyproj before any spatial library imports
_proj_lib_path = os.path.join(os.path.dirname(sys.executable), 'Library', 'share', 'proj')
if os.path.exists(_proj_lib_path):
    os.environ['PROJ_LIB'] = _proj_lib_path

import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext, filedialog
import csv
import json
import shutil
import subprocess
import tempfile
import threading
import time
from datetime import datetime

from python.dataset_statistics.common import percentage
from python.dataset_statistics.dataset_workbook import (
    update_dataset_availability_statistics,
    write_dataset_statistics,
)
from python.dataset_statistics.network import write_network_statistics
from python.dataset_statistics.summary import (
    collect_dataset_statistics,
    read_approximation_metrics,
)


def _remove_work_directory(path, attempts=4):
    """Remove a workflow directory, retrying transient Windows file locks."""
    if not path:
        return True
    for attempt in range(attempts):
        try:
            shutil.rmtree(path)
            return True
        except FileNotFoundError:
            return True
        except PermissionError:
            if attempt + 1 < attempts:
                time.sleep(0.25 * (attempt + 1))
    return not os.path.exists(path)


def _remove_empty_directory(path):
    """Remove *path* if it exists and is empty; keep it otherwise."""
    try:
        if path and os.path.isdir(path) and not os.listdir(path):
            os.rmdir(path)
    except OSError:
        pass


def _sanitize_export_value(value):
    """Replace delimiter characters in attributes without touching geometry."""
    if isinstance(value, str):
        return value.replace(";", ",")
    if isinstance(value, list):
        return [_sanitize_export_value(item) for item in value]
    if isinstance(value, dict):
        return {key: _sanitize_export_value(item) for key, item in value.items()}
    return value


def _sanitize_geojson_attributes(dataset_dir):
    """Remove semicolons from every GeoJSON property value in a dataset."""
    changed = 0
    for filename in sorted(os.listdir(dataset_dir)):
        if not filename.lower().endswith(".geojson"):
            continue
        path = os.path.join(dataset_dir, filename)
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
        file_changed = False
        for feature in data.get("features", []):
            properties = feature.get("properties") or {}
            sanitized = _sanitize_export_value(properties)
            if sanitized != properties:
                feature["properties"] = sanitized
                changed += 1
                file_changed = True
        if file_changed:
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(data, handle, ensure_ascii=False, separators=(",", ":"))
    return changed


def _csv_attribute(value):
    """Serialize a GeoJSON property as a readable CSV cell."""
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    if isinstance(value, bool):
        return "true" if value else "false"
    return value


def _write_csv_config(dataset_dir, layer_rows, output_filename):
    """Create a QGas layer configuration that references CSV exports."""
    from openpyxl import Workbook
    from openpyxl.styles import Font

    workbook = Workbook()
    worksheet = workbook.active
    worksheet.title = "Layers"
    headers = [
        "Filename", "Legend Name", "Color", "Marker Type", "Size",
        "Layer Type", "Parent Filename",
    ]
    worksheet.append(headers)
    for cell in worksheet[1]:
        cell.font = Font(bold=True)
    for row in layer_rows:
        worksheet.append(row)
    worksheet.freeze_panes = "A2"
    for index, width in enumerate((24, 24, 14, 16, 10, 14, 24), start=1):
        worksheet.column_dimensions[chr(64 + index)].width = width
    output_path = os.path.join(dataset_dir, output_filename)
    workbook.save(output_path)
    return output_path


def _export_geojson_to_csv(
    dataset_dir, config_filename="config.xlsx", output_dir=None,
    filename_suffix=True,
):
    """Export every GeoJSON layer as semicolon-delimited CSV with WKT geometry."""
    from shapely.geometry import shape

    legend_names = {
        "pipelines": "Pipelines", "compressorline": "Compressor lines",
        "shortpipes": "Short-pipes", "valves": "Valves", "nodes": "Nodes",
        "compressors": "Compressor stations", "powerplants": "Power plants",
        "lngs": "LNG terminals", "storages": "Storage sites",
        "productions": "Production sites",
    }
    colors = {
        "pipelines": "#0070F3", "compressorline": "#F9F871",
        "shortpipes": "#FF6A00", "valves": "#FF6EC7",
        "nodes": "#FF6B6B", "compressors": "#F9F871",
        "powerplants": "#2EC4B6", "lngs": "#6C63FF",
        "storages": "#1BC47D", "productions": "#FF8C42",
    }
    output_dir = output_dir or dataset_dir
    os.makedirs(output_dir, exist_ok=True)
    layer_rows = []
    exported = 0
    for filename in sorted(os.listdir(dataset_dir)):
        if not filename.lower().endswith(".geojson"):
            continue
        source_path = os.path.join(dataset_dir, filename)
        with open(source_path, encoding="utf-8") as handle:
            data = json.load(handle)
        features = data.get("features", [])
        fields = []
        seen = set()
        for feature in features:
            for field in (feature.get("properties") or {}):
                if field not in seen:
                    seen.add(field)
                    fields.append(field)
        csv_filename = os.path.splitext(filename)[0] + ("_csv.csv" if filename_suffix else ".csv")
        csv_path = os.path.join(output_dir, csv_filename)
        with open(csv_path, "w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=fields + ["geometry"], delimiter=";",
                quoting=csv.QUOTE_MINIMAL, lineterminator="\n",
            )
            writer.writeheader()
            for feature in features:
                properties = feature.get("properties") or {}
                geometry = feature.get("geometry")
                row = {field: _csv_attribute(properties.get(field)) for field in fields}
                row["geometry"] = shape(geometry).wkt if geometry else ""
                writer.writerow(row)
        geometry_types = {
            str((feature.get("geometry") or {}).get("type") or "").lower()
            for feature in features
        }
        stem = os.path.splitext(filename)[0].lower()
        if stem in {"nodes", "compressors"}:
            layer_type = "Node"
        elif geometry_types.intersection({"linestring", "multilinestring"}):
            layer_type = "Line"
        else:
            layer_type = "Point"
        layer_rows.append([
            csv_filename,
            legend_names.get(stem, stem.replace("_", " ").title()),
            colors.get(stem, "#808080"),
            "line" if layer_type == "Line" else "circle",
            3 if layer_type == "Line" else 6,
            layer_type,
            "",
        ])
        exported += 1
    return exported, _write_csv_config(output_dir, layer_rows, config_filename)


def _safe_project_name(value):
    """Return a filesystem-safe project name without workflow suffixes."""
    name = str(value or "").strip()
    name = "".join(character if character.isalnum() or character in "-_ " else "_"
                   for character in name).strip(" ._-")
    for suffix in ("_approximated_csv", "_approximated", "_raw_csv", "_raw"):
        if name.lower().endswith(suffix):
            name = name[:-len(suffix)].rstrip(" _-")
            break
    if not name:
        raise ValueError("Enter a valid export project name.")
    return name


def _project_paths(output_root, project_name, stage):
    """Return sibling GeoJSON and CSV project directories."""
    base = _safe_project_name(project_name)
    return (
        os.path.join(output_root, f"{base}_{stage}"),
        os.path.join(output_root, f"{base}_{stage}_csv"),
    )


def _find_raw_project(output_root, requested_name):
    """Resolve the requested raw project or the newest available raw project."""
    requested = _safe_project_name(requested_name)
    exact_geo, exact_csv = _project_paths(output_root, requested, "raw")
    if os.path.isdir(exact_geo) or os.path.isdir(exact_csv):
        return requested, exact_geo if os.path.isdir(exact_geo) else None, \
            exact_csv if os.path.isdir(exact_csv) else None

    candidates = []
    if os.path.isdir(output_root):
        for entry in os.scandir(output_root):
            if not entry.is_dir():
                continue
            lower = entry.name.lower()
            if lower.endswith("_raw_csv"):
                base = entry.name[:-8]
            elif lower.endswith("_raw"):
                base = entry.name[:-4]
            else:
                continue
            geo_path, csv_path = _project_paths(output_root, base, "raw")
            modified = max(
                os.path.getmtime(path)
                for path in (geo_path, csv_path) if os.path.isdir(path)
            )
            candidates.append((modified, base, geo_path, csv_path))
    if not candidates:
        raise FileNotFoundError(
            f"No raw project found for '{requested}' and no *_raw project exists in {output_root}."
        )
    _, base, geo_path, csv_path = max(candidates, key=lambda item: item[0])
    return base, geo_path if os.path.isdir(geo_path) else None, \
        csv_path if os.path.isdir(csv_path) else None


def _materialize_csv_project(csv_dir):
    """Create a temporary GeoJSON working copy of a CSV-only project."""
    work_dir = tempfile.mkdtemp(prefix="dataset_csv_work_")
    for filename in os.listdir(csv_dir):
        if filename.lower().endswith(".csv"):
            shutil.copy2(os.path.join(csv_dir, filename), os.path.join(work_dir, filename))
    restored = _restore_geojson_from_csv(work_dir)
    if restored == 0:
        shutil.rmtree(work_dir)
        raise ValueError(f"CSV project contains no layer CSV files: {csv_dir}")
    return work_dir


def _apply_output_provenance_labels(dataset_dir):
    """Rename internal provenance labels to their published names.

    E.g. "France Distribution Reconstruction" becomes "ODRÉ".
    Readers of published projects map these names back to the internal ones.
    """
    from python.matching.final_layer_schema import OUTPUT_PROVENANCE_LABELS

    changed = 0
    for filename in sorted(os.listdir(dataset_dir)):
        if not filename.lower().endswith(".geojson"):
            continue
        path = os.path.join(dataset_dir, filename)
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
        file_changed = False
        for feature in data.get("features", []):
            properties = feature.get("properties") or {}
            for key, value in properties.items():
                if key.endswith("provenance") and value in OUTPUT_PROVENANCE_LABELS:
                    properties[key] = OUTPUT_PROVENANCE_LABELS[value]
                    changed += 1
                    file_changed = True
        if file_changed:
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(data, handle, ensure_ascii=False, separators=(",", ":"))
    return changed


def _publish_project_formats(geojson_dir, csv_dir, export_geojson, export_csv):
    """Publish one project into separate GeoJSON and CSV directories."""
    _apply_output_provenance_labels(geojson_dir)
    sanitized = _sanitize_geojson_attributes(geojson_dir)
    _generate_dataset_config(geojson_dir)
    csv_count, csv_config = (0, None)
    if export_csv:
        if os.path.isdir(csv_dir):
            shutil.rmtree(csv_dir)
        csv_count, csv_config = _export_geojson_to_csv(
            geojson_dir, "config.xlsx", csv_dir, filename_suffix=False
        )
    elif os.path.isdir(csv_dir):
        shutil.rmtree(csv_dir)
    if not export_geojson and os.path.isdir(geojson_dir):
        shutil.rmtree(geojson_dir)
    return sanitized, csv_count, csv_config


def _restore_geojson_from_csv(dataset_dir):
    """Restore internal GeoJSON inputs from a previous CSV-only export."""
    from shapely import wkt
    from shapely.geometry import mapping

    restored = 0
    for filename in sorted(os.listdir(dataset_dir)):
        if not filename.lower().endswith(".csv"):
            continue
        stem = os.path.splitext(filename)[0]
        if stem.lower().endswith("_csv"):
            stem = stem[:-4]
        target = os.path.join(dataset_dir, stem + ".geojson")
        if os.path.isfile(target):
            continue
        features = []
        with open(os.path.join(dataset_dir, filename), encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle, delimiter=";"):
                geometry_text = row.pop("geometry", "").strip()
                properties = {}
                for key, value in row.items():
                    if value == "":
                        properties[key] = None
                    elif value.lower() in {"true", "false"}:
                        properties[key] = value.lower() == "true"
                    else:
                        try:
                            properties[key] = float(value) if "." in value else int(value)
                        except ValueError:
                            try:
                                properties[key] = json.loads(value) if value[:1] in "[{" else value
                            except (json.JSONDecodeError, TypeError):
                                properties[key] = value
                geometry = mapping(wkt.loads(geometry_text)) if geometry_text else None
                features.append({"type": "Feature", "properties": properties, "geometry": geometry})
        with open(target, "w", encoding="utf-8") as handle:
            json.dump({"type": "FeatureCollection", "features": features}, handle,
                      ensure_ascii=False, separators=(",", ":"))
        restored += 1
    return restored


def _generate_dataset_config(dataset_dir):
    """Create the QGas ``config.xlsx`` for every GeoJSON layer in a dataset."""
    from openpyxl import Workbook
    from openpyxl.styles import Font

    dataset_dir = os.path.abspath(dataset_dir)
    legend_names = {
        "pipelines.geojson": "Pipelines",
        "compressorlines.geojson": "Compressor Lines",
        "shortpipes.geojson": "Short Pipes",
        "controlvalves.geojson": "Valves",
        "nodes.geojson": "Nodes",
        "compressorstations.geojson": "Compressor Stations",
        "powerplants.geojson": "Power Plants",
        "lngs.geojson": "LNG Terminals",
        "storages.geojson": "Storage Sites",
        "productions.geojson": "Production Sites",
    }
    colors = {
        "pipelines.geojson": "#0070F3",
        "compressorlines.geojson": "#F4C430",
        "shortpipes.geojson": "#FF6A00",
        "controlvalves.geojson": "#FF6EC7",
        "nodes.geojson": "#FF6B6B",
        "compressorstations.geojson": "#F4C430",
        "powerplants.geojson": "#2EC4B6",
        "lngs.geojson": "#6C63FF",
        "storages.geojson": "#1BC47D",
        "productions.geojson": "#FF8C42",
    }
    preferred_order = {
        filename: index for index, filename in enumerate(legend_names)
    }
    known_line_layers = {
        "pipelines.geojson",
        "compressorlines.geojson", "shortpipes.geojson", "controlvalves.geojson",
    }

    rows = []
    paths = sorted(
        (
            os.path.join(dataset_dir, filename)
            for filename in os.listdir(dataset_dir)
            if filename.lower().endswith(".geojson")
        ),
        key=lambda path: (
            preferred_order.get(os.path.basename(path).lower(), 999),
            os.path.basename(path).lower(),
        ),
    )
    for path in paths:
        filename = os.path.basename(path)
        lower_filename = filename.lower()
        with open(path, encoding="utf-8") as handle:
            collection = json.load(handle)
        geometry_types = {
            str((feature.get("geometry") or {}).get("type") or "").lower()
            for feature in collection.get("features", [])
        }
        if lower_filename in {"nodes.geojson", "compressorstations.geojson"}:
            layer_type = "Node"
        elif (lower_filename in known_line_layers
              or geometry_types.intersection({"linestring", "multilinestring"})):
            layer_type = "Line"
        else:
            layer_type = "Point"
        stem = os.path.splitext(filename)[0]
        legend_name = legend_names.get(
            lower_filename, stem.replace("_", " ").title()
        )
        rows.append([
            filename,
            legend_name,
            colors.get(lower_filename, "#808080"),
            "line" if layer_type == "Line" else "circle",
            3 if layer_type == "Line" else 6,
            layer_type,
            "",
        ])

    workbook = Workbook()
    worksheet = workbook.active
    worksheet.title = "Layers"
    headers = [
        "Filename", "Legend Name", "Color", "Marker Type", "Size",
        "Layer Type", "Parent Filename",
    ]
    worksheet.append(headers)
    for cell in worksheet[1]:
        cell.font = Font(bold=True)
    for row in rows:
        worksheet.append(row)
    worksheet.freeze_panes = "A2"
    widths = (24, 24, 14, 16, 10, 14, 24)
    for index, width in enumerate(widths, start=1):
        worksheet.column_dimensions[chr(64 + index)].width = width
    output_path = os.path.join(dataset_dir, "config.xlsx")
    workbook.save(output_path)
    return output_path, len(rows)


def _candidate_python_executables():
    """Return Python executables in the order preferred for subprocess runs."""
    candidates = [sys.executable]
    user_profile = os.environ.get("USERPROFILE")
    if user_profile:
        candidates.extend([
            os.path.join(user_profile, "anaconda3", "python.exe"),
            os.path.join(user_profile, "miniconda3", "python.exe"),
        ])
    return [path for path in dict.fromkeys(candidates) if path and os.path.isfile(path)]


def _python_can_import_required_packages(python_exe):
    """Return whether an interpreter can import the required data-science stack."""
    try:
        result = subprocess.run(
            [
                python_exe,
                "-c",
                (
                    "import geopandas, pandas, numpy, openpyxl; "
                    "from scipy.spatial import cKDTree; "
                    "from sklearn.ensemble import (ExtraTreesClassifier, "
                    "ExtraTreesRegressor, RandomForestClassifier, "
                    "RandomForestRegressor); "
                    "from sklearn.model_selection import StratifiedKFold"
                ),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=20,
        )
        return result.returncode == 0
    except Exception:
        return False


def _select_python_executable():
    """Pick a Python executable that can run the approximation stack."""
    for python_exe in _candidate_python_executables():
        if _python_can_import_required_packages(python_exe):
            return python_exe
    return sys.executable


def _add_conda_dll_paths(env, python_exe):
    """Make GDAL/PROJ DLLs visible to subprocesses started from the GUI."""
    python_dir = os.path.dirname(os.path.abspath(python_exe))
    paths = []
    for dll_sub in [
        os.path.join("Library", "bin"),
        os.path.join("Library", "mingw-w64", "bin"),
        os.path.join("Library", "usr", "bin"),
    ]:
        dll_path = os.path.join(python_dir, dll_sub)
        if os.path.isdir(dll_path):
            paths.append(dll_path)
    if paths:
        current_path = env.get("PATH", "")
        env["PATH"] = os.pathsep.join(paths + [current_path])
        proj_lib = os.path.join(python_dir, "Library", "share", "proj")
        gdal_data = os.path.join(python_dir, "Library", "share", "gdal")
        if os.path.isdir(proj_lib):
            env.setdefault("PROJ_LIB", proj_lib)
        if os.path.isdir(gdal_data):
            env.setdefault("GDAL_DATA", gdal_data)


def _is_noisy_approximation_line(line):
    """Suppress known harmless warning chatter in the GUI console."""
    text = (line or "").strip()
    if not text:
        return False
    noisy_fragments = [
        "`sklearn.utils.parallel.delayed` should be used with",
        "UserWarning: `sklearn.utils.parallel.delayed` should be used with",
        "FutureWarning:",
        "ConvergenceWarning:",
    ]
    return any(fragment in text for fragment in noisy_fragments)


# ============================================================
# WORKFLOW ENGINE
# ============================================================

class WorkflowEngine:
    """Encapsulates all pipeline dataset creation workflow steps."""

    def __init__(
        self,
        base_dir,
        minimal_overlap,
        minimal_percentage,
        log_callback,
        cancel_fn=None,
        generate_plots=True,
        matching_steps=None,
        output_dir=None,
        temporal_dir=None,
    ):
        """Initialize workflow settings and resolve every input/output path."""
        self.base_dir = base_dir
        self.minimal_overlap = minimal_overlap
        self.minimal_percentage = minimal_percentage
        self.log = log_callback
        self.cancel_fn = cancel_fn or (lambda: False)
        self.generate_plots = generate_plots
        self.matching_steps = {"GEM": True, "OSM": True, "INET": True, "FRANCE": True}
        if matching_steps:
            self.matching_steps.update(matching_steps)

        self.output_root = os.path.join(base_dir, "output")
        self.output_matching_dir = output_dir or os.path.join(self.output_root, "OpenGasGrid_raw")
        self.stats_dir = os.path.join(base_dir, "statistics")
        self.matching_plots_dir = None
        self.temporal_dir = temporal_dir or os.path.join(self.output_root, "temporal")

        # Input paths
        # input/initial sub-folders: raw_input (source downloads), manual_input
        # (author spreadsheets), topology (digitized network), regions (NUTS
        # polygons), and prepared (generated from raw_input and manual_input).
        input_dir    = os.path.join(base_dir, "input", "initial")
        manual_dir   = os.path.join(input_dir, "manual_input")
        topology_dir = os.path.join(input_dir, "topology")
        regions_dir  = os.path.join(input_dir, "regions")
        prepared_dir = os.path.join(input_dir, "prepared")
        self.Input_Pipelines          = os.path.join(topology_dir, "pipelines.geojson")
        self.Input_Nodes              = os.path.join(topology_dir, "nodes.geojson")
        self.Input_Compressors_Excel  = os.path.join(manual_dir, "compressors_manual.xlsx")
        self.Input_Compressors        = os.path.join(prepared_dir, "compressorstations.geojson")
        self.Input_Compressor_Mapping = os.path.join(manual_dir, "compressor_mapping.xlsx")
        # Optional: IDs of input pipelines that become short pipes.
        self.Input_ShortPipes_Manual  = os.path.join(manual_dir, "shortpipes_manual.xlsx")
        self.Input_Storages_Excel     = os.path.join(manual_dir, "GIE_storages_locations.xlsx")
        self.Input_Storages           = os.path.join(prepared_dir, "storages.geojson")
        # GEM, OSM, INET, ODRÉ, and power plant inputs are prepared from input/initial/raw_input
        # (python/matching/input_preparation.py).
        self.Input_Dir                = input_dir
        self.Input_LNG                = os.path.join(prepared_dir, "GEM_lngs.geojson")
        self.Input_Powerplants        = os.path.join(prepared_dir, "powerplants.geojson")
        self.Input_Productions        = os.path.join(prepared_dir, "GEM_productions.geojson")
        self.Input_NUTS3              = os.path.join(regions_dir, "nuts3_regions.geojson")
        self.Input_Pipelines_Manual   = os.path.join(manual_dir, "pipelines_manual.xlsx")
        self.Input_OSM                = os.path.join(prepared_dir, "OSM_pipelines.geojson")
        self.Input_GEM                = os.path.join(prepared_dir, "GEM_pipelines.geojson")
        self.Input_INET               = os.path.join(prepared_dir, "INET_pipelines.geojson")
        # France matching is self-contained in the standard project folders;
        # the original France_Matching development folder is not required.
        self.France_Dir               = base_dir

        # Temporal paths
        self.Temporal                 = os.path.join(self.temporal_dir, "output_temporal.geojson")
        self.OSM_Parsed               = os.path.join(self.temporal_dir, "OSM_parsed.geojson")
        self.GEM_Parsed               = os.path.join(self.temporal_dir, "GEM_parsed.geojson")
        self.GEM_Diagnostics          = os.path.join(self.temporal_dir, "GEM_match_diagnostics.geojson")
        self.OSM_Diagnostics          = os.path.join(self.temporal_dir, "OSM_match_diagnostics.geojson")
        self.OSM_Chained              = os.path.join(self.temporal_dir, "OSM_chained.geojson")
        self.INET_Diagnostics         = os.path.join(self.temporal_dir, "INET_match_diagnostics.geojson")

        # Output paths
        self.Output_Pipelines         = os.path.join(self.output_matching_dir, "pipelines.geojson")
        self.Output_Nodes             = os.path.join(self.output_matching_dir, "nodes.geojson")
        self.Output_Compressors       = os.path.join(self.output_matching_dir, "compressorstations.geojson")
        self.Output_CompressorLines   = os.path.join(self.output_matching_dir, "compressorlines.geojson")
        self.Output_ShortPipes        = os.path.join(self.output_matching_dir, "shortpipes.geojson")
        self.Output_Storages          = os.path.join(self.output_matching_dir, "storages.geojson")
        self.Output_Powerplants       = os.path.join(self.output_matching_dir, "powerplants.geojson")
        self.Output_LNG               = os.path.join(self.output_matching_dir, "lngs.geojson")
        self.Output_Productions       = os.path.join(self.output_matching_dir, "productions.geojson")
        output_name = os.path.basename(os.path.normpath(self.output_matching_dir))
        project_name = output_name[:-4] if output_name.lower().endswith("_raw") else output_name
        self.project_stats_dir        = os.path.join(self.stats_dir, project_name)
        self.Output_Statistics        = os.path.join(
            self.project_stats_dir, "Dataset_Statistics.xlsx"
        )

    def _import_functions(self, log=None):
        """Import the five workflow modules, adding base_dir to sys.path if needed."""
        _log = log or (lambda msg: None)

        # Ensure conda DLL directories are on PATH (required for GDAL/PROJ used by geopandas)
        python_dir = os.path.dirname(sys.executable)
        for dll_sub in [
            os.path.join("Library", "bin"),
            os.path.join("Library", "mingw-w64", "bin"),
            os.path.join("Library", "usr", "bin"),
        ]:
            dll_path = os.path.join(python_dir, dll_sub)
            if os.path.isdir(dll_path) and dll_path not in os.environ.get("PATH", ""):
                os.environ["PATH"] = dll_path + os.pathsep + os.environ.get("PATH", "")
                if hasattr(os, "add_dll_directory"):
                    try:
                        os.add_dll_directory(dll_path)
                    except OSError:
                        pass

        if self.base_dir not in sys.path:
            sys.path.insert(0, self.base_dir)

        from python.geojson_io import install_geopandas_geojson_io
        install_geopandas_geojson_io()

        # ── Phase 1: Topology Creation ───────────────────────────────────────
        _log("  importing preprocessing...")
        from python.matching.input_preparation import prepare_inputs
        from python.matching.preprocessing import (
            convert_excel_to_geojson,
            add_manual_input,
            filter_points_to_bbox,
        )
        _log("  importing route_based_matching...")
        from python.matching.route_based_matching import reformat_geojson
        _log("  importing postprocessing...")
        from python.matching.postprocessing import (
            add_points_to_topology,
            add_country_and_nuts,
            assign_pipeline_regions,
            finalize_pipeline_crossings,
            reformat_nodes_and_pipelines,
        )

        # ── Phase 2: Matching ────────────────────────────────────────────────
        _log("  importing GEM route matching...")
        from python.matching.preprocessing import parse_gem, parse_osm
        from python.matching.route_based_matching import gem_graph_match
        _log("  importing OSM route matching...")
        from python.matching.route_based_matching import osm_graph_match
        _log("  importing plot_matching_results...")
        from python.matching.route_based_matching import plot_matching_results
        _log("  importing INET route matching...")
        from python.matching.route_based_matching import inet_graph_match
        from python.matching.france_distribution import france_distribution_match

        # ── Phase 3: Finalize ────────────────────────────────────────────────
        _log("  importing finalize functions...")
        from python.matching.postprocessing import (
            extract_shortpipes, structure_final_output,
            propagate_pressure_to_nodes,
        )

        return {
            # Phase 1 – Topology
            "prepare_inputs":               prepare_inputs,
            "convert_excel_to_geojson":     convert_excel_to_geojson,
            "add_manual_input":             add_manual_input,
            "filter_points_to_bbox":        filter_points_to_bbox,
            "reformat_geojson":             reformat_geojson,
            "add_points_to_topology":       add_points_to_topology,
            "add_country_and_nuts":         add_country_and_nuts,
            "assign_pipeline_regions":      assign_pipeline_regions,
            "finalize_pipeline_crossings":  finalize_pipeline_crossings,
            "reformat_nodes_and_pipelines": reformat_nodes_and_pipelines,
            # Phase 2 – Matching
            "parse_gem":                    parse_gem,
            "gem_graph_match":              gem_graph_match,
            "parse_osm":                    parse_osm,
            "osm_graph_match":              osm_graph_match,
            "inet_graph_match":             inet_graph_match,
            "france_distribution_match":   france_distribution_match,
            "plot_matching_results":        plot_matching_results,
            # Phase 3 – Finalize
            "extract_shortpipes":           extract_shortpipes,
            "structure_final_output":       structure_final_output,
            "propagate_pressure_to_nodes":  propagate_pressure_to_nodes,
        }

    def _log_diameter_matching_statistics(self):
        """Log total element-level diameter coverage after all matching stages."""
        with open(self.Output_Pipelines, encoding="utf-8") as handle:
            features = json.load(handle).get("features", [])

        known = 0
        by_source = {}
        for feature in features:
            props = feature.get("properties") or {}
            diameter = props.get("diameter_mm")
            if diameter is None or (isinstance(diameter, str) and not diameter.strip()):
                diameter = props.get("Diameter", props.get("Diameter_mm"))
            try:
                has_diameter = float(diameter) > 0
            except (TypeError, ValueError):
                has_diameter = False
            if not has_diameter:
                continue
            known += 1
            source = props.get("diameter_source", props.get("Diameter_Source"))
            source = str(source).strip() if source is not None else ""
            source = source or "Existing / unspecified"
            by_source[source] = by_source.get(source, 0) + 1

        total = len(features)
        missing = total - known
        coverage = 100.0 * known / total if total else 0.0
        self.log("=== Overall diameter matching statistics ===")
        self.log(f"  Pipeline elements total : {total}")
        self.log(f"  Elements with diameter  : {known} ({coverage:.2f}%)")
        self.log(f"  Elements without diameter: {missing} ({100.0 - coverage:.2f}%)")
        if by_source:
            self.log("  Elements with diameter by source:")
            for source, count in sorted(by_source.items(), key=lambda item: (-item[1], item[0])):
                source_pct = 100.0 * count / known if known else 0.0
                self.log(f"    {source}: {count} ({source_pct:.2f}% of known diameters)")

    def _assign_pipeline_ids(self):
        """Assign one sequential PL_* ID series to every pipeline segment."""
        with open(self.Output_Pipelines, encoding="utf-8") as handle:
            pipelines = json.load(handle)

        features = pipelines.get("features", [])
        for pipeline_number, feature in enumerate(features, start=1):
            props = feature.get("properties") or {}
            props["id"] = f"PL_{pipeline_number}"
            feature["properties"] = props

        with open(self.Output_Pipelines, "w", encoding="utf-8") as handle:
            json.dump(pipelines, handle, ensure_ascii=False, separators=(",", ":"))

        self.log(
            "  Pipeline ID assignment complete: "
            f"{len(features)} PL_* elements in pipelines.geojson."
        )

    def run(self):
        """Execute all workflow steps sequentially."""
        os.chdir(self.base_dir)  # ensure relative paths in modules work correctly
        os.makedirs(self.output_matching_dir, exist_ok=True)
        os.makedirs(self.temporal_dir, exist_ok=True)
        self.log("Importing modules (geopandas, networkx, shapely — may take ~30 s)...")
        fn = self._import_functions(log=self.log)
        self.log("  Modules imported.")

        # ══════════════════════════════════════════════════════════════════════
        # PHASE 1 — TOPOLOGY CREATION
        # Build the complete, structurally-finished network topology BEFORE
        # any attribute matching.  After this phase the output/ files contain
        # the full graph including compressor-split pipeline segments with
        # correct IDs, node_start / node_end references, lengths, and all
        # country / NUTS3 metadata.  Pipeline Research pipelines are embedded
        # here and will never be overwritten by later matching steps.
        # ══════════════════════════════════════════════════════════════════════

        self.log("Phase 0: Preparing source inputs from input/initial/raw_input...")
        sources = ["gem_lngs", "gem_productions", "powerplants"]
        if self.matching_steps["GEM"]:
            sources.insert(0, "gem_pipelines")
        if self.matching_steps["OSM"]:
            sources.append("osm")
        if self.matching_steps["INET"]:
            sources.append("inet")
        if self.matching_steps["FRANCE"]:
            sources.append("france")
        fn["prepare_inputs"](self.Input_Dir, sources, log=self.log)
        if self.cancel_fn(): self.log("Cancelled."); return

        self.log("Phase 1a: Converting Excel files to GeoJSON...")
        fn["convert_excel_to_geojson"](self.Input_Compressors_Excel, self.Input_Compressors)
        fn["convert_excel_to_geojson"](self.Input_Storages_Excel, self.Input_Storages)
        self.log("  Excel conversion complete.")

        # Point infrastructure is limited to the OSM query box (study area).
        # Filtered copies go to the temporal folder; inputs stay unchanged.
        self.log("Phase 1a: Filtering point infrastructure to the study area (OSM bounding box)...")
        point_inputs = {}
        for label, input_path in (
            ("storages", self.Input_Storages),
            ("powerplants", self.Input_Powerplants),
            ("lngs", self.Input_LNG),
            ("productions", self.Input_Productions),
        ):
            filtered_path = os.path.join(self.temporal_dir, f"{label}_study_area.geojson")
            kept, removed = fn["filter_points_to_bbox"](input_path, filtered_path)
            point_inputs[label] = filtered_path
            self.log(f"  {label}: {kept} kept, {removed} outside the study area removed.")

        self.log("Phase 1b: Adding manual pipeline input...")
        fn["add_manual_input"](self.Input_Pipelines, self.Input_Pipelines_Manual, self.Temporal)
        self.log("  Manual input added.")

        self.log("Phase 1c: Standardising column structure (reformat)...")
        fn["reformat_geojson"](self.Temporal, self.Temporal)
        self.log("  Columns standardised.")

        self.log("Phase 1d: Integrating infrastructure — splitting pipelines at compressors, assigning IDs and lengths...")
        fn["add_points_to_topology"](
            self.Temporal,
            self.Input_Nodes,
            point_inputs["storages"],
            point_inputs["powerplants"],
            point_inputs["lngs"],
            self.Input_Compressors,
            point_inputs["productions"],
            self.Output_Pipelines,
            self.Output_Nodes,
            self.Output_Storages,
            self.Output_Powerplants,
            self.Output_LNG,
            self.Output_Compressors,
            self.Output_Productions,
            compressor_mapping_path=self.Input_Compressor_Mapping,
            out_compressorlines=self.Output_CompressorLines,
            cancel_fn=self.cancel_fn,
        )
        self.log("  Infrastructure integrated — topology files written to output/.")

        self.log("Phase 1e: Assigning country and NUTS3 information to all point layers...")
        if self.cancel_fn(): self.log("Cancelled."); return
        for node_file in [
            self.Output_Nodes,
            self.Output_Storages,
            self.Output_Compressors,
            self.Output_Powerplants,
            self.Output_LNG,
            self.Output_Productions,
        ]:
            fn["add_country_and_nuts"](node_file, self.Input_NUTS3)
        self.log("  Country and NUTS3 assignment complete.")

        self.log("Phase 1f: Assigning node_start / node_end references to all pipelines...")
        fn["reformat_nodes_and_pipelines"](
            self.Output_Compressors, self.Output_Nodes, self.Output_Pipelines,
            self.Output_CompressorLines)
        self.log("  Node references assigned — full topology with compressor A/B nodes ready.")

        self.log("Phase 1g: Rechecking crossings after free-endpoint connections...")
        crossing_stats = fn["finalize_pipeline_crossings"](
            self.Output_Nodes, self.Output_Pipelines)
        fn["add_country_and_nuts"](self.Output_Nodes, self.Input_NUTS3)
        fn["assign_pipeline_regions"](self.Output_Nodes, self.Output_Pipelines)
        self.log(
            "  Final crossing pass complete: "
            f"{crossing_stats['split_lines']} line(s) split, "
            f"{crossing_stats['new_nodes']} node(s) added."
        )

        # ══════════════════════════════════════════════════════════════════════
        # PHASE 2 — ATTRIBUTE MATCHING
        # All three matching steps operate directly on the finished topology
        # in the raw project's pipelines.geojson (node_start / node_end already set,
        # compressor A/B bridge edges present, IDs and lengths computed).
        # GEM and INET use output/nodes.geojson for accurate node coordinates.
        # ══════════════════════════════════════════════════════════════════════

        if self.matching_steps["GEM"]:
            self.log("Phase 2a: Parsing and matching GEM pipelines...")
            fn["parse_gem"](self.Input_GEM, self.GEM_Parsed)
            if self.cancel_fn(): self.log("Cancelled."); return
            fn["gem_graph_match"](
                ENTSOG=self.Output_Pipelines, GEM=self.GEM_Parsed,
                Output=self.Output_Pipelines, Attribute="ALL",
                cancel_fn=self.cancel_fn, nodes_path=self.Output_Nodes,
                diagnostics_path=self.GEM_Diagnostics)
            self.log("  GEM matching complete.")
        else:
            self.log("Phase 2a: GEM matching disabled - skipped.")

        if self.matching_steps["OSM"]:
            self.log("Phase 2b: Parsing and matching OSM pipelines...")
            fn["parse_osm"](self.Input_OSM, self.OSM_Parsed)
            if self.cancel_fn(): self.log("Cancelled."); return
            fn["osm_graph_match"](
                ENTSOG=self.Output_Pipelines, OSM=self.OSM_Parsed,
                Output=self.Output_Pipelines, Attribute="ALL",
                cancel_fn=self.cancel_fn, nodes_path=self.Output_Nodes,
                diagnostics_path=self.OSM_Diagnostics, chained_path=self.OSM_Chained)
            self.log("  OSM matching complete.")
        else:
            self.log("Phase 2b: OSM matching disabled - skipped.")

        self.log("Phase 2c: Matching INET pipelines to ENTSOG topology (missing diameter/pressure)...")
        if self.cancel_fn(): self.log("Cancelled."); return
        if self.matching_steps["INET"] and os.path.isfile(self.Input_INET):
            fn["inet_graph_match"](
                ENTSOG=self.Output_Pipelines,
                INET=self.Input_INET,
                Output=self.Output_Pipelines,
                cancel_fn=self.cancel_fn,
                nodes_path=self.Output_Nodes,
                diagnostics_path=self.INET_Diagnostics,
            )
            self.log("  INET matching complete.")
        elif self.matching_steps["INET"]:
            self.log(f"  INET file not found at {self.Input_INET} — step skipped.")
        else:
            self.log("  INET matching disabled - skipped.")

        self.log("Phase 2d: Matching ODRÉ data (missing diameters only)...")
        if self.matching_steps["FRANCE"]:
            if self.cancel_fn(): self.log("Cancelled."); return
            fn["france_distribution_match"](
                self.Output_Pipelines, self.Output_Nodes, self.France_Dir,
                self.temporal_dir, cancel_fn=self.cancel_fn, log_fn=self.log)
        else:
            self.log("  ODRÉ matching disabled - skipped.")

        # Short pipes stay in the routing graph during matching and are moved
        # to their own layer afterwards, so the optional input does not change
        # the matching of other pipelines and is excluded from its statistics.
        self.log("Phase 2e: Moving manual short pipes to shortpipes.geojson...")
        if self.cancel_fn(): self.log("Cancelled."); return
        shortpipe_stats = fn["extract_shortpipes"](
            self.Output_Pipelines,
            self.Input_ShortPipes_Manual,
            self.Output_ShortPipes,
            diagnostics_paths=[
                path for source, path in (
                    ("GEM", self.GEM_Diagnostics),
                    ("OSM", self.OSM_Diagnostics),
                    ("INET", self.INET_Diagnostics),
                )
                if self.matching_steps[source]
            ],
        )
        if shortpipe_stats["listed_ids"]:
            self.log(
                f"  {shortpipe_stats['found_ids']} of {shortpipe_stats['listed_ids']} "
                f"listed pipelines moved as {shortpipe_stats['shortpipes']} short pipe(s); "
                f"{shortpipe_stats['pipelines']} pipelines remain."
            )
        else:
            self.log("  No shortpipes_manual.xlsx entries - skipped.")

        self._log_diameter_matching_statistics()

        if self.generate_plots and self.matching_plots_dir:
            self.log(
                "Phase 2f: Generating accepted-match grids "
                "(best 27 and worst 27)..."
            )
            try:
                plots_dir = self.matching_plots_dir
                os.makedirs(plots_dir, exist_ok=True)
                fn["plot_matching_results"](
                    entsog_matched_path=self.Output_Pipelines,
                    gem_source_path=self.GEM_Parsed if self.matching_steps["GEM"] else None,
                    osm_source_path=self.OSM_Parsed if self.matching_steps["OSM"] else None,
                    inet_source_path=(self.Input_INET if self.matching_steps["INET"]
                                      and os.path.isfile(self.Input_INET) else None),
                    output_dir=plots_dir,
                    gem_diagnostics_path=(self.GEM_Diagnostics
                                          if self.matching_steps["GEM"] else None),
                    n_singles=27,
                    gem_n_singles=27,
                    inet_diagnostics_path=(self.INET_Diagnostics
                                           if self.matching_steps["INET"] else None),
                    osm_diagnostics_path=(self.OSM_Diagnostics
                                          if self.matching_steps["OSM"] else None),
                )
                self.log(
                    "  Six accepted-match grids saved to "
                    "statistics/Matching_Plots/."
                )
            except Exception as _plot_exc:
                self.log(f"  Match plot generation skipped: {_plot_exc}")
        else:
            self.log("Phase 2f: Match plots disabled — skipped.")

        # ══════════════════════════════════════════════════════════════════════
        # PHASE 3 — FINALISE OUTPUT
        # Apply canonical column names / ordering and compute statistics.
        # ══════════════════════════════════════════════════════════════════════

        self.log("Phase 3a: Applying final column structure to all output layers...")
        if self.cancel_fn(): self.log("Cancelled."); return
        fn["structure_final_output"](
            self.Output_Pipelines, self.Output_Nodes, self.Output_Compressors,
            self.Output_Storages, self.Output_Powerplants, self.Output_LNG,
            self.Output_Productions, self.Output_CompressorLines,
        )
        self.log("  Final output structure applied.")

        self.log("Phase 3b: Assigning sequential PL_* IDs in the pipeline layer...")
        self._assign_pipeline_ids()

        self.log("Phase 3c: Propagating pipeline pressure to nodes (pressure_upper)...")
        n_with_pressure = fn["propagate_pressure_to_nodes"](
            self.Output_Pipelines, self.Output_Nodes)
        self.log(f"  Pressure propagated — {n_with_pressure} nodes have pressure_upper.")

        self.log("Phase 3d: Computing final dataset and matching statistics...")
        os.makedirs(self.project_stats_dir, exist_ok=True)
        write_dataset_statistics(
            self.output_matching_dir,
            self.Output_Statistics,
            diagnostics_paths={
                "GEM": self.GEM_Diagnostics,
                "OSM": self.OSM_Diagnostics,
                "INET": self.INET_Diagnostics,
            },
        )
        self.log(f"  Detailed statistics created: {self.Output_Statistics}")

        config_path, configured_layers = _generate_dataset_config(
            self.output_matching_dir
        )
        self.log(
            f"  Dataset config generated for {configured_layers} layer(s): "
            f"{config_path}"
        )


# ============================================================
# GUI
# ============================================================

class DatasetGUI:
    """Desktop controller for dataset creation, updating, and approximation."""

    def __init__(self, root):
        """Initialize application state, required directories, and GUI widgets."""
        self.root = root
        self.root.title("OpenGasGrid")
        self.root.geometry("900x700")
        self.root.resizable(True, True)

        # Application directory
        if getattr(sys, 'frozen', False):
            self.app_dir = os.path.dirname(sys.executable)
        else:
            self.app_dir = os.path.dirname(os.path.abspath(__file__))

        # Workflow parameters
        self.minimal_overlap    = tk.IntVar(value=10000)
        self.minimal_percentage = tk.IntVar(value=10)
        self.generate_plots     = tk.BooleanVar(value=True)
        self.match_gem          = tk.BooleanVar(value=True)
        self.match_osm          = tk.BooleanVar(value=True)
        self.match_inet         = tk.BooleanVar(value=True)
        self.match_france       = tk.BooleanVar(value=True)
        self.export_geojson     = tk.BooleanVar(value=True)
        self.export_csv         = tk.BooleanVar(value=False)
        self.export_project_name = tk.StringVar(value="OpenGasGrid")
        self.geojson_dir        = tk.StringVar(value=self.app_dir)
        self.is_running        = False

        self._ensure_directories()
        self._build_ui()

    # -------------------------------------------------------
    # Directory setup
    # -------------------------------------------------------
    def _ensure_directories(self):
        """Create the standard input, output, plot, and source directories."""
        for folder in [
            "input",
            os.path.join("input", "initial"),
            os.path.join("input", "initial", "raw_input"),
            os.path.join("input", "initial", "manual_input"),
            os.path.join("input", "initial", "topology"),
            os.path.join("input", "initial", "regions"),
            os.path.join("input", "initial", "prepared"),
            os.path.join("input", "update"),
            "output",
            "statistics",
            os.path.join("python", "matching"),
            os.path.join("python", "approximation"),
        ]:
            path = os.path.join(self.app_dir, folder)
            os.makedirs(path, exist_ok=True)

        # output/temporal is created only while a workflow runs. Remove work
        # directories left behind by an interrupted run, then the folder itself
        # when it is empty.
        temporal_root = os.path.join(self.app_dir, "output", "temporal")
        if os.path.isdir(temporal_root):
            for name in os.listdir(temporal_root):
                if name.startswith(".") and "_raw_work_" in name:
                    _remove_work_directory(os.path.join(temporal_root, name))
            _remove_empty_directory(temporal_root)

    # -------------------------------------------------------
    # Logging
    # -------------------------------------------------------
    def _log(self, message):
        """Thread-safe log output."""
        def _insert():
            ts = datetime.now().strftime("%H:%M:%S")
            self.log_text.config(state=tk.NORMAL)
            self.log_text.insert(tk.END, f"[{ts}] {message}\n")
            self.log_text.see(tk.END)
            self.log_text.config(state=tk.DISABLED)
        self.root.after(0, _insert)

    # -------------------------------------------------------
    # Simplified two-button GUI
    # -------------------------------------------------------
    def _build_ui(self):
        """Construct the workflow controls, progress bar, and console output area."""
        style = ttk.Style()
        style.configure("Start.TButton", font=("Arial", 12, "bold"))

        root_frame = ttk.Frame(self.root, padding=10)
        root_frame.pack(fill=tk.BOTH, expand=True)

        ttk.Label(root_frame, text="OpenGasGrid Workflow",
                  font=("Arial", 16, "bold")).pack(pady=(0, 15))

        btn_row = ttk.Frame(root_frame)
        btn_row.pack(fill=tk.X, pady=(0, 12))
        btn_row.columnconfigure(0, weight=1)
        btn_row.columnconfigure(1, weight=1)
        btn_row.columnconfigure(2, weight=1)
        btn_row.columnconfigure(3, weight=1)

        self.dataset_btn = ttk.Button(
            btn_row,
            text="Start Dataset Creation",
            command=self._start_dataset_creation,
            style="Start.TButton",
        )
        self.dataset_btn.grid(row=0, column=0, sticky=tk.EW, padx=(0, 8), ipady=8)

        self.approximation_btn = ttk.Button(
            btn_row,
            text="Start Approximation",
            command=self._start_approximation,
            style="Start.TButton",
        )
        self.approximation_btn.grid(row=0, column=1, sticky=tk.EW, padx=8, ipady=8)

        self.comparison_btn = ttk.Button(
            btn_row,
            text="Start Method Comparison",
            command=self._start_method_comparison,
            style="Start.TButton",
        )
        self.comparison_btn.grid(row=0, column=2, sticky=tk.EW, padx=8, ipady=8)

        self.update_btn = ttk.Button(
            btn_row,
            text="Update Dataset",
            command=self._start_dataset_update,
            style="Start.TButton",
        )
        self.update_btn.grid(row=0, column=3, sticky=tk.EW, padx=(8, 0), ipady=8)

        self.progress = ttk.Progressbar(root_frame, mode="indeterminate")
        self.progress.pack(fill=tk.X, pady=(0, 12))

        matching_options = ttk.LabelFrame(root_frame, text="Matching stages", padding=(10, 6))
        matching_options.pack(fill=tk.X, pady=(0, 12))
        for column, (label, variable) in enumerate((
            ("GEM", self.match_gem), ("OSM", self.match_osm),
            ("SciGRID_gas INET", self.match_inet),
            ("ODRÉ", self.match_france),
        )):
            ttk.Checkbutton(matching_options, text=label, variable=variable).grid(
                row=0, column=column, sticky=tk.W, padx=(0, 22))

        export_options = ttk.LabelFrame(root_frame, text="Export formats", padding=(10, 6))
        export_options.pack(fill=tk.X, pady=(0, 12))
        ttk.Label(export_options, text="Project folder name:").grid(
            row=0, column=0, sticky=tk.W, padx=(0, 8)
        )
        ttk.Entry(
            export_options, textvariable=self.export_project_name, width=32
        ).grid(row=0, column=1, sticky=tk.W, padx=(0, 24))
        ttk.Checkbutton(
            export_options, text="GeoJSON", variable=self.export_geojson
        ).grid(row=0, column=2, sticky=tk.W, padx=(0, 22))
        ttk.Checkbutton(
            export_options, text="CSV", variable=self.export_csv
        ).grid(row=0, column=3, sticky=tk.W)

        lf = ttk.LabelFrame(root_frame, text="Console Output", padding=10)
        lf.pack(fill=tk.BOTH, expand=True)

        self.log_text = scrolledtext.ScrolledText(
            lf,
            wrap=tk.WORD,
            font=("Consolas", 9),
            bg="#F8F9FA",
            fg="#212529",
            state=tk.DISABLED,
        )
        self.log_text.pack(fill=tk.BOTH, expand=True, pady=(0, 8))

        self.status_label = ttk.Label(lf, text="Ready",
                                      font=("Arial", 9), foreground="#28A745")
        self.status_label.pack(anchor=tk.E)

    def _set_running_controls(self, running, status_text, color):
        """Synchronize button states, progress animation, and status text."""
        self.is_running = running
        state = tk.DISABLED if running else tk.NORMAL
        self.dataset_btn.config(state=state)
        self.approximation_btn.config(state=state)
        self.comparison_btn.config(state=state)
        self.update_btn.config(state=state)
        self.status_label.config(text=status_text, foreground=color)
        if running:
            self.progress.start()
        else:
            self.progress.stop()

    def _show_dataset_statistics(self, statistics):
        """Display layer counts, pipeline lengths, and data-coverage statistics."""
        window = tk.Toplevel(self.root)
        window.title("Dataset creation summary")
        window.geometry("920x690")
        window.minsize(760, 560)
        window.transient(self.root)

        header = ttk.Frame(window, padding=(18, 16, 18, 8))
        header.pack(fill=tk.X)
        ttk.Label(
            header,
            text="Dataset successfully created",
            font=("Arial", 16, "bold"),
        ).pack(anchor=tk.W)
        ttk.Label(
            header,
            text="Layer inventory and pipeline data coverage",
            foreground="#555555",
        ).pack(anchor=tk.W, pady=(3, 0))

        notebook = ttk.Notebook(window)
        notebook.pack(fill=tk.BOTH, expand=True, padx=18, pady=8)

        layers_tab = ttk.Frame(notebook, padding=12)
        pipelines_tab = ttk.Frame(notebook, padding=12)
        notebook.add(layers_tab, text="Layers")
        notebook.add(pipelines_tab, text="Pipelines")

        # The layer tab provides a compact inventory of every generated layer.
        layer_tree = ttk.Treeview(
            layers_tab,
            columns=("layer", "count"),
            show="headings",
            height=max(6, len(statistics["layers"])),
        )
        layer_tree.heading("layer", text="Layer")
        layer_tree.heading("count", text="Elements")
        layer_tree.column("layer", anchor=tk.W, width=430)
        layer_tree.column("count", anchor=tk.E, width=160)
        for layer_name, count in statistics["layers"]:
            layer_tree.insert("", tk.END, values=(layer_name, f"{count:,}"))
        layer_tree.pack(fill=tk.BOTH, expand=True)

        pipelines = statistics["pipelines"]
        # The pipeline tab separates headline totals from detailed coverage rows.
        overview = ttk.LabelFrame(
            pipelines_tab, text="Pipeline network", padding=12
        )
        overview.pack(fill=tk.X, pady=(0, 10))
        ttk.Label(
            overview,
            text=f"{pipelines['count']:,}",
            font=("Arial", 18, "bold"),
        ).grid(row=0, column=0, sticky=tk.W, padx=(0, 55))
        ttk.Label(overview, text="Elements").grid(
            row=1, column=0, sticky=tk.W
        )
        ttk.Label(
            overview,
            text=f"{pipelines['length_km']:,.1f} km",
            font=("Arial", 18, "bold"),
        ).grid(row=0, column=1, sticky=tk.W)
        ttk.Label(overview, text="Total length").grid(
            row=1, column=1, sticky=tk.W
        )

        table = ttk.Treeview(
            pipelines_tab,
            columns=("category", "elements", "elements_pct", "length", "length_pct"),
            show="headings",
            height=11,
        )
        for column, title, width, anchor in (
            ("category", "Category", 270, tk.W),
            ("elements", "Elements", 110, tk.E),
            ("elements_pct", "Elements %", 110, tk.E),
            ("length", "Length (km)", 130, tk.E),
            ("length_pct", "Length %", 105, tk.E),
        ):
            table.heading(column, text=title)
            table.column(column, width=width, anchor=anchor)

        def insert_group(label):
            """Insert a visual section heading into the pipeline statistics table."""
            table.insert("", tk.END, values=(label, "", "", "", ""),
                         tags=("group",))

        def insert_row(label, values, percentages=True):
            """Insert counts and lengths with percentages relative to network totals."""
            table.insert(
                "", tk.END,
                values=(
                    label,
                    f"{values['count']:,}",
                    (
                        f"{values.get('count_pct', percentage(values['count'], pipelines['count'])):.1f}%"
                        if percentages else ""
                    ),
                    f"{values['length_km']:,.1f}",
                    (
                        f"{values.get('length_pct', percentage(values['length_km'], pipelines['length_km'])):.1f}%"
                        if percentages else ""
                    ),
                ),
            )

        insert_group("SIZE CLASSES")
        for size_name in ("S", "M", "L"):
            insert_row(f"Size {size_name}", pipelines["sizes"][size_name])
        insert_group("ATTRIBUTE COVERAGE")
        insert_row("diameter available", pipelines["attributes"]["diameter"])
        insert_row("pressure_upper available", pipelines["attributes"]["pressure_upper"])
        insert_row("pressure_lower available", pipelines["attributes"]["pressure_lower"])
        insert_group("DATA PROVIDERS")
        for provider in ("GEM", "OSM", "INET", "ODRÉ"):
            insert_row(f"Data received from {provider}", pipelines["providers"][provider])
        table.tag_configure(
            "group", background="#E9ECEF", foreground="#212529",
            font=("Arial", 9, "bold"),
        )
        table.pack(fill=tk.BOTH, expand=True)

        footer = ttk.Frame(window, padding=(18, 8, 18, 16))
        footer.pack(fill=tk.X)
        ttk.Button(footer, text="Close", command=window.destroy).pack(
            side=tk.RIGHT
        )
        window.grab_set()

    def _show_approximation_metrics(self, metrics):
        """Display the four principal approximation quality metrics."""
        window = tk.Toplevel(self.root)
        window.title("Approximation summary")
        window.geometry("760x330")
        window.resizable(False, False)
        window.transient(self.root)

        ttk.Label(
            window,
            text="Approximation successfully completed",
            font=("Arial", 16, "bold"),
        ).pack(anchor=tk.W, padx=20, pady=(18, 2))
        ttk.Label(
            window,
            text=metrics["method"],
            foreground="#555555",
        ).pack(anchor=tk.W, padx=20, pady=(0, 16))

        cards = ttk.Frame(window, padding=(20, 0))
        cards.pack(fill=tk.BOTH, expand=True)
        values = (
            ("MAE", f"{metrics['MAE']:.2f} mm"),
            ("MAPE", f"{metrics['MAPE']:.2f}%"),
            ("R²", f"{metrics['R2']:.3f}"),
            (
                "Accuracy",
                f"{(metrics['Accuracy'] * 100.0 if metrics['Accuracy'] <= 1.0 else metrics['Accuracy']):.2f}%",
            ),
        )
        for index, (label, value) in enumerate(values):
            cards.columnconfigure(index, weight=1, uniform="metric")
            card = ttk.LabelFrame(cards, text=label, padding=(15, 18))
            card.grid(row=0, column=index, sticky=tk.NSEW, padx=5)
            ttk.Label(
                card, text=value, font=("Arial", 16, "bold")
            ).pack()

        footer = ttk.Frame(window, padding=20)
        footer.pack(fill=tk.X)
        ttk.Button(footer, text="Close", command=window.destroy).pack(
            side=tk.RIGHT
        )
        window.grab_set()

    def _start_dataset_creation(self):
        """Validate inputs and launch dataset creation in a background thread."""
        if self.is_running:
            return
        if not self._validate():
            return
        if not messagebox.askyesno("Confirm", "Start dataset creation now?"):
            return

        self._set_running_controls(True, "Dataset creation running...", "#D08000")
        t = threading.Thread(target=self._workflow_thread, daemon=True)
        t.start()

    def _validate(self):
        """Verify the project directory and mandatory initial GeoJSON inputs."""
        base = self.geojson_dir.get()

        if not self.export_geojson.get() and not self.export_csv.get():
            messagebox.showerror(
                "Error", "Select at least one export format: GeoJSON or CSV."
            )
            return False
        try:
            _safe_project_name(self.export_project_name.get())
        except ValueError as exc:
            messagebox.showerror("Error", str(exc))
            return False

        if not os.path.isdir(base):
            messagebox.showerror("Error", f"Directory not found:\n{base}")
            return False

        input_dir = os.path.join(base, "input", "initial")
        required_inputs = [
            os.path.join(input_dir, "topology", "pipelines.geojson"),
            os.path.join(input_dir, "topology", "nodes.geojson"),
        ]
        if self.match_france.get():
            required_inputs.append(
                os.path.join(base, "python", "matching", "france_size_transfer.py"))
        missing = [p for p in required_inputs if not os.path.exists(p)]

        # Source inputs: raw file in input/initial/raw_input or prepared file.
        from python.matching.input_preparation import RAW_DIR_NAME, has_input
        sources = ["gem_lngs", "gem_productions", "powerplants"]
        if self.match_gem.get():
            sources.append("gem_pipelines")
        if self.match_osm.get():
            sources.append("osm")
        if self.match_france.get():
            sources.append("france")
        try:
            missing += [
                f"{source} (raw file in input/initial/{RAW_DIR_NAME} or prepared file in input/initial/prepared)"
                for source in sources if not has_input(input_dir, source)
            ]
        except ValueError as exc:
            messagebox.showerror("Error", str(exc))
            return False
        if missing:
            messagebox.showerror(
                "Error",
                "Missing required input files:\n" + "\n".join(missing),
            )
            return False

        return True

    def _start_approximation(self):
        """Validate matching output and launch the approximation workflow."""
        if self.is_running:
            return

        base = self.geojson_dir.get()
        output_root = os.path.join(base, "output")
        try:
            project_name, raw_geo_dir, raw_csv_dir = _find_raw_project(
                output_root, self.export_project_name.get()
            )
        except (ValueError, FileNotFoundError) as exc:
            messagebox.showerror("Error", str(exc))
            return
        matching_dir = raw_geo_dir
        temporary_input = None
        if matching_dir is None and raw_csv_dir is not None:
            try:
                temporary_input = _materialize_csv_project(raw_csv_dir)
                matching_dir = temporary_input
            except (OSError, ValueError) as exc:
                messagebox.showerror("Error", str(exc))
                return
        approximation_output_dir, approximation_csv_dir = _project_paths(
            output_root, project_name, "approximated"
        )
        source = os.path.join(matching_dir, "pipelines.geojson")
        approx_dir = os.path.join(base, "python", "approximation")
        main_py = os.path.join(approx_dir, "main.py")

        if not os.path.isfile(source):
            if temporary_input and os.path.isdir(temporary_input):
                shutil.rmtree(temporary_input)
            messagebox.showerror(
                "Error",
                "Dataset output not found:\n"
                f"{source}\n\nRun Start Dataset Creation first.",
            )
            return
        if not os.path.isfile(main_py):
            if temporary_input and os.path.isdir(temporary_input):
                shutil.rmtree(temporary_input)
            messagebox.showerror("Error", f"Approximation entry point not found:\n{main_py}")
            return
        if not messagebox.askyesno(
            "Confirm", f"Start approximation with raw project '{project_name}'?"
        ):
            if temporary_input and os.path.isdir(temporary_input):
                shutil.rmtree(temporary_input)
            return

        self._set_running_controls(True, "Approximation running...", "#D08000")
        t = threading.Thread(
            target=self._approximation_thread,
            args=(matching_dir, approximation_output_dir, approximation_csv_dir,
                  approx_dir, project_name, raw_geo_dir is not None,
                  raw_csv_dir is not None, temporary_input),
            daemon=True,
        )
        t.start()

    def _start_method_comparison(self):
        """Validate matching output and launch evaluation of all configured methods."""
        if self.is_running:
            return

        base = self.geojson_dir.get()
        output_root = os.path.join(base, "output")
        try:
            project_name, raw_geo_dir, raw_csv_dir = _find_raw_project(
                output_root, self.export_project_name.get()
            )
        except (ValueError, FileNotFoundError) as exc:
            messagebox.showerror("Error", str(exc))
            return
        temporary_input = None
        matching_dir = raw_geo_dir
        if matching_dir is None and raw_csv_dir is not None:
            try:
                temporary_input = _materialize_csv_project(raw_csv_dir)
                matching_dir = temporary_input
            except (OSError, ValueError) as exc:
                messagebox.showerror("Error", str(exc))
                return
        source = os.path.join(matching_dir, "pipelines.geojson")
        approx_dir = os.path.join(base, "python", "approximation")
        main_py = os.path.join(approx_dir, "main.py")

        if not os.path.isfile(source):
            if temporary_input and os.path.isdir(temporary_input):
                shutil.rmtree(temporary_input)
            messagebox.showerror(
                "Error",
                "Dataset output not found:\n"
                f"{source}\n\nRun Start Dataset Creation first.",
            )
            return
        if not os.path.isfile(main_py):
            if temporary_input and os.path.isdir(temporary_input):
                shutil.rmtree(temporary_input)
            messagebox.showerror(
                "Error", f"Approximation entry point not found:\n{main_py}"
            )
            return
        if not messagebox.askyesno(
            "Confirm",
            "Evaluate all configured approximation methods now?\n\n"
            "The comparison uses the cross-validation modes configured in "
            "python/approximation/config.py and can take a long time.",
        ):
            if temporary_input and os.path.isdir(temporary_input):
                shutil.rmtree(temporary_input)
            return

        self._set_running_controls(True, "Method comparison running...", "#D08000")
        threading.Thread(
            target=self._method_comparison_thread,
            args=(matching_dir, approx_dir, project_name, temporary_input),
            daemon=True,
        ).start()

    def _start_dataset_update(self):
        """Select and validate an update project before starting its workflow."""
        if self.is_running:
            return
        if not self.export_geojson.get() and not self.export_csv.get():
            messagebox.showerror(
                "Error", "Select at least one export format: GeoJSON or CSV."
            )
            return
        base = self.geojson_dir.get()
        update_root = os.path.join(base, "input", "update")
        project_dir = filedialog.askdirectory(
            title="Select update project folder",
            initialdir=update_root if os.path.isdir(update_root) else base,
        )
        if not project_dir:
            return
        temporary_input = None
        required = ["pipelines.geojson", "nodes.geojson", "compressorstations.geojson"]
        missing = [name for name in required if not os.path.isfile(os.path.join(project_dir, name))]
        if missing and any(name.lower().endswith(".csv") for name in os.listdir(project_dir)):
            try:
                temporary_input = _materialize_csv_project(project_dir)
                project_dir = temporary_input
                missing = [name for name in required if not os.path.isfile(os.path.join(project_dir, name))]
            except (OSError, ValueError) as exc:
                messagebox.showerror("Error", str(exc))
                return
        if missing:
            if temporary_input:
                shutil.rmtree(temporary_input)
            messagebox.showerror(
                "Error",
                "Selected update project is missing:\n" + "\n".join(missing),
            )
            return
        update_choice = messagebox.askyesnocancel(
            "Select update workflow",
            "Choose the update variant:\n\n"
            "Yes: Re-match with GEM/OSM and then re-approximate\n"
            "No: Re-approximate only (skip matching)\n"
            "Cancel: Do not start\n\n"
            "Existing IDs and attributes with higher or unknown source priority "
            "are preserved.",
        )
        if update_choice is None:
            if temporary_input:
                shutil.rmtree(temporary_input)
            return
        update_mode = (
            "rematch-approximate" if update_choice else "approximate-only"
        )
        project_name = _safe_project_name(self.export_project_name.get())
        self._set_running_controls(True, "Dataset update running...", "#D08000")
        threading.Thread(
            target=self._dataset_update_thread,
            args=(project_dir, project_name, self.export_geojson.get(),
                  self.export_csv.get(), update_mode, temporary_input),
            daemon=True,
        ).start()

    def _dataset_update_thread(self, project_dir, project_name, export_geojson,
                               export_csv, update_mode,
                               temporary_input=None):
        """Run dataset updating as a subprocess and forward its output to the GUI."""
        process = None
        try:
            script = os.path.join(
                self.geojson_dir.get(), "python", "matching", "update_dataset.py"
            )
            python_exe = _select_python_executable()
            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            env["PYTHONIOENCODING"] = "utf-8"
            env["PYTHONUTF8"] = "1"
            _add_conda_dll_paths(env, python_exe)
            self._log("=== Dataset update started ===")
            self._log(f"Project: {project_dir}")
            self._log(f"Mode: {update_mode}")
            self._log("ID protection enabled for all layers.")
            output_root = os.path.join(self.geojson_dir.get(), "output")
            raw_geo, raw_csv = _project_paths(output_root, project_name, "raw")
            approx_geo, approx_csv = _project_paths(output_root, project_name, "approximated")
            temporal = tempfile.mkdtemp(prefix=f".{project_name}_update_", dir=output_root)
            process = subprocess.Popen(
                [python_exe, "-u", script, project_dir,
                 "--matching-output", raw_geo,
                 "--approximation-output", approx_geo,
                 "--temporal-dir", temporal,
                 "--mode", update_mode],
                cwd=self.geojson_dir.get(),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
            )
            self.current_process = process
            for line in iter(process.stdout.readline, ""):
                if line:
                    self._log(line.rstrip())
            return_code = process.wait()
            if return_code:
                raise RuntimeError(f"Dataset update failed with exit code {return_code}.")
            for label, geo_dir, csv_dir in (
                ("raw", raw_geo, raw_csv),
                ("approximated", approx_geo, approx_csv),
            ):
                sanitized, csv_count, _ = _publish_project_formats(
                    geo_dir, csv_dir, export_geojson, export_csv
                )
                self._log(f"{label}: sanitized {sanitized} feature(s), exported {csv_count} CSV layer(s).")
            self._log("=== Dataset update completed successfully! ===")
            self.root.after(0, lambda: self._set_running_controls(
                False, "Dataset update completed", "#28A745"))
            self.root.after(0, lambda: messagebox.showinfo(
                "Success",
                f"Dataset update completed.\n\nProjects: {project_name}_raw and "
                f"{project_name}_approximated (plus _csv folders when selected).",
            ))
        except Exception as exc:
            self._log(f"ERROR: {exc}")
            self.root.after(0, lambda: self._set_running_controls(
                False, "Dataset update failed", "#C00000"))
            self.root.after(0, lambda error=exc: messagebox.showerror(
                "Error", f"Dataset update failed:\n\n{error}"))
        finally:
            if process is not None and process.poll() is None:
                process.terminate()
            self.current_process = None
            if temporary_input and os.path.isdir(temporary_input):
                shutil.rmtree(temporary_input)
            if 'temporal' in locals() and os.path.isdir(temporal):
                shutil.rmtree(temporal)

    def _workflow_thread(self):
        """Execute dataset construction and show the resulting statistics dialog."""
        base = self.geojson_dir.get()
        export_geojson = self.export_geojson.get()
        export_csv = self.export_csv.get()
        project_name = _safe_project_name(self.export_project_name.get())
        output_root = os.path.join(base, "output")
        temporal_root = os.path.join(output_root, "temporal")
        os.makedirs(temporal_root, exist_ok=True)
        raw_geo_dir, raw_csv_dir = _project_paths(output_root, project_name, "raw")
        temporal_dir = tempfile.mkdtemp(prefix=f".{project_name}_raw_work_", dir=temporal_root)
        try:
            self._log("=== Dataset creation started ===")
            self._log(f"Directory : {base}")
            self._log(f"Project   : {project_name}")
            if os.path.isdir(raw_geo_dir):
                shutil.rmtree(raw_geo_dir)

            engine = WorkflowEngine(
                base_dir=base,
                minimal_overlap=10000,
                minimal_percentage=10,
                log_callback=self._log,
                cancel_fn=lambda: False,
                generate_plots=False,
                matching_steps={
                    "GEM": self.match_gem.get(),
                    "OSM": self.match_osm.get(),
                    "INET": self.match_inet.get(),
                    "FRANCE": self.match_france.get(),
                },
                output_dir=raw_geo_dir,
                temporal_dir=temporal_dir,
            )
            engine.run()

            statistics = collect_dataset_statistics(raw_geo_dir)
            sanitized, csv_count, csv_config = _publish_project_formats(
                raw_geo_dir, raw_csv_dir, export_geojson, export_csv
            )
            self._log(
                f"Export complete: sanitized {sanitized} feature(s); "
                f"{csv_count} CSV layer(s) written"
                + (f" with {csv_config}." if csv_config else ".")
            )
            self._log("=== Dataset creation completed successfully! ===")
            self.root.after(0, lambda: self.status_label.config(
                text="Dataset creation completed", foreground="#28A745"))
            self.root.after(
                0,
                lambda result=statistics: self._show_dataset_statistics(result),
            )

        except Exception as exc:
            import traceback
            self._log(f"ERROR: {exc}")
            self._log(traceback.format_exc())
            self.root.after(0, lambda: self.status_label.config(
                text="Error", foreground="#DC3545"))
            self.root.after(0, lambda error=exc: messagebox.showerror(
                "Error", f"Dataset creation failed:\n\n{error}"))

        finally:
            if _remove_work_directory(temporal_dir):
                self._log("Temporary workflow files removed.")
            else:
                self._log(
                    "WARNING: Temporary workflow files are still locked and "
                    "will be removed the next time the application starts."
                )
            _remove_empty_directory(temporal_root)
            self.root.after(0, self._reset_controls)

    def _method_comparison_thread(
        self, matching_dir, approx_dir, project_name, temporary_input=None
    ):
        """Run all configured methods without full-network prediction or pressure output."""
        process = None
        try:
            self._log("=== Method comparison started ===")
            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            env["PYTHONIOENCODING"] = "utf-8"
            env["PYTHONUTF8"] = "1"
            env["DATASET_MATCHING_DIR"] = matching_dir
            comparison_dir = os.path.join(
                self.geojson_dir.get(), "statistics", project_name,
                "Method_Comparison",
            )
            env["DATASET_APPROXIMATION_STATS_DIR"] = comparison_dir
            python_exe = _select_python_executable()
            _add_conda_dll_paths(env, python_exe)
            self._log("Running all configured methods via main.py --comparison-only...")
            process = subprocess.Popen(
                [python_exe, "-u", "main.py", "--comparison-only"],
                cwd=approx_dir,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=env,
            )
            self.current_process = process

            for line in process.stdout:
                if line and not _is_noisy_approximation_line(line.rstrip()):
                    self._log(line.rstrip())

            return_code = process.wait()
            if return_code:
                raise RuntimeError(
                    f"Method comparison failed with exit code {return_code}."
                )
            self._log("=== Method comparison completed successfully! ===")
            self.root.after(
                0,
                lambda: self.status_label.config(
                    text="Method comparison completed", foreground="#28A745"
                ),
            )
            self.root.after(
                0,
                lambda: messagebox.showinfo(
                    "Success",
                    "Method comparison completed.\n\n"
                    f"Outputs: {comparison_dir}",
                ),
            )
        except Exception as exc:
            import traceback

            self._log(f"ERROR: {exc}")
            self._log(traceback.format_exc())
            self.root.after(
                0,
                lambda error=exc: messagebox.showerror(
                    "Error", f"Method comparison failed:\n\n{error}"
                ),
            )
        finally:
            if process is not None and process.poll() is None:
                process.terminate()
            self.current_process = None
            if temporary_input and os.path.isdir(temporary_input):
                shutil.rmtree(temporary_input)
            self.root.after(0, self._reset_controls)

    def _approximation_thread(self, matching_dir, approximation_output_dir,
                              approximation_csv_dir, approx_dir, project_name,
                              source_has_geojson, source_has_csv,
                              temporary_input=None):
        """Prepare approximation inputs, run the model, and display its metrics."""
        process = None
        export_geojson = source_has_geojson
        export_csv = source_has_csv
        try:
            if os.path.isdir(approximation_output_dir):
                shutil.rmtree(approximation_output_dir)
            os.makedirs(approximation_output_dir, exist_ok=True)
            self._log("=== Approximation started ===")
            self._log(f"Preparing {project_name}_approximated from {project_name}_raw...")
            for filename in [
                "compressorlines.geojson",
                "compressorstations.geojson",
                "lngs.geojson",
                "nodes.geojson",
                "pipelines.geojson",
                "powerplants.geojson",
                "productions.geojson",
                "storages.geojson",
                "shortpipes.geojson",
                "controlvalves.geojson",
            ]:
                src = os.path.join(matching_dir, filename)
                if os.path.isfile(src):
                    shutil.copy2(src, os.path.join(approximation_output_dir, filename))
            self._log("Approximation base files prepared.")
            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            env["PYTHONIOENCODING"] = "utf-8"
            env["PYTHONUTF8"] = "1"
            env["PYTHONWARNINGS"] = (
                "ignore:`sklearn.utils.parallel.delayed` should be used with:UserWarning"
            )
            env["DATASET_MATCHING_DIR"] = matching_dir
            env["DATASET_APPROXIMATION_DIR"] = approximation_output_dir
            env["DATASET_APPROXIMATION_STATS_DIR"] = os.path.join(
                self.geojson_dir.get(), "statistics", project_name
            )
            python_exe = _select_python_executable()
            _add_conda_dll_paths(env, python_exe)
            self._log("Running production approximation: ExtraTrees Classifier + FE only...")
            self._log(f"Python executable: {python_exe}")
            process = subprocess.Popen(
                [python_exe, "-u", "main.py"],
                cwd=approx_dir,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=env,
            )
            self.current_process = process

            for line in process.stdout:
                if line:
                    line = line.rstrip()
                    if not _is_noisy_approximation_line(line):
                        self._log(line)

            return_code = process.wait()
            if return_code != 0:
                raise RuntimeError(f"Approximation failed with exit code {return_code}.")

            config_path, configured_layers = _generate_dataset_config(
                approximation_output_dir
            )
            self._log(
                f"Dataset config generated for {configured_layers} layer(s): "
                f"{config_path}"
            )

            sanitized, csv_count, csv_config = _publish_project_formats(
                approximation_output_dir, approximation_csv_dir,
                export_geojson, export_csv
            )
            self._log(
                f"Export complete: sanitized {sanitized} feature(s); "
                f"{csv_count} CSV layer(s) written"
                + (f" with {csv_config}." if csv_config else ".")
            )

            statistics_dir = os.path.join(
                self.geojson_dir.get(), "statistics", project_name
            )
            statistics_path = os.path.join(
                statistics_dir, "Dataset_Statistics.xlsx"
            )
            os.makedirs(statistics_dir, exist_ok=True)
            if not os.path.isfile(statistics_path):
                write_dataset_statistics(matching_dir, statistics_path)
            update_dataset_availability_statistics(
                statistics_path, approximation_output_dir
            )
            self._log(
                "Availability statistics updated from approximated pipelines: "
                f"{statistics_path}"
            )
            write_network_statistics(
                approximation_output_dir,
                os.path.join(self.geojson_dir.get(), "input", "initial"),
                statistics_dir,
                log=self._log,
            )

            metrics = read_approximation_metrics(
                self.geojson_dir.get(), project_name
            )
            self._log("=== Approximation completed successfully! ===")
            self.root.after(0, lambda: self.status_label.config(
                text="Approximation completed", foreground="#28A745"))
            self.root.after(
                0,
                lambda result=metrics: self._show_approximation_metrics(result),
            )

        except Exception as exc:
            import traceback
            self._log(f"ERROR: {exc}")
            self._log(traceback.format_exc())
            self.root.after(0, lambda: self.status_label.config(
                text="Error", foreground="#DC3545"))
            self.root.after(0, lambda error=exc: messagebox.showerror(
                "Error", f"Approximation failed:\n\n{error}"))

        finally:
            if process is not None and process.poll() is None:
                process.terminate()
            self.current_process = None
            if temporary_input and os.path.isdir(temporary_input):
                shutil.rmtree(temporary_input)
            self.root.after(0, self._reset_controls)

    def _reset_controls(self):
        """Return all controls to their idle state after a background task."""
        self.is_running = False
        self.dataset_btn.config(state=tk.NORMAL)
        self.approximation_btn.config(state=tk.NORMAL)
        self.comparison_btn.config(state=tk.NORMAL)
        self.update_btn.config(state=tk.NORMAL)
        self.progress.stop()

    def on_closing(self):
        """Confirm shutdown during active work and terminate child processes safely."""
        if self.is_running:
            if not messagebox.askyesno("Confirm", "A workflow is running. Close anyway?"):
                return
            process = getattr(self, "current_process", None)
            if process is not None and process.poll() is None:
                process.terminate()
        self.is_running = False
        self.root.destroy()


# ============================================================
# ENTRY POINT
# ============================================================

def main():
    """Run the module's command-line entry point."""
    root = tk.Tk()
    app = DatasetGUI(root)
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    root.mainloop()


if __name__ == "__main__":
    main()
