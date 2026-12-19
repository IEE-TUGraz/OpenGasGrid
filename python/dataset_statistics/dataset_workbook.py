# =============================================================================
# OpenGasGrid RESEARCH SOFTWARE - MODULE INFORMATION
# File: dataset_workbook.py
# Module role: Dataset_Statistics.xlsx: dataset overview and matching sheets after
#   dataset creation, availability after approximation, and the feature
#   weights of the production diameter model.
# Top-level functions: write_dataset_statistics, update_dataset_availability_statistics,
#                      write_feature_statistics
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
"""Write and update ``Dataset_Statistics.xlsx``.

The workbook is built in three steps:

1. ``write_dataset_statistics`` creates it after dataset creation (sheets
   Dataset Overview, Matching Statistics, Matching_Detailed, Final Matching
   Count and Final Matching Length).
2. ``write_feature_statistics`` adds the Approximation Features sheet during
   the diameter approximation.
3. ``update_dataset_availability_statistics`` fills the diameter and pressure
   availability of the Matching Statistics sheet from the approximated
   pipelines.
"""

import json
import math
import os
from pathlib import Path

from .common import (
    DIAMETER_AVAILABLE_SOURCES,
    PRESSURE_AVAILABLE_SOURCES,
    percentage,
    pipeline_length_km,
    published_provenance,
    reported_pipeline_length_km,
)
from .feature_descriptions import describe_feature


FINAL_MATCHING_DIAMETER_SOURCES = (
    "GEM",
    "OSM",
    "INET",
    "ODRÉ",
    "Pipeline Research",
)


def _write_final_matching_diameter_sheets(workbook, edge_features, header_fill):
    """Add per-country diameter-source counts and lengths of the matched pipelines.

    Rows are ``country_start`` values; columns are the ``diameter_provenance``
    of pipelines with a diameter, plus pipelines without a diameter.
    """
    from openpyxl.styles import Font

    no_diameter = "No diameter"
    counts = {}
    lengths = {}
    sources = list(FINAL_MATCHING_DIAMETER_SOURCES)
    for feature in edge_features:
        props = feature.get("properties") or {}
        country = str(props.get("country_start") or "").strip() or "N.A"
        diameter = props.get("diameter")
        if diameter is None or str(diameter).strip() == "":
            source = no_diameter
        else:
            source = published_provenance(props.get("diameter_provenance")) or "Unknown"
            if source not in sources:
                sources.append(source)
        key = (country, source)
        counts[key] = counts.get(key, 0) + 1
        lengths[key] = lengths.get(key, 0.0) + reported_pipeline_length_km(feature)
    sources.append(no_diameter)

    countries = sorted(
        {country for country, _ in counts},
        key=lambda country: (
            -sum(counts.get((country, source), 0) for source in sources),
            country,
        ),
    )
    columns = (
        ["country_start"] + sources
        + ["With diameter", "Total", "Share with diameter (%)"]
    )

    for sheet_name, values, digits in (
        ("Final Matching Count", counts, None),
        ("Final Matching Length", lengths, 1),
    ):
        sheet = workbook.create_sheet(sheet_name)
        sheet.append(columns)
        for cell in sheet[1]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = header_fill
        totals = [0] * len(sources)
        for country in countries + ["All countries"]:
            if country == "All countries":
                row_values = totals
            else:
                row_values = [values.get((country, source), 0) for source in sources]
                totals = [a + b for a, b in zip(totals, row_values)]
            with_diameter = sum(row_values[:-1])
            total = with_diameter + row_values[-1]
            row = row_values + [with_diameter, total]
            if digits is not None:
                row = [round(value, digits) for value in row]
            sheet.append(
                [country] + row + [round(percentage(with_diameter, total), 1)]
            )
        for cell in sheet[sheet.max_row]:
            cell.font = Font(bold=True)
        sheet.freeze_panes = "B2"
        sheet.auto_filter.ref = f"A1:{sheet.cell(1, len(columns)).column_letter}{sheet.max_row - 1}"
        sheet.column_dimensions["A"].width = 22
        for index in range(2, len(columns) + 1):
            sheet.column_dimensions[sheet.cell(1, index).column_letter].width = 20


def write_dataset_statistics(dataset_dir, output_path, diagnostics_paths=None):
    """Write dataset summaries and per-pipeline matching provenance."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    dataset_dir = os.path.abspath(dataset_dir)
    layers = []
    edge_features = []
    for filename in sorted(os.listdir(dataset_dir)):
        if not filename.lower().endswith(".geojson"):
            continue
        path = os.path.join(dataset_dir, filename)
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
        features = data.get("features", [])
        geometry_types = {
            str((feature.get("geometry") or {}).get("type") or "").lower()
            for feature in features
        }
        is_line = bool(geometry_types.intersection({"linestring", "multilinestring"}))
        is_pipeline_layer = filename.lower() == "pipelines.geojson"
        length_for_layer = (
            reported_pipeline_length_km if is_pipeline_layer else pipeline_length_km
        )
        total_length = (
            sum(length_for_layer(feature) for feature in features) if is_line else None
        )
        layers.append((filename, "Line" if is_line else "Point/Node", len(features), total_length))
        if is_pipeline_layer:
            edge_features.extend(features)

    total_edges = len(edge_features)
    total_edge_length = sum(
        reported_pipeline_length_km(feature) for feature in edge_features
    )

    workbook = Workbook()
    overview = workbook.active
    overview.title = "Dataset Overview"
    matching = workbook.create_sheet("Matching Statistics")
    detailed = workbook.create_sheet("Matching_Detailed")
    title_fill = PatternFill("solid", fgColor="1F4E78")
    section_fill = PatternFill("solid", fgColor="D9EAF7")
    header_fill = PatternFill("solid", fgColor="5B9BD5")

    def title(sheet, row, text):
        sheet.cell(row, 1, text)
        sheet.cell(row, 1).font = Font(bold=True, color="FFFFFF", size=14)
        sheet.cell(row, 1).fill = title_fill
        sheet.merge_cells(start_row=row, start_column=1, end_row=row, end_column=7)

    def section(sheet, row, text):
        sheet.cell(row, 1, text)
        sheet.cell(row, 1).font = Font(bold=True, size=12)
        sheet.cell(row, 1).fill = section_fill
        sheet.merge_cells(start_row=row, start_column=1, end_row=row, end_column=7)

    def headers(sheet, row, values):
        for column, value in enumerate(values, start=1):
            cell = sheet.cell(row, column, value)
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = header_fill
            cell.alignment = Alignment(horizontal="center")

    title(overview, 1, "Dataset Overview")
    section(overview, 3, "Element Count and Length per Layer")
    headers(overview, 4, ["Layer", "Layer Class", "Element Count", "Total Length (km)"])
    row = 5
    for filename, layer_class, count, length in layers:
        overview.append([filename, layer_class, count, round(length, 2) if length is not None else None])
        row += 1
    overview.append(["TOTAL", "", sum(item[2] for item in layers),
                     round(sum(item[3] or 0 for item in layers), 2)])
    row += 2

    section(overview, row, "Pipeline Size Classes")
    row += 1
    headers(overview, row, [
        "Size Class", "Element Count", "Element Share (%)",
        "Total Length (km)", "Length Share (%)",
    ])
    row += 1
    for size in ("S", "M", "L", "Unknown"):
        selected = []
        for feature in edge_features:
            raw_size = str((feature.get("properties") or {}).get("size") or "").strip().upper()
            if raw_size == size or (size == "Unknown" and raw_size not in {"S", "M", "L"}):
                selected.append(feature)
        length = sum(reported_pipeline_length_km(feature) for feature in selected)
        overview.append([
            size, len(selected), round(percentage(len(selected), total_edges), 2),
            round(length, 2), round(percentage(length, total_edge_length), 2),
        ])
        row += 1
    overview.append(["TOTAL", total_edges, 100.0 if total_edges else 0.0,
                     round(total_edge_length, 2), 100.0 if total_edge_length else 0.0])

    provenance_categories = (
        "GEM",
        "OSM",
        "INET",
        "Pipeline Research",
    )

    def element_provenance(feature):
        props = feature.get("properties") or {}
        return published_provenance(props.get("element_provenance"))

    title(matching, 1, "Matching Statistics")
    section(matching, 3, "Matching by Source")
    headers(matching, 4, [
        "Category", "Element Count", "Element Share (%)",
        "Total Length (km)", "Length Share (%)",
    ])
    matched_indices = set()
    row = 5
    for provider in provenance_categories:
        selected_indices = {
            index for index, feature in enumerate(edge_features)
            if element_provenance(feature) == provider
        }
        matched_indices.update(selected_indices)
        selected = [edge_features[index] for index in sorted(selected_indices)]
        length = sum(reported_pipeline_length_km(feature) for feature in selected)
        matching.append([
            f"Matched with {provider}", len(selected),
            round(percentage(len(selected), total_edges), 2), round(length, 2),
            round(percentage(length, total_edge_length), 2),
        ])
        row += 1
    unmatched = [
        feature for index, feature in enumerate(edge_features)
        if index not in matched_indices
    ]
    unmatched_length = sum(reported_pipeline_length_km(feature) for feature in unmatched)
    matching.append([
        "Not matched with the above", len(unmatched),
        round(percentage(len(unmatched), total_edges), 2), round(unmatched_length, 2),
        round(percentage(unmatched_length, total_edge_length), 2),
    ])
    row += 2

    for label in ("Diameter Availability", "Pressure Availability"):
        section(matching, row, label)
        row += 1
        headers(matching, row, [
            "Status", "Element Count", "Element Share (%)",
            "Total Length (km)", "Length Share (%)",
        ])
        row += 1
        for status in ("Available", "Missing"):
            matching.append([
                status,
                "Awaiting approximation" if status == "Available" else None,
                None,
                None,
                None,
            ])
            row += 1
        matching.append(["TOTAL", None, None, None, None])
        row += 2

    section(matching, row, "Similarity Score Weights")
    row += 1
    headers(matching, row, ["Component", "Weight (%)", "Weighted Contribution"])
    row += 1
    for component, weight in (
        ("Bearing Similarity", 20.0),
        ("Length Similarity", 15.0),
        ("Shape Similarity", 50.0),
        ("Snap Similarity", 15.0),
    ):
        matching.append([component, weight, f"{weight / 100:.2f} × component similarity"])
        row += 1
    matching.append(["TOTAL", 100.0, "Sum = Similarity Score"])

    detailed_headers = [
        "Pipeline ID", "Country Start", "Country End", "Matched Source",
        "Bearing Similarity", "Bearing Weighted Contribution",
        "Length Similarity", "Length Weighted Contribution",
        "Shape Similarity", "Shape Weighted Contribution",
        "Snap Similarity", "Snap Weighted Contribution", "Similarity Score",
        "Transferred Attributes", "Source Feature Index", "Source Segment Index",
        "Bearing Difference (deg)", "Length Ratio", "Shape Relative",
        "Snap Relative", "Shape Distance (km)", "Snap Distance (km)",
        "Matched Path (km)", "Effective Shape Limit (km)",
        "Effective Snap Limit (km)", "Size Violations",
    ]
    detailed.append(detailed_headers)
    for cell in detailed[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = header_fill
        cell.alignment = Alignment(horizontal="center", vertical="center")

    source_specs = {
        "GEM": ("gem_feature_index", "gem_segment_index"),
        "OSM": ("osm_feature_index", "osm_segment_index"),
        "INET": ("inet_feature_index", "inet_segment_index"),
    }
    for source, diagnostics_path in (diagnostics_paths or {}).items():
        if source not in source_specs or not diagnostics_path or not os.path.isfile(diagnostics_path):
            continue
        with open(diagnostics_path, encoding="utf-8") as handle:
            diagnostics = json.load(handle).get("features", [])
        feature_key, segment_key = source_specs[source]
        for diagnostic in diagnostics:
            props = diagnostic.get("properties") or {}
            transferred = props.get("transferred_attributes") or {}
            # ``entsog_feat_idxs`` contains every final-network edge covered by
            # the accepted route. ``Transferred Attributes`` remains empty
            # when a valid geometric match did not change that edge.
            for raw_index in props.get("entsog_feat_idxs") or []:
                try:
                    pipeline_index = int(raw_index)
                    pipeline = edge_features[pipeline_index]
                except (TypeError, ValueError, IndexError):
                    continue
                pipeline_props = pipeline.get("properties") or {}
                attributes = transferred.get(str(pipeline_index), [])
                if isinstance(attributes, str):
                    attributes = [attributes]
                bearing_diff = props.get("bearing_diff")
                length_ratio = props.get("length_ratio")
                shape_rel = props.get("shape_rel")
                snap_rel = props.get("snap_rel")
                try:
                    bearing_similarity = (
                        1.0 + math.cos(math.radians(float(bearing_diff)))
                    ) / 2.0
                except (TypeError, ValueError):
                    bearing_similarity = None
                try:
                    ratio_value = max(float(length_ratio), 0.0000001)
                    length_similarity = math.exp(-abs(math.log(ratio_value)))
                except (TypeError, ValueError):
                    length_similarity = None
                try:
                    shape_similarity = math.exp(-float(shape_rel) / 0.20)
                except (TypeError, ValueError):
                    shape_similarity = None
                try:
                    snap_similarity = math.exp(-float(snap_rel) / 0.15)
                except (TypeError, ValueError):
                    snap_similarity = None
                detailed.append([
                    pipeline_props.get("id"), pipeline_props.get("country_start"),
                    pipeline_props.get("country_end"), source,
                    bearing_similarity,
                    bearing_similarity * 0.20 if bearing_similarity is not None else None,
                    length_similarity,
                    length_similarity * 0.15 if length_similarity is not None else None,
                    shape_similarity,
                    shape_similarity * 0.50 if shape_similarity is not None else None,
                    snap_similarity,
                    snap_similarity * 0.15 if snap_similarity is not None else None,
                    props.get("score"), ", ".join(str(value) for value in attributes),
                    props.get(feature_key), props.get(segment_key), bearing_diff,
                    length_ratio, shape_rel, snap_rel, props.get("shape_dist_km"),
                    props.get("snap_dist_km"), props.get("path_km"),
                    props.get("effective_shape_max_km"),
                    props.get("effective_snap_max_km"), props.get("n_size_violations"),
                ])

    # France reconstruction does not use the graph-similarity scorer. Record
    # the provenance with empty score cells so every transferred diameter is
    # still auditable in the same sheet.
    for pipeline in edge_features:
        props = pipeline.get("properties") or {}
        diameter_origin = props.get("diameter_provenance", props.get("diameter_source"))
        if published_provenance(diameter_origin) != "ODRÉ":
            continue
        detailed.append([
            props.get("id"), props.get("country_start"), props.get("country_end"),
            "ODRÉ", None, None, None, None, None,
            None, None, None, None, "diameter_mm", None, None, None, None, None,
            None, None, None, None, None, None, None,
        ])

    for sheet in (overview, matching):
        sheet.freeze_panes = "A4"
        widths = (38, 22, 20, 22, 20, 18, 18)
        for index, width in enumerate(widths, start=1):
            sheet.column_dimensions[chr(64 + index)].width = width
        for row_cells in sheet.iter_rows():
            for cell in row_cells:
                cell.alignment = Alignment(vertical="center")
    detailed.freeze_panes = "A2"
    detailed.auto_filter.ref = detailed.dimensions
    detailed_widths = (
        18, 15, 15, 34, 19, 29, 18, 28, 17, 27, 16, 26, 18, 42, 22, 22,
        24, 15, 16, 16, 22, 20, 20, 27, 25, 17,
    )
    for index, width in enumerate(detailed_widths, start=1):
        detailed.column_dimensions[get_column_letter(index)].width = width
    for row_cells in detailed.iter_rows(min_row=2):
        for cell in row_cells:
            cell.alignment = Alignment(vertical="top", wrap_text=True)
    _write_final_matching_diameter_sheets(workbook, edge_features, header_fill)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    workbook.save(output_path)
    return output_path


def update_dataset_availability_statistics(output_path, approximation_dir):
    """Populate availability metrics from the approximated pipeline layer."""
    from openpyxl import load_workbook

    pipeline_path = os.path.join(approximation_dir, "pipelines.geojson")
    if not os.path.isfile(pipeline_path):
        raise FileNotFoundError(
            f"Approximated pipeline layer not found: {pipeline_path}"
        )
    with open(pipeline_path, encoding="utf-8") as handle:
        features = json.load(handle).get("features", [])

    workbook = load_workbook(output_path)
    if "Matching Statistics" not in workbook.sheetnames:
        raise ValueError(f"Matching Statistics sheet not found in {output_path}")
    worksheet = workbook["Matching Statistics"]
    total_edges = len(features)
    total_length = sum(reported_pipeline_length_km(feature) for feature in features)

    sources_by_metric = {
        "Diameter Availability": (
            "diameter_provenance",
            set(DIAMETER_AVAILABLE_SOURCES),
        ),
        "Pressure Availability": (
            "pressure_upper_provenance",
            set(PRESSURE_AVAILABLE_SOURCES),
        ),
    }

    for section_name, (provenance_field, allowed_sources) in sources_by_metric.items():
        section_row = next(
            (
                row
                for row in range(1, worksheet.max_row + 1)
                if worksheet.cell(row, 1).value == section_name
            ),
            None,
        )
        if section_row is None:
            raise ValueError(f"{section_name} section not found in {output_path}")

        available = [
            feature
            for feature in features
            if published_provenance(
                (feature.get("properties") or {}).get(provenance_field)
            ) in allowed_sources
        ]
        available_length = sum(
            reported_pipeline_length_km(feature) for feature in available
        )
        missing_count = total_edges - len(available)
        missing_length = total_length - available_length

        for row, status, count, length in (
            (section_row + 2, "Available", len(available), available_length),
            (section_row + 3, "Missing", missing_count, missing_length),
            (section_row + 4, "TOTAL", total_edges, total_length),
        ):
            worksheet.cell(row, 1, status)
            worksheet.cell(row, 2, count)
            worksheet.cell(row, 3, round(percentage(count, total_edges), 2))
            worksheet.cell(row, 4, round(length, 2))
            worksheet.cell(row, 5, round(percentage(length, total_length), 2))

    workbook.save(output_path)


def write_feature_statistics(output_path, feature_importances, model_name):
    """Replace the production feature sheet while preserving other sheets."""
    from openpyxl import Workbook, load_workbook
    from openpyxl.styles import Alignment, Font, PatternFill

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    workbook = load_workbook(output_path) if output_path.exists() else Workbook()
    sheet_name = "Approximation Features"
    if sheet_name in workbook.sheetnames:
        del workbook[sheet_name]
    if not output_path.exists():
        workbook.remove(workbook.active)
    sheet = workbook.create_sheet(sheet_name)
    sheet.append(["Full-network diameter approximation", model_name])
    sheet.append(["Training", "All known-diameter segments; no cross-validation averages"])
    sheet.append(["Weight definition", "ExtraTrees impurity-based feature importance (MDI)"])
    sheet.append(["Scope", "All encoded model features, including zero importance"])
    sheet.append(["Status", "Fitted" if feature_importances else "No unknown segments; no model fitted"])
    sheet.append(["Rank", "Feature", "Importance", "Weight (%)", "Description"])
    for rank, (name, weight) in enumerate(
        sorted(feature_importances, key=lambda item: (-item[1], item[0])), start=1
    ):
        description = describe_feature(name)
        sheet.append([rank, name, float(weight), float(weight), description])
        sheet.cell(sheet.max_row, 5).alignment = Alignment(wrap_text=True, vertical="top")
        sheet.row_dimensions[sheet.max_row].height = 32
        sheet.cell(sheet.max_row, 3).number_format = "0.000000"
        sheet.cell(sheet.max_row, 4).number_format = "0.00%"
    for cell in sheet[6]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="5B9BD5")
    sheet.freeze_panes = "C7"
    sheet.auto_filter.ref = f"A6:E{sheet.max_row}"
    for column, width in {"A": 38, "B": 85, "C": 18, "D": 18, "E": 95}.items():
        sheet.column_dimensions[column].width = width
    workbook.save(output_path)
    workbook.close()
