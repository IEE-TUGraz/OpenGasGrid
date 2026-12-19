# -*- coding: utf-8 -*-
# =============================================================================
# OpenGasGrid RESEARCH SOFTWARE - MODULE INFORMATION
# File: postprocessing.py
# Module role: Topology refinement, attribute normalization, and final dataset assembly.
# Top-level functions: add_points_to_topology, add_country_and_nuts, _repair_dangling_pipeline_endpoints,
#                      reformat_nodes_and_pipelines, propagate_pressure_to_nodes, extract_shortpipes,
#                      structure_final_output, validate_final_topology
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
"""
Postprocessing module for the Pipeline Dataset Creation workflow.

This module covers every processing step that follows geographical matching.
It operates on all six output layers (pipelines, nodes, compressors,
storages, power plants, LNG terminals) and produces the final, publication-
ready GeoJSON files.

Principal functions
-------------------
``add_points_to_topology`` snaps compressors to pipelines, splits pipelines at
compressor positions, assigns IDs, computes geodesic lengths, and saves all
point layers.

``add_country_and_nuts`` enriches a point layer with ISO country codes and
NUTS-3 region identifiers through spatial joins.

``reformat_nodes_and_pipelines`` duplicates compressor nodes, assigns endpoint
node IDs to pipelines, normalizes pressure values, and renames diameter fields.

``extract_shortpipes`` moves the pipelines listed in the optional
``shortpipes_manual.xlsx`` to ``shortpipes.geojson`` after matching.

``structure_final_output`` applies canonical column selection, renaming, and
rounding to every output layer.

Created on August 7, 2025
@author: Marco Quantschnig BSc.  (some parts are AI-generated, Claude Sonnet 4)
"""

import json
import math
import os
import re
import warnings
from collections import defaultdict
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from openpyxl.utils import get_column_letter
from pyproj import Geod
from scipy.spatial import cKDTree
from shapely.geometry import LineString, MultiLineString, Point, shape
from shapely.ops import nearest_points, substring
from shapely.strtree import STRtree

from .final_layer_schema import COLUMNS, PROVENANCE_LABELS, RENAME

from .crs_config import (
    OUTPUT_CRS,
    POSTPROCESSING_CRS,
    ensure_crs,
    reproject_for_postprocessing,
)


# =============================================================================
# 1. Add points to topology
# =============================================================================

def _intersection_points(geometry):
    """Yield point components from a Shapely intersection geometry."""
    if geometry is None or geometry.is_empty:
        return
    if geometry.geom_type == "Point":
        yield geometry
    elif geometry.geom_type in {"MultiPoint", "GeometryCollection"}:
        for part in geometry.geoms:
            yield from _intersection_points(part)


def _split_pipelines_at_all_crossings(pipelines: gpd.GeoDataFrame) -> tuple[gpd.GeoDataFrame, dict]:
    """Node every exact pipeline crossing by splitting all incident lines.

    A crossing at an existing endpoint needs no cut on that line, while the
    other (interior) line is still split. Collinear overlaps are left unchanged
    because they do not define one unique crossing coordinate.
    """
    expanded = []
    for _, row in pipelines.iterrows():
        geometry = row.geometry
        parts = (
            list(geometry.geoms)
            if isinstance(geometry, MultiLineString)
            else [geometry]
        )
        for part in parts:
            if not isinstance(part, LineString) or part.is_empty:
                continue
            copied = row.copy()
            copied.geometry = part
            expanded.append(copied.to_dict())
    lines = gpd.GeoDataFrame(expanded, crs=pipelines.crs).reset_index(drop=True)
    if lines.empty:
        return lines, {
            "crossing_points": 0, "crossing_coordinates": [],
            "split_lines": 0, "output_lines": 0,
        }

    geometries = list(lines.geometry)
    tree = STRtree(geometries)
    cuts: dict[int, list[float]] = defaultdict(list)
    cut_coordinates: dict[int, list[tuple[float, tuple[float, float]]]] = defaultdict(list)
    crossing_coordinates: dict[tuple[float, float], tuple[float, float]] = {}
    endpoint_tolerance_m = 0.01

    # Node self-crossing LineStrings as well. STRtree comparisons below only
    # cover different features, while a single digitised line can cross itself.
    for line_index, line in enumerate(geometries):
        coordinates = list(line.coords)
        if len(coordinates) < 4 or line.is_simple:
            continue
        segments = [
            LineString([coordinates[index], coordinates[index + 1]])
            for index in range(len(coordinates) - 1)
        ]
        cumulative = [0.0]
        for segment in segments:
            cumulative.append(cumulative[-1] + float(segment.length))
        segment_tree = STRtree(segments)
        for left_segment_index, left_segment in enumerate(segments):
            for raw_right_segment_index in segment_tree.query(left_segment):
                right_segment_index = int(raw_right_segment_index)
                if right_segment_index <= left_segment_index + 1:
                    continue
                # The first and last segments of a closed ring are adjacent.
                if (
                    left_segment_index == 0
                    and right_segment_index == len(segments) - 1
                    and coordinates[0] == coordinates[-1]
                ):
                    continue
                try:
                    intersection = left_segment.intersection(
                        segments[right_segment_index]
                    )
                except Exception:
                    continue
                for point in _intersection_points(intersection):
                    crossing_coordinates.setdefault(
                        (round(point.x, 3), round(point.y, 3)),
                        (float(point.x), float(point.y)),
                    )
                    point_xy = (float(point.x), float(point.y))
                    for cut_distance in (
                        cumulative[left_segment_index]
                        + float(left_segment.project(point)),
                        cumulative[right_segment_index]
                        + float(segments[right_segment_index].project(point)),
                    ):
                        cuts[line_index].append(cut_distance)
                        cut_coordinates[line_index].append((cut_distance, point_xy))

    for left_index, left in enumerate(geometries):
        for raw_right_index in tree.query(left):
            right_index = int(raw_right_index)
            if right_index <= left_index:
                continue
            right = geometries[right_index]
            try:
                intersection = left.intersection(right)
            except Exception:
                continue
            for point in _intersection_points(intersection):
                crossing_coordinates.setdefault(
                    (round(point.x, 3), round(point.y, 3)),
                    (float(point.x), float(point.y)),
                )
                for line_index, line in ((left_index, left), (right_index, right)):
                    distance = float(line.project(point))
                    if endpoint_tolerance_m < distance < line.length - endpoint_tolerance_m:
                        cuts[line_index].append(distance)
                        cut_coordinates[line_index].append(
                            (distance, (float(point.x), float(point.y)))
                        )

    output_rows = []
    split_lines = 0
    for line_index, row in lines.iterrows():
        line = row.geometry
        distances = sorted(cuts.get(line_index, []))
        unique_distances = []
        for distance in distances:
            if not unique_distances or distance - unique_distances[-1] > endpoint_tolerance_m:
                unique_distances.append(distance)
        bounds = [0.0, *unique_distances, float(line.length)]
        if unique_distances:
            split_lines += 1
        for start, end in zip(bounds, bounds[1:]):
            if end - start <= endpoint_tolerance_m:
                continue
            segment = substring(line, start, end)
            if not isinstance(segment, LineString) or segment.is_empty:
                continue
            segment_coordinates = list(segment.coords)
            for coordinate_index, distance in ((0, start), (-1, end)):
                exact_coordinate = next(
                    (
                        coordinate for cut_distance, coordinate
                        in cut_coordinates.get(line_index, [])
                        if abs(cut_distance - distance) <= endpoint_tolerance_m
                    ),
                    None,
                )
                if exact_coordinate is not None:
                    segment_coordinates[coordinate_index] = exact_coordinate
            segment = LineString(segment_coordinates)
            copied = row.copy()
            copied.geometry = segment
            output_rows.append(copied.to_dict())

    result = gpd.GeoDataFrame(output_rows, crs=lines.crs).reset_index(drop=True)
    return result, {
        "crossing_points": len(crossing_coordinates),
        "crossing_coordinates": list(crossing_coordinates.values()),
        "split_lines": split_lines,
        "output_lines": len(result),
    }


def finalize_pipeline_crossings(nodes_path: str, pipelines_path: str) -> dict:
    """Re-node crossings introduced by later endpoint-to-node connections."""
    nodes = gpd.read_file(nodes_path).to_crs(POSTPROCESSING_CRS)
    pipelines = gpd.read_file(pipelines_path).to_crs(POSTPROCESSING_CRS)
    split_pipelines, stats = _split_pipelines_at_all_crossings(pipelines)

    coordinate_nodes: dict[tuple[float, float], list[str]] = defaultdict(list)
    node_points: dict[str, Point] = {}
    for _, row in nodes.iterrows():
        if row.get("id") is None or not isinstance(row.geometry, Point):
            continue
        node_id = str(row["id"])
        node_points[node_id] = row.geometry
        coordinate_nodes[(round(row.geometry.x, 3), round(row.geometry.y, 3))].append(node_id)
    numeric_ids = [
        int(match.group(1)) for node_id in node_points
        if (match := re.fullmatch(r"N_(\d+)", node_id))
    ]
    next_node_number = max(numeric_ids, default=0) + 1
    new_nodes = []

    def resolve_node(row, field, coordinate):
        nonlocal next_node_number
        expected = Point(float(coordinate[0]), float(coordinate[1]))
        current_id = row.get(field)
        current_point = node_points.get(str(current_id))
        if current_point is not None and current_point.distance(expected) <= 0.01:
            return str(current_id)
        key = (round(expected.x, 3), round(expected.y, 3))
        candidates = coordinate_nodes.get(key, [])
        if candidates:
            return candidates[0]
        node_id = f"N_{next_node_number}"
        next_node_number += 1
        properties = {column: None for column in nodes.columns if column != "geometry"}
        properties.update({
            "id": node_id,
            "generated_reason": "post_endpoint_connection_crossing",
            "geometry": expected,
        })
        new_nodes.append(properties)
        node_points[node_id] = expected
        coordinate_nodes[key].append(node_id)
        return node_id

    for _, row in split_pipelines.iterrows():
        geometry = row.geometry
        row["node_start"] = resolve_node(row, "node_start", geometry.coords[0])
        row["node_end"] = resolve_node(row, "node_end", geometry.coords[-1])
        # Assignment through .at below is required because iterrows returns a copy.
        split_pipelines.at[row.name, "node_start"] = row["node_start"]
        split_pipelines.at[row.name, "node_end"] = row["node_end"]

    if new_nodes:
        nodes = gpd.GeoDataFrame(
            pd.concat([nodes, gpd.GeoDataFrame(new_nodes, crs=nodes.crs)], ignore_index=True),
            geometry="geometry", crs=nodes.crs,
        )
    split_pipelines = split_pipelines.reset_index(drop=True)
    split_pipelines["id"] = [f"PL_{index + 1}" for index in range(len(split_pipelines))]
    geod = Geod(ellps="WGS84")
    nodes = nodes.to_crs(OUTPUT_CRS)
    split_pipelines = split_pipelines.to_crs(OUTPUT_CRS)
    if "Length" in split_pipelines.columns:
        split_pipelines["Length"] = split_pipelines.geometry.apply(
            lambda geometry: abs(geod.geometry_length(geometry)) / 1000
        )
    nodes.to_file(nodes_path, driver="GeoJSON")
    split_pipelines.to_file(pipelines_path, driver="GeoJSON")
    stats["new_nodes"] = len(new_nodes)
    return stats


def _mapping_key(value) -> str:
    """Return a forgiving key for matching Excel and GeoJSON station names."""
    import unicodedata

    text = unicodedata.normalize("NFKD", str(value or ""))
    return re.sub(r"[^a-z0-9]+", "", text.encode("ascii", "ignore").decode().lower())


def _compressor_mapping(path: str | None) -> dict[str, tuple[str, list[str]]]:
    """Load and normalize compressor-to-topology assignments."""
    if not path or not os.path.exists(path):
        return {}
    table = pd.read_excel(path)
    result = {}
    for _, row in table.iterrows():
        name = row.iloc[0] if len(row) else None
        kind = str(row.iloc[1] if len(row) > 1 else "Line").strip().title()
        raw_segments = row.iloc[2] if len(row) > 2 else None
        segments = [] if pd.isna(raw_segments) else [
            part.strip() for part in str(raw_segments).split(";") if part.strip()
        ]
        result[_mapping_key(name)] = (kind, segments)
    return result


def _nonempty_score(row) -> int:
    """Return a sortable score indicating whether a value is populated."""
    return sum(
        value is not None and not (isinstance(value, float) and pd.isna(value))
        and str(value).strip() not in {"", "nan", "None"}
        for key, value in row.items() if key != "geometry"
    )


_WEB_MERCATOR_RADIUS_M = 6378137.0


def _web_mercator_scale(y: float) -> float:
    """Return the Web Mercator scale factor 1 / cos(latitude) at northing *y*."""
    latitude = 2.0 * math.atan(math.exp(y / _WEB_MERCATOR_RADIUS_M)) - math.pi / 2.0
    return 1.0 / max(math.cos(latitude), 0.05)


def _build_mapped_compressor_topology(
    pipelines, nodes, compressors, mapping_path, out_pipelines, out_nodes,
    out_compressors, out_compressorlines,
):
    """Build physical 50 m compressor topology for Node/Line/Loop modes.

    The 50 m interruption (25 m on each side for Line/Loop stations) is a
    true ground distance: when the layers are in Web Mercator (EPSG:3857),
    the nominal metres are multiplied by the local scale factor
    1 / cos(latitude) before they are applied along the projected lines.
    """
    mapping = _compressor_mapping(mapping_path)
    if not mapping:
        return False

    pipelines = pipelines.reset_index(drop=True).copy()
    nodes = nodes.reset_index(drop=True).copy()
    is_web_mercator = pipelines.crs is not None and pipelines.crs.to_epsg() == 3857

    def to_crs_units(metres: float, y: float) -> float:
        """Convert a true distance in metres to CRS units at northing *y*."""
        return metres * _web_mercator_scale(y) if is_web_mercator else metres

    cuts: dict[int, list[tuple[float, str]]] = defaultdict(list)
    removed_intervals: dict[int, list[tuple[float, float]]] = defaultdict(list)
    new_nodes: list[dict] = []
    compressor_rows: list[dict] = []
    compressor_lines: list[dict] = []
    removed_node_indices: set[int] = set()
    cp_number = 1

    valid_lines = [
        (i, geom) for i, geom in enumerate(pipelines.geometry)
        if isinstance(geom, LineString) and not geom.is_empty
        and geom.length > to_crs_units(51.0, geom.centroid.y)
    ]
    if not valid_lines:
        raise ValueError("No pipeline is long enough for 25 m compressor topology.")
    line_tree = STRtree([geom for _, geom in valid_lines])
    line_indices = [i for i, _ in valid_lines]

    def add_node(node_id, point, reason="compressor_boundary"):
        props = {column: None for column in nodes.columns if column != "geometry"}
        props.update({"id": node_id, "typ": "Node", "generated_reason": reason,
                      "geometry": point})
        new_nodes.append(props)

    def add_cp(start_id, end_id, start_point, end_point, role):
        nonlocal cp_number
        compressor_lines.append({
            "id": f"CL_{cp_number}", "node_start": start_id, "node_end": end_id,
            "typ": "CompressorLine", "connection_role": role,
            "geometry": LineString([start_point, end_point]),
        })
        cp_number += 1

    def place_on_line(comp_row, comp_id, pipe_index, centre_distance, letters,
                      boundary_base=None):
        line = pipelines.at[pipe_index, "geometry"]
        half_gap = to_crs_units(25.0, line.interpolate(float(centre_distance)).y)
        centre_distance = min(
            max(float(centre_distance), half_gap), line.length - half_gap
        )
        left_d, right_d = centre_distance - half_gap, centre_distance + half_gap
        centre = line.interpolate(centre_distance)
        left, right = line.interpolate(left_d), line.interpolate(right_d)
        boundary_base = boundary_base or comp_id
        a_id, b_id = (f"{boundary_base}_{letters[0]}",
                      f"{boundary_base}_{letters[1]}")
        cuts[pipe_index].extend([(left_d, a_id), (right_d, b_id)])
        removed_intervals[pipe_index].append((left_d, right_d))
        add_node(a_id, left)
        add_node(b_id, right)
        row = comp_row.copy().to_dict()
        row["id"] = comp_id
        row.pop("node_start", None)
        row.pop("node_end", None)
        row.pop("Start_Node", None)
        row.pop("End_Node", None)
        row["compressor_type"], row["geometry"] = "Line", centre
        compressor_rows.append(row)
        add_cp(a_id, comp_id, left, centre, "inlet")
        add_cp(comp_id, b_id, centre, right, "outlet")
        return {"id": comp_id, "a_id": a_id, "b_id": b_id,
                "a": left, "b": right, "centre": centre,
                "vector": (right.x - left.x, right.y - left.y)}

    next_base = 1
    merged_node_compressors: dict[int, int] = {}
    unmatched = []
    for _, original in compressors.iterrows():
        name = original.get("Name", original.get("name", ""))
        entry = mapping.get(_mapping_key(name))
        if entry is None:
            unmatched.append(str(name))
            kind, segment_ids = "Node", []
        else:
            kind, segment_ids = entry
        compressor_id = f"CS_{next_base}"
        port_base_id = f"C_{next_base}"
        next_base += 1
        point = original.geometry

        if kind == "Node":
            distances = nodes.geometry.distance(point)
            node_index = int(distances.idxmin())
            if node_index in merged_node_compressors:
                kept = merged_node_compressors[node_index]
                if _nonempty_score(original) > _nonempty_score(pd.Series(compressor_rows[kept])):
                    geometry = compressor_rows[kept]["geometry"]
                    saved_id = compressor_rows[kept]["id"]
                    replacement = original.copy().to_dict()
                    replacement.update({"id": saved_id, "compressor_type": "Node",
                                        "geometry": geometry})
                    compressor_rows[kept] = replacement
                continue
            main = nodes.at[node_index, "geometry"]
            gap = to_crs_units(50.0, main.y)
            incident = []
            for pipe_index, line in valid_lines:
                if main.distance(Point(line.coords[0])) <= 0.01:
                    incident.append((pipe_index, gap, line.interpolate(gap)))
                elif main.distance(Point(line.coords[-1])) <= 0.01:
                    incident.append((pipe_index, line.length - gap,
                                     line.interpolate(line.length - gap)))
            if not incident:
                # A source node may be microscopically off the line after CRS conversion.
                nearest_pos = int(line_tree.nearest(main))
                pipe_index = line_indices[nearest_pos]
                line = pipelines.at[pipe_index, "geometry"]
                d = line.project(main)
                boundary_distance = (
                    min(gap, line.length)
                    if d <= line.length / 2.0
                    else max(0.0, line.length - gap)
                )
                incident = [(pipe_index, boundary_distance,
                             line.interpolate(boundary_distance))]
            row = original.copy().to_dict()
            row.update({"id": compressor_id, "compressor_type": "Node", "geometry": main})
            compressor_rows.append(row)
            merged_node_compressors[node_index] = len(compressor_rows) - 1
            removed_node_indices.add(node_index)
            # Several source records may describe the same physical branch (for
            # example once in each direction).  Counting those records directly
            # creates two compressor ports at the same coordinate; the later
            # endpoint assignment then attaches both records to only one of the
            # ports and leaves the other one dangling.  Build ports from unique
            # spatial exits instead, while still cutting every source record.
            incident_groups: list[list[tuple[int, float, Point]]] = []
            for connection in incident:
                boundary = connection[2]
                matching_group = next(
                    (
                        group for group in incident_groups
                        if group[0][2].distance(boundary) <= 0.01
                    ),
                    None,
                )
                if matching_group is None:
                    incident_groups.append([connection])
                else:
                    matching_group.append(connection)

            for offset, group in enumerate(incident_groups):
                letter = get_column_letter(offset + 1)
                boundary_id = f"{port_base_id}_{letter}"
                boundary = group[0][2]
                add_node(boundary_id, boundary)
                add_cp(boundary_id, compressor_id, boundary, main, "radial")
                for pipe_index, distance, _ in group:
                    line = pipelines.at[pipe_index, "geometry"]
                    cuts[pipe_index].append((distance, boundary_id))
                    if main.distance(Point(line.coords[0])) <= main.distance(Point(line.coords[-1])):
                        removed_intervals[pipe_index].append((0.0, distance))
                    else:
                        removed_intervals[pipe_index].append((distance, line.length))

        elif kind == "Loop" and segment_ids:
            # Every looped pipeline receives its own 50 m interruption:
            # A/B on the first line, C/D on the second, E/F on the third, etc.
            # All boundary nodes connect radially to the central compressor.
            ports = []
            for part_no, source_id in enumerate(segment_ids, start=1):
                candidates = pipelines.index[
                    pipelines["_source_pipeline_id"].astype(str).str.replace(r"\.0$", "", regex=True)
                    == re.sub(r"\.0$", "", source_id)
                ].tolist()
                if not candidates:
                    raise ValueError(f"{name}: mapped pipeline {source_id} was not found.")
                pipe_index = min(candidates, key=lambda i: pipelines.at[i, "geometry"].distance(point))
                line = pipelines.at[pipe_index, "geometry"]
                half_gap = to_crs_units(25.0, point.y)
                if line.length <= 2.0 * half_gap:
                    raise ValueError(
                        f"{name}: mapped pipeline {source_id} is too short for "
                        "a 50 m compressor interruption."
                    )
                centre_distance = min(
                    max(line.project(point), half_gap), line.length - half_gap
                )
                left_distance = centre_distance - half_gap
                right_distance = centre_distance + half_gap
                left_point = line.interpolate(left_distance)
                right_point = line.interpolate(right_distance)
                left_letter = get_column_letter(2 * part_no - 1)
                right_letter = get_column_letter(2 * part_no)
                left_id = f"{port_base_id}_{left_letter}"
                right_id = f"{port_base_id}_{right_letter}"
                cuts[pipe_index].extend([
                    (left_distance, left_id),
                    (right_distance, right_id),
                ])
                removed_intervals[pipe_index].append(
                    (left_distance, right_distance)
                )
                add_node(left_id, left_point)
                add_node(right_id, right_point)
                ports.extend([
                    (left_id, left_point, source_id),
                    (right_id, right_point, source_id),
                ])

            centre = point
            row = original.copy().to_dict()
            row.update({
                "id": compressor_id,
                "compressor_type": "Loop",
                "source_pipeline_id": ";".join(segment_ids),
                "geometry": centre,
            })
            row.pop("node_start", None)
            row.pop("node_end", None)
            row.pop("Start_Node", None)
            row.pop("End_Node", None)
            compressor_rows.append(row)
            for port_id, port, _ in ports:
                add_cp(port_id, compressor_id, port, centre, "radial")
        else:
            nearest_pos = int(line_tree.nearest(point))
            pipe_index = line_indices[nearest_pos]
            line = pipelines.at[pipe_index, "geometry"]
            place_on_line(
                original,
                compressor_id,
                pipe_index,
                line.project(point),
                ("A", "B"),
                boundary_base=port_base_id,
            )

    output_segments = []
    for pipe_index, pipeline in pipelines.iterrows():
        line = pipeline.geometry
        events = sorted(cuts.get(pipe_index, []))
        bounds = [0.0] + [distance for distance, _ in events] + [line.length]
        node_at = {round(distance, 6): node_id for distance, node_id in events}
        for start, end in zip(bounds, bounds[1:]):
            if end - start <= 0.01:
                continue
            midpoint = (start + end) / 2.0
            if any(lo - 0.01 <= midpoint <= hi + 0.01
                   for lo, hi in removed_intervals.get(pipe_index, [])):
                continue
            segment = substring(line, start, end)
            if segment.is_empty or segment.length <= 0.01:
                continue
            row = pipeline.copy().to_dict()
            row["geometry"] = segment
            if round(start, 6) in node_at:
                row["Start_Node"] = node_at[round(start, 6)]
            if round(end, 6) in node_at:
                row["End_Node"] = node_at[round(end, 6)]
            output_segments.append(row)

    final_pipelines = gpd.GeoDataFrame(output_segments, crs=pipelines.crs).reset_index(drop=True)
    final_pipelines["id"] = [f"PL_{i + 1}" for i in range(len(final_pipelines))]
    geod = Geod(ellps="WGS84")
    final_pipelines = ensure_crs(final_pipelines, OUTPUT_CRS)
    final_pipelines["Length"] = final_pipelines.geometry.apply(
        lambda geom: abs(geod.geometry_length(geom)) / 1000)
    final_nodes = nodes.drop(index=list(removed_node_indices)).copy()
    if new_nodes:
        final_nodes = gpd.GeoDataFrame(pd.concat([
            final_nodes, gpd.GeoDataFrame(new_nodes, crs=nodes.crs)
        ], ignore_index=True), geometry="geometry", crs=nodes.crs)
    for row in compressor_rows:
        for field in ("node_start", "node_end", "Start_Node", "End_Node"):
            row.pop(field, None)
    final_compressors = gpd.GeoDataFrame(compressor_rows, crs=compressors.crs)
    final_cp = gpd.GeoDataFrame(compressor_lines, crs=compressors.crs)
    # _source_pipeline_id is kept until extract_shortpipes (after matching).
    final_pipelines.to_file(out_pipelines, driver="GeoJSON")
    ensure_crs(final_nodes, OUTPUT_CRS).to_file(out_nodes, driver="GeoJSON")
    ensure_crs(final_compressors, OUTPUT_CRS).to_file(out_compressors, driver="GeoJSON")
    ensure_crs(final_cp, OUTPUT_CRS).to_file(out_compressorlines, driver="GeoJSON")
    if unmatched:
        print(f"  Info: {len(unmatched)} compressor(s) absent from mapping; treated as Node.")
    print(f"SUCCESS: created {len(final_cp)} compressor lines in {out_compressorlines}.")
    return True


def add_points_to_topology(
    pipelines_path: str,
    nodes_path: str,
    storages_path: str,
    powerplants_path: str,
    lng_path: str,
    compressors_path: str,
    productions_path: str,
    out_pipelines: str,
    out_nodes: str,
    out_storages: str,
    out_powerplants: str,
    out_lng: str,
    out_compressors: str,
    out_productions: str,
    compressor_mapping_path: str | None = None,
    out_compressorlines: str | None = None,
    cancel_fn=None,
) -> None:
    """
    Integrate all point layers into the pipeline topology.

    Processing steps
    ----------------
    1. Load all GeoJSON layers from their input paths.
    2. Reproject everything to EPSG:3857 for metric distance calculations.
    3. Assign sequential IDs to storages (ST_*), power plants (PP_*), LNG
       terminals (LN_*), and productions (PR_*).
    4. Save storages, power plants, LNG terminals, productions, and nodes to their output
       paths in WGS84 (no connection lines are created).
    5. Snap each compressor to the geometrically nearest point on its closest
       M- or L-size pipeline and record the split position. S pipelines are
       never eligible compressor hosts.
    6. Split pipelines at compressor positions and reassign IDs (PL_*).
    7. Reassign compressor IDs (CS_*).
    8. Compute geodesic lengths (Karney, WGS84 ellipsoid, km) for every
       pipeline segment.
    9. Save pipelines and compressors to their output paths.

    Parameters
    ----------
    pipelines_path : str
        Input path to the temporal pipeline GeoJSON (produced by matching step).
    nodes_path : str
        Input path to the nodes GeoJSON (ENTSOG border / cross-border points).
    storages_path : str
        Input path to the storage facilities GeoJSON.
    powerplants_path : str
        Input path to the power plants GeoJSON.
    lng_path : str
        Input path to the LNG terminal GeoJSON.
    compressors_path : str
        Input path to the compressor stations GeoJSON.
    out_pipelines : str
        Output path for the processed pipeline GeoJSON.
    out_nodes : str
        Output path for the nodes GeoJSON.
    out_storages : str
        Output path for the storages GeoJSON.
    out_powerplants : str
        Output path for the power plants GeoJSON.
    out_lng : str
        Output path for the LNG terminals GeoJSON.
    out_compressors : str
        Output path for the snapped compressor stations GeoJSON.
    """
    # --- 1. Load data ---
    nodes_gdf       = gpd.read_file(nodes_path)
    storages_gdf    = gpd.read_file(storages_path)
    powerplants_gdf = gpd.read_file(powerplants_path)
    lng_gdf         = gpd.read_file(lng_path)
    pipelines       = gpd.read_file(pipelines_path)
    compressors     = gpd.read_file(compressors_path)
    productions_gdf = gpd.read_file(productions_path)

    # --- 2. Reproject to POSTPROCESSING_CRS (EPSG:3857) for metric calculations ---
    # All input files are GeoJSON (OUTPUT_CRS = EPSG:4326). reproject_for_postprocessing
    # validates that each frame has a CRS before reprojecting; raises ValueError if not.
    nodes_gdf       = reproject_for_postprocessing(nodes_gdf)
    storages_gdf    = reproject_for_postprocessing(storages_gdf)
    powerplants_gdf = reproject_for_postprocessing(powerplants_gdf)
    lng_gdf         = reproject_for_postprocessing(lng_gdf)
    pipelines       = reproject_for_postprocessing(pipelines)
    compressors     = reproject_for_postprocessing(compressors)
    productions_gdf = reproject_for_postprocessing(productions_gdf)
    # Keep the immutable input/initial/topology/pipelines.geojson identifier through crossing
    # and compressor splits.  compressor_mapping.xlsx refers to this value.
    pipelines["_source_pipeline_id"] = pipelines.get("id", pipelines.index + 1)

    # --- 3. Assign sequential IDs ---
    storages_gdf["id"]    = [f"ST_{i + 1}" for i in range(len(storages_gdf))]
    powerplants_gdf["id"] = [f"PP_{i + 1}" for i in range(len(powerplants_gdf))]
    lng_gdf["id"]         = [f"LN_{i + 1}" for i in range(len(lng_gdf))]
    productions_gdf["id"] = [f"PR_{i + 1}" for i in range(len(productions_gdf))]

    # --- 4. Save point layers to output paths in OUTPUT_CRS (EPSG:4326) ---
    ensure_crs(storages_gdf, OUTPUT_CRS).to_file(out_storages, driver="GeoJSON")
    print("storages.geojson saved.")
    ensure_crs(powerplants_gdf, OUTPUT_CRS).to_file(out_powerplants, driver="GeoJSON")
    print("powerplants.geojson saved.")
    ensure_crs(lng_gdf, OUTPUT_CRS).to_file(out_lng, driver="GeoJSON")
    print("lngs.geojson saved.")
    ensure_crs(productions_gdf, OUTPUT_CRS).to_file(out_productions, driver="GeoJSON")
    print("productions.geojson saved.")
    ensure_crs(nodes_gdf, OUTPUT_CRS).to_file(out_nodes, driver="GeoJSON")
    print("nodes.geojson saved.")

    # --- 5. Snap compressors to nearest pipeline (exact projection, not vertex) ---
    # Build STRtree spatial index once for all pipeline geometries
    pipelines = pipelines.reset_index(drop=True)

    # Closed LineStrings otherwise become graph self-loops because their first
    # and last coordinates are identical. Store each ring as two normal graph
    # edges meeting at its half-way point.
    expanded_pipelines: list[dict] = []
    closed_pipeline_count = 0
    for _, pipeline in pipelines.iterrows():
        geometry = pipeline.geometry
        if (
            isinstance(geometry, LineString)
            and not geometry.is_empty
            and geometry.length > 2.0
            and geometry.coords[0] == geometry.coords[-1]
        ):
            midpoint = geometry.length / 2.0
            for start_distance, end_distance in (
                (0.0, midpoint),
                (midpoint, geometry.length),
            ):
                segment = substring(geometry, start_distance, end_distance)
                new_pipeline = pipeline.copy()
                new_pipeline.geometry = segment
                expanded_pipelines.append(new_pipeline.to_dict())
            closed_pipeline_count += 1
        else:
            expanded_pipelines.append(pipeline.to_dict())
    if closed_pipeline_count:
        pipelines = gpd.GeoDataFrame(expanded_pipelines, crs=pipelines.crs)
        pipelines = pipelines.reset_index(drop=True)
        print(
            f"  Split {closed_pipeline_count} closed pipeline ring(s) "
            "into two graph edges."
        )

    # The source topology does not encode whether geometric crossings are
    # connected. Project convention: treat every exact crossing as connected.
    pipelines, crossing_stats = _split_pipelines_at_all_crossings(pipelines)
    print(
        "  Pipeline crossing topology: "
        f"{crossing_stats['crossing_points']} crossing coordinate(s), "
        f"{crossing_stats['split_lines']} intersected line(s) split, "
        f"{crossing_stats['output_lines']} line segment(s) produced."
    )

    # Materialise crossing coordinates as ordinary nodes now, before Phase 1e
    # enriches the complete node layer with country and NUTS3 attributes.
    existing_node_coords = np.array(
        [(geometry.x, geometry.y) for geometry in nodes_gdf.geometry],
        dtype=float,
    )
    node_tree = cKDTree(existing_node_coords) if len(existing_node_coords) else None
    numeric_node_ids = [
        int(match.group(1))
        for value in nodes_gdf.get("id", pd.Series(dtype=object)).astype(str)
        if (match := re.fullmatch(r"N_(\d+)", value))
    ]
    next_node_number = max(numeric_node_ids, default=0) + 1
    crossing_nodes = []
    for x, y in crossing_stats.pop("crossing_coordinates"):
        nearest_distance = (
            float(node_tree.query((x, y))[0]) if node_tree is not None else float("inf")
        )
        if nearest_distance <= 0.01:
            continue
        properties = {column: None for column in nodes_gdf.columns if column != "geometry"}
        properties["id"] = f"N_{next_node_number}"
        properties["generated_reason"] = "pipeline_crossing"
        properties["geometry"] = Point(x, y)
        crossing_nodes.append(properties)
        next_node_number += 1
    if crossing_nodes:
        nodes_gdf = gpd.GeoDataFrame(
            pd.concat(
                [nodes_gdf, gpd.GeoDataFrame(crossing_nodes, crs=nodes_gdf.crs)],
                ignore_index=True,
            ),
            geometry="geometry",
            crs=nodes_gdf.crs,
        )
        ensure_crs(nodes_gdf, OUTPUT_CRS).to_file(out_nodes, driver="GeoJSON")
    print(f"  Added {len(crossing_nodes)} new pipeline-crossing node(s).")

    if compressor_mapping_path and out_compressorlines:
        built = _build_mapped_compressor_topology(
            pipelines, nodes_gdf, compressors, compressor_mapping_path,
            out_pipelines, out_nodes, out_compressors, out_compressorlines,
        )
        if built:
            return

    size_column = "Size" if "Size" in pipelines.columns else "size"
    if size_column not in pipelines.columns:
        raise ValueError(
            "Cannot snap compressors: pipeline size column is missing. "
            "Only M/L pipelines are valid compressor hosts."
        )
    eligible_mask = (
        pipelines[size_column].astype(str).str.strip().str.upper().isin({"M", "L"})
    )
    eligible_pipeline_indices = pipelines.index[eligible_mask].tolist()
    if not eligible_pipeline_indices:
        raise ValueError(
            "Cannot snap compressors: no M- or L-size pipelines are available."
        )
    eligible_pipeline_geometries = [
        pipelines.at[index, "geometry"] for index in eligible_pipeline_indices
    ]
    strtree = STRtree(eligible_pipeline_geometries)
    print(
        "  Compressor snapping candidates: "
        f"{len(eligible_pipeline_indices)} M/L pipeline segment(s); "
        f"{int((~eligible_mask).sum())} S/invalid segment(s) excluded."
    )

    snapped_compressors_list = []
    # Maps pipeline positional index → list of distances-along-line for splitting
    compressor_records: list[tuple[int, float, int]] = []

    for comp_idx, comp in compressors.iterrows():
        if cancel_fn and cancel_fn():
            print("Snapping cancelled by user.")
            break

        comp_point = comp.geometry
        if comp_point is None or comp_point.is_empty:
            print(f"  Skipping compressor {comp_idx}: empty geometry.")
            continue

        # Find nearest pipeline via spatial index (O(log n) instead of O(n))
        eligible_position = int(strtree.nearest(comp_point))
        near_idx = eligible_pipeline_indices[eligible_position]
        nearest_pipe = pipelines.iloc[near_idx]
        line = nearest_pipe.geometry

        if isinstance(line, MultiLineString):
            line = max(line.geoms, key=lambda ln: ln.length)
        if not isinstance(line, LineString) or line.is_empty:
            print(f"  Skipping compressor {comp_idx}: no valid LineString found.")
            continue

        # Project compressor onto line — exact nearest point, not nearest vertex
        try:
            _, snapped_pt = nearest_points(comp_point, line)
        except Exception as exc:
            print(f"  Skipping compressor {comp_idx}: nearest_points failed — {exc}")
            continue

        comp = comp.copy()
        comp.geometry = snapped_pt
        compressor_position = len(snapped_compressors_list)
        snapped_compressors_list.append(comp)

        # Distance along line (for split position)
        d = line.project(snapped_pt)
        compressor_records.append((int(near_idx), float(d), compressor_position))

    # Keep cuts away from pipeline endpoints and separate multiple compressor
    # records at one coordinate. Five metres is negligible geographically but
    # creates an unambiguous serial graph topology.
    minimum_offset_m = 5.0
    records_by_pipeline: dict[int, list[tuple[float, int]]] = defaultdict(list)
    for pipeline_index, distance, compressor_position in compressor_records:
        records_by_pipeline[pipeline_index].append((distance, compressor_position))

    compressor_groups: dict[int, list[float]] = {}
    adjusted_compressor_count = 0
    for pipeline_index, records in records_by_pipeline.items():
        line = pipelines.iloc[pipeline_index].geometry
        if isinstance(line, MultiLineString):
            line = max(line.geoms, key=lambda ln: ln.length)
        total_length = line.length
        if total_length <= 2 * minimum_offset_m:
            raise ValueError(
                "Pipeline is too short to place compressor topology on both "
                f"sides (pipeline index {pipeline_index}, "
                f"length={total_length:.2f} m)."
            )

        ordered = sorted(records, key=lambda item: (item[0], item[1]))
        colocated_groups: list[list[tuple[float, int]]] = []
        for record in ordered:
            if (
                not colocated_groups
                or abs(record[0] - colocated_groups[-1][0][0]) > 0.01
            ):
                colocated_groups.append([record])
            else:
                colocated_groups[-1].append(record)

        adjusted_records: list[tuple[float, int]] = []
        for group in colocated_groups:
            centre = group[0][0]
            count = len(group)
            first = centre - minimum_offset_m * (count - 1) / 2.0
            positions = [
                first + minimum_offset_m * offset
                for offset in range(count)
            ]
            if positions[0] < minimum_offset_m:
                shift = minimum_offset_m - positions[0]
                positions = [position + shift for position in positions]
            if positions[-1] > total_length - minimum_offset_m:
                shift = positions[-1] - (total_length - minimum_offset_m)
                positions = [position - shift for position in positions]
            if positions[0] < minimum_offset_m:
                raise ValueError(
                    "Not enough pipeline length for co-located compressors "
                    f"at pipeline index {pipeline_index}."
                )
            for position, (_, compressor_position) in zip(positions, group):
                adjusted_records.append((position, compressor_position))
                if abs(position - centre) > 0.01:
                    adjusted_compressor_count += 1

        adjusted_records.sort()
        compressor_groups[pipeline_index] = [
            position for position, _ in adjusted_records
        ]
        for position, compressor_position in adjusted_records:
            snapped_compressors_list[compressor_position].geometry = (
                line.interpolate(position)
            )

    if adjusted_compressor_count:
        print(
            f"  Adjusted {adjusted_compressor_count} endpoint/co-located "
            "compressor split position(s)."
        )

    snapped_compressors = (
        gpd.GeoDataFrame(snapped_compressors_list, crs=compressors.crs)
        if snapped_compressors_list
        else gpd.GeoDataFrame(columns=compressors.columns, crs=compressors.crs)
    )

    # --- 6. Split pipelines at exact compressor projection points ---
    final_pipelines_list = []

    for pipe_pos_idx, split_distances in compressor_groups.items():
        nearest_pipe = pipelines.iloc[pipe_pos_idx]
        line = nearest_pipe.geometry

        if isinstance(line, MultiLineString):
            line = max(line.geoms, key=lambda ln: ln.length)
        if not isinstance(line, LineString) or line.is_empty:
            print(f"  Skipping split for pipeline {pipe_pos_idx}: invalid geometry.")
            continue

        total_len = line.length
        split_distances = sorted(set(split_distances))

        prev_d = 0.0
        for d in split_distances:
            if d <= prev_d or d >= total_len:
                continue  # skip degenerate / out-of-range split points
            try:
                seg = substring(line, prev_d, d)
            except Exception as exc:
                print(f"  Segment creation failed at d={d:.1f} — {exc}")
                continue
            if seg and not seg.is_empty and seg.length > 1.0:
                new_row = nearest_pipe.copy()
                new_row.geometry = seg
                final_pipelines_list.append(new_row.to_dict())
            prev_d = d

        # Final trailing segment
        if prev_d < total_len:
            try:
                seg = substring(line, prev_d, total_len)
            except Exception as exc:
                print(f"  Final segment creation failed — {exc}")
                seg = None
            if seg and not seg.is_empty and seg.length > 1.0:
                new_row = nearest_pipe.copy()
                new_row.geometry = seg
                final_pipelines_list.append(new_row.to_dict())

    # Add pipelines that were not split
    unsplit = pipelines[~pipelines.index.isin(compressor_groups.keys())]
    final_pipelines_list.extend(unsplit.to_dict("records"))

    final_pipelines = (
        gpd.GeoDataFrame(final_pipelines_list, crs=pipelines.crs)
        if final_pipelines_list
        else gpd.GeoDataFrame(columns=pipelines.columns, crs=pipelines.crs)
    )

    # Prevent a degenerate source feature at a compressor from receiving the
    # A and B virtual node IDs at two identical endpoints.
    zero_length_mask = final_pipelines.geometry.apply(
        lambda geometry: (
            geometry is None or geometry.is_empty or float(geometry.length) <= 0.01
        )
    )
    removed_zero_length = int(zero_length_mask.sum())
    if removed_zero_length:
        final_pipelines = final_pipelines.loc[~zero_length_mask].copy()
        print(
            f"  Removed {removed_zero_length} zero-length pipeline edge(s) "
            "before topology ID assignment."
        )

    # --- 7. Reassign sequential IDs ---
    final_pipelines       = final_pipelines.reset_index(drop=True)
    final_pipelines["id"] = [f"PL_{i + 1}" for i in range(len(final_pipelines))]

    snapped_compressors       = snapped_compressors.reset_index(drop=True)
    snapped_compressors["id"] = [f"CS_{i + 1}" for i in range(len(snapped_compressors))]

    # --- 8. Compute geodesic lengths (Karney, WGS84 ellipsoid, km) ---
    final_pipelines = ensure_crs(final_pipelines, OUTPUT_CRS)
    geod = Geod(ellps="WGS84")
    final_pipelines["Length"] = final_pipelines.geometry.apply(
        lambda geom: abs(geod.geometry_length(geom)) / 1000
    )

    # --- 9. Save final pipeline and compressor layers to output paths ---
    final_pipelines.to_file(out_pipelines, driver="GeoJSON")
    ensure_crs(snapped_compressors, OUTPUT_CRS).to_file(out_compressors, driver="GeoJSON")

    print("SUCCESS: Pipelines split, renumbered, and length attributes added.")
    print("SUCCESS: Compressors snapped and renumbered.")


# =============================================================================
# 2. Country and NUTS3 enrichment
# =============================================================================

def add_country_and_nuts(
    points_file: str,
    regions_file: str,
) -> None:
    """
    Enrich a point layer with country codes and NUTS3 region identifiers.

    The combined land/sea region layer contains both ``CNTR_CODE`` and
    ``NUTS_ID``. A single spatial join assigns the canonical ``country`` and
    ``nuts3`` attributes. Values that cannot be assigned are written as
    ``"N.A"``. Region names are deliberately not carried through the workflow.

    Parameters
    ----------
    points_file : str
        Path to the GeoJSON file containing point geometries (modified in-place).
    regions_file : str
        Path to ``nuts3_regions.geojson``. It must contain
        ``CNTR_CODE`` and ``NUTS_ID``.
    """
    print("Loading input files...")
    points = ensure_crs(gpd.read_file(points_file), OUTPUT_CRS)
    regions = ensure_crs(gpd.read_file(regions_file), OUTPUT_CRS)
    required = {"CNTR_CODE", "NUTS_ID"}
    missing = required.difference(regions.columns)
    if missing:
        raise ValueError(
            f"{regions_file} is missing required columns: {sorted(missing)}"
        )

    print("Assigning country and NUTS3 codes from combined land/sea regions...")
    joined = gpd.sjoin(
        points,
        regions[["CNTR_CODE", "NUTS_ID", "geometry"]],
        how="left",
        predicate="within",
    )
    joined = joined[~joined.index.duplicated(keep="first")]
    points["country"] = joined["CNTR_CODE"].reindex(points.index)
    points["nuts3"] = joined["NUTS_ID"].reindex(points.index)

    # Remove former workflow aliases so every downstream stage sees one schema.
    points = points.drop(
        columns=["Country_Code", "NUTS_3_ID", "NUTS_3_Name", "NUTS_NAME"],
        errors="ignore",
    )

    for column in ("country", "nuts3"):
        points[column] = points[column].replace(r"^\s*$", pd.NA, regex=True).fillna("N.A")

    print("Saving enriched points...")
    points.to_file(points_file, driver="GeoJSON")
    print(f"Enriched with country and NUTS3 data: {points_file}")


def assign_pipeline_regions(nodes_file: str, pipelines_file: str) -> None:
    """Copy canonical country/NUTS3 codes from endpoint nodes to pipelines."""
    nodes = gpd.read_file(nodes_file)
    pipelines = gpd.read_file(pipelines_file)
    country_by_node = nodes.set_index("id")["country"].to_dict()
    nuts3_by_node = nodes.set_index("id")["nuts3"].to_dict()

    def assigned(mapping, node_id):
        value = mapping.get(node_id)
        return "N.A" if pd.isna(value) or str(value).strip() == "" else value

    pipelines["country_start"] = pipelines["node_start"].map(
        lambda node_id: assigned(country_by_node, node_id)
    )
    pipelines["country_end"] = pipelines["node_end"].map(
        lambda node_id: assigned(country_by_node, node_id)
    )
    pipelines["nuts3_start"] = pipelines["node_start"].map(
        lambda node_id: assigned(nuts3_by_node, node_id)
    )
    pipelines["nuts3_end"] = pipelines["node_end"].map(
        lambda node_id: assigned(nuts3_by_node, node_id)
    )
    pipelines.to_file(pipelines_file, driver="GeoJSON")


# =============================================================================
# 3. Reformat nodes and pipelines
# =============================================================================

def _repair_dangling_pipeline_endpoints(
    nodes_data: dict,
    pipelines_data: dict,
    max_distance_m: float = 1000.0,
) -> dict[str, int]:
    """
    Connect degree-one pipeline endpoints to nearby existing nodes.

    A dangling endpoint is moved only to the closest eligible node within the
    configured tolerance. Pipeline interiors are deliberately not projection
    targets and this repair never splits pipelines. Candidates are searched in
    ``POSTPROCESSING_CRS`` with the radius widened by the local Web Mercator
    scale factor, 1 / cos(latitude); the final decision uses the geodesic
    distance on the WGS 84 ellipsoid, so ``max_distance_m`` is a true distance
    in metres at every latitude.
    """
    stats = {
        "merged_nodes": 0, "snapped_to_pipelines": 0,
        "split_pipelines": 0, "geometry_endpoints_synced": 0,
    }
    node_features = nodes_data.get("features", [])
    pipeline_features = pipelines_data.get("features", [])
    if not node_features or not pipeline_features:
        return stats

    # ``GeoDataFrame.from_features`` does not retain the collection-level CRS.
    # These dictionaries originate from GeoJSON, whose coordinates are WGS84.
    nodes_lonlat = gpd.GeoDataFrame.from_features(node_features, crs=OUTPUT_CRS)
    nodes_gdf = nodes_lonlat.to_crs(POSTPROCESSING_CRS)
    geod = Geod(ellps="WGS84")
    pipes_gdf = gpd.GeoDataFrame.from_features(
        pipeline_features, crs=OUTPUT_CRS
    ).to_crs(POSTPROCESSING_CRS)

    node_id_to_index = {
        str(row["id"]): idx
        for idx, row in nodes_gdf.iterrows()
        if row.get("id") is not None
    }
    node_index_to_id = {
        idx: node_id for node_id, idx in node_id_to_index.items()
    }
    node_positions = list(nodes_gdf.index)
    node_xy = np.array(
        [
            (nodes_gdf.at[idx, "geometry"].x, nodes_gdf.at[idx, "geometry"].y)
            for idx in node_positions
        ],
        dtype=float,
    )
    node_tree = cKDTree(node_xy)

    degree: dict[str, int] = defaultdict(int)
    incident: dict[str, list[int]] = defaultdict(list)
    for pipe_idx, row in pipes_gdf.iterrows():
        for column in ("node_start", "node_end"):
            node_id = row.get(column)
            if node_id is not None:
                node_id = str(node_id)
                degree[node_id] += 1
                incident[node_id].append(pipe_idx)

    dangling_ids = sorted(
        node_id for node_id, count in degree.items()
        if (
            count == 1
            and node_id in node_id_to_index
            # Every compressor port (A/B/C/...) is a permanent topology
            # anchor. Loop stations can have more than two ports, so no
            # alphabetic C_n_* port may be merged, moved, or removed here.
            and not re.fullmatch(r"C_\d+_[A-Z]+", node_id, re.IGNORECASE)
        )
    )
    removed_node_ids: set[str] = set()
    def _set_line_endpoint(pipe_idx: int, column: str, point: Point) -> None:
        line = pipes_gdf.at[pipe_idx, "geometry"]
        if not isinstance(line, LineString) or line.is_empty:
            return
        coords = list(line.coords)
        coords[0 if column == "node_start" else -1] = (point.x, point.y)
        pipes_gdf.at[pipe_idx, "geometry"] = LineString(coords)

    for dangling_id in dangling_ids:
        if dangling_id in removed_node_ids or degree.get(dangling_id) != 1:
            continue
        own_pipe_idx = incident[dangling_id][0]
        if own_pipe_idx not in pipes_gdf.index:
            continue
        own_row = pipes_gdf.loc[own_pipe_idx]
        endpoint_column = (
            "node_start"
            if str(own_row.get("node_start")) == dangling_id
            else "node_end"
        )
        other_column = "node_end" if endpoint_column == "node_start" else "node_start"
        other_id = str(own_row.get(other_column))
        point = nodes_gdf.at[node_id_to_index[dangling_id], "geometry"]
        if not isinstance(point, Point) or point.is_empty:
            continue
        point_lonlat = nodes_lonlat.at[node_id_to_index[dangling_id], "geometry"]
        # Web Mercator stretches distances by 1 / cos(latitude). Widen the
        # search radius accordingly (plus 1 % margin) and decide on geodesic
        # distance below.
        mercator_scale = 1.0 / max(math.cos(math.radians(point_lonlat.y)), 0.05)
        search_radius = max_distance_m * mercator_scale * 1.01

        # Compressor ports are deliberate station boundaries and must never
        # be used as ordinary junction candidates.
        own_match = re.fullmatch(r"(C_\d+)_[A-Z]+", dangling_id, re.IGNORECASE)
        own_base = own_match.group(1) if own_match else None
        node_candidate = None
        node_distance = float("inf")
        nearby_node_positions = node_tree.query_ball_point(
            [point.x, point.y], search_radius
        )
        for position in nearby_node_positions:
            candidate_idx = node_positions[int(position)]
            candidate_id = node_index_to_id[candidate_idx]
            if (
                candidate_id == dangling_id
                or candidate_id == other_id
                or candidate_id in removed_node_ids
                # Virtual compressor nodes are not ordinary junctions.  A
                # generated/free endpoint close to a compressor must remain
                # on its own side; merging it onto any C_x_* port can leave
                # the corresponding CompressorLine with a missing endpoint.
                or re.fullmatch(r"C_\d+_[A-Z]+", candidate_id, re.IGNORECASE)
                or (
                    own_base is not None
                    and candidate_id.startswith(own_base + "_")
                )
            ):
                continue
            candidate_point = nodes_gdf.at[candidate_idx, "geometry"]
            candidate_lonlat = nodes_lonlat.at[candidate_idx, "geometry"]
            _, _, distance = geod.inv(
                point_lonlat.x, point_lonlat.y,
                candidate_lonlat.x, candidate_lonlat.y,
            )
            distance = abs(distance)
            if distance < node_distance:
                node_distance = distance
                node_candidate = (candidate_id, candidate_point)

        # Only connect one free endpoint to another existing node. Never
        # project onto a pipeline interior and never split a target pipeline.
        if node_candidate is None or node_distance > max_distance_m:
            continue
        target_id, target_point = node_candidate
        pipes_gdf.at[own_pipe_idx, endpoint_column] = target_id
        _set_line_endpoint(own_pipe_idx, endpoint_column, target_point)
        degree[dangling_id] -= 1
        degree[target_id] += 1
        incident[target_id].append(own_pipe_idx)
        removed_node_ids.add(dangling_id)
        stats["merged_nodes"] += 1

    if removed_node_ids:
        nodes_gdf = nodes_gdf[
            ~nodes_gdf["id"].astype(str).isin(removed_node_ids)
        ].copy()

    # Enforce the core topology invariant after all sequential merge/split
    # operations: stored line endpoints and referenced node coordinates must
    # be exactly identical. A junction reused by a later repair can otherwise
    # leave an earlier split segment with a stale endpoint coordinate.
    final_node_points = {
        str(row["id"]): row.geometry
        for _, row in nodes_gdf.iterrows()
        if row.get("id") is not None
        and isinstance(row.geometry, Point)
        and not row.geometry.is_empty
    }
    for pipe_idx, row in pipes_gdf.iterrows():
        line = row.geometry
        if not isinstance(line, LineString) or line.is_empty:
            continue
        coords = list(line.coords)
        changed = False
        for coordinate_index, reference_field in (
            (0, "node_start"), (-1, "node_end")
        ):
            node_point = final_node_points.get(str(row.get(reference_field)))
            if node_point is None:
                continue
            expected = (float(node_point.x), float(node_point.y))
            if coords[coordinate_index][:2] != expected:
                coords[coordinate_index] = expected
                changed = True
        if changed:
            pipes_gdf.at[pipe_idx, "geometry"] = LineString(coords)
            stats["geometry_endpoints_synced"] += 1

    # Appending a split row via ``.loc`` can drop the CRS metadata in older
    # GeoPandas releases, even though all coordinates remain metric.
    if pipes_gdf.crs is None:
        pipes_gdf = pipes_gdf.set_crs(POSTPROCESSING_CRS)
    if nodes_gdf.crs is None:
        nodes_gdf = nodes_gdf.set_crs(POSTPROCESSING_CRS)
    pipes_wgs84 = pipes_gdf.to_crs(OUTPUT_CRS)
    nodes_wgs84 = nodes_gdf.to_crs(OUTPUT_CRS)
    if "Length" in pipes_wgs84.columns:
        pipes_wgs84["Length"] = pipes_wgs84.geometry.apply(
            lambda geom: abs(geod.geometry_length(geom)) / 1000
        )

    nodes_data["features"] = json.loads(nodes_wgs84.to_json())["features"]
    pipelines_data["features"] = json.loads(pipes_wgs84.to_json())["features"]
    return stats


def reformat_nodes_and_pipelines(
    compressors_path: str,
    nodes_path: str,
    pipelines_path: str,
    compressorlines_path: str | None = None,
) -> None:
    """
    Standardise the node, compressor, and pipeline layers after topology
    integration.

    Steps
    -----
    1. Duplicate each compressor into two virtual nodes (_A / _B) and append
       them to the node layer.
    2. Add default level columns (Level S / M / L) to all nodes.
    3. Save the merged node layer.
    4. Build a KD-tree over node coordinates and assign ``node_start`` /
       ``node_end`` to every pipeline based on endpoint proximity.
    5. Derive ``country_start``, ``country_end``, ``nuts3_start``, and
       ``nuts3_end`` from the matched nodes.
    6. Normalise pressure values (MPa → bar) and coerce to float.
    7. Save the updated pipeline layer.

    Parameters
    ----------
    compressors_path : str
        Path to the compressor GeoJSON.
    nodes_path : str
        Path to the nodes GeoJSON (modified in-place with merged compressors).
    pipelines_path : str
        Path to the pipeline GeoJSON (modified in-place).
    """
    gdf_nodes = gpd.read_file(nodes_path)
    gdf_compr = gpd.read_file(compressors_path)
    mapped_topology = bool(compressorlines_path and os.path.exists(compressorlines_path))

    # --- 1. Duplicate compressors into _A / _B virtual nodes ---
    if not mapped_topology:
        gdf_compr["id_start"] = gdf_compr["id"].astype(str) + "_A"
        gdf_compr["id_end"]   = gdf_compr["id"].astype(str) + "_B"

        # Store sub-node references as edge topology attributes on the compressor
        gdf_compr["node_start"] = gdf_compr["id_start"]
        gdf_compr["node_end"]   = gdf_compr["id_end"]
        gdf_compr.to_file(compressors_path, driver="GeoJSON", encoding="utf-8")

        compr_a      = gdf_compr.copy()
        compr_b      = gdf_compr.copy()
        compr_a["id"] = compr_a["id_start"]
        compr_b["id"] = compr_b["id_end"]

    # --- 2. Merge node sets and add level columns ---
    gdf_all = (gdf_nodes.copy() if mapped_topology else
               pd.concat([gdf_nodes, compr_a, compr_b], ignore_index=True))
    for col in ["Level S", "Level M", "Level L"]:
        gdf_all[col] = 1

    # --- 3. Save merged nodes ---
    gdf_all.to_file(nodes_path, driver="GeoJSON", encoding="utf-8")
    print(f"SUCCESS: Nodes saved to: {nodes_path}")

    # --- 4. Build KD-tree over merged node coordinates ---
    with open(nodes_path, encoding="utf-8") as f:
        nodes_data = json.load(f)

    node_coords  = []
    node_ids     = []
    id_to_country = {}
    id_to_nuts    = {}

    for feature in nodes_data["features"]:
        geom    = shape(feature["geometry"])
        node_id = feature["properties"]["id"]
        node_coords.append((geom.x, geom.y))
        node_ids.append(node_id)
        id_to_country[node_id] = feature["properties"].get("country") or "N.A"
        id_to_nuts[node_id]    = feature["properties"].get("nuts3") or "N.A"

    tree = cKDTree(node_coords)
    compressor_usage_count: dict[str, int] = defaultdict(int)
    generated_endpoint_ids: dict[tuple[float, float], str] = {}
    numeric_node_ids = [
        int(match.group(1))
        for node_id in node_ids
        if (match := re.fullmatch(r"N_(\d+)", str(node_id)))
    ]
    next_node_number = max(numeric_node_ids, default=0) + 1

    def _find_node(coord):
        nonlocal next_node_number
        dist, idx = tree.query(coord)
        if dist > 1e-6:
            # Some source pipeline endpoints have no corresponding source
            # node.  A pipeline must never leave this phase with a blank
            # topology reference, so create one deterministic endpoint node
            # at the actual line coordinate. Reuse it when several pipelines
            # share exactly the same endpoint.
            key = (round(float(coord[0]), 10), round(float(coord[1]), 10))
            existing = generated_endpoint_ids.get(key)
            if existing is not None:
                return existing
            generated_id = f"N_{next_node_number}"
            next_node_number += 1
            generated_endpoint_ids[key] = generated_id
            nodes_data["features"].append(
                {
                    "type": "Feature",
                    "properties": {
                        "id": generated_id,
                        "country": "N.A",
                        "nuts3": "N.A",
                        "generated_reason": "missing_pipeline_endpoint",
                    },
                    "geometry": {
                        "type": "Point",
                        "coordinates": [float(coord[0]), float(coord[1])],
                    },
                }
            )
            id_to_country[generated_id] = "N.A"
            id_to_nuts[generated_id] = "N.A"
            return generated_id
        nid = node_ids[idx]
        if not mapped_topology and (nid.endswith("_A") or nid.endswith("_B")):
            base_id  = nid[:-2]
            selected = base_id + ("_A" if compressor_usage_count[base_id] == 0 else "_B")
            compressor_usage_count[base_id] += 1
            return selected
        return nid

    # --- 5. Assign node IDs and country metadata to pipelines ---
    with open(pipelines_path, encoding="utf-8") as f:
        pipelines_data = json.load(f)

    for feature in pipelines_data["features"]:
        props = feature["properties"]
        line  = shape(feature["geometry"])

        for legacy_field in (
            "Start_Node", "End_Node", "Country_Start", "Country_End",
            "NUTS3_Start", "NUTS3_End",
        ):
            props.pop(legacy_field, None)

        start_node = _find_node(line.coords[0])
        end_node   = _find_node(line.coords[-1])

        props["node_start"]    = start_node
        props["node_end"]      = end_node
        props["country_start"] = id_to_country.get(start_node) or "N.A"
        props["country_end"]   = id_to_country.get(end_node) or "N.A"
        props["nuts3_start"]   = id_to_nuts.get(start_node) or "N.A"
        props["nuts3_end"]     = id_to_nuts.get(end_node) or "N.A"

    def _compressor_side(node_id):
        match = re.fullmatch(r"(C_\d+)_([AB])", str(node_id or ""))
        return match.groups() if match else (None, None)

    # The compressor asset is the sole connection between its A/B sides. A
    # pipeline connecting the same pair would be an electrical-style bypass.
    retained_pipeline_features = []
    removed_compressor_bypasses = 0
    for feature in pipelines_data["features"]:
        props = feature.get("properties") or {}
        start_base, start_side = _compressor_side(props.get("node_start"))
        end_base, end_side = _compressor_side(props.get("node_end"))
        is_bypass = (not mapped_topology and
            start_base is not None
            and start_base == end_base
            and {start_side, end_side} == {"A", "B"}
        )
        if is_bypass:
            removed_compressor_bypasses += 1
        else:
            retained_pipeline_features.append(feature)
    pipelines_data["features"] = retained_pipeline_features
    if removed_compressor_bypasses:
        for pipeline_number, feature in enumerate(
            pipelines_data["features"], start=1
        ):
            feature.setdefault("properties", {})["id"] = f"PL_{pipeline_number}"
        print(
            f"  Removed {removed_compressor_bypasses} pipeline compressor "
            "A/B bypass edge(s)."
        )

    repair_stats = _repair_dangling_pipeline_endpoints(
        nodes_data, pipelines_data, max_distance_m=1000.0
    )
    referenced_node_ids = {
        str(props.get(field))
        for feature in pipelines_data.get("features", [])
        for props in [feature.get("properties") or {}]
        for field in ("node_start", "node_end")
        if props.get(field) is not None
    }
    nodes_before_cleanup = len(nodes_data.get("features", []))
    nodes_data["features"] = [
        feature for feature in nodes_data.get("features", [])
        if (
            not str((feature.get("properties") or {}).get("id", "")).startswith("N_")
            or str((feature.get("properties") or {}).get("id")) in referenced_node_ids
        )
    ]
    removed_unconnected_nodes = nodes_before_cleanup - len(nodes_data["features"])
    if removed_unconnected_nodes:
        print(
            f"  Removed {removed_unconnected_nodes} unconnected ordinary node(s)."
        )
    if generated_endpoint_ids or any(repair_stats.values()) or removed_unconnected_nodes:
        with open(nodes_path, "w", encoding="utf-8") as f:
            json.dump(nodes_data, f, ensure_ascii=False)
    if any(repair_stats.values()):
        print(
            "  Connected free endpoints to existing nodes within 1 km: "
            f"{repair_stats['merged_nodes']} endpoint connection(s), "
            f"{repair_stats['geometry_endpoints_synced']} geometry endpoint(s) synced."
        )
    if generated_endpoint_ids:
        print(
            "  Created "
            f"{len(generated_endpoint_ids)} missing pipeline endpoint node(s)."
        )

    # Keep compressor asset geometry byte-for-byte aligned with its virtual
    # node coordinates. Independent CRS round-trips can otherwise create tiny
    # floating differences that exact-equality topology checkers flag.
    node_geometry_by_id = {
        str((feature.get("properties") or {}).get("id")): feature.get("geometry")
        for feature in nodes_data.get("features", [])
    }
    with open(compressors_path, encoding="utf-8") as f:
        compressors_data = json.load(f)
    synced_compressors = 0
    for feature in compressors_data.get("features", []):
        props = feature.get("properties") or {}
        node_geometry = node_geometry_by_id.get(str(props.get("node_start")))
        if (not mapped_topology and node_geometry is not None
                and feature.get("geometry") != node_geometry):
            feature["geometry"] = json.loads(json.dumps(node_geometry))
            synced_compressors += 1
    if synced_compressors:
        with open(compressors_path, "w", encoding="utf-8") as f:
            json.dump(compressors_data, f, ensure_ascii=False)
        print(
            f"  Synchronized {synced_compressors} compressor geometries "
            "with their virtual nodes."
        )

    # --- 6. Normalise pressure values ---
    for feature in pipelines_data["features"]:
        raw = feature["properties"].get("Pressure", "")
        value = None

        if isinstance(raw, (int, float)):
            value = float(raw)
        elif isinstance(raw, str):
            s = raw.strip().lower()
            if "mpa" in s:
                m = re.search(r"([\d.,]+)", s)
                if m:
                    try:
                        value = float(m.group(1).replace(",", ".")) * 10  # MPa → bar
                    except ValueError:
                        pass
            elif any(u in s for u in ("bar", "bars", "b")) or re.search(r"\d", s):
                m = re.search(r"([\d.,]+)", s)
                if m:
                    try:
                        value = float(m.group(1).replace(",", "."))
                    except ValueError:
                        pass

        feature["properties"]["Pressure"] = value

    # --- 7. Save pipelines ---
    with open(pipelines_path, "w", encoding="utf-8") as f:
        json.dump(pipelines_data, f)
    print(f"SUCCESS: Pipelines updated and saved to: {pipelines_path}")


# =============================================================================
# 4. Structure final output
# =============================================================================


def propagate_pressure_to_nodes(pipelines_path: str, nodes_path: str) -> int:
    """
    Propagate pipeline pressure values to their connected nodes.

    For each pipeline with a non-null *pressure_upper* value both its
    *node_start* and *node_end* receive that pressure as *pressure_upper*.
    When multiple pipelines connect to the same node the highest pressure
    wins.  *pressure_lower* is added as an empty column (reserved for manual
    or future enrichment).

    Parameters
    ----------
    pipelines_path : str
        Path to the final pipelines GeoJSON (requires *node_start*,
        *node_end*, *pressure_upper* columns — produced by
        ``structure_final_output``).
    nodes_path : str
        Path to the final nodes GeoJSON (requires *id* column).

    Returns
    -------
    int
        Number of nodes that received a *pressure_upper* value.
    """
    gdf_pipes = gpd.read_file(pipelines_path)
    gdf_nodes = gpd.read_file(nodes_path)

    # Build node_id → max pressure mapping
    pressure_map: dict = {}
    for _, row in gdf_pipes.iterrows():
        p = row.get("pressure_upper")
        if p is None or (isinstance(p, float) and np.isnan(p)):
            continue
        try:
            p_val = float(p)
        except (TypeError, ValueError):
            continue
        for node_col in ("node_start", "node_end"):
            nid = row.get(node_col)
            if nid is None or (isinstance(nid, float) and np.isnan(nid)):
                continue
            nid_str = str(nid)
            if nid_str not in pressure_map or p_val > pressure_map[nid_str]:
                pressure_map[nid_str] = p_val

    # Apply to node layer
    gdf_nodes["pressure_upper"] = (
        gdf_nodes["id"].astype(str).map(pressure_map)
    )
    gdf_nodes["pressure_lower"] = None

    n_enriched = int(gdf_nodes["pressure_upper"].notna().sum())
    print(f"  Nodes with pressure_upper: {n_enriched} / {len(gdf_nodes)}")

    # Enforce final column order
    NODE_FINAL = ["id", "pressure_upper", "pressure_lower", "country", "nuts3", "geometry"]
    gdf_nodes = gdf_nodes[[c for c in NODE_FINAL if c in gdf_nodes.columns]]
    gdf_nodes.to_file(nodes_path, driver="GeoJSON")
    return n_enriched


def _normalise_pipeline_diameter_columns(gdf_pipes: gpd.GeoDataFrame) -> None:
    """Keep the original source diameter separate from the snapped diameter."""
    candidates = (
        "Diameter_raw",
        "diameter_raw",
        "Diameter",
        "Diameter_mm",
        "diameter_mm",
        "diameter",
    )
    columns = [column for column in candidates if column in gdf_pipes.columns]
    if not columns:
        return

    raw_diameter = pd.to_numeric(gdf_pipes[columns[0]], errors="coerce")
    for column in columns[1:]:
        raw_diameter = raw_diameter.combine_first(
            pd.to_numeric(gdf_pipes[column], errors="coerce")
        )
    gdf_pipes["diameter_raw"] = raw_diameter
    gdf_pipes["diameter_mm"] = raw_diameter
    gdf_pipes.drop(
        columns=[
            column
            for column in columns
            if column not in {"diameter_mm", "diameter_raw"}
        ],
        inplace=True,
    )


def _normalise_pipeline_pressure_columns(gdf_pipes: gpd.GeoDataFrame) -> None:
    """Consolidate pressure inputs under internal names before final export."""
    normalized: dict[str, pd.Series] = {}
    all_candidates: set[str] = set()
    for internal, candidates in (
        (
            "pressure_bar",
            ("pressure_bar", "Pressure_bar", "Pressure_Bar", "PRESSURE_BAR",
             "pressure_upper", "Pressure"),
        ),
        (
            "pressure_min_bar",
            ("pressure_min_bar", "Pressure_min_bar", "Pressure_min",
             "pressure_lower", "pressure_min"),
        ),
    ):
        positions = [
            index
            for candidate in candidates
            for index, column in enumerate(gdf_pipes.columns)
            if column == candidate
        ]
        all_candidates.update(candidates)
        values = pd.Series(np.nan, index=gdf_pipes.index, dtype=float)
        for position in positions:
            values = values.combine_first(
                pd.to_numeric(gdf_pipes.iloc[:, position], errors="coerce")
            )
        normalized[internal] = values
    gdf_pipes.drop(
        columns=[column for column in gdf_pipes.columns if column in all_candidates],
        inplace=True,
    )
    for internal, values in normalized.items():
        gdf_pipes[internal] = values


def _normalise_pipeline_provenance_columns(
    gdf_pipes: gpd.GeoDataFrame,
) -> None:
    """Consolidate legacy source fields under final pipeline provenance names."""
    normalized: dict[str, pd.Series] = {}
    consumed_aliases: set[str] = set()
    for public, aliases in (
        ("element_provenance", ("element_provenance", "source", "Source")),
        ("diameter_provenance", ("diameter_provenance", "diameter_source")),
        ("pressure_upper_provenance", (
            "pressure_upper_provenance", "pressure_source",
        )),
        ("pressure_lower_provenance", ("pressure_lower_provenance",)),
    ):
        present = [
            position
            for alias in aliases
            for position, column in enumerate(gdf_pipes.columns)
            if column == alias
        ]
        consumed_aliases.update(aliases)
        if present:
            values = gdf_pipes.iloc[:, present[0]].replace(
                r"^\s*$", np.nan, regex=True
            )
            for position in present[1:]:
                candidate = gdf_pipes.iloc[:, position].replace(
                    r"^\s*$", np.nan, regex=True
                )
                values = values.combine_first(candidate)
            normalized[public] = values
    gdf_pipes.drop(
        columns=[
            column for column in gdf_pipes.columns if column in consumed_aliases
        ],
        inplace=True,
    )
    for public, values in normalized.items():
        gdf_pipes[public] = values
    for column in (
        "element_provenance",
        "diameter_provenance",
        "pressure_upper_provenance",
        "pressure_lower_provenance",
    ):
        if column in gdf_pipes.columns:
            gdf_pipes[column] = gdf_pipes[column].replace(PROVENANCE_LABELS)
    if "pressure_upper_provenance" in gdf_pipes.columns:
        pressure_values = pd.to_numeric(
            gdf_pipes.get(
                "pressure_bar",
                pd.Series(np.nan, index=gdf_pipes.index),
            ),
            errors="coerce",
        )
        gdf_pipes.loc[pressure_values.isna(), "pressure_upper_provenance"] = None
    if "element_provenance" not in gdf_pipes.columns:
        gdf_pipes["element_provenance"] = "ENTSOG"
    else:
        gdf_pipes["element_provenance"] = (
            gdf_pipes["element_provenance"]
            .replace(r"^\s*$", "ENTSOG", regex=True)
            .fillna("ENTSOG")
        )
    # Pipeline Research elements are fully protected during matching, so a known
    # upper pressure on them without its own provenance is manually researched.
    if "pressure_upper_provenance" not in gdf_pipes.columns:
        gdf_pipes["pressure_upper_provenance"] = None
    upper_values = pd.to_numeric(
        gdf_pipes.get("pressure_bar", pd.Series(np.nan, index=gdf_pipes.index)),
        errors="coerce",
    )
    upper_provenance = gdf_pipes["pressure_upper_provenance"].replace(
        r"^\s*$", np.nan, regex=True
    )
    gdf_pipes.loc[
        upper_values.notna()
        & upper_provenance.isna()
        & (gdf_pipes["element_provenance"] == "Pipeline Research"),
        "pressure_upper_provenance",
    ] = "Pipeline Research"
    # Matching transfers no lower pressures, so a known lower pressure without
    # its own provenance comes from the element source (Pipeline Research).
    lower_values = pd.to_numeric(
        gdf_pipes.get("pressure_min_bar", pd.Series(np.nan, index=gdf_pipes.index)),
        errors="coerce",
    )
    if "pressure_lower_provenance" not in gdf_pipes.columns:
        gdf_pipes["pressure_lower_provenance"] = None
    lower_provenance = gdf_pipes["pressure_lower_provenance"].replace(
        r"^\s*$", np.nan, regex=True
    )
    fill_mask = lower_values.notna() & lower_provenance.isna()
    gdf_pipes.loc[fill_mask, "pressure_lower_provenance"] = (
        gdf_pipes.loc[fill_mask, "element_provenance"]
    )
    gdf_pipes.loc[lower_values.isna(), "pressure_lower_provenance"] = None


# =============================================================================
# Short pipes (optional manual input)
# =============================================================================

SHORTPIPE_FIELDS = (
    "node_start", "node_end", "country_start", "country_end",
    "nuts3_start", "nuts3_end",
)
# Short pipes keep the years of their source pipeline. During matching the
# start year is still named StartYear1 (renamed later by structure_final_output).
SHORTPIPE_YEAR_FIELDS = {
    "year_start": (("year_start", "StartYear1", "Start Year"), 0),
    "year_end": (("year_end", "StopYear"), 9999),
}


def _shortpipe_year(props: dict, aliases: tuple[str, ...], default: int) -> int:
    """Return the first valid year among *aliases*, else *default*."""
    for alias in aliases:
        value = pd.to_numeric(props.get(alias), errors="coerce")
        if pd.notna(value) and value > 0:
            return int(round(float(value)))
    return default
# Diagnostics fields that hold positional indices into pipelines.geojson.
_DIAGNOSTIC_INDEX_FIELDS = ("entsog_feat_idxs", "enriched_feat_idxs")


def _normalise_source_id(value) -> str:
    """Return an input pipeline ID as text without a trailing ``.0``."""
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return re.sub(r"\.0$", "", str(value).strip())


def _read_shortpipe_ids(shortpipes_manual_path: str | None) -> set[str]:
    """Read the input pipeline IDs listed in ``shortpipes_manual.xlsx``."""
    if not shortpipes_manual_path or not os.path.isfile(shortpipes_manual_path):
        return set()
    table = pd.read_excel(shortpipes_manual_path)
    id_column = next(
        (column for column in table.columns if str(column).strip().lower() == "id"),
        None,
    )
    if id_column is None:
        raise ValueError(f"{shortpipes_manual_path} requires an 'id' column.")
    return {
        source_id
        for source_id in (_normalise_source_id(value) for value in table[id_column])
        if source_id
    }


def _remap_diagnostics(diagnostics_path: str, index_map: dict[int, int]) -> int:
    """Rewrite pipeline indices in a match-diagnostics file after removals.

    Indices of removed pipelines are dropped. Diagnostics whose route covered
    only removed pipelines are deleted, so they do not count as matches.
    Returns the number of deleted diagnostics.
    """
    with open(diagnostics_path, encoding="utf-8") as handle:
        diagnostics = json.load(handle)
    kept_features = []
    removed = 0
    for feature in diagnostics.get("features", []):
        props = feature.get("properties") or {}
        covered_before = props.get("entsog_feat_idxs") or []
        for field in _DIAGNOSTIC_INDEX_FIELDS:
            if field in props and props[field] is not None:
                props[field] = sorted(
                    index_map[int(index)]
                    for index in props[field]
                    if int(index) in index_map
                )
        transferred = props.get("transferred_attributes")
        if isinstance(transferred, dict):
            props["transferred_attributes"] = {
                str(index_map[int(key)]): value
                for key, value in transferred.items()
                if str(key).lstrip("-").isdigit() and int(key) in index_map
            }
        if covered_before and not props.get("entsog_feat_idxs"):
            removed += 1
            continue
        feature["properties"] = props
        kept_features.append(feature)
    diagnostics["features"] = kept_features
    with open(diagnostics_path, "w", encoding="utf-8") as handle:
        json.dump(diagnostics, handle, ensure_ascii=False)
    return removed


def extract_shortpipes(
    pipelines_path: str,
    shortpipes_manual_path: str | None,
    out_shortpipes: str,
    diagnostics_paths=(),
) -> dict:
    """Move manually listed short pipes from the pipeline layer to their own layer.

    ``shortpipes_manual.xlsx`` lists IDs of ``input/initial/topology/pipelines.geojson``.
    Every pipeline segment derived from such an input pipeline (also after
    splits at compressors and crossings) is removed from *pipelines_path* and
    written to *out_shortpipes* with the structure of ``controlvalves.geojson``:
    ``id`` (``SP_1``, ``SP_2``, ...), node and region references, and the
    ``year_start``/``year_end`` of the source pipeline (defaults 0/9999).

    Run after matching: the short pipes stay in the routing graph during
    matching, so the optional input does not change the matching of other
    pipelines. Positional pipeline indices in *diagnostics_paths* are remapped,
    so matching statistics exclude short pipes. The helper column
    ``_source_pipeline_id`` is removed from all pipelines. Without the Excel
    file (or with an empty list) only that column is removed.
    """
    shortpipe_ids = _read_shortpipe_ids(shortpipes_manual_path)
    with open(pipelines_path, encoding="utf-8") as handle:
        pipelines = json.load(handle)
    features = pipelines.get("features", [])

    if shortpipe_ids and not any(
        "_source_pipeline_id" in (feature.get("properties") or {})
        for feature in features
    ):
        raise ValueError(
            "Cannot extract short pipes: pipelines have no _source_pipeline_id."
        )

    kept_features, shortpipe_features = [], []
    index_map: dict[int, int] = {}
    found_ids: set[str] = set()
    for old_index, feature in enumerate(features):
        props = feature.get("properties") or {}
        source_id = _normalise_source_id(props.pop("_source_pipeline_id", None))
        feature["properties"] = props
        if source_id and source_id in shortpipe_ids:
            found_ids.add(source_id)
            shortpipe_props = {"id": f"SP_{len(shortpipe_features) + 1}"}
            shortpipe_props.update({
                field: props.get(field) for field in SHORTPIPE_FIELDS
            })
            shortpipe_props.update({
                field: _shortpipe_year(props, aliases, default)
                for field, (aliases, default) in SHORTPIPE_YEAR_FIELDS.items()
            })
            shortpipe_features.append({
                "type": "Feature",
                "properties": shortpipe_props,
                "geometry": feature.get("geometry"),
            })
        else:
            index_map[old_index] = len(kept_features)
            kept_features.append(feature)

    missing_ids = sorted(shortpipe_ids - found_ids)
    if missing_ids:
        print(
            f"  WARNING: {len(missing_ids)} short-pipe ID(s) not found in the "
            f"pipeline layer: {', '.join(missing_ids[:20])}"
        )

    pipelines["features"] = kept_features
    with open(pipelines_path, "w", encoding="utf-8") as handle:
        json.dump(pipelines, handle, ensure_ascii=False)

    removed_diagnostics = 0
    if shortpipe_features:
        shortpipes = {"type": "FeatureCollection", "name": "shortpipes"}
        if "crs" in pipelines:
            shortpipes["crs"] = pipelines["crs"]
        shortpipes["features"] = shortpipe_features
        os.makedirs(os.path.dirname(out_shortpipes) or ".", exist_ok=True)
        with open(out_shortpipes, "w", encoding="utf-8") as handle:
            json.dump(shortpipes, handle, ensure_ascii=False)
        for diagnostics_path in diagnostics_paths or ():
            if diagnostics_path and os.path.isfile(diagnostics_path):
                removed_diagnostics += _remap_diagnostics(diagnostics_path, index_map)
    elif os.path.isfile(out_shortpipes):
        # Remove a short-pipe layer left over from an earlier run.
        os.remove(out_shortpipes)

    return {
        "listed_ids": len(shortpipe_ids),
        "found_ids": len(found_ids),
        "shortpipes": len(shortpipe_features),
        "pipelines": len(kept_features),
        "removed_diagnostics": removed_diagnostics,
    }


def _shortpipe_layer_path(pipelines_path: str) -> str:
    """Return the short-pipe layer stored next to *pipelines_path*."""
    return os.path.join(os.path.dirname(pipelines_path), "shortpipes.geojson")


def _shortpipe_node_ids(pipelines_path: str) -> set[str]:
    """Return all node IDs referenced by the short-pipe layer, if present."""
    path = _shortpipe_layer_path(pipelines_path)
    if not os.path.isfile(path):
        return set()
    with open(path, encoding="utf-8") as handle:
        features = json.load(handle).get("features", [])
    return {
        str(value).strip()
        for feature in features
        for value in (
            (feature.get("properties") or {}).get("node_start"),
            (feature.get("properties") or {}).get("node_end"),
        )
        if value is not None and str(value).strip()
    }


def structure_final_output(
    pipelines_path: str,
    nodes_path: str,
    compressors_path: str,
    storages_path: str,
    powerplants_path: str,
    lng_path: str,
    productions_path: str,
    compressorlines_path: str | None = None,
) -> None:
    """Normalize all final GeoJSON layers to their canonical output schemas."""

    def _normalise_year_defaults(gdf):
        for col, default in (("year_start", 0), ("year_end", 9999)):
            if col not in gdf.columns:
                gdf[col] = default
            values = pd.to_numeric(gdf[col], errors="coerce")
            gdf[col] = values.fillna(default).round(0).astype("Int64")
        return gdf

    def _normalise_region_defaults(gdf, columns=("country", "nuts3")):
        """Ensure canonical region fields exist and use ``N.A`` when unknown."""
        for column in columns:
            if column not in gdf.columns:
                gdf[column] = "N.A"
            else:
                gdf[column] = (
                    gdf[column]
                    .replace(r"^\s*$", pd.NA, regex=True)
                    .fillna("N.A")
                )
        return gdf

    def _unit_sphere_xyz(lon_deg, lat_deg):
        """Map lon/lat (degrees) to 3-D points on the unit sphere."""
        lon = np.radians(np.asarray(lon_deg, dtype=float))
        lat = np.radians(np.asarray(lat_deg, dtype=float))
        return np.column_stack(
            (np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat))
        )

    def _assign_nearest_node(points_gdf, nodes_gdf):
        """Link each point to the node with the smallest great-circle distance.

        Straight-line chord distance between points on the unit sphere grows
        monotonically with great-circle distance, so a KD-tree on 3-D
        unit-sphere coordinates returns the great-circle nearest node. This
        avoids the latitude-dependent bias of Euclidean distance in degrees.
        """
        if points_gdf.empty or nodes_gdf.empty or "geometry" not in points_gdf.columns:
            return points_gdf
        points_lonlat = ensure_crs(points_gdf, OUTPUT_CRS, source_crs=OUTPUT_CRS)
        nodes_lonlat = ensure_crs(nodes_gdf, OUTPUT_CRS, source_crs=OUTPUT_CRS)
        valid_nodes = [
            (str(row["id"]), row.geometry)
            for _, row in nodes_lonlat.iterrows()
            if row.geometry is not None and not row.geometry.is_empty
        ]
        if not valid_nodes:
            return points_gdf
        node_ids = [node_id for node_id, _ in valid_nodes]
        tree = cKDTree(
            _unit_sphere_xyz(
                [geom.x for _, geom in valid_nodes],
                [geom.y for _, geom in valid_nodes],
            )
        )

        assigned = []
        for geom in points_lonlat.geometry:
            if geom is None or geom.is_empty:
                assigned.append(None)
                continue
            _, idx = tree.query(_unit_sphere_xyz([geom.x], [geom.y])[0])
            assigned.append(node_ids[int(idx)])
        points_gdf["node"] = assigned
        return points_gdf

    def _load_dn_diameter_classes() -> np.ndarray:
        path = Path(__file__).resolve().parents[2] / "input" / "initial" / "manual_input" / "candidate_diameters.xlsx"
        if not path.exists():
            warnings.warn(
                f"DN diameter class file not found: {path}. Known diameters will not be snapped.",
                stacklevel=2,
            )
            return np.array([], dtype=float)
        try:
            df = pd.read_excel(path, header=None)
            values = pd.to_numeric(df.values.ravel(), errors="coerce")
            values = values[~np.isnan(values)].astype(float)
            values = values[values > 0]
            return np.sort(np.unique(values))
        except Exception as exc:
            warnings.warn(
                f"Could not read DN diameter classes from {path}: {exc}. "
                "Known diameters will not be snapped.",
                stacklevel=2,
            )
            return np.array([], dtype=float)

    def _snap_series_to_dn(values: pd.Series, dn_classes: np.ndarray) -> pd.Series:
        numeric = pd.to_numeric(values, errors="coerce")
        if len(dn_classes) == 0:
            return numeric.round(0)

        snapped = numeric.copy()
        mask = numeric.notna() & (numeric > 0)
        if mask.any():
            raw = numeric.loc[mask].to_numpy(dtype=float)
            nearest_idx = np.abs(raw[:, None] - dn_classes[None, :]).argmin(axis=1)
            snapped.loc[mask] = dn_classes[nearest_idx]
        return snapped.round(0)

    # --- Pipelines --------------------------------------------------------
    gdf_pipes = gpd.read_file(pipelines_path)

    # Matching stages are intended to enrich attributes, but reconstructed
    # geometries can occasionally close a previously open line after the
    # initial topology generation.  A closed line with one referenced node
    # is a graph self-loop.  Split it here as a final safety net and create a
    # real midpoint node so both resulting edges have distinct endpoints.
    gdf_nodes_for_loops = gpd.read_file(nodes_path)
    start_column = "Start_Node" if "Start_Node" in gdf_pipes.columns else "node_start"
    end_column = "End_Node" if "End_Node" in gdf_pipes.columns else "node_end"
    closed_rows = []
    closed_count = 0
    numeric_node_ids = [
        int(match.group(1))
        for value in gdf_nodes_for_loops.get("id", pd.Series(dtype=object)).astype(str)
        if (match := re.fullmatch(r"N_(\d+)", value))
    ]
    next_node_number = max(numeric_node_ids, default=0) + 1
    node_by_id = {
        str(row.get("id")): row
        for _, row in gdf_nodes_for_loops.iterrows()
        if row.get("id") is not None
    }
    for _, pipeline in gdf_pipes.iterrows():
        geometry = pipeline.geometry
        is_self_loop = (
            start_column in pipeline.index
            and end_column in pipeline.index
            and pd.notna(pipeline.get(start_column))
            and str(pipeline.get(start_column)) == str(pipeline.get(end_column))
        )
        if not (
            is_self_loop
            and isinstance(geometry, LineString)
            and not geometry.is_empty
            and geometry.length > 0
        ):
            closed_rows.append(pipeline.to_dict())
            continue

        midpoint_distance = geometry.length / 2.0
        first_geometry = substring(geometry, 0.0, midpoint_distance)
        second_geometry = substring(geometry, midpoint_distance, geometry.length)
        if (
            first_geometry is None or first_geometry.is_empty
            or second_geometry is None or second_geometry.is_empty
        ):
            closed_rows.append(pipeline.to_dict())
            continue

        midpoint_id = f"N_{next_node_number}"
        next_node_number += 1
        original_node_id = str(pipeline.get(start_column))
        template = node_by_id.get(original_node_id)
        node_values = {
            column: (template.get(column) if template is not None else None)
            for column in gdf_nodes_for_loops.columns
            if column != "geometry"
        }
        node_values["id"] = midpoint_id
        if "generated_reason" in gdf_nodes_for_loops.columns:
            node_values["generated_reason"] = "matched_pipeline_self_loop"
        node_values["geometry"] = Point(first_geometry.coords[-1])
        gdf_nodes_for_loops = gpd.GeoDataFrame(
            pd.concat(
                [gdf_nodes_for_loops, gpd.GeoDataFrame([node_values], crs=gdf_nodes_for_loops.crs)],
                ignore_index=True,
            ),
            geometry="geometry",
            crs=gdf_nodes_for_loops.crs,
        )

        first = pipeline.copy()
        second = pipeline.copy()
        first.geometry = first_geometry
        second.geometry = second_geometry
        first[end_column] = midpoint_id
        second[start_column] = midpoint_id
        closed_rows.extend([first.to_dict(), second.to_dict()])
        closed_count += 1

    if closed_count:
        gdf_pipes = gpd.GeoDataFrame(closed_rows, geometry="geometry", crs=gdf_pipes.crs)
        gdf_pipes = gdf_pipes.reset_index(drop=True)
        id_column = "ID" if "ID" in gdf_pipes.columns else "id"
        gdf_pipes[id_column] = [f"PL_{number}" for number in range(1, len(gdf_pipes) + 1)]
        geod = Geod(ellps="WGS84")
        length_column = next(
            (
                column
                for column in ("Length", "length", "Length_km", "length_km")
                if column in gdf_pipes.columns
            ),
            "Length",
        )
        gdf_pipes[length_column] = gdf_pipes.geometry.apply(
            lambda geometry: abs(geod.geometry_length(geometry)) / 1000.0
        )
        gdf_nodes_for_loops.to_file(nodes_path, driver="GeoJSON")
        print(
            f"  Split {closed_count} post-matching pipeline self-loop(s) "
            "and added midpoint node(s)."
        )

    # Pre-consolidate column pairs that would become duplicates after rename
    # (e.g. OSM adds lowercase 'name'/'operator' while ENTSOG keeps uppercase).
    # combine_first keeps the first non-null value; the source column is dropped.
    _pipe_consolidate = [
        ("Name",     "name"),
        ("Operator", "operator"),
        ("Length",   "length"),
        ("Source",   "element_provenance"),
        ("Pressure", "pressure"),
        ("Pressure_min", "pressure_min_bar"),
    ]
    for _upper, _lower in _pipe_consolidate:
        if _upper in gdf_pipes.columns and _lower in gdf_pipes.columns:
            gdf_pipes[_upper] = gdf_pipes[_upper].combine_first(gdf_pipes[_lower])
            gdf_pipes = gdf_pipes.drop(columns=[_lower])
    _normalise_pipeline_diameter_columns(gdf_pipes)
    for length_field in ("Length_km", "length_km"):
        if length_field not in gdf_pipes.columns:
            continue
        if "Length" in gdf_pipes.columns:
            gdf_pipes["Length"] = gdf_pipes["Length"].combine_first(
                gdf_pipes[length_field]
            )
        elif "length" in gdf_pipes.columns:
            gdf_pipes["length"] = gdf_pipes["length"].combine_first(
                gdf_pipes[length_field]
            )
        else:
            gdf_pipes["Length"] = gdf_pipes[length_field]
        gdf_pipes = gdf_pipes.drop(columns=[length_field])

    gdf_pipes = gdf_pipes.rename(columns=RENAME['PIPE'])
    _normalise_pipeline_pressure_columns(gdf_pipes)
    _normalise_pipeline_provenance_columns(gdf_pipes)
    if "year_end" not in gdf_pipes.columns:
        gdf_pipes["year_end"] = None
    if "length_km" in gdf_pipes.columns:
        if "length" in gdf_pipes.columns:
            gdf_pipes["length"] = gdf_pipes["length"].combine_first(gdf_pipes["length_km"])
        else:
            gdf_pipes["length"] = gdf_pipes["length_km"]
        gdf_pipes = gdf_pipes.drop(columns=["length_km"])
    gdf_pipes["length"] = pd.to_numeric(
        gdf_pipes.get("length", pd.Series(np.nan, index=gdf_pipes.index)),
        errors="coerce",
    ).round(3)
    raw_diameter = pd.to_numeric(
        gdf_pipes.get("diameter_mm", pd.Series(np.nan, index=gdf_pipes.index)),
        errors="coerce",
    )
    if "diameter_provenance" not in gdf_pipes.columns:
        gdf_pipes["diameter_provenance"] = None
    gdf_pipes.loc[
        raw_diameter.isna() | (raw_diameter <= 0),
        "diameter_provenance",
    ] = None
    # Pipeline Research elements are fully protected during matching, so a known
    # diameter on them without its own provenance is manually researched.
    gdf_pipes.loc[
        raw_diameter.notna()
        & (raw_diameter > 0)
        & gdf_pipes["diameter_provenance"].replace(r"^\s*$", np.nan, regex=True).isna()
        & (gdf_pipes["element_provenance"] == "Pipeline Research"),
        "diameter_provenance",
    ] = "Pipeline Research"
    if "diameter_raw" not in gdf_pipes.columns:
        gdf_pipes["diameter_raw"] = raw_diameter
    else:
        gdf_pipes["diameter_raw"] = pd.to_numeric(
            gdf_pipes["diameter_raw"], errors="coerce"
        ).combine_first(raw_diameter)
    dn_classes = _load_dn_diameter_classes()
    gdf_pipes["diameter_mm"] = _snap_series_to_dn(raw_diameter, dn_classes)
    gdf_pipes["diameter"] = gdf_pipes["diameter_mm"]
    snapped_count = int((raw_diameter.notna() & (raw_diameter > 0)).sum())
    if snapped_count and len(dn_classes) > 0:
        changed_count = int(
            (
                raw_diameter.notna()
                & (raw_diameter > 0)
                & (raw_diameter.round(0) != gdf_pipes["diameter_mm"])
            ).sum()
        )
        print(
            f"  Diameter DN snapping applied to {snapped_count} pipeline(s) "
            f"using {len(dn_classes)} class(es) from candidate_diameters.xlsx "
            f"({changed_count} changed)."
        )
    for public, internal in (
        ("pressure_upper", "pressure_bar"),
        ("pressure_lower", "pressure_min_bar"),
    ):
        if internal in gdf_pipes.columns:
            gdf_pipes[internal] = pd.to_numeric(
                gdf_pipes[internal], errors="coerce"
            )
            if public in gdf_pipes.columns:
                gdf_pipes[internal] = gdf_pipes[internal].combine_first(
                    pd.to_numeric(gdf_pipes[public], errors="coerce")
                )
        elif public in gdf_pipes.columns:
            gdf_pipes[internal] = pd.to_numeric(
                gdf_pipes[public], errors="coerce"
            )
        else:
            gdf_pipes[internal] = np.nan
    gdf_pipes["pressure_bar"] = gdf_pipes["pressure_bar"].round(1)
    gdf_pipes["pressure_min_bar"] = gdf_pipes["pressure_min_bar"].round(1)
    gdf_pipes["pressure_upper"] = gdf_pipes["pressure_bar"]
    gdf_pipes["pressure_lower"] = gdf_pipes["pressure_min_bar"]
    gdf_pipes = gdf_pipes.drop(
        columns=["pressure_bar", "pressure_min_bar"], errors="ignore"
    )
    gdf_pipes["bidirectional_perc"] = pd.to_numeric(
        gdf_pipes.get("bidirectional_perc"), errors="coerce")
    for yr_col in ("year_start", "year_end"):
        if yr_col in gdf_pipes.columns:
            gdf_pipes[yr_col] = pd.to_numeric(
                gdf_pipes[yr_col], errors="coerce"
            ).astype("Int64")
    gdf_pipes = _normalise_year_defaults(gdf_pipes)
    gdf_pipes = _normalise_region_defaults(
        gdf_pipes,
        ("country_start", "country_end", "nuts3_start", "nuts3_end"),
    )
    PIPE_ORDER = COLUMNS['PIPE']
    # Keep only the canonical columns — drop everything else
    gdf_pipes = gdf_pipes[[c for c in PIPE_ORDER if c in gdf_pipes.columns]]
    if "diameter" in gdf_pipes.columns:
        gdf_pipes["diameter"] = pd.to_numeric(
            gdf_pipes["diameter"], errors="coerce"
        ).round(0).astype("Int64")

    # Correct size class where diameter is known but doesn't match the
    # canonical boundaries (S <600 mm, M 600 to <900 mm, L >=900 mm).
    if "size" in gdf_pipes.columns and "diameter_mm" in gdf_pipes.columns:
        mask = gdf_pipes["diameter_mm"].notna()
        d    = gdf_pipes.loc[mask, "diameter_mm"]
        corrected = np.select(
            [d < 600, d >= 900],
            ["S",      "L"],
            default="M",
        )
        old_vals  = gdf_pipes.loc[mask, "size"]
        n_changed = (old_vals.values != corrected).sum()
        gdf_pipes.loc[mask, "size"] = corrected
        if n_changed:
            print(f"  Size class corrected for {n_changed} pipeline(s) "
                  f"(boundaries: S <600 mm, M 600 to <900 mm, L >=900 mm).")

    gdf_pipes.to_file(pipelines_path, driver="GeoJSON")

    # --- Nodes ------------------------------------------------------------
    gdf_nodes = gpd.read_file(nodes_path)
    gdf_nodes = gdf_nodes.drop(
        columns=["distance", "name", "country_code", "tags", "param",
                 "uncertainty", "method", "id_start", "id_end",
                 "Level L", "Level M", "Level S", "type"],
        errors="ignore",
    )
    gdf_nodes = gdf_nodes.rename(columns=RENAME['NODE'])
    gdf_nodes = _normalise_region_defaults(gdf_nodes)
    # Keep only graph nodes. Source node files may contain points that are not
    # endpoints of any final pipeline. Asset layers are linked afterwards and
    # must attach to this cleaned network, not keep accidental source points
    # alive.
    referenced_node_ids = {
        str(value)
        for column in ("node_start", "node_end")
        if column in gdf_pipes.columns
        for value in gdf_pipes[column].dropna()
        if str(value).strip()
    }
    raw_compressors = gpd.read_file(compressors_path)
    for column in ("node_start", "node_end"):
        if column in raw_compressors.columns:
            referenced_node_ids.update(
                str(value)
                for value in raw_compressors[column].dropna()
                if str(value).strip()
            )
    if compressorlines_path and os.path.exists(compressorlines_path):
        raw_cp = gpd.read_file(compressorlines_path)
        for column in ("node_start", "node_end"):
            if column in raw_cp.columns:
                referenced_node_ids.update(
                    str(value) for value in raw_cp[column].dropna()
                    if str(value).strip() and str(value).startswith("C_")
                    and str(value) not in set(raw_compressors["id"].astype(str))
                )
    # Nodes connected only by short pipes belong to the network as well.
    referenced_node_ids.update(_shortpipe_node_ids(pipelines_path))
    orphan_mask = ~gdf_nodes["id"].astype(str).isin(referenced_node_ids)
    orphan_count = int(orphan_mask.sum())
    if orphan_count:
        gdf_nodes = gdf_nodes.loc[~orphan_mask].copy()
        print(f"  Removed {orphan_count} unreferenced source node(s).")
    NODE_ORDER = COLUMNS['NODE']
    # Keep only the canonical columns — drop everything else
    gdf_nodes = gdf_nodes[[c for c in NODE_ORDER if c in gdf_nodes.columns]]
    gdf_nodes.to_file(nodes_path, driver="GeoJSON")
    nodes_for_links = gdf_nodes.copy()

    # --- Compressors ------------------------------------------------------
    gdf_comps = gpd.read_file(compressors_path)
    compressor_pressure_columns = [
        column
        for column in (
            "pressure_upper", "pressure", "pressure_bar",
            "Pressure_bar", "Pressure",
        )
        if column in gdf_comps.columns
    ]
    if compressor_pressure_columns:
        compressor_pressure = pd.to_numeric(
            gdf_comps[compressor_pressure_columns[0]], errors="coerce"
        )
        for column in compressor_pressure_columns[1:]:
            compressor_pressure = compressor_pressure.combine_first(
                pd.to_numeric(gdf_comps[column], errors="coerce")
            )
        gdf_comps["pressure_upper"] = compressor_pressure
        gdf_comps = gdf_comps.drop(
            columns=[
                column for column in compressor_pressure_columns
                if column != "pressure_upper"
            ],
            errors="ignore",
        )
    # Normalize source variants before applying the canonical compressor schema.
    rated_power_columns = [
        column
        for column in ("rated_power", "rated_power_MW", "Rated_Power_MW", "Rated_Power")
        if column in gdf_comps.columns
    ]
    if rated_power_columns:
        rated_power = gdf_comps[rated_power_columns[0]]
        for column in rated_power_columns[1:]:
            rated_power = rated_power.combine_first(gdf_comps[column])
        gdf_comps["rated_power"] = rated_power
    gdf_comps = gdf_comps.rename(columns=RENAME['COMP'])
    gdf_comps = gdf_comps.drop(
        columns=["Country", "id_start", "id_end",
                 "Type_Manufacturer", "Unnamed: 14",
                 "Unnamed: 15", "Unnamed 14", "Unnamed 15"],
        errors="ignore",
    )
    for col, val in [
        ("compressor_ratio", None),
        ("year_end", None), ("element_provenance", "Compressor Research"),
    ]:
        if col not in gdf_comps.columns:
            gdf_comps[col] = val
    gdf_comps["element_provenance"] = "Compressor Research"
    # Fuel type: gas, electricity or both (lower case).
    if "fueltype" in gdf_comps.columns:
        gdf_comps["fueltype"] = gdf_comps["fueltype"].map(
            lambda value: str(value).strip().lower()
            if pd.notna(value) and str(value).strip() else None
        )
    if "rated_power" in gdf_comps.columns:
        gdf_comps["rated_power"] = pd.to_numeric(
            gdf_comps["rated_power"], errors="coerce"
        ).round(1)
    if "pressure_upper" in gdf_comps.columns:
        gdf_comps["pressure_upper"] = pd.to_numeric(
            gdf_comps["pressure_upper"], errors="coerce"
        ).round(1)
        if "pressure_upper_provenance" not in gdf_comps.columns:
            gdf_comps["pressure_upper_provenance"] = None
        gdf_comps.loc[
            gdf_comps["pressure_upper"].notna(), "pressure_upper_provenance"
        ] = "Compressor Research"
    gdf_comps = _normalise_year_defaults(gdf_comps)
    gdf_comps = _normalise_region_defaults(gdf_comps)
    gdf_comps = gdf_comps.drop(
        columns=["node_start", "node_end", "Start_Node", "End_Node"],
        errors="ignore",
    )
    COMP_ORDER = COLUMNS['COMP']
    gdf_comps = gdf_comps[[c for c in COMP_ORDER if c in gdf_comps.columns]]
    gdf_comps.to_file(compressors_path, driver="GeoJSON")

    if compressorlines_path and os.path.exists(compressorlines_path):
        gdf_cp = gpd.read_file(compressorlines_path)
        # Keep the compressor-line layer to its topology and display fields.
        COMP_LINE_ORDER = COLUMNS['COMP_LINE']
        for column in COMP_LINE_ORDER:
            if column not in gdf_cp.columns:
                gdf_cp[column] = None
        gdf_cp = gdf_cp.drop(columns=["diameter"], errors="ignore")
        # Compressor lines run from the compressor node to the station.
        station_ids = set(gdf_comps["id"].dropna().astype(str))
        reversed_lines = (
            gdf_cp["node_start"].astype(str).isin(station_ids)
            & ~gdf_cp["node_end"].astype(str).isin(station_ids)
        )
        if reversed_lines.any():
            gdf_cp.loc[reversed_lines, ["node_start", "node_end"]] = (
                gdf_cp.loc[reversed_lines, ["node_end", "node_start"]].to_numpy()
            )
            gdf_cp.loc[reversed_lines, "geometry"] = gdf_cp.loc[
                reversed_lines, "geometry"
            ].apply(lambda geom: geom.reverse() if geom is not None else geom)
            print(f"  Reoriented {int(reversed_lines.sum())} compressor lines "
                  "to run from compressor node to station.")
        years_by_compressor = {
            str(row["id"]): (row.get("year_start"), row.get("year_end"))
            for _, row in gdf_comps.iterrows()
            if pd.notna(row.get("id"))
        }

        def compressor_line_years(row):
            for endpoint in ("node_start", "node_end"):
                compressor_id = row.get(endpoint)
                if pd.isna(compressor_id):
                    continue
                years = years_by_compressor.get(str(compressor_id))
                if years is not None:
                    return years
            return row.get("year_start"), row.get("year_end")

        line_years = gdf_cp.apply(compressor_line_years, axis=1)
        gdf_cp["year_start"] = [years[0] for years in line_years]
        gdf_cp["year_end"] = [years[1] for years in line_years]
        gdf_cp = _normalise_year_defaults(gdf_cp)
        regions_by_topology_id = {
            str(row["id"]): (row.get("country"), row.get("nuts3"))
            for layer in (gdf_nodes, gdf_comps)
            for _, row in layer.iterrows()
            if pd.notna(row.get("id"))
        }

        for endpoint, suffix in (("node_start", "start"), ("node_end", "end")):
            endpoint_regions = gdf_cp[endpoint].map(
                lambda node_id: regions_by_topology_id.get(str(node_id))
                if pd.notna(node_id) else None
            )
            for field, position in (
                (f"country_{suffix}", 0),
                (f"nuts3_{suffix}", 1),
            ):
                gdf_cp[field] = endpoint_regions.map(
                    lambda regions: (
                        regions[position]
                        if regions is not None
                        and pd.notna(regions[position])
                        and str(regions[position]).strip()
                        else "N.A"
                    )
                )
        gdf_cp[COMP_LINE_ORDER].to_file(compressorlines_path, driver="GeoJSON")

        # A researched compressor pressure is an upper operating limit for
        # every directly attached M/L pipeline.  CompressorLine endpoints
        # identify the port nodes belonging to each central compressor asset.
        # Existing pipeline pressures always take precedence.
        compressor_ids = set(gdf_comps["id"].dropna().astype(str))
        ports_by_compressor: dict[str, set[str]] = defaultdict(set)
        for _, connection in gdf_cp.iterrows():
            start = str(connection.get("node_start"))
            end = str(connection.get("node_end"))
            if start in compressor_ids and end not in compressor_ids:
                ports_by_compressor[start].add(end)
            elif end in compressor_ids and start not in compressor_ids:
                ports_by_compressor[end].add(start)

        if "pressure_upper_provenance" not in gdf_pipes.columns:
            gdf_pipes["pressure_upper_provenance"] = None
        pipeline_pressure_column = next(
            (
                column
                for column in ("pressure_bar", "pressure_upper")
                if column in gdf_pipes.columns
            ),
            None,
        )
        if pipeline_pressure_column is None:
            raise ValueError(
                "Pipeline output is missing its pressure field "
                "('pressure_bar' or 'pressure_upper')."
            )
        inherited_pressure_count = 0
        for _, compressor in gdf_comps.iterrows():
            pressure = compressor.get("pressure_upper")
            if pd.isna(pressure):
                continue
            compressor_id = str(compressor.get("id"))
            port_ids = set(ports_by_compressor.get(compressor_id, set()))
            for field in ("node_start", "node_end"):
                value = compressor.get(field)
                if value is not None and not pd.isna(value):
                    port_ids.add(str(value))
            if not port_ids:
                continue
            connected_mask = (
                gdf_pipes["node_start"].astype(str).isin(port_ids)
                | gdf_pipes["node_end"].astype(str).isin(port_ids)
            )
            eligible_mask = (
                connected_mask
                & gdf_pipes["size"].astype(str).str.upper().isin({"M", "L"})
                & gdf_pipes[pipeline_pressure_column].isna()
            )
            inherited_pressure_count += int(eligible_mask.sum())
            gdf_pipes.loc[eligible_mask, pipeline_pressure_column] = float(pressure)
            gdf_pipes.loc[eligible_mask, "pressure_upper_provenance"] = "Compressor Research"
        if inherited_pressure_count:
            gdf_pipes.to_file(pipelines_path, driver="GeoJSON")
            print(
                f"  Applied researched compressor pressure to {pipeline_pressure_column} on "
                f"{inherited_pressure_count} connected M/L pipeline(s)."
            )

    # --- Storages ---------------------------------------------------------
    gdf_stor = gpd.read_file(storages_path)
    gdf_stor = gdf_stor.rename(columns=RENAME['STOR'])
    _keep_stor = set(COLUMNS['STOR'])
    gdf_stor = gdf_stor.drop(
        columns=[c for c in gdf_stor.columns if c not in _keep_stor],
        errors="ignore",
    )
    # Unit conversions for storage (multiply by conversion factor)
    STOR_WORKING_GAS_CONVERSION = (10**9 / 11.5) / 10**6  # Convert TWh   to million m3/day assuming GCV(0°C) 11.5 kWh/m3  (default: 1 = no conversion)
    STOR_INJECTION_CONVERSION = (10**6 / 11.5) / 10**6    # Convert GWh/d to million m3/day assuming GCV(0°C) 11.5 kWh/m3  (default: 1 = no conversion)
    STOR_WITHDRAWAL_CONVERSION = (10**6 / 11.5) / 10**6   # Convert GWh/d to million m3/day assuming GCV(0°C) 11.5 kWh/m3  (default: 1 = no conversion)
    
    if "working_gas" in gdf_stor.columns:
        gdf_stor["working_gas"] = (pd.to_numeric(gdf_stor["working_gas"], errors="coerce") * STOR_WORKING_GAS_CONVERSION).round(3)
    if "injection" in gdf_stor.columns:
        gdf_stor["injection"] = (pd.to_numeric(gdf_stor["injection"], errors="coerce") * STOR_INJECTION_CONVERSION).round(3)
    if "withdrawal" in gdf_stor.columns:
        gdf_stor["withdrawal"] = (pd.to_numeric(gdf_stor["withdrawal"], errors="coerce") * STOR_WITHDRAWAL_CONVERSION).round(3)
    
    if "technology" in gdf_stor.columns:
        # GIE mixes capitalisations ("Depleted Field", "Depleted field").
        gdf_stor["technology"] = gdf_stor["technology"].map(
            lambda value: str(value).strip().capitalize()
            if pd.notna(value) and str(value).strip() else None
        )
    if "node" not in gdf_stor.columns:
        gdf_stor["node"] = None
    gdf_stor["element_provenance"] = "GIE"
    gdf_stor = _assign_nearest_node(gdf_stor, nodes_for_links)
    gdf_stor = _normalise_year_defaults(gdf_stor)
    gdf_stor = _normalise_region_defaults(gdf_stor)
    STOR_ORDER = COLUMNS['STOR']
    gdf_stor = gdf_stor[[c for c in STOR_ORDER if c in gdf_stor.columns]]
    gdf_stor["id"] = [f"ST_{index + 1}" for index in range(len(gdf_stor))]
    gdf_stor.to_file(storages_path, driver="GeoJSON")

    # --- Powerplants ------------------------------------------------------
    gdf_pp = gpd.read_file(powerplants_path)
    gdf_pp = gdf_pp.rename(columns=RENAME['PP'])
    _keep_pp = set(COLUMNS['PP'])
    gdf_pp = gdf_pp.drop(
        columns=[c for c in gdf_pp.columns if c not in _keep_pp],
        errors="ignore",
    )
    # Filter power plants by year_end
    if "year_end" in gdf_pp.columns:
        year_end_numeric = pd.to_numeric(gdf_pp["year_end"], errors="coerce")
        gdf_pp = gdf_pp[(year_end_numeric >= 2024) | (year_end_numeric.isna())].copy()

    for col, val in [("node", None), ("operator", None), ("element_provenance", "PyPSA powerplantmatching")]:
        if col not in gdf_pp.columns:
            gdf_pp[col] = val
    if "capacity" in gdf_pp.columns:
        gdf_pp["capacity"]   = pd.to_numeric(gdf_pp["capacity"],   errors="coerce").round(1)
    if "efficiency" in gdf_pp.columns:
        gdf_pp["efficiency"] = pd.to_numeric(gdf_pp["efficiency"], errors="coerce").round(3)
    if "technology" in gdf_pp.columns:
        # Keep powerplantmatching's gas-fired technologies; source entries such
        # as "not found", "Pv" or "Onshore" are not gas technologies.
        pp_technologies = {
            name.lower(): name
            for name in ("CCGT", "OCGT", "Steam Turbine", "Combustion Engine")
        }
        gdf_pp["technology"] = gdf_pp["technology"].map(
            lambda value: pp_technologies.get(str(value).strip().lower())
            if pd.notna(value) else None
        )
    gdf_pp = _assign_nearest_node(gdf_pp, nodes_for_links)
    gdf_pp = _normalise_year_defaults(gdf_pp)
    gdf_pp = _normalise_region_defaults(gdf_pp)
    PP_ORDER = COLUMNS['PP']
    gdf_pp = gdf_pp[[c for c in PP_ORDER if c in gdf_pp.columns]]
    gdf_pp["id"] = [f"PP_{index + 1}" for index in range(len(gdf_pp))]
    gdf_pp.to_file(powerplants_path, driver="GeoJSON")

    # --- LNG terminals ----------------------------------------------------
    gdf_lng = gpd.read_file(lng_path)
    gdf_lng = gdf_lng.rename(columns=RENAME['LNG'])
    _keep_lng = set(COLUMNS['LNG'])
    gdf_lng = gdf_lng.drop(
        columns=[c for c in gdf_lng.columns if c not in _keep_lng],
        errors="ignore",
    )
    # GEM_lngs.geojson holds operating terminals only (input_preparation.py).
    # LNG capacity uses the source's bcm/y value.
    LNG_CAPACITY_CONVERSION = 1000 / 365 # Convert bcm/y to million m3/day  (default: 1 = no conversion)
    if "capacity" in gdf_lng.columns:
        gdf_lng["capacity"] = (pd.to_numeric(gdf_lng["capacity"], errors="coerce") * LNG_CAPACITY_CONVERSION).round(3)
    gdf_lng["capacityUnits"] = "million m3/d"
    for col, val in [("node", None), ("element_provenance", "GEM")]:
        if col not in gdf_lng.columns:
            gdf_lng[col] = val
    gdf_lng = _assign_nearest_node(gdf_lng, nodes_for_links)
    gdf_lng = _normalise_year_defaults(gdf_lng)
    gdf_lng = _normalise_region_defaults(gdf_lng)
    LNG_ORDER = COLUMNS['LNG']
    gdf_lng = gdf_lng[[c for c in LNG_ORDER if c in gdf_lng.columns]]
    gdf_lng["id"] = [f"LN_{index + 1}" for index in range(len(gdf_lng))]
    gdf_lng.to_file(lng_path, driver="GeoJSON")

    # --- Gas production fields -------------------------------------------
    # GEM_productions.geojson holds the selected gas production rows
    # (gas, operating or mothballed, latest data year; input_preparation.py).
    gdf_prod = gpd.read_file(productions_path)

    # Unit conversion for production capacity
    PROD_CAPACITY_CONVERSION = 1 / 365  # Convert million m³/y to million m³/d  (default: 1 = no conversion)
    
    if "capacity" in gdf_prod.columns:
        gdf_prod["capacity"] = (pd.to_numeric(gdf_prod["capacity"], errors="coerce") * PROD_CAPACITY_CONVERSION).round(3)
    
    if "Country_Code" in gdf_prod.columns:
        gdf_prod["country"] = gdf_prod["Country_Code"].fillna(gdf_prod.get("country"))
    if "NUTS_3_ID" in gdf_prod.columns:
        gdf_prod["nuts3"] = gdf_prod["NUTS_3_ID"]
    for col, val in [("node", None), ("element_provenance", "GEM")]:
        if col not in gdf_prod.columns:
            gdf_prod[col] = val
    gdf_prod = _assign_nearest_node(gdf_prod, nodes_for_links)
    for col in ("year_start",):
        if col in gdf_prod.columns:
            gdf_prod[col] = pd.to_numeric(gdf_prod[col], errors="coerce").round(0).astype("Int64")
    gdf_prod = _normalise_year_defaults(gdf_prod)
    gdf_prod = _normalise_region_defaults(gdf_prod)
    PROD_ORDER = COLUMNS['PROD']
    gdf_prod = gdf_prod[[c for c in PROD_ORDER if c in gdf_prod.columns]]
    gdf_prod["id"] = [f"PR_{index + 1}" for index in range(len(gdf_prod))]
    gdf_prod.to_file(productions_path, driver="GeoJSON")

    validate_final_topology(
        pipelines_path=pipelines_path,
        nodes_path=nodes_path,
        compressors_path=compressors_path,
        compressorlines_path=compressorlines_path,
    )
    print("Final output structure applied to all layers.")


def validate_final_topology(
    pipelines_path: str,
    nodes_path: str,
    compressors_path: str,
    compressorlines_path: str | None = None,
) -> None:
    """Reject a final network with missing, floating, or ambiguous topology."""
    pipelines = gpd.read_file(pipelines_path)
    nodes = gpd.read_file(nodes_path)
    compressors = gpd.read_file(compressors_path)
    compressorlines = (
        gpd.read_file(compressorlines_path)
        if compressorlines_path and os.path.exists(compressorlines_path) else None
    )

    node_ids = set(nodes["id"].dropna().astype(str))
    compressorline_asset_ids = set()
    if compressorlines is not None:
        compressor_ids = set(compressors["id"].dropna().astype(str))
        for field in ("node_start", "node_end"):
            compressorline_asset_ids.update(
                compressorlines[field].dropna().astype(str)
            )
        compressorline_asset_ids &= compressor_ids
    errors: list[str] = []
    pipeline_degree: dict[str, int] = defaultdict(int)
    graph_degree: dict[str, int] = defaultdict(int)

    for _, pipeline in pipelines.iterrows():
        pipeline_id = str(pipeline.get("id"))
        start = pipeline.get("node_start")
        end = pipeline.get("node_end")
        start = None if pd.isna(start) else str(start).strip()
        end = None if pd.isna(end) else str(end).strip()
        if not start or start not in node_ids:
            errors.append(f"{pipeline_id}: invalid node_start={start!r}")
        if not end or end not in node_ids:
            errors.append(f"{pipeline_id}: invalid node_end={end!r}")
        if start and end and start == end:
            errors.append(f"{pipeline_id}: node_start equals node_end ({start})")
        for node_id in (start, end):
            if node_id in node_ids:
                pipeline_degree[node_id] += 1
                graph_degree[node_id] += 1

    # Short pipes are pipeline edges stored in their own layer.
    shortpipes_path = _shortpipe_layer_path(pipelines_path)
    n_shortpipes = 0
    if os.path.isfile(shortpipes_path):
        with open(shortpipes_path, encoding="utf-8") as handle:
            shortpipe_features = json.load(handle).get("features", [])
        n_shortpipes = len(shortpipe_features)
        for feature in shortpipe_features:
            props = feature.get("properties") or {}
            shortpipe_id = str(props.get("id"))
            start = str(props.get("node_start") or "").strip()
            end = str(props.get("node_end") or "").strip()
            if start not in node_ids:
                errors.append(f"{shortpipe_id}: invalid node_start={start!r}")
            if end not in node_ids:
                errors.append(f"{shortpipe_id}: invalid node_end={end!r}")
            for node_id in (start, end):
                if node_id in node_ids:
                    pipeline_degree[node_id] += 1
                    graph_degree[node_id] += 1

    for _, compressor in compressors.iterrows():
        compressor_id = str(compressor.get("id"))
        start = compressor.get("node_start")
        end = compressor.get("node_end")
        start = None if pd.isna(start) else str(start).strip()
        end = None if pd.isna(end) else str(end).strip()
        if (str(compressor.get("compressor_type", "")).lower() == "node"
                or compressor_id in compressorline_asset_ids):
            # Mapped Node/Line/Loop stations express their topology via
            # compressorlines.geojson.  In particular, a Loop station has
            # an arbitrary number of radial ports and cannot be represented
            # faithfully by the two legacy node_start/node_end fields.
            continue
        for side, node_id in (("node_start", start), ("node_end", end)):
            if not node_id or node_id not in node_ids:
                errors.append(
                    f"{compressor_id}: invalid {side}={node_id!r}"
                )
            elif pipeline_degree[node_id] == 0:
                errors.append(
                    f"{compressor_id}: {side} {node_id} has no pipeline"
                )
            if node_id in node_ids:
                graph_degree[node_id] += 1

    if compressorlines is not None:
        allowed = node_ids | compressor_ids
        for _, line in compressorlines.iterrows():
            line_id = str(line.get("id"))
            start, end = str(line.get("node_start")), str(line.get("node_end"))
            if start not in allowed or end not in allowed:
                errors.append(f"{line_id}: invalid compressor-line reference {start}->{end}")
            if start in node_ids:
                graph_degree[start] += 1
            if end in node_ids:
                graph_degree[end] += 1

    floating = sorted(node_ids - set(graph_degree))
    if floating:
        errors.append(
            "floating nodes: "
            + ", ".join(floating[:25])
            + (" ..." if len(floating) > 25 else "")
        )

    if errors:
        preview = "\n  - ".join(errors[:50])
        raise ValueError(
            "Final topology validation failed:\n  - "
            + preview
            + ("\n  - ..." if len(errors) > 50 else "")
        )

    print(
        "  Topology validation passed: "
        f"{len(pipelines)} pipelines, {n_shortpipes} short pipes, "
        f"{len(compressors)} compressors, {len(nodes)} connected nodes."
    )

