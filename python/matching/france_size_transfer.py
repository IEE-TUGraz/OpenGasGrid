#!/usr/bin/env python3
"""Transfer size categories from the digitized topology to the finer ODRÉ network.

The script is deliberately self-contained.  It builds a graph from the target
network, searches topology-preserving routes for every source line (L, then M,
then S), scores geometry/length/endpoints, resolves target conflicts by score,
and writes both a matched GeoJSON and a JSON statistics report.

Dependencies: shapely, networkx, numpy, scipy
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import networkx as nx
import numpy as np
from scipy.spatial import cKDTree
from shapely.affinity import scale as shapely_scale
from shapely.geometry import LineString, MultiLineString, Point, shape
from shapely.ops import substring
from shapely.strtree import STRtree


EARTH_KM = 6371.0088
SIZE_ORDER = {"L": 0, "M": 1, "S": 2}


def haversine(a, b):
    """Return great-circle distance in kilometres between two coordinates."""
    lon1, lat1, lon2, lat2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    dlon, dlat = lon2 - lon1, lat2 - lat1
    h = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return 2 * EARTH_KM * math.asin(min(1.0, math.sqrt(h)))


#: Length of one degree of latitude (km) on the sphere used by haversine().
KM_PER_DEG_LAT = math.pi * EARTH_KM / 180.0


def to_local_km(geometry, ref_lat):
    """Return *geometry* in a local equirectangular frame with km units.

    Longitudes are scaled by cos(ref_lat), so distances, buffers and lengths
    are true in all directions near ``ref_lat`` (accurate for the few-km
    tolerances used here).
    """
    x_factor = KM_PER_DEG_LAT * max(math.cos(math.radians(ref_lat)), 0.05)
    return shapely_scale(geometry, xfact=x_factor, yfact=KM_PER_DEG_LAT, origin=(0, 0))


def length_km(coords):
    """Return the geodesic length of a coordinate sequence."""
    return sum(haversine(coords[i], coords[i + 1]) for i in range(len(coords) - 1))


def line_parts(geometry):
    """Yield LineString parts from supported line geometries."""
    if geometry is None or geometry.is_empty:
        return []
    if isinstance(geometry, LineString):
        return [geometry]
    if isinstance(geometry, MultiLineString):
        return [g for g in geometry.geoms if len(g.coords) >= 2]
    return []


def chain_size_segments(raw_segments):
    """Chain same-size segments wherever their shared node has degree two."""
    by_size = defaultdict(list)
    for record in raw_segments:
        by_size[record["size"]].append(record)
    result = []
    for size_value in ("L", "M", "S"):
        records = by_size.get(size_value, [])
        incidence = defaultdict(list)
        for index, record in enumerate(records):
            coords = list(record["line"].coords)
            incidence[node_key(coords[0])].append(index)
            incidence[node_key(coords[-1])].append(index)
        joinable = {}
        for key, incident in incidence.items():
            if len(incident) == 2 and incident[0] != incident[1]:
                joinable[key] = tuple(incident)

        unused = set(range(len(records)))
        while unused:
            seed = next((i for i in unused
                         if node_key(list(records[i]["line"].coords)[0]) not in joinable
                         or node_key(list(records[i]["line"].coords)[-1]) not in joinable),
                        next(iter(unused)))
            seed_coords = list(records[seed]["line"].coords)
            # Prefer an open chain end; cycles can start anywhere.
            if node_key(seed_coords[0]) in joinable and node_key(seed_coords[-1]) not in joinable:
                seed_coords.reverse()
            elif node_key(seed_coords[-1]) in joinable and node_key(seed_coords[0]) not in joinable:
                pass
            chain_coords = seed_coords
            chain_indices = [seed]
            unused.remove(seed)
            while True:
                end_key = node_key(chain_coords[-1])
                pair = joinable.get(end_key)
                if pair is None:
                    break
                next_index = pair[1] if pair[0] == chain_indices[-1] else pair[0]
                if next_index not in unused:
                    break
                next_coords = list(records[next_index]["line"].coords)
                if node_key(next_coords[-1]) == end_key:
                    next_coords.reverse()
                if node_key(next_coords[0]) != end_key:
                    break
                chain_coords.extend(next_coords[1:])
                chain_indices.append(next_index)
                unused.remove(next_index)
            first = records[chain_indices[0]]
            source_indices = sorted({records[i]["source_index"] for i in chain_indices})
            props = dict(first["props"])
            props["id"] = ";".join(str(records[i]["props"].get("id", records[i]["source_index"]))
                                   for i in chain_indices)
            result.append({"size": size_value, "line": LineString(chain_coords),
                           "source_index": source_indices[0], "part_index": 0,
                           "source_indices": source_indices, "props": props,
                           "chained_segments": len(chain_indices)})
    return result


def node_key(coord, decimals=6):
    """Return a stable rounded key for a coordinate pair."""
    return round(float(coord[0]), decimals), round(float(coord[1]), decimals)


def sample_line(line, n=20):
    """Sample a line at approximately regular kilometre intervals."""
    if line.length == 0:
        return np.repeat([[line.coords[0][0], line.coords[0][1]]], n, axis=0)
    return np.asarray([[line.interpolate(i / (n - 1), normalized=True).x,
                        line.interpolate(i / (n - 1), normalized=True).y]
                       for i in range(n)], dtype=float)


def mean_nearest_km(a, b):
    """Return mean nearest-sample distance between two routes."""
    if not len(a) or not len(b):
        return 9999.0
    lat = math.radians(float(np.r_[a[:, 1], b[:, 1]].mean()))
    scale = np.asarray([111.32 * max(math.cos(lat), 0.2), 110.57])
    aa, bb = a * scale, b * scale
    return float(cKDTree(bb).query(aa)[0].mean())


def bearing(a, b):
    """Return the initial bearing between two coordinates."""
    lon1, lat1, lon2, lat2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    x = math.sin(lon2 - lon1) * math.cos(lat2)
    y = math.cos(lat1) * math.sin(lat2) - math.sin(lat1) * math.cos(lat2) * math.cos(lon2 - lon1)
    return math.degrees(math.atan2(x, y)) % 360


def route_score(source, route, snap_start, snap_end):
    """The GEM example's bearing/length/shape/snap composite score."""
    src_pts, route_pts = sample_line(source), sample_line(route)
    shape_km = (mean_nearest_km(src_pts, route_pts) + mean_nearest_km(route_pts, src_pts)) / 2
    src_km = length_km(list(source.coords))
    route_km = length_km(list(route.coords))
    ref = max(min(src_km, route_km), 0.5)
    length_ratio = max(route_km, .001) / max(src_km, .001)
    length_component = math.exp(-abs(math.log(length_ratio)))
    shape_component = math.exp(-(shape_km / ref) / 0.22)
    snap_km = (haversine(source.coords[0], snap_start) + haversine(source.coords[-1], snap_end)) / 2
    snap_component = math.exp(-(snap_km / ref) / 0.18)
    difference = abs(bearing(source.coords[0], source.coords[-1]) -
                     bearing(route.coords[0], route.coords[-1])) % 360
    difference = min(difference, 360 - difference)
    bearing_component = (1 + math.cos(math.radians(difference))) / 2
    score = .50 * shape_component + .15 * length_component + .15 * snap_component + .20 * bearing_component
    return score, {"shape_distance_km": shape_km, "snap_distance_km": snap_km,
                   "length_ratio": length_ratio, "source_length_km": src_km,
                   "route_length_km": route_km, "bearing_difference": difference}


def read_geojson(path):
    """Read and validate a GeoJSON FeatureCollection."""
    with path.open("r", encoding="utf-8-sig") as handle:
        return json.load(handle)


def feature_length_km(feature):
    """Return the total line length of a GeoJSON feature."""
    try:
        return sum(length_km(list(part.coords)) for part in line_parts(shape(feature.get("geometry"))))
    except Exception:
        return 0.0


def map_distribution_diameter(diameter, allowed_diameters):
    """Map a France distribution DN to the nearest available class; omit DN80."""
    diameter = float(diameter)
    if math.isclose(diameter, 80.0, abs_tol=1e-9):
        return None
    return min(
        allowed_diameters,
        key=lambda candidate: (abs(float(candidate) - diameter), float(candidate)),
    )


def reconstruct_diameters(target_data, distribution_csv, report_xlsx,
                          diameter_map_path=None, department_plots_path=None,
                          allowed_diameters_xlsx=None):
    """Allocate department DN distributions to indivisible TSO features."""
    try:
        from openpyxl import load_workbook, Workbook
        from openpyxl.styles import Font, PatternFill
    except ImportError as exc:
        print(f"WARNING: Diameter reconstruction skipped ({exc})", flush=True)
        return None
    if allowed_diameters_xlsx is None:
        raise ValueError("candidate_diameters.xlsx is required for France DN reconstruction.")
    allowed_book = load_workbook(allowed_diameters_xlsx, read_only=True, data_only=True)
    allowed_diameters = sorted({
        float(value)
        for allowed_sheet in allowed_book.worksheets
        for allowed_row in allowed_sheet.iter_rows(values_only=True)
        for value in allowed_row
        if isinstance(value, (int, float)) and float(value) > 0
    })
    if not allowed_diameters:
        raise ValueError(f"No DN classes found in {allowed_diameters_xlsx}.")
    # ODRE_department_distributions.csv: one row per department with
    # department, department_code, region, total_length_km, DN_<dn>_km.
    with open(distribution_csv, encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.reader(handle))
    headers = list(rows[0])
    dn_columns = []
    for index, header in enumerate(headers):
        text = str(header or "")
        if text.startswith("DN_") and text.endswith("_km"):
            try:
                dn_columns.append((index, int(text[3:-3])))
            except ValueError:
                pass
    official = defaultdict(dict)
    department_meta = {}
    for row in rows[1:]:
        department = str(row[0] or "").strip()
        if not department:
            continue
        department_meta[department] = {"code": row[1], "region": row[2]}
        for index, diameter in dn_columns:
            value = float(row[index] or 0.0) if index < len(row) else 0.0
            if value <= 0:
                continue
            mapped_diameter = map_distribution_diameter(
                diameter, allowed_diameters
            )
            if mapped_diameter is None:
                continue
            official[department][mapped_diameter] = (
                official[department].get(mapped_diameter, 0.0) + value
            )

    # Degrees in the geometrically cleaned topology identify open endpoints.
    degree = Counter()
    endpoints_by_feature = {}
    for feature_index, feature in enumerate(target_data.get("features", [])):
        keys = []
        try:
            for part in line_parts(shape(feature.get("geometry"))):
                a, b = node_key(part.coords[0]), node_key(part.coords[-1])
                degree[a] += 1; degree[b] += 1; keys.extend((a, b))
        except Exception:
            pass
        endpoints_by_feature[feature_index] = keys

    groups = defaultdict(list)
    for feature_index, feature in enumerate(target_data.get("features", [])):
        props = feature.setdefault("properties", {})
        size_value = str(props.get("Size") or "S").upper()
        if size_value not in SIZE_ORDER:
            size_value = "S"
        props["Size"] = size_value
        department = str(props.get("department") or "").strip()
        km = feature_length_km(feature)
        is_open = any(degree[key] == 1 for key in endpoints_by_feature[feature_index])
        props["length_geometry_km"] = round(km, 6)
        props["is_open_end_segment"] = bool(is_open)
        groups[(department, size_value)].append((feature_index, km, is_open))

    class_filter = {
        "S": lambda dn: dn < 600,
        "M": lambda dn: 600 <= dn < 900,
        "L": lambda dn: dn >= 900,
    }
    defaults = {"S": 400, "M": 700, "L": 1000}
    report_records = []
    for (department, size_value), features in sorted(groups.items()):
        dn_target = {dn: km for dn, km in official.get(department, {}).items()
                   if class_filter[size_value](dn)}
        if not dn_target:
            dn_target = {defaults[size_value]: 0.0}
        diameters = sorted(dn_target)
        geometry_total = sum(item[1] for item in features)
        official_total = sum(dn_target.values())
        if official_total > 0:
            scaled = {dn: geometry_total * dn_target[dn] / official_total for dn in diameters}
        else:
            scaled = {diameters[0]: geometry_total}
        # Weighted-quantile allocation. For S, open ends occur first and thus
        # preferentially consume the lower ascending diameter quotas.
        if size_value == "S":
            features.sort(key=lambda item: (not item[2], item[0]))
        else:
            features.sort(key=lambda item: item[0])
        boundaries, cumulative = [], 0.0
        for dn in diameters:
            cumulative += scaled[dn]
            boundaries.append((cumulative, dn))
        running = 0.0
        actual_km, counts, open_counts = Counter(), Counter(), Counter()
        for feature_index, km, is_open in features:
            midpoint = running + km / 2
            diameter = next((dn for boundary, dn in boundaries if midpoint <= boundary), diameters[-1])
            props = target_data["features"][feature_index]["properties"]
            props["diameter_mm"] = diameter
            props["diameter_method"] = "department_distribution_reconstruction"
            actual_km[diameter] += km; counts[diameter] += 1
            if is_open:
                open_counts[diameter] += 1
            running += km
        meta = department_meta.get(department, {})
        for dn in diameters:
            report_records.append({
                "department": department, "department_code": meta.get("code"),
                "region": meta.get("region"), "Size": size_value, "diameter_mm": dn,
                "official_target_km": dn_target.get(dn, 0.0),
                "scaled_target_km": scaled.get(dn, 0.0), "actual_km": actual_km[dn],
                "difference_official_km": actual_km[dn] - dn_target.get(dn, 0.0),
                "difference_scaled_km": actual_km[dn] - scaled.get(dn, 0.0),
                "absolute_error_official_pct": (
                    abs(actual_km[dn] - dn_target.get(dn, 0.0)) / dn_target[dn] * 100
                    if dn_target.get(dn, 0.0) > 0 else None
                ),
                "absolute_error_scaled_pct": (
                    abs(actual_km[dn] - scaled.get(dn, 0.0)) / scaled[dn] * 100
                    if scaled.get(dn, 0.0) > 0 else None
                ),
                "segment_count": counts[dn], "open_end_segment_count": open_counts[dn],
            })

    report_book = Workbook()
    detail = report_book.active; detail.title = "Department_DN_Target_Actual"
    columns = list(report_records[0]) if report_records else []
    detail.append(columns)
    for record in report_records:
        detail.append([record[column] for column in columns])
    fill = PatternFill("solid", fgColor="2E4057")
    for cell in detail[1]:
        cell.fill = fill; cell.font = Font(color="FFFFFF", bold=True)
    detail.freeze_panes = "A2"; detail.auto_filter.ref = detail.dimensions
    for letter, width in {"A":28,"B":16,"C":28,"D":10,"E":14,"F":18,"G":18,"H":14}.items():
        detail.column_dimensions[letter].width = width

    ranking_rows = []
    by_department = defaultdict(list)
    for record in report_records:
        by_department[record["department"]].append(record)
    for department, records_for_department in by_department.items():
        official_total = sum(r["official_target_km"] for r in records_for_department)
        scaled_total = sum(r["scaled_target_km"] for r in records_for_department)
        actual_total = sum(r["actual_km"] for r in records_for_department)
        official_abs = sum(abs(r["actual_km"] - r["official_target_km"]) for r in records_for_department)
        scaled_abs = sum(abs(r["actual_km"] - r["scaled_target_km"]) for r in records_for_department)
        ranking_rows.append({
            "department": department,
            "department_code": records_for_department[0]["department_code"],
            "region": records_for_department[0]["region"],
            "official_target_total_km": official_total,
            "scaled_target_total_km": scaled_total,
            "actual_total_km": actual_total,
            "sum_absolute_error_official_km": official_abs,
            "error_official_percent": official_abs / official_total * 100 if official_total else None,
            "sum_absolute_error_scaled_km": scaled_abs,
            "error_scaled_percent": scaled_abs / scaled_total * 100 if scaled_total else None,
        })
    ranking_rows.sort(key=lambda row: (
        row["error_official_percent"] is not None,
        row["error_official_percent"] or -1
    ), reverse=True)
    ranking = report_book.create_sheet("Department_Error_Ranking")
    ranking_columns = list(ranking_rows[0]) if ranking_rows else []
    ranking.append(ranking_columns)
    for record in ranking_rows:
        ranking.append([record[column] for column in ranking_columns])
    for cell in ranking[1]:
        cell.fill = fill; cell.font = Font(color="FFFFFF", bold=True)
    ranking.freeze_panes = "A2"; ranking.auto_filter.ref = ranking.dimensions
    for column in ranking.columns:
        ranking.column_dimensions[column[0].column_letter].width = 22
    report_xlsx.parent.mkdir(parents=True, exist_ok=True)
    report_book.save(report_xlsx)
    print(f"      Diameter target/actual report saved: {report_xlsx}", flush=True)
    map_written = write_diameter_map(target_data, diameter_map_path) if diameter_map_path else False
    plots_written = write_department_distribution_pdf(
        report_records, ranking_rows, department_plots_path
    ) if department_plots_path else False
    return {"report": str(report_xlsx), "rows": len(report_records),
            "diameter_map": str(diameter_map_path) if map_written else None,
            "department_distribution_plots": str(department_plots_path) if plots_written else None}


def write_diameter_map(target_data, output_path):
    """Plot all target geometries using a continuous DN colour scale."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.collections import LineCollection
        from matplotlib.colors import Normalize
    except ImportError as exc:
        print(f"WARNING: Diameter map skipped ({exc})", flush=True)
        return False
    segments, values, missing_segments = [], [], []
    for feature in target_data.get("features", []):
        props = feature.get("properties") or {}
        try:
            diameter = float(props["diameter_mm"])
            for part in line_parts(shape(feature.get("geometry"))):
                coords = np.asarray(part.coords)[:, :2]
                for a, b in zip(coords, coords[1:]):
                    segments.append([a, b]); values.append(diameter)
        except Exception:
            try:
                for part in line_parts(shape(feature.get("geometry"))):
                    coords = np.asarray(part.coords)[:, :2]
                    missing_segments.extend([[a, b] for a, b in zip(coords, coords[1:])])
            except Exception:
                pass
    if not segments:
        return False
    minimum, maximum = min(values), max(values)
    norm = Normalize(vmin=minimum, vmax=maximum)
    collection = LineCollection(segments, array=np.asarray(values), cmap="turbo", norm=norm,
                                linewidths=.65, alpha=.95)
    fig, axis = plt.subplots(figsize=(13, 13), dpi=190)
    if missing_segments:
        axis.add_collection(LineCollection(missing_segments, colors="#9e9e9e",
                                           linewidths=.8, alpha=.95))
    axis.add_collection(collection); axis.autoscale(); axis.set_aspect("equal", adjustable="box")
    axis.set_xlabel("Longitude"); axis.set_ylabel("Latitude")
    axis.set_title("Reconstructed Pipeline Diameter", fontsize=16, fontweight="bold")
    colorbar = fig.colorbar(collection, ax=axis, fraction=.035, pad=.02)
    colorbar.set_label("Diameter (mm)")
    axis.grid(color="#eeeeee", linewidth=.35)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    print(f"      Diameter map saved: {output_path}", flush=True)
    return True


def write_department_distribution_pdf(report_records, ranking_rows, output_path):
    """Create one official target/actual distribution page per department."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.backends.backend_pdf import PdfPages
    except ImportError as exc:
        print(f"WARNING: Department-Plots skipped ({exc})", flush=True)
        return False
    by_department = defaultdict(list)
    for record in report_records:
        by_department[record["department"]].append(record)
    rank_lookup = {row["department"]: (index + 1, row) for index, row in enumerate(ranking_rows)}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(output_path) as pdf:
        for department in sorted(by_department):
            rows = sorted(by_department[department], key=lambda r: (SIZE_ORDER[r["Size"]], r["diameter_mm"]))
            labels = [f"{r['Size']}\nDN {r['diameter_mm']}" for r in rows]
            x = np.arange(len(rows)); width = .38
            official = [r["official_target_km"] for r in rows]
            actual = [r["actual_km"] for r in rows]
            rank, summary = rank_lookup[department]
            error = summary["error_official_percent"]
            fig, axis = plt.subplots(figsize=(13, 7), dpi=130)
            axis.bar(x - width / 2, official, width, label="Target (official)", color="#4C78A8")
            axis.bar(x + width / 2, actual, width, label="Actual (reconstructed)", color="#F58518")
            axis.set_xticks(x, labels); axis.set_ylabel("Pipeline Length (km)")
            axis.set_title(
                f"{department} · {rows[0]['region']}\n"
                f"Error Rank {rank}/{len(ranking_rows)} · Percentage Error: "
                f"{error:.1f}%" if error is not None else f"{department} · no official target length",
                fontweight="bold"
            )
            axis.legend(); axis.grid(axis="y", color="#e5e5e5", linewidth=.5)
            fig.tight_layout(); pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)
    print(f"      Department target/actual plots saved: {output_path}", flush=True)
    return True




def transfer_diameters_to_size_topology(source_data, target_data, output_path,
                                        sample_km=0.5, max_distance_km=10.0,
                                        coverage_plot_path=None,
                                        diameter_color_plot_path=None):
    """Transfer one DN per intact topology feature by maximum TSO overlap."""
    del sample_km  # retained as a CLI-compatible argument; no fragmentation occurs
    target_by_size = {size_value: [] for size_value in SIZE_ORDER}
    for feature_index, feature in enumerate(target_data.get("features", [])):
        props = feature.get("properties") or {}
        size_value = str(props.get("Size") or "").upper()
        diameter = props.get("diameter_mm")
        if size_value not in SIZE_ORDER or diameter is None:
            continue
        try:
            geometry = shape(feature.get("geometry"))
        except Exception:
            continue
        if geometry.is_empty:
            continue
        target_by_size[size_value].append({
            "geometry": geometry, "diameter": int(diameter),
            "feature_index": feature_index, "pipeline_id": props.get("pipeline_id"),
        })
    trees = {size_value: STRtree([record["geometry"] for record in records])
             for size_value, records in target_by_size.items() if records}
    output_features = []
    matched = unmatched = class_violations = 0
    totals_by_size, matched_by_size = Counter(), Counter()
    overlap_buffer_km = min(2.0, max_distance_km)
    for source_index, feature in enumerate(source_data.get("features", [])):
        props = dict(feature.get("properties") or {})
        size_value = str(props.get("Size", props.get("size", ""))).strip().upper()
        if size_value in SIZE_ORDER:
            totals_by_size[size_value] += 1
        if "diameter_mm_original" not in props:
            props["diameter_mm_original"] = props.get("diameter_mm")
        props["diameter_mm"] = None
        new_feature = {"type": "Feature", "properties": props,
                       "geometry": feature.get("geometry")}
        if size_value not in trees:
            props["diameter_method"] = "unmatched_no_same_size_TSO"
            output_features.append(new_feature); unmatched += 1; continue
        try:
            source_geometry = shape(feature.get("geometry"))
        except Exception:
            props["diameter_method"] = "unmatched_invalid_geometry"
            output_features.append(new_feature); unmatched += 1; continue
        mean_lat = source_geometry.centroid.y
        search_degrees = max_distance_km / (111.0 * max(math.cos(math.radians(mean_lat)), .3))
        records, tree = target_by_size[size_value], trees[size_value]
        candidates = list(tree.query(source_geometry.buffer(search_degrees)))
        # Distances, the overlap corridor and overlap lengths are evaluated in
        # a local km frame, so they are true in every direction.
        source_local = to_local_km(source_geometry, mean_lat)
        source_corridor = source_local.buffer(overlap_buffer_km)
        best = None
        for raw in candidates:
            record = records[int(raw)]
            target_local = to_local_km(record["geometry"], mean_lat)
            distance_km = float(source_local.distance(target_local))
            if distance_km > max_distance_km:
                continue
            # Length of the candidate TSO geometry that lies in the corridor of
            # the complete, unchanged topology element.
            overlap_km = max(0.0, float(target_local.intersection(source_corridor).length))
            candidate = (overlap_km, -distance_km, record)
            if best is None or candidate[:2] > best[:2]:
                best = candidate
        if best is None:
            props["diameter_method"] = "unmatched_no_same_size_TSO_within_tolerance"
            unmatched += 1
        else:
            overlap_km, negative_distance, record = best
            props["diameter_mm"] = record["diameter"]
            props["diameter_method"] = "same_size_maximum_TSO_overlap"
            props["diameter_tso_feature_index"] = record["feature_index"]
            props["diameter_tso_pipeline_id"] = record["pipeline_id"]
            props["diameter_overlap_km"] = round(overlap_km, 6)
            props["diameter_match_distance_km"] = round(-negative_distance, 6)
            valid = ((size_value == "S" and 100 <= record["diameter"] < 600) or
                     (size_value == "M" and 600 <= record["diameter"] < 900) or
                     (size_value == "L" and record["diameter"] >= 900))
            class_violations += int(not valid); matched += 1
            matched_by_size[size_value] += 1
        output_features.append(new_feature)
    output_data = dict(source_data); output_data["features"] = output_features
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(output_data, handle, ensure_ascii=False, separators=(",", ":"))
    total = len(source_data.get("features", []))
    coverage_by_size = {
        size_value: {
            "total": totals_by_size[size_value], "with_diameter": matched_by_size[size_value],
            "coverage_percent": round(100 * matched_by_size[size_value] /
                                      max(totals_by_size[size_value], 1), 2),
        } for size_value in ("L", "M", "S")
    }
    plot_written = write_size_diameter_coverage_plot(
        output_data, coverage_plot_path, matched, unmatched
    ) if coverage_plot_path else False
    color_plot_written = write_diameter_map(
        output_data, diameter_color_plot_path
    ) if diameter_color_plot_path else False
    result = {"output": str(output_path), "input_features": total,
              "output_features": len(output_features), "matched_features": matched,
              "unmatched_features": unmatched, "size_class_violations": class_violations,
              "coverage_percent": round(100 * matched / max(total, 1), 2),
              "coverage_by_size": coverage_by_size,
              "coverage_plot": str(coverage_plot_path) if plot_written else None,
              "diameter_color_plot": str(diameter_color_plot_path) if color_plot_written else None,
              "selection_rule": "same size, maximum overlapping TSO length",
              "overlap_buffer_km": overlap_buffer_km,
              "max_distance_km": max_distance_km, "fragmentation": False}
    print(f"      Topology diameter transfer saved: {output_path}", flush=True)
    print(f"      Elements unchanged: {len(output_features)}, matched: {matched}, "
          f"without Same-Size-Match: {unmatched}, Class violations: {class_violations}", flush=True)
    return result


def write_size_diameter_coverage_plot(output_data, output_path, matched, unmatched):
    """Plot topology coverage: reconstructed DN red, missing DN grey."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
    except ImportError as exc:
        print(f"WARNING: Coverage-Plot skipped ({exc})", flush=True)
        return False
    fig, axis = plt.subplots(figsize=(13, 13), dpi=190)
    for feature in output_data.get("features", []):
        props = feature.get("properties") or {}
        has_diameter = props.get("diameter_mm") is not None
        color, width, zorder = ("#e31a1c", .85, 3) if has_diameter else ("#9e9e9e", .7, 2)
        try:
            for part in line_parts(shape(feature.get("geometry"))):
                xy = np.asarray(part.coords)
                axis.plot(xy[:, 0], xy[:, 1], color=color, linewidth=width,
                          alpha=.9, zorder=zorder)
        except Exception:
            pass
    total = matched + unmatched
    percent = 100 * matched / max(total, 1)
    axis.set_title(f"Topology – reconstructed diameter\n"
                   f"{matched}/{total} elements ({percent:.2f} %) with diameter_mm",
                   fontsize=16, fontweight="bold")
    axis.set_aspect("equal", adjustable="box"); axis.set_xlabel("Longitude")
    axis.set_ylabel("Latitude"); axis.grid(color="#eeeeee", linewidth=.35)
    axis.legend(handles=[
        Line2D([0], [0], color="#e31a1c", lw=2, label=f"with diameter_mm ({matched})"),
        Line2D([0], [0], color="#9e9e9e", lw=2, label=f"without diameter_mm ({unmatched})"),
    ], loc="lower center", ncol=2)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight"); plt.close(fig)
    print(f"      Topology diameter coverage plot saved: {output_path}", flush=True)
    return True


def write_match_plot(target_data, assignments, accepted_sources, output_path):
    """Write one overview panel per Size class (no GeoPandas required)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
    except ImportError as exc:
        print(f"WARNING: Plot skipped (matplotlib missing: {exc})", flush=True)
        return False

    colors = {"L": "#d73027", "M": "#f59e0b", "S": "#2563eb"}
    fig, axes = plt.subplots(1, 3, figsize=(21, 9), dpi=170, sharex=True, sharey=True)
    parsed_targets = []
    for index, feature in enumerate(target_data.get("features", [])):
        if (feature.get("properties") or {}).get("__remove_collapsed_topology"):
            continue
        try:
            parts = line_parts(shape(feature.get("geometry")))
        except Exception:
            parts = []
        parsed_targets.append((index, parts))
    for axis, size_value in zip(axes, ("L", "M", "S")):
        # Full TSO network as geographic context.
        for _, parts in parsed_targets:
            for part in parts:
                xy = np.asarray(part.coords)
                axis.plot(xy[:, 0], xy[:, 1], color="#d4d4d4", linewidth=.22, zorder=1)
        count = 0
        for target_index, parts in parsed_targets:
            proposal = assignments.get(target_index)
            if proposal is None or proposal["size"] != size_value:
                continue
            count += 1
            for part in parts:
                xy = np.asarray(part.coords)
                axis.plot(xy[:, 0], xy[:, 1], color=colors[size_value], linewidth=1.35,
                          alpha=.9, zorder=3)
        source_count = 0
        for record in accepted_sources:
            if record["size"] != size_value:
                continue
            source_count += 1
            xy = np.asarray(record["source_geometry"].coords)
            axis.plot(xy[:, 0], xy[:, 1], color="#111827", linewidth=.65,
                      linestyle="--", alpha=.65, zorder=4)
        axis.set_title(f"Size {size_value}\n{count} TSO-Elements · {source_count} accepted source routes",
                       fontsize=12, fontweight="bold")
        axis.set_aspect("equal", adjustable="box")
        axis.grid(color="#eeeeee", linewidth=.4)
        axis.set_xlabel("Longitude")
    axes[0].set_ylabel("Latitude")
    fig.legend(handles=[
        Line2D([0], [0], color="#d4d4d4", lw=1, label="TSO Context"),
        Line2D([0], [0], color="#111827", lw=1, ls="--", label="Topology (accepted)"),
        Line2D([0], [0], color="#d73027", lw=2, label="Matched TSO-Elements"),
    ], loc="lower center", ncol=3)
    fig.suptitle("Size-route matching: topology → ODRÉ network", fontsize=17, fontweight="bold")
    fig.tight_layout(rect=(0, .045, 1, .95))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    print(f"      Matching-Plot saved: {output_path}", flush=True)
    return True


def write_unmatched_plot(target_data, rejected_sources, output_path):
    """Plot rejected/chained topology routes in separate L/M/S panels."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
    except ImportError as exc:
        print(f"WARNING: Unmatched-Plot skipped (matplotlib missing: {exc})", flush=True)
        return False
    colors = {"L": "#d73027", "M": "#f59e0b", "S": "#2563eb"}
    target_parts = []
    for feature in target_data.get("features", []):
        if (feature.get("properties") or {}).get("__remove_collapsed_topology"):
            continue
        try:
            target_parts.extend(line_parts(shape(feature.get("geometry"))))
        except Exception:
            pass
    fig, axes = plt.subplots(1, 3, figsize=(21, 9), dpi=170, sharex=True, sharey=True)
    for axis, size_value in zip(axes, ("L", "M", "S")):
        for part in target_parts:
            xy = np.asarray(part.coords)
            axis.plot(xy[:, 0], xy[:, 1], color="#dddddd", linewidth=.22, zorder=1)
        selected = [r for r in rejected_sources if r["size"] == size_value]
        for record in selected:
            xy = np.asarray(record["source_geometry"].coords)
            axis.plot(xy[:, 0], xy[:, 1], color=colors[size_value], linewidth=1.15,
                      alpha=.9, zorder=3)
        axis.set_title(f"Size {size_value}\n{len(selected)} unmatched routes",
                       fontsize=12, fontweight="bold")
        axis.set_aspect("equal", adjustable="box")
        axis.grid(color="#eeeeee", linewidth=.4)
        axis.set_xlabel("Longitude")
    axes[0].set_ylabel("Latitude")
    fig.legend(handles=[
        Line2D([0], [0], color="#dddddd", lw=1, label="TSO Network"),
        Line2D([0], [0], color="#d73027", lw=2, label="Unmatched topology routes"),
    ], loc="lower center", ncol=2)
    fig.suptitle("Unmatched Size Elements", fontsize=17, fontweight="bold")
    fig.tight_layout(rect=(0, .045, 1, .95))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    print(f"      Unmatched-Plot saved: {output_path}", flush=True)
    return True


def _endpoint_snap_lookup(parsed_features, tolerance_m):
    """Cluster line endpoints in non-transitive metric-radius groups."""
    coords = []
    seen = set()
    for _, parts in parsed_features:
        for part in parts:
            for coord in (part.coords[0], part.coords[-1]):
                key = node_key(coord)
                if key not in seen:
                    seen.add(key); coords.append(key)
    if not coords or tolerance_m <= 0:
        return {coord: coord for coord in coords}, 0
    array = np.asarray(coords, dtype=float)
    mean_lat = math.radians(float(array[:, 1].mean()))
    scale = np.asarray([111320.0 * max(math.cos(mean_lat), .3), 110570.0])
    metric = array * scale
    tree = cKDTree(metric)
    # Do not use transitive single-linkage here: A<->B and B<->C must not
    # collapse A and C when they are more than the requested radius apart.
    groups = []
    unassigned = set(range(len(coords)))
    while unassigned:
        seed = min(unassigned)
        members = sorted(set(tree.query_ball_point(metric[seed], float(tolerance_m))) & unassigned)
        groups.append(members)
        unassigned.difference_update(members)
    lookup = {}
    for members in groups:
        representative = tuple(array[members].mean(axis=0))
        for index in members:
            lookup[coords[index]] = representative
    merged = sum(len(members) - 1 for members in groups)
    return lookup, merged


def build_target(target_data, node_snap_m=1000.0):
    """Build the routable French target graph and spatial lookup."""
    graph = nx.Graph()
    edge_records, geoms = [], []
    parsed_features = []
    for feature_index, feature in enumerate(target_data.get("features", [])):
        try:
            parts = line_parts(shape(feature.get("geometry")))
        except Exception:
            parts = []
        parsed_features.append((feature_index, parts))
    endpoint_lookup, merged_endpoints = _endpoint_snap_lookup(parsed_features, node_snap_m)
    print(f"  TSO Endpoint-Snapping: {merged_endpoints} Endpoints merged "
          f"(Tolerance {node_snap_m:.0f} m)", flush=True)
    # Materialize the snapped topology in the actual output geometries. All
    # connected lines therefore share the exact same coordinate, rather than
    # being connected only through an abstract graph node.
    snapped_features = []
    removed_collapsed_parts = 0
    removed_collapsed_features = 0
    for feature_index, parts in parsed_features:
        snapped_parts = []
        for part in parts:
            coords = [tuple(c[:2]) for c in part.coords]
            first_key, last_key = node_key(coords[0]), node_key(coords[-1])
            coords[0] = tuple(endpoint_lookup.get(first_key, first_key))
            coords[-1] = tuple(endpoint_lookup.get(last_key, last_key))
            # Remove duplicate vertices produced by snapping. If both ends now
            # represent the same 1-km node, the complete part is redundant.
            coords = [coord for i, coord in enumerate(coords)
                      if i == 0 or node_key(coord) != node_key(coords[i - 1])]
            if len(coords) < 2 or node_key(coords[0]) == node_key(coords[-1]):
                removed_collapsed_parts += 1
                continue
            snapped_parts.append(LineString(coords))
        geometry = target_data["features"][feature_index].get("geometry") or {}
        if not snapped_parts:
            removed_collapsed_features += 1
            target_data["features"][feature_index].setdefault("properties", {})[
                "__remove_collapsed_topology"
            ] = True
            continue
        snapped_features.append((feature_index, snapped_parts))
        if len(snapped_parts) == 1:
            geometry["type"] = "LineString"
            geometry["coordinates"] = [list(c) for c in snapped_parts[0].coords]
        else:
            geometry["type"] = "MultiLineString"
            geometry["coordinates"] = [
                [list(c) for c in part.coords] for part in snapped_parts
            ]
    parsed_features = snapped_features

    collapsed_segments = 0
    collapsed_features = set()
    for feature_index, parts in parsed_features:
        for part_index, part in enumerate(parts):
            coords = list(part.coords)
            # As in the Example Matching, only actual line endpoints are graph
            # nodes. Interior shape vertices remain in the stored edge geometry.
            u, v = node_key(coords[0]), node_key(coords[-1])
            if u == v:
                collapsed_segments += 1
                collapsed_features.add(feature_index)
                continue
            km = max(length_km(coords), .0001)
            record_index = len(edge_records)
            edge_records.append({"feature": feature_index, "part": part_index,
                                 "segment": 0, "u": u, "v": v,
                                 "geometry": part, "km": km})
            geoms.append(part)
            if graph.has_edge(u, v):
                graph[u][v]["records"].append(record_index)
                graph[u][v]["km"] = min(graph[u][v]["km"], km)
            else:
                graph.add_edge(u, v, km=km, records=[record_index])
        if (feature_index + 1) % 500 == 0:
            print(f"  Graph construction: {feature_index + 1}/{len(target_data.get('features', []))} target objects",
                  flush=True)
    nodes = list(graph.nodes)
    node_array = np.asarray(nodes, dtype=float)
    graph.graph["collapsed_segments"] = collapsed_segments
    graph.graph["collapsed_features"] = len(collapsed_features)
    graph.graph["removed_collapsed_parts"] = removed_collapsed_parts
    graph.graph["removed_collapsed_features"] = removed_collapsed_features
    print(f"  Removed from routing topology: {collapsed_segments} collapsed segments "
          f"in {len(collapsed_features)} features; additionally {removed_collapsed_parts} "
          f"collapsed line parts/{removed_collapsed_features} complete features", flush=True)
    return graph, edge_records, geoms, STRtree(geoms), nodes, cKDTree(node_array)


def project_to_edges(point, edge_records, spatial_index, count, snap_km):
    """Project a point onto the nearest distinct target features (GEM method)."""
    degrees = snap_km / (111.0 * max(math.cos(math.radians(point.y)), .3))
    candidates = list(spatial_index.query(point.buffer(degrees)))
    if not candidates:
        return []
    best_by_feature = {}
    for raw in candidates:
        record_index = int(raw)
        rec = edge_records[record_index]
        segment = rec["geometry"]
        fraction = segment.project(point, normalized=True)
        projected = segment.interpolate(fraction, normalized=True)
        distance = haversine((point.x, point.y), (projected.x, projected.y))
        old = best_by_feature.get(rec["feature"])
        item = (distance, projected, record_index)
        if old is None or distance < old[0]:
            best_by_feature[rec["feature"]] = item
    return sorted(best_by_feature.values(), key=lambda item: item[0])[:count]


def mandatory_geometric_fallback(source, edge_records, spatial_index, tolerance_km=1.5):
    """Find all target features lying very close to a rejected L/M route."""
    ref_lat = source.centroid.y
    degrees = tolerance_km / (111.0 * max(math.cos(math.radians(ref_lat)), .3))
    source_local = to_local_km(source, ref_lat)
    accepted = {}
    for raw in spatial_index.query(source.buffer(degrees)):
        record = edge_records[int(raw)]
        distance_km = float(source_local.distance(to_local_km(record["geometry"], ref_lat)))
        if distance_km <= tolerance_km:
            accepted[record["feature"]] = min(
                distance_km, accepted.get(record["feature"], float("inf"))
            )
    if not accepted:
        nearest = spatial_index.nearest(source)
        if nearest is not None:
            record = edge_records[int(nearest)]
            accepted[record["feature"]] = float(
                source_local.distance(to_local_km(record["geometry"], ref_lat))
            )
    return accepted


def exact_route_geometry(path, routing_graph, edge_records, start_point, end_point):
    """Reconstruct the routed shape while retaining all interior vertices."""
    result = []
    for edge_number, (a, b) in enumerate(zip(path, path[1:])):
        record_ids = routing_graph[a][b]["records"]
        record = min((edge_records[i] for i in record_ids), key=lambda r: r["km"])
        line = record["geometry"]
        if edge_number == 0:
            from_distance = line.project(start_point)
        else:
            from_distance = 0.0 if a == record["u"] else line.length
        if edge_number == len(path) - 2:
            to_distance = line.project(end_point)
        else:
            to_distance = line.length if b == record["v"] else 0.0
        traversed = substring(line, from_distance, to_distance)
        if traversed.is_empty or traversed.geom_type != "LineString":
            continue
        coords = list(traversed.coords)
        if result and node_key(result[-1]) == node_key(coords[0]):
            result.extend(coords[1:])
        else:
            result.extend(coords)
    return LineString(result) if len(result) >= 2 else None


def best_route(source, graph, edge_records, spatial_index, nodes, node_tree,
               snap_km, corridor_km, endpoint_candidates, n_paths,
               search_buffer_km):
    # Just like route_based_matching: several edge projections, exact temporary
    # virtual nodes, and several shortest-simple-path alternatives per pair.
    """Select the highest-scoring feasible route for one source geometry."""
    starts = project_to_edges(Point(source.coords[0]), edge_records, spatial_index,
                              endpoint_candidates, snap_km)
    ends = project_to_edges(Point(source.coords[-1]), edge_records, spatial_index,
                            endpoint_candidates, snap_km)
    if not starts or not ends:
        return None
    # The acceptance gates reject routes with large spatial displacement. Search
    # only in a deliberately wider local graph instead of all of France. This
    # preserves every plausible candidate while making Yen/Dijkstra much faster.
    buffer_degrees = search_buffer_km / (
        111.0 * max(math.cos(math.radians(source.centroid.y)), .3)
    )
    local_record_ids = {int(i) for i in spatial_index.query(source.buffer(buffer_degrees))}
    local_record_ids.update(item[2] for item in starts)
    local_record_ids.update(item[2] for item in ends)
    allowed_nodes = set()
    for record_index in local_record_ids:
        allowed_nodes.add(edge_records[record_index]["u"])
        allowed_nodes.add(edge_records[record_index]["v"])
    routing_graph = graph.subgraph(allowed_nodes).copy()
    source_samples = sample_line(source, 16)
    lat = math.radians(source.centroid.y)
    scale = np.asarray([111.32 * max(math.cos(lat), .2), 110.57])
    source_tree = cKDTree(source_samples * scale)

    def weight(u, v, data):
        if str(u).startswith("__virt_") or str(v).startswith("__virt_"):
            return float(data["km"])
        midpoint = np.asarray([(u[0] + v[0]) / 2, (u[1] + v[1]) / 2]) * scale
        lateral = float(source_tree.query(midpoint)[0])
        return data["km"] * (1.0 + min(lateral, corridor_km) / max(corridor_km, .1) * 3.0)

    best = None
    virtual_counter = 0
    max_path_km = max(length_km(list(source.coords)) * 2.5, 10.0)
    for _, start_point, start_record_index in starts:
        for _, end_point, end_record_index in ends:
            start_rec, end_rec = edge_records[start_record_index], edge_records[end_record_index]
            start = f"__virt_{virtual_counter}"; virtual_counter += 1
            end = f"__virt_{virtual_counter}"; virtual_counter += 1
            routing_graph.add_node(start); routing_graph.add_node(end)
            for vnode, projected, rec_index, rec in ((start, start_point, start_record_index, start_rec),
                                                      (end, end_point, end_record_index, end_rec)):
                total = max(rec["km"], .0001)
                frac = rec["geometry"].project(projected, normalized=True)
                routing_graph.add_edge(vnode, rec["u"], km=max(total * frac, .000001), records=[rec_index])
                routing_graph.add_edge(vnode, rec["v"], km=max(total * (1 - frac), .000001), records=[rec_index])
            try:
                paths = itertools.islice(
                    nx.shortest_simple_paths(routing_graph, start, end, weight=weight), n_paths
                )
                for path in paths:
                    path_km = sum(float(routing_graph[u][v]["km"]) for u, v in zip(path, path[1:]))
                    if path_km > max_path_km:
                        break
                    route = exact_route_geometry(
                        path, routing_graph, edge_records, start_point, end_point
                    )
                    if route is None:
                        continue
                    score, details = route_score(
                        source, route, route.coords[0], route.coords[-1]
                    )
                    route_records = []
                    for u, v in zip(path, path[1:]):
                        route_records.extend(routing_graph[u][v]["records"])
                    candidate = (score, route_records, details, route)
                    if best is None or score > best[0]:
                        best = candidate
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                pass
            finally:
                routing_graph.remove_node(start); routing_graph.remove_node(end)
    return best


def main():
    """Run the module's command-line workflow."""
    parser = argparse.ArgumentParser(description="Match Size L/M/S onto a finer TSO pipeline network")
    parser.add_argument("--source", type=Path, default=Path("input/initial/topology/pipelines.geojson"))
    parser.add_argument("--target", type=Path, default=Path("input/initial/prepared/ODRE_pipelines.geojson"))
    parser.add_argument("--output", type=Path, default=Path("output/france_pipelines_with_size.geojson"))
    parser.add_argument("--statistics", type=Path, default=Path("output/matching_statistics.json"))
    parser.add_argument("--plot", type=Path, default=Path("output/matching_results.png"))
    parser.add_argument("--unmatched-plot", type=Path,
                        default=Path("output/unmatched_size_elements.png"))
    parser.add_argument("--diameter-distribution", type=Path,
                        default=Path("input/initial/prepared/ODRE_department_distributions.csv"))
    parser.add_argument("--allowed-diameters", type=Path,
                        default=Path("input/initial/manual_input/candidate_diameters.xlsx"))
    parser.add_argument("--diameter-report", type=Path,
                        default=Path("output/department_diameter_target_actual.xlsx"))
    parser.add_argument("--diameter-map", type=Path,
                        default=Path("output/pipeline_diameter_map.png"))
    parser.add_argument("--department-distribution-plots", type=Path,
                        default=Path("output/department_diameter_target_actual_plots.pdf"))
    parser.add_argument("--size-topology-output", type=Path,
                        default=Path("output/pipelines_size_with_reconstructed_diameter.geojson"))
    parser.add_argument("--size-diameter-coverage-plot", type=Path,
                        default=Path("output/input_size_diameter_coverage.png"))
    parser.add_argument("--size-diameter-color-plot", type=Path,
                        default=Path("output/input_size_diameter_color_map.png"))
    parser.add_argument("--reverse-sample-km", type=float, default=0.5,
                        help="Sampling interval for fragmented DN transfer to the topology")
    parser.add_argument("--reverse-max-distance-km", type=float, default=10.0,
                        help="Maximum same-Size TSO distance for reverse DN transfer")
    parser.add_argument("--min-score", type=float, default=.65,
                        help="Minimum Similarity Score (Standard: 0.65; Example-Matching: 0.70)")
    parser.add_argument("--snap-km", type=float, default=35.0)
    parser.add_argument("--corridor-km", type=float, default=25.0)
    parser.add_argument("--endpoint-candidates", type=int, default=5)
    parser.add_argument("--paths-per-pair", type=int, default=3)
    parser.add_argument("--search-buffer-km", type=float, default=50.0,
                        help="Local routing corridor around each source route (default: 50 km)")
    parser.add_argument("--node-snap-m", type=float, default=1000.0,
                        help="TSO endpoint connection tolerance in metres (default: 1000)")
    args = parser.parse_args()
    started = time.time()

    print(f"[1/4] Reading Source Data: {args.source}", flush=True)
    print(f"[1/4] Reading Target Data:   {args.target}", flush=True)
    source_data, target_data = read_geojson(args.source), read_geojson(args.target)
    print(f"[2/4] Building TSO Routing Graph ({len(target_data.get('features', []))} Target Objects) ...",
          flush=True)
    graph, records, target_geoms, spatial_index, nodes, node_tree = build_target(
        target_data, node_snap_m=args.node_snap_m
    )
    if not nodes:
        raise RuntimeError("Target contains no usable line network")
    print(f"[2/4] Graph ready: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges",
          flush=True)

    raw_sources = []
    invalid_sizes = 0
    for feature_index, feature in enumerate(source_data.get("features", [])):
        props = feature.get("properties") or {}
        size_value = str(props.get("Size", props.get("size", ""))).strip().upper()
        if size_value not in SIZE_ORDER:
            invalid_sizes += 1
            continue
        try:
            for part_index, part in enumerate(line_parts(shape(feature.get("geometry")))):
                raw_sources.append({"size": size_value, "line": part, "source_index": feature_index,
                                    "part_index": part_index, "source_indices": [feature_index],
                                    "props": props, "chained_segments": 1})
        except Exception:
            continue
    print("[2/4] Chaining: L -> M -> S; Connection at equally ranked Grade-2 Nodes ...", flush=True)
    chained_sources = chain_size_segments(raw_sources)
    sources = [(SIZE_ORDER[r["size"]], r["source_index"], r["part_index"],
                r["size"], r["line"], r["props"], r["source_indices"], r["chained_segments"])
               for r in chained_sources]
    sources.sort(key=lambda row: (row[0], row[1], row[2]))
    raw_counts = Counter(r["size"] for r in raw_sources)
    chain_counts = Counter(r["size"] for r in chained_sources)
    print(f"      L: {raw_counts['L']} -> {chain_counts['L']} Matching Routes; "
          f"M: {raw_counts['M']} -> {chain_counts['M']}; "
          f"S: {raw_counts['S']} -> {chain_counts['S']}", flush=True)
    print(f"[3/4] Start matching of {len(sources)} routes in order L -> M -> S", flush=True)

    assignments = {}  # target feature -> best proposal
    accepted_routes, rejected_routes = [], []
    accepted_by_size, rejected_by_size = Counter(), Counter()
    accepted_source_plots = []
    rejected_source_plots = []
    target_counts_per_route = []
    for processed, (_, source_index, part_index, size_value, source_line, props,
                    source_indices, chained_segments) in enumerate(sources, 1):
        match = best_route(source_line, graph, records, spatial_index, nodes, node_tree,
                           args.snap_km, args.corridor_km, args.endpoint_candidates,
                           args.paths_per_pair, args.search_buffer_km)
        # Same hard plausibility gates as the GEM example, adaptively tightened
        # for short source segments.
        source_km = length_km(list(source_line.coords))
        # Moderately relaxed versus the original GEM defaults. Absolute caps
        # remain in force, while short/medium routes tolerate more relative
        # displacement between differently generalized datasets.
        shape_limit = min(35.0, max(8.0, source_km * .25))
        snap_limit = min(args.snap_km, max(10.0, source_km * .18))
        plausible = (match is not None and match[0] >= args.min_score and
                     match[2]["shape_distance_km"] <= shape_limit and
                     match[2]["snap_distance_km"] <= snap_limit)
        if not plausible:
            rejected_routes.append(source_index); rejected_by_size[size_value] += 1
            rejected_source_plots.append({"size": size_value, "source_geometry": source_line,
                                          "source_id": props.get("id", source_index),
                                          "source_index": source_index,
                                          "source_indices": source_indices,
                                          "chained_segments": chained_segments,
                                          "best_score": match[0] if match is not None else None})
        else:
            score, record_ids, details, _ = match
            feature_ids = sorted({records[r]["feature"] for r in record_ids})
            if not feature_ids:
                rejected_routes.append(source_index); rejected_by_size[size_value] += 1
                rejected_source_plots.append({"size": size_value, "source_geometry": source_line,
                                              "source_id": props.get("id", source_index),
                                              "source_index": source_index,
                                              "source_indices": source_indices,
                                              "chained_segments": chained_segments,
                                              "best_score": score})
                continue
            accepted_routes.append(source_index); accepted_by_size[size_value] += 1
            source_id = props.get("id", source_index)
            target_counts_per_route.append(len(feature_ids))
            accepted_source_plots.append({"size": size_value, "source_geometry": source_line,
                                          "route_geometry": match[3], "target_count": len(feature_ids),
                                          "score": score, "source_id": source_id})
            proposal = {"size": size_value, "score": score, "source_index": source_index,
                        "source_indices": source_indices, "chained_segments": chained_segments,
                        "source_id": source_id, **details}
            for target_index in feature_ids:
                old = assignments.get(target_index)
                # Best similarity wins. Exact ties preserve requested L>M>S priority.
                if old is None or score > old["score"] + 1e-12 or (
                        abs(score - old["score"]) <= 1e-12 and SIZE_ORDER[size_value] < SIZE_ORDER[old["size"]]):
                    assignments[target_index] = proposal
        elapsed_matching = time.time() - started
        eta = elapsed_matching / processed * (len(sources) - processed)
        status = "accepted" if plausible else "rejected"
        print(f"  {processed:4d}/{len(sources)} | Size {size_value} | {status:10s} | "
              f"TSO matched: {len(assignments):5d} | Runtime: {elapsed_matching/60:6.1f} min | "
              f"ETA approx. {eta/60:6.1f} min", flush=True)

    # Mandatory second stage for rejected L/M routes. The normal graph match
    # remains authoritative; fallback only fills still-unassigned nearby TSO
    # features and is explicitly labelled in the output.
    mandatory_fallback_sources = []
    still_rejected = []
    for record in rejected_source_plots:
        if record["size"] not in ("L", "M"):
            still_rejected.append(record)
            continue
        fallback_targets = mandatory_geometric_fallback(
            record["source_geometry"], records, spatial_index, tolerance_km=1.5
        )
        if not fallback_targets:
            still_rejected.append(record)
            continue
        mandatory_fallback_sources.append(record)
        accepted_source_plots.append({**record, "route_geometry": record["source_geometry"],
                                      "target_count": len(fallback_targets), "score": None})
        for target_index, distance_km in fallback_targets.items():
            if target_index in assignments:
                continue
            assignments[target_index] = {
                "size": record["size"], "score": 0.0,
                "source_index": record["source_index"],
                "source_indices": record["source_indices"],
                "chained_segments": record["chained_segments"],
                "source_id": record["source_id"],
                "match_method": "mandatory_geometric_fallback",
                "fallback_distance_km": distance_km,
            }
    rejected_source_plots = still_rejected

    for target_index, proposal in assignments.items():
        props = target_data["features"][target_index].setdefault("properties", {})
        props["Size"] = proposal["size"]
        props["size_match_score"] = round(float(proposal["score"]), 6)
        props["size_match_source_id"] = proposal["source_id"]
        props["size_match_source_index"] = proposal["source_index"]
        props["size_match_chain_segments"] = proposal["chained_segments"]
        props["size_match_method"] = proposal.get("match_method", "graph_routing")

    # Requested completion rule: every TSO feature not reached by L/M/S
    # matching is interpreted as Size S.
    defaulted_to_s = 0
    for feature in target_data.get("features", []):
        props = feature.setdefault("properties", {})
        if props.get("__remove_collapsed_topology"):
            continue
        if str(props.get("Size") or "").upper() not in SIZE_ORDER:
            props["Size"] = "S"
            props["size_match_method"] = "default_unmatched_to_S"
            defaulted_to_s += 1

    print(f"      Creating Matching-Plot: {args.plot}", flush=True)
    plot_written = write_match_plot(target_data, assignments, accepted_source_plots, args.plot)
    print(f"      Creating Unmatched-Plot: {args.unmatched_plot}", flush=True)
    unmatched_plot_written = write_unmatched_plot(
        target_data, rejected_source_plots, args.unmatched_plot
    )

    # Physically remove complete elements whose start and end collapsed into
    # the same snapped node. Partial multipart collapses were already removed.
    target_data["features"] = [
        feature for feature in target_data.get("features", [])
        if not (feature.get("properties") or {}).pop("__remove_collapsed_topology", False)
    ]
    print(f"      Reconstructing Diameters from: {args.diameter_distribution}", flush=True)
    diameter_result = reconstruct_diameters(
        target_data, args.diameter_distribution, args.diameter_report,
        args.diameter_map, args.department_distribution_plots,
        args.allowed_diameters
    )
    print("      Transferring reconstructed diameters to the digitized topology ...", flush=True)
    size_topology_result = transfer_diameters_to_size_topology(
        source_data, target_data, args.size_topology_output,
        sample_km=args.reverse_sample_km,
        max_distance_km=args.reverse_max_distance_km,
        coverage_plot_path=args.size_diameter_coverage_plot,
        diameter_color_plot_path=args.size_diameter_color_plot,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    print(f"[4/4] Writing cleaned result: {args.output}", flush=True)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(target_data, handle, ensure_ascii=False, separators=(",", ":"))

    target_count = len(target_data.get("features", []))
    matched_by_size = Counter(p["size"] for p in assignments.values())
    final_size_counts = Counter(
        str((feature.get("properties") or {}).get("Size") or "")
        for feature in target_data.get("features", [])
    )
    stats = {
        "source_file": str(args.source), "target_file": str(args.target), "output_file": str(args.output),
        "parameters": {"min_score": args.min_score, "snap_km": args.snap_km,
                       "corridor_km": args.corridor_km,
                       "search_buffer_km": args.search_buffer_km,
                       "node_snap_m": args.node_snap_m,
                       "endpoint_candidates": args.endpoint_candidates,
                       "paths_per_pair": args.paths_per_pair},
        "source_features_total": len(source_data.get("features", [])),
        "tso_topology_collapsed_segments_removed": graph.graph.get("collapsed_segments", 0),
        "tso_features_containing_collapsed_segments": graph.graph.get("collapsed_features", 0),
        "tso_collapsed_parts_removed_from_geometry": graph.graph.get("removed_collapsed_parts", 0),
        "tso_collapsed_features_removed_from_output": graph.graph.get("removed_collapsed_features", 0),
        "source_segments_before_chaining": len(raw_sources),
        "source_routes_with_valid_size": len(sources), "source_features_invalid_size": invalid_sizes,
        "chaining_angle_restriction": None,
        "chaining_rule": "exactly two segments of the same Size class at the shared node",
        "source_segments_before_chaining_by_size": dict(sorted(raw_counts.items())),
        "source_routes_after_chaining_by_size": dict(sorted(chain_counts.items())),
        "source_routes_accepted": len(accepted_routes), "source_routes_rejected": len(rejected_routes),
        "source_routes_accepted_by_size": dict(sorted(accepted_by_size.items())),
        "source_routes_rejected_by_size": dict(sorted(rejected_by_size.items())),
        "mandatory_L_M_fallback_routes": len(mandatory_fallback_sources),
        "mandatory_L_M_fallback_routes_by_size": dict(sorted(
            Counter(r["size"] for r in mandatory_fallback_sources).items()
        )),
        "source_routes_final_unmatched_by_size": dict(sorted(
            Counter(r["size"] for r in rejected_source_plots).items()
        )),
        "accepted_routes_matching_multiple_target_features": sum(n > 1 for n in target_counts_per_route),
        "maximum_target_features_matched_by_one_route": max(target_counts_per_route, default=0),
        "mean_target_features_per_accepted_route": round(float(np.mean(target_counts_per_route)), 2) if target_counts_per_route else 0,
        "target_features_total": target_count, "target_features_matched": len(assignments),
        "target_features_unmatched": target_count - len(assignments),
        "target_match_rate_percent": round(100 * len(assignments) / max(target_count, 1), 2),
        "target_features_matched_by_size": dict(sorted(matched_by_size.items())),
        "target_features_defaulted_to_S": defaulted_to_s,
        "target_features_final_by_size": dict(sorted(final_size_counts.items())),
        "diameter_minimum_mm": 100,
        "diameter_distribution_source": str(args.diameter_distribution),
        "diameter_report": diameter_result,
        "diameter_transfer_to_size_topology": size_topology_result,
        "mean_accepted_score": round(float(np.mean([
            p["score"] for p in assignments.values()
            if p.get("match_method", "graph_routing") == "graph_routing"
        ])), 6) if any(p.get("match_method", "graph_routing") == "graph_routing"
                     for p in assignments.values()) else None,
        "matching_plot": str(args.plot) if plot_written else None,
        "unmatched_size_plot": str(args.unmatched_plot) if unmatched_plot_written else None,
        "runtime_seconds": round(time.time() - started, 2),
    }
    args.statistics.parent.mkdir(parents=True, exist_ok=True)
    with args.statistics.open("w", encoding="utf-8") as handle:
        json.dump(stats, handle, ensure_ascii=False, indent=2)
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Matching interrupted", file=sys.stderr)
        raise SystemExit(130)
