# -*- coding: utf-8 -*-
# =============================================================================
# OpenGasGrid RESEARCH SOFTWARE - MODULE INFORMATION
# File: route_based_matching.py
# Module role: Route-based GEM, OSM, and INET matching plus shared formatting and diagnostics.
# Top-level functions: _haversine_km, _seg_length_km, _bearing, _bearing_diff, _local_distance_km,
#                      _line_local_bearing, _edge_coords_for_weight, _geometric_edge_penalty,
#                      _sample_polyline, _lonlat_to_unit_xyz, _mean_min_dist_km, _full_similarity, _pipeline_coords,
#                      _proj_on_seg, _frac_along, _parse_preferred_sizes,
#                      _best_diameter_for_size_class, _diameter_error_mm, _size_class_routing_factor,
#                      _missing_value, _build_graph, _add_vnode, _remove_vnode, _project_to_n_pipelines,
#                      _build_path_geometry, _transfer_gem_attrs, gem_graph_match,
#                      _chain_osm_features, _transfer_osm_attrs, osm_graph_match,
#                      _needs_enrichment, _transfer_inet_attrs, inet_graph_match,
#                      reformat_geojson, plot_matching_results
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
"""Match GEM, OSM, and INET lines to connected reference-graph routes.

Endpoints are projected to candidate reference edges, temporary virtual
nodes define exact snap positions, shortest simple paths are generated,
and complete routes are accepted by geometry and endpoint similarity. OSM
features are chained before routing; INET is restricted to gap filling. The
module also normalizes final GeoJSON and renders accepted-match diagnostics.
"""

import itertools
import json
import logging
import math
import os
import re
from typing import Dict, List, Optional, Set, Tuple

import networkx as nx
import numpy as np
import geopandas as gpd
from scipy.spatial import cKDTree
from shapely.geometry import LineString, MultiLineString, Point
from shapely.affinity import scale as shapely_scale
from shapely.ops import linemerge, substring
try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **_kwargs):
        """Return the iterable unchanged when tqdm is unavailable."""
        return iterable

from .crs_config import MATCHING_CRS

_InetLineString = LineString

logger = logging.getLogger(__name__)

# ── Constants ────────────────────────────────────────────────────────────────
_ENTSOG_PROTECTED: Set[str] = {"id", "Size", "Length"}
SIZE_PENALTY  = 50.0  # routing cost multiplier for non-preferred size class
SIM_THRESHOLD = 0.7   # minimum similarity score to accept a path
SHAPE_MAX_KM  = 35.0  # maximum symmetric shape distance (Hausdorff-like)
SNAP_MAX_KM   = 35.0  # maximum GEM-endpoint-to-virtual-node snap distance

# Soft geometric routing penalties. These are deliberately penalties, not hard
# filters, because GEM geometries are often generalized and can be offset from
# ENTSOG. The goal is to make implausible branch jumps expensive while still
# allowing real GEM/ENTSOG displacement.
LATERAL_WEIGHT      = 1.5   # added km-cost per km distance from GEM line
LATERAL_CAP_KM      = 40.0  # cap lateral penalty contribution
ANGLE_WEIGHT        = 10.0  # max-ish km-cost for a 90° local angle mismatch
PROGRESSION_WEIGHT  = 3.0   # added km-cost per backwards km along GEM

# GEM fields eligible for transfer (all others are ignored)
_GEM_TRANSFER_FIELDS: Set[str] = {
    "PipelineName", "SegmentName", "Diameter", "Pressure",
    "Year", "Status", "Country", "Operator", "Type",
    "ProjectType", "StartCountry", "EndCountry",
    "Link 1", "Link 2",
}


# =============================================================================
# Geometry helpers  (WGS-84 lon/lat + haversine — exactly as in analysis script)
# =============================================================================

def _haversine_km(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    """Return great-circle distance in kilometres."""
    R = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2) ** 2
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def _seg_length_km(coords: List) -> float:
    """Return the geodesic length of one coordinate segment."""
    return sum(
        _haversine_km(coords[i][0], coords[i][1], coords[i + 1][0], coords[i + 1][1])
        for i in range(len(coords) - 1)
    )


def _bearing(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    """Return the bearing between two longitude/latitude coordinates."""
    dlon = math.radians(lon2 - lon1)
    lat1r, lat2r = math.radians(lat1), math.radians(lat2)
    x = math.sin(dlon) * math.cos(lat2r)
    y = math.cos(lat1r) * math.sin(lat2r) - math.sin(lat1r) * math.cos(lat2r) * math.cos(dlon)
    return math.degrees(math.atan2(x, y)) % 360


def _bearing_diff(b1: float, b2: float) -> float:
    """Return the smallest angular difference between two bearings."""
    d = abs(b1 - b2) % 360
    return d if d <= 180 else 360 - d


#: Length of one degree of latitude (km) on the sphere used by _haversine_km.
_KM_PER_DEG_LAT = math.pi * 6371.0 / 180.0


def _local_distance_km(geometry, point: Point) -> float:
    """Distance (km) from *point* to *geometry* in a local equirectangular frame.

    Longitudes are scaled by cos(latitude of *point*), which makes the frame
    locally distance-true in all directions. Accurate for the short lateral
    distances (tens of km) used in routing penalties.
    """
    x_scale = max(math.cos(math.radians(point.y)), 0.05)
    local_geometry = shapely_scale(geometry, xfact=x_scale, yfact=1.0, origin=(0, 0))
    local_point = Point(point.x * x_scale, point.y)
    return float(local_geometry.distance(local_point)) * _KM_PER_DEG_LAT


def _line_local_bearing(line: LineString, pos_norm: float, window_norm: float = 0.025) -> float:
    """Bearing of GEM line around a normalized projection position."""
    if line.length <= 0:
        return 0.0
    a = max(0.0, min(1.0, pos_norm - window_norm))
    b = max(0.0, min(1.0, pos_norm + window_norm))
    if abs(b - a) < 1e-6:
        a = max(0.0, pos_norm - 0.05)
        b = min(1.0, pos_norm + 0.05)
    p1 = line.interpolate(a, normalized=True)
    p2 = line.interpolate(b, normalized=True)
    return _bearing(p1.x, p1.y, p2.x, p2.y)


def _edge_coords_for_weight(
    u,
    v,
    node_coords: Dict,
    edge_to_pipe_coords: Dict,
) -> List[Tuple[float, float]]:
    """Return path-oriented coordinates for a graph edge."""
    coords = edge_to_pipe_coords.get((u, v))
    if coords:
        return [(float(x), float(y)) for x, y, *_ in coords]
    ux, uy = node_coords.get(u, (None, None))
    vx, vy = node_coords.get(v, (None, None))
    if ux is None or vx is None:
        return []
    return [(float(ux), float(uy)), (float(vx), float(vy))]


def _geometric_edge_penalty(
    u,
    v,
    node_coords: Dict,
    edge_to_pipe_coords: Dict,
    gem_line: LineString,
    gem_km: float,
    lateral_weight: float = LATERAL_WEIGHT,
    lateral_cap_km: float = LATERAL_CAP_KM,
    angle_weight: float = ANGLE_WEIGHT,
    progression_weight: float = PROGRESSION_WEIGHT,
) -> Tuple[float, Dict[str, float]]:
    """
    Soft geometric edge penalty for routing.

    It combines:
      1) lateral distance from the GEM line,
      2) local direction mismatch,
      3) backwards movement along the GEM line.

    The penalties are intentionally soft so that offset GEM geometries can still
    match ENTSOG corridors when the overall path is plausible.
    """
    coords = _edge_coords_for_weight(u, v, node_coords, edge_to_pipe_coords)
    if len(coords) < 2 or gem_line.length <= 0:
        return 0.0, {"lateral_km": 0.0, "angle_diff": 0.0, "backtrack_km": 0.0}

    edge_line = LineString(coords)
    mid = edge_line.interpolate(0.5, normalized=True)

    lateral_km = _local_distance_km(gem_line, mid)
    lateral_penalty = lateral_weight * min(lateral_km, lateral_cap_km)

    # Path-oriented edge direction: first coordinate -> last coordinate.
    ex0, ey0 = coords[0]
    ex1, ey1 = coords[-1]
    edge_angle = _bearing(ex0, ey0, ex1, ey1)

    mid_pos = gem_line.project(mid, normalized=True)
    gem_angle = _line_local_bearing(gem_line, mid_pos)
    angle_diff = _bearing_diff(edge_angle, gem_angle)
    # Treat >90° as increasingly suspicious but cap the main angle term.
    angle_penalty = angle_weight * min(angle_diff, 120.0) / 90.0

    # Penalize backwards movement along the GEM line. This is directional and
    # helps prevent branch hopping / loops, while allowing a small tolerance.
    p_start = Point(coords[0])
    p_end = Point(coords[-1])
    start_pos = gem_line.project(p_start, normalized=True)
    end_pos = gem_line.project(p_end, normalized=True)
    backwards_norm = max(0.0, start_pos - end_pos - 0.01)
    backtrack_km = backwards_norm * max(gem_km, 0.001)
    progression_penalty = progression_weight * backtrack_km

    total = lateral_penalty + angle_penalty + progression_penalty
    return total, {
        "lateral_km": lateral_km,
        "angle_diff": angle_diff,
        "backtrack_km": backtrack_km,
    }


def _sample_polyline(coords: List, n: int = 12) -> List[Tuple[float, float]]:
    """Sample coordinates along a polyline at regular distances."""
    if len(coords) < 2:
        return [tuple(coords[0][:2])] * n if coords else []
    total = _seg_length_km(coords)
    if total < 1e-9:
        return [tuple(coords[0][:2])] * n
    step = total / max(n - 1, 1)
    pts: List[Tuple[float, float]] = []
    accum, j, target = 0.0, 0, 0.0
    for _ in range(n):
        while j < len(coords) - 1:
            sl = _haversine_km(
                coords[j][0], coords[j][1], coords[j + 1][0], coords[j + 1][1]
            )
            if accum + sl >= target - 1e-12:
                t = max(0.0, min(1.0, (target - accum) / max(sl, 1e-9)))
                lon = coords[j][0] + t * (coords[j + 1][0] - coords[j][0])
                lat = coords[j][1] + t * (coords[j + 1][1] - coords[j][1])
                pts.append((lon, lat))
                break
            accum += sl
            j += 1
        else:
            pts.append(tuple(coords[-1][:2]))
        target += step
    return pts


_EARTH_RADIUS_KM = 6371.0


def _lonlat_to_unit_xyz(points: np.ndarray) -> np.ndarray:
    """Map an (n, 2) array of lon/lat degrees to 3-D unit-sphere points."""
    lon = np.radians(points[:, 0])
    lat = np.radians(points[:, 1])
    return np.column_stack(
        (np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat))
    )


def _mean_min_dist_km(pts_a: List, pts_b: List) -> float:
    """Return the mean great-circle distance from each point in *pts_a* to its
    nearest point in *pts_b* (km).

    The nearest-neighbour search runs on 3-D unit-sphere coordinates, where
    the straight-line chord grows monotonically with great-circle distance,
    so the result is direction-independent at every latitude. The chord
    length c is converted to great-circle distance as 2 R asin(c / 2), using
    the same Earth radius as :func:`_haversine_km`.
    """
    if not pts_a or not pts_b:
        return 999.0
    xyz_a = _lonlat_to_unit_xyz(np.asarray(pts_a, dtype=float)[:, :2])
    xyz_b = _lonlat_to_unit_xyz(np.asarray(pts_b, dtype=float)[:, :2])
    chords, _ = cKDTree(xyz_b).query(xyz_a)
    great_circle_km = 2.0 * _EARTH_RADIUS_KM * np.arcsin(
        np.clip(np.asarray(chords) / 2.0, 0.0, 1.0)
    )
    return float(np.mean(great_circle_km))


def _full_similarity(
    seg_coords: List,
    path_geom: List,
    path_km: float,
    gem_km: float,
    s_vlon: float,
    s_vlat: float,
    e_vlon: float,
    e_vlat: float,
) -> Tuple[float, Dict]:
    """
    Composite similarity score [0, 1] (higher = more similar).

    Weights (must sum to 1):
      bearing  0.20  — overall direction alignment
      length   0.15  — path/GEM length ratio
      shape    0.50  — symmetric Hausdorff-like shape distance
      snap     0.15  — GEM endpoint → virtual projection distance
    """
    if len(seg_coords) < 2 or len(path_geom) < 2:
        return 0.0, {
            "bearing_diff": 180.0, "length_ratio": 0.0,
            "shape_dist_km": 999.0, "snap_dist_km": 999.0,
        }

    gem_b  = _bearing(seg_coords[0][0], seg_coords[0][1],
                      seg_coords[-1][0], seg_coords[-1][1])
    path_b = _bearing(path_geom[0][0],  path_geom[0][1],
                      path_geom[-1][0], path_geom[-1][1])
    b_diff = _bearing_diff(gem_b, path_b)
    bearing_score = (1 + math.cos(math.radians(b_diff))) / 2

    ratio = max(path_km, 0.01) / max(gem_km, 0.01)
    length_score = math.exp(-abs(math.log(ratio)))

    gem_pts  = _sample_polyline(seg_coords, 14)
    path_pts = _sample_polyline(path_geom,  14)
    d1 = _mean_min_dist_km(gem_pts, path_pts)
    d2 = _mean_min_dist_km(path_pts, gem_pts)
    shape_dist  = (d1 + d2) / 2

    snap_s    = _haversine_km(seg_coords[0][0],  seg_coords[0][1],  s_vlon, s_vlat)
    snap_e    = _haversine_km(seg_coords[-1][0], seg_coords[-1][1], e_vlon, e_vlat)
    snap_dist = (snap_s + snap_e) / 2

    # Relative scoring keeps short segments honest: an 800 m offset is tiny on
    # an 80 km corridor, but a poor match on a 1.6 km segment.
    length_ref_km = max(min(max(gem_km, 0.01), max(path_km, 0.01)), 0.5)
    shape_rel = shape_dist / length_ref_km
    snap_rel = snap_dist / length_ref_km
    shape_score = math.exp(-shape_rel / 0.20)
    snap_score = math.exp(-snap_rel / 0.15)

    score = (
        0.20 * bearing_score
        + 0.15 * length_score
        + 0.50 * shape_score
        + 0.15 * snap_score
    )
    return score, {
        "bearing_diff": b_diff,
        "length_ratio": ratio,
        "shape_dist_km": shape_dist,
        "snap_dist_km": snap_dist,
        "shape_rel": shape_rel,
        "snap_rel": snap_rel,
    }


# =============================================================================
# Pipeline / node coordinate helpers
# =============================================================================

def _pipeline_coords(feat: Dict) -> List:
    """Extract a usable coordinate sequence from a pipeline feature."""
    geom = feat["geometry"]
    if geom["type"] == "LineString":
        return geom["coordinates"]
    elif geom["type"] == "MultiLineString":
        coords: List = []
        for seg in geom["coordinates"]:
            coords.extend(seg)
        return coords
    return []


def _proj_on_seg(
    px: float, py: float,
    ax: float, ay: float,
    bx: float, by: float,
) -> Tuple[float, float, float]:
    """Closest point on segment A→B to P. Returns (cx, cy, t) with t in [0,1]."""
    dx, dy = bx - ax, by - ay
    denom = dx * dx + dy * dy
    if denom == 0:
        return ax, ay, 0.0
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / denom))
    return ax + t * dx, ay + t * dy, t


def _frac_along(coords: List, seg_i: int, t: float) -> float:
    """Fraction [0, 1] of polyline length from coords[0] to the projected point."""
    seg_km = [
        _haversine_km(coords[j][0], coords[j][1], coords[j + 1][0], coords[j + 1][1])
        for j in range(len(coords) - 1)
    ]
    total = sum(seg_km) or 1e-9
    return (sum(seg_km[:seg_i]) + t * (seg_km[seg_i] if seg_i < len(seg_km) else 0)) / total


# =============================================================================
# GEM diameter → preferred size classes
# =============================================================================

def _parse_preferred_sizes(diameter_str) -> Set[str]:
    """
    Parse a GEM Diameter string (e.g. "914;813;254") → set of preferred
    pipeline Size classes {"S", "M", "L"}.
    Boundaries: <600 mm -> S, 600 mm inclusive to <900 mm -> M,
    >=900 mm -> L.
    Returns set() if no preference (all classes, or empty/invalid input).
    """
    if not diameter_str:
        return set()
    sizes: Set[str] = set()
    for part in str(diameter_str).split(";"):
        part = part.strip()
        if not part:
            continue
        try:
            d = float(part)
        except ValueError:
            continue
        if d < 600:
            sizes.add("S")
        elif d < 900:
            sizes.add("M")
        else:
            sizes.add("L")
    if sizes >= {"S", "M", "L"}:
        return set()
    return sizes




def _best_diameter_for_size_class(diameter_str, entsog_size: str) -> str:
    """
    From a semicolon-separated GEM Diameter string select the single value
    that best fits *entsog_size* ("S", "M", or "L").

    Selection rules
    ---------------
    1. Prefer values whose size class matches *entsog_size*.
    2. Among matching values, pick the one closest to the class midpoint
       (S→300 mm, M→750 mm, L→1100 mm).
    3. If none match, pick the value closest to the class boundary.
    4. If *entsog_size* is unknown or only one value exists, return as-is.

    Boundaries: S < 600 mm, M 600 mm inclusive to <900 mm, L >= 900 mm.
    """
    if not diameter_str:
        return str(diameter_str) if diameter_str is not None else ""
    raw = str(diameter_str)
    parts = [p.strip() for p in raw.split(";") if p.strip()]
    if len(parts) <= 1:
        return raw
    valid: List[Tuple[float, str]] = []
    for p in parts:
        try:
            valid.append((float(p), p))
        except ValueError:
            pass
    if not valid:
        return raw
    if len(valid) == 1:
        return valid[0][1]
    if entsog_size not in ("S", "M", "L"):
        valid.sort(key=lambda x: x[0])
        return valid[len(valid) // 2][1]   # median when no size guidance

    _midpoints = {"S": 300.0, "M": 750.0, "L": 1100.0}
    mid = _midpoints[entsog_size]

    def _in_class(d: float, cls: str) -> bool:
        if cls == "S":
            return d < 600
        if cls == "M":
            return 600 <= d < 900
        return d >= 900   # L

    def _dist_to_boundary(d: float, cls: str) -> float:
        if cls == "S":
            return max(0.0, d - np.nextafter(600.0, -np.inf))
        if cls == "M":
            return max(0.0, 600.0 - d) if d < 600 else max(0.0, d - np.nextafter(900.0, -np.inf))
        return max(0.0, 900.0 - d)   # L

    matching = [(d, p) for d, p in valid if _in_class(d, entsog_size)]
    if matching:
        return min(matching, key=lambda x: abs(x[0] - mid))[1]
    # None in correct class — pick closest to boundary
    return min(valid, key=lambda x: _dist_to_boundary(x[0], entsog_size))[1]


def _diameter_error_mm(diameter_mm: float, entsog_size: str) -> float:
    """
    Distance (mm) from *diameter_mm* to the nearest valid range for
    *entsog_size*.  Returns 0.0 when the diameter is within the correct class.

    Boundaries: S < 600 mm, M 600 mm inclusive to <900 mm, L >= 900 mm.
    Severity thresholds used by the caller: ≤100 soft, 100–400 medium, >400 severe.
    """
    if entsog_size == "S":
        return max(0.0, diameter_mm - np.nextafter(600.0, -np.inf))
    if entsog_size == "M":
        if diameter_mm < 600:
            return 600.0 - diameter_mm
        if diameter_mm >= 900:
            return diameter_mm - np.nextafter(900.0, -np.inf)
        return 0.0
    if entsog_size == "L":
        return max(0.0, 900.0 - diameter_mm)
    return 0.0   # unknown size class


def _size_class_routing_factor(
    preferred_sizes: Set[str], edge_size: str, size_penalty: float
) -> float:
    """
    Graduated routing cost multiplier based on class distance.

    Returns 1.0 for edges whose size class matches any preferred class.
    Adjacent class (S↔M or M↔L): size_penalty ** 0.5  (e.g. ≈7× for penalty=50).
    Opposite class (S↔L):        size_penalty          (e.g. 50×).

    This is softer than the previous binary approach and allows the router to
    still choose adjacent-class corridors when no preferred-class path exists,
    while strongly discouraging class-crossing paths (S↔L).
    """
    if not preferred_sizes or not edge_size or edge_size not in ("S", "M", "L"):
        return 1.0
    if edge_size in preferred_sizes:
        return 1.0
    order = ("S", "M", "L")
    try:
        e_idx = order.index(edge_size)
        min_dist = min(
            abs(e_idx - order.index(p)) for p in preferred_sizes if p in order
        )
    except ValueError:
        return size_penalty
    # distance 1 (adjacent) → sqrt(penalty); distance 2 (opposite) → full penalty
    return size_penalty ** (min_dist / 2.0)


# =============================================================================
# Attribute / value helpers
# =============================================================================

def _missing_value(val) -> bool:
    """Return True if val is None, empty string, or the string "null"."""
    if val is None:
        return True
    return str(val).strip().lower() in ("", "null")


# =============================================================================
# Graph construction
# =============================================================================

def _build_graph(
    features_pipelines: List[Dict],
    node_coords_input: Optional[Dict[str, Tuple[float, float]]] = None,
    compressor_connections: Optional[List[Tuple[str, str]]] = None,
) -> Tuple:
    """
    Build a weighted nx.Graph from ENTSOG pipeline features.

    Parameters
    ----------
    features_pipelines : list of GeoJSON feature dicts
        Must have Start_Node / End_Node in properties.
    node_coords_input : dict {node_id: (lon, lat)}, optional
        Accurate node positions from nodes.geojson.  When provided, node
        coordinates are taken from this dict; pipeline endpoint coordinates
        are used as fallback for nodes not in the dict.

    Returns
    -------
    G                      : nx.Graph
    node_coords            : dict {node_id: (lon, lat)}
    node_ids_list          : list  [node_id, ...]
    node_xy_arr            : np.ndarray  shape (N, 2) lon/lat
    node_tree              : cKDTree over node_xy_arr
    micro_segs             : list of (coord_a, coord_b, feat_idx, seg_i)
    micro_tree             : cKDTree over micro-segment midpoints
    edge_to_pipe_coords    : dict {(u,v): coords, (v,u): reversed_coords}
    edge_to_all_feat_idxs  : dict {(u,v): [feat_idx, ...]}  (parallel pipes)
    """
    G = nx.Graph()
    parent: Dict[str, str] = {}

    def find(value: str) -> str:
        parent.setdefault(value, value)
        if parent[value] != value:
            parent[value] = find(parent[value])
        return parent[value]

    def union(left: str, right: str) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            keep, replace = sorted((left_root, right_root))
            parent[replace] = keep

    for left, right in compressor_connections or []:
        union(str(left), str(right))
    node_coords: Dict[str, Tuple[float, float]] = {}
    micro_segs: List = []
    micro_midpoints: List = []
    edge_to_pipe_coords: Dict = {}
    edge_to_all_feat_idxs: Dict[Tuple, List[int]] = {}

    # ── Pre-populate node positions from the nodes file if provided ───────────
    if node_coords_input:
        for nid, xy in node_coords_input.items():
            graph_id = find(str(nid))
            node_coords.setdefault(graph_id, xy)
            G.add_node(graph_id)

    # ── Add pipeline edges ────────────────────────────────────────────────────
    for feat_idx, feat in enumerate(features_pipelines):
        props  = feat.get("properties", {})
        pid    = props.get("id") or props.get("ID") or f"__pipe_{feat_idx}"
        # Accept both pre- and post-structure_final_output field names
        sn     = props.get("Start_Node") or props.get("node_start")
        en     = props.get("End_Node")   or props.get("node_end")
        if not sn or not en:
            continue
        sn, en = find(str(sn)), find(str(en))

        coords = _pipeline_coords(feat)
        if len(coords) < 2:
            continue

        # Use pipeline endpoint coords to fill in missing node positions
        if sn not in node_coords:
            node_coords[sn] = (coords[0][0], coords[0][1])
        if en not in node_coords:
            node_coords[en] = (coords[-1][0], coords[-1][1])

        G.add_node(sn)
        G.add_node(en)

        # Use stored length when available; compute from geometry as fallback
        stored_len = (props.get("Length_km") or props.get("length_km")
                      or props.get("Length") or props.get("length"))
        try:
            length_km = float(stored_len) if stored_len else 0.0
        except (TypeError, ValueError):
            length_km = 0.0
        if length_km <= 0:
            length_km = _seg_length_km(coords) or 1.0

        size = (props.get("Size") or props.get("size") or "").strip()

        # Graph edge: keep the shortest pipeline between two nodes for routing
        key_uv = (min(sn, en), max(sn, en))
        if not G.has_edge(sn, en):
            G.add_edge(sn, en, weight=length_km, pipeline_id=pid, size=size, feat_idx=feat_idx)
            edge_to_pipe_coords[(sn, en)] = coords
            edge_to_pipe_coords[(en, sn)] = list(reversed(coords))
        else:
            if length_km < G[sn][en].get("weight", float("inf")):
                G[sn][en]["weight"] = length_km
                G[sn][en]["pipeline_id"] = pid
                G[sn][en]["size"] = size
                G[sn][en]["feat_idx"] = feat_idx
                edge_to_pipe_coords[(sn, en)] = coords
                edge_to_pipe_coords[(en, sn)] = list(reversed(coords))

        # Track ALL feat_idxs for each node pair (for full attribute transfer)
        if key_uv not in edge_to_all_feat_idxs:
            edge_to_all_feat_idxs[key_uv] = []
        edge_to_all_feat_idxs[key_uv].append(feat_idx)

        # Micro-segments for projection
        for seg_i in range(len(coords) - 1):
            ca, cb = coords[seg_i], coords[seg_i + 1]
            micro_segs.append((ca, cb, feat_idx, seg_i))
            micro_midpoints.append((
                (ca[0] + cb[0]) / 2,
                (ca[1] + cb[1]) / 2,
            ))

    # ── Compressor station A/B bridge edges ───────────────────────────────────
    _c_a_pattern = re.compile(r"^(.+)_([Aa])$")
    n_bridges = 0
    for nid in ([] if compressor_connections else list(G.nodes())):
        m = _c_a_pattern.match(nid)
        if m:
            base = m.group(1)
            partner_b = f"{base}_B"
            if partner_b not in G.nodes():
                partner_b = f"{base}_b"
            if partner_b in G.nodes() and not G.has_edge(nid, partner_b):
                G.add_edge(nid, partner_b, weight=0.001, pipeline_id="__bridge_AB",
                           size="", feat_idx=-1)
                n_bridges += 1
    if n_bridges:
        logger.info("Added %d compressor A/B bridge edges to routing graph", n_bridges)

    # ── Build node KDTree ─────────────────────────────────────────────────────
    node_ids_list = list(G.nodes())
    node_xy_arr = np.array(
        [node_coords.get(nid, (0.0, 0.0)) for nid in node_ids_list], dtype=float
    )
    node_tree = cKDTree(node_xy_arr)

    # ── Build micro-segment KDTree ────────────────────────────────────────────
    if micro_midpoints:
        micro_xy = np.array(micro_midpoints, dtype=float)
        micro_tree = cKDTree(micro_xy)
    else:
        micro_xy = np.zeros((1, 2))
        micro_tree = cKDTree(micro_xy)

    G.graph["edge_to_pipe_coords"] = edge_to_pipe_coords
    G.graph["edge_to_all_feat_idxs"] = edge_to_all_feat_idxs

    logger.info(
        "Graph built: %d nodes, %d edges, %d micro-segments, %d A/B bridges",
        G.number_of_nodes(), G.number_of_edges(), len(micro_segs), n_bridges,
    )
    return (
        G, node_coords, node_ids_list, node_xy_arr, node_tree,
        micro_segs, micro_tree, edge_to_pipe_coords, edge_to_all_feat_idxs,
    )


# =============================================================================
# Virtual node insertion / removal
# =============================================================================

def _add_vnode(
    G: nx.Graph,
    node_coords: Dict,
    lon: float, lat: float,
    pipe_feat: Dict,
    seg_i: int, t: float,
    pipe_coords: List,
    virt_counter: List,
) -> str:
    """Insert a temporary virtual node on a pipeline edge; return its ID."""
    nid = f"__virt_{virt_counter[0]}"
    virt_counter[0] += 1

    props = pipe_feat.get("properties", {})
    sn  = props.get("Start_Node") or props.get("node_start")
    en  = props.get("End_Node")   or props.get("node_end")
    pid = props.get("id") or props.get("ID") or ""
    sz  = (props.get("Size") or props.get("size") or "").strip()

    # Use stored length for fractional weight; compute from geometry as fallback
    stored_len = (props.get("Length_km") or props.get("length_km")
                  or props.get("Length") or props.get("length"))
    try:
        w = float(stored_len) if stored_len else 0.0
    except (TypeError, ValueError):
        w = 0.0
    if w <= 0:
        w = _seg_length_km(pipe_coords) or 1.0
    frac  = _frac_along(pipe_coords, seg_i, t)

    G.add_node(nid)
    node_coords[nid] = (lon, lat)

    if sn and G.has_node(sn):
        G.add_edge(nid, sn, weight=max(w * frac, 0.001),
                   pipeline_id=pid, size=sz, feat_idx=-1)
    if en and G.has_node(en):
        G.add_edge(nid, en, weight=max(w * (1.0 - frac), 0.001),
                   pipeline_id=pid, size=sz, feat_idx=-1)
    return nid


def _remove_vnode(G: nx.Graph, node_coords: Dict, nid: str) -> None:
    """Remove a temporary virtual node and all associated graph state."""
    if G.has_node(nid):
        G.remove_node(nid)
    node_coords.pop(nid, None)


# =============================================================================
# Pipeline projection
# =============================================================================

def _project_to_n_pipelines(
    lon: float, lat: float,
    micro_segs: List,
    micro_tree: cKDTree,
    features_pipelines: List[Dict],
    n: int = 5,
    k_search: int = 200,
) -> List[Tuple]:
    """
    Project (lon, lat) onto the n nearest distinct ENTSOG pipeline edges.

    Returns list of up to n tuples:
      (proj_lon, proj_lat, pipe_feat, pipe_feat_idx, seg_i, t, polyline_coords)
    sorted by ascending projection distance.
    """
    k = min(k_search, len(micro_segs))
    if k == 0:
        return []
    _, idxs = micro_tree.query([lon, lat], k=k)
    if not hasattr(idxs, "__iter__"):
        idxs = [idxs]

    seen: Dict[int, Tuple[float, Tuple]] = {}
    for idx in idxs:
        ca, cb, pipe_feat_idx, seg_i = micro_segs[int(idx)]
        cx, cy, t_val = _proj_on_seg(lon, lat, ca[0], ca[1], cb[0], cb[1])
        d = _haversine_km(lon, lat, cx, cy)
        if pipe_feat_idx not in seen or d < seen[pipe_feat_idx][0]:
            pcoords = _pipeline_coords(features_pipelines[pipe_feat_idx])
            seen[pipe_feat_idx] = (d, (cx, cy, features_pipelines[pipe_feat_idx],
                                       pipe_feat_idx, seg_i, t_val, pcoords))
        if len(seen) >= n:
            break
    return [v[1] for v in sorted(seen.values(), key=lambda x: x[0])]


# =============================================================================
# Path geometry reconstruction
# =============================================================================

def _build_path_geometry(
    path: List,
    node_coords: Dict,
    edge_to_pipe_coords: Dict,
    s_pcoords: List,
    e_pcoords: List,
) -> List:
    """
    Build the exact traversed geometry for a graph path.

    Virtual start/end nodes lie somewhere inside a pipeline.  Therefore only
    the part between the virtual projection and the adjacent real node may be
    included.  The old implementation appended the complete start and end
    pipelines, which produced loops and made the plotted geometry much longer
    than ``path_km``.
    """
    result: List = []
    start_vn = path[0]
    end_vn   = path[-1]
    for i in range(len(path) - 1):
        u, v = path[i], path[i + 1]
        if start_vn in (u, v):
            coords = s_pcoords
        elif end_vn in (u, v):
            coords = e_pcoords
        else:
            coords = (edge_to_pipe_coords.get((u, v))
                      or edge_to_pipe_coords.get((v, u))
                      or [])
        if not coords or len(coords) < 2:
            continue

        # Cut the source pipeline at the two graph-node positions.  This works
        # for both full real-node edges and partial virtual-node edges, and
        # substring preserves the requested u -> v traversal direction.
        u_xy = node_coords.get(u)
        v_xy = node_coords.get(v)
        if u_xy is None or v_xy is None:
            continue
        line = LineString([(float(x), float(y)) for x, y, *_ in coords])
        u_dist = line.project(Point(float(u_xy[0]), float(u_xy[1])))
        v_dist = line.project(Point(float(v_xy[0]), float(v_xy[1])))
        traversed = substring(line, u_dist, v_dist)
        if traversed.is_empty or traversed.geom_type != "LineString":
            continue
        coords = list(traversed.coords)

        if (result
                and coords
                and abs(result[-1][0] - coords[0][0]) < 1e-9
                and abs(result[-1][1] - coords[0][1]) < 1e-9):
            result.extend(coords[1:])
        else:
            result.extend(coords)
    return result


# =============================================================================
# Attribute transfer
# =============================================================================

def _transfer_gem_attrs(
    entsog_props: Dict,
    gem_props: Dict,
    attribute: str,
    entsog_size: str = "",
) -> None:
    """
    Copy eligible GEM attributes into *entsog_props* in-place.

    Rules
    -----
    - id / Size / Length are never overwritten.
    - Diameter and Pressure: only written when currently missing.
    - Diameter: when GEM supplies multiple semicolon-separated values, the one
      that best fits *entsog_size* is chosen via _best_diameter_for_size_class.
    - attribute = "ALL": transfer all _GEM_TRANSFER_FIELDS.
    - attribute = specific key: transfer only that one field.
    """
    keys = _GEM_TRANSFER_FIELDS if attribute == "ALL" else {attribute}
    for key in keys:
        if key in _ENTSOG_PROTECTED:
            continue
        val = gem_props.get(key)
        if val is None:
            continue
        # Diameter and Pressure: never overwrite existing non-empty value
        if key in ("Diameter", "Pressure"):
            if not _missing_value(entsog_props.get(key)):
                continue
        # For Diameter: pick the single value that best matches the ENTSOG size class
        if key == "Diameter" and entsog_size:
            val = _best_diameter_for_size_class(val, entsog_size)
        entsog_props[key] = val
        # Track which source provided the diameter / pressure
        if key == "Diameter":
            entsog_props["diameter_provenance"] = "GEM"
        elif key == "Pressure":
            entsog_props["pressure_upper_provenance"] = "GEM"
    # GEM stores the operator under 'Owner' — map it to the ENTSOG 'Operator' field
    if _missing_value(entsog_props.get("Operator")):
        owner_val = gem_props.get("Owner")
        if owner_val is not None:
            entsog_props["Operator"] = owner_val
    entsog_props["Source"] = "Global Energy Monitor"


# =============================================================================
# Main matching function
# =============================================================================

def gem_graph_match(
    ENTSOG: str,
    GEM: str,
    Output: str,
    Attribute: str = "ALL",
    cancel_fn=None,
    nodes_path: Optional[str] = None,
    diagnostics_path: Optional[str] = None,
    *,
    n_projections: int = 5,
    n_paths: int = 4,
    max_path_ratio: float = 3.0,
    size_penalty: float = SIZE_PENALTY,
    sim_threshold: float = SIM_THRESHOLD,
    shape_max_km: float = SHAPE_MAX_KM,
    snap_max_km: float = SNAP_MAX_KM,
    lateral_weight: float = LATERAL_WEIGHT,
    lateral_cap_km: float = LATERAL_CAP_KM,
    angle_weight: float = ANGLE_WEIGHT,
    progression_weight: float = PROGRESSION_WEIGHT,
    adaptive_thresholds: bool = True,
) -> None:
    """
    Match GEM pipeline features to ENTSOG reference network.

    The full algorithm is described in the module docstring.  Call this
    after topology integration has written the endpoint node references.

    Parameters
    ----------
    ENTSOG : str
        Path to the temporal ENTSOG GeoJSON (Start_Node / End_Node required).
    GEM : str
        Path to the parsed GEM GeoJSON (diameter already normalised).
    Output : str
        Destination path (may equal ENTSOG for in-place update).
    Attribute : str
        "ALL" to transfer all eligible GEM fields; or a single field name.
    cancel_fn : callable, optional
        Zero-argument callable; returns True to abort the loop.
    nodes_path : str, optional
        Path to input/initial/topology/nodes.geojson for accurate node coordinate lookup.
    diagnostics_path : str, optional
        Path to write per-GEM-segment shortest-path diagnostics for plotting.
    n_projections : int
        Number of nearest pipeline projections to try per endpoint (default 5).
    n_paths : int
        Max candidate paths evaluated per start/end projection combo (default 4).
    max_path_ratio : float
        Reject paths longer than GEM_length * max_path_ratio (default 3.0).
    sim_threshold : float
        Minimum similarity score (default 0.7 = SIM_THRESHOLD).
    shape_max_km : float
        Maximum shape distance in km (default 35 km = SHAPE_MAX_KM).
    snap_max_km : float
        Maximum snap distance in km (default 35 km = SNAP_MAX_KM).
    lateral_weight : float
        Soft routing cost per km lateral distance from GEM line.
    lateral_cap_km : float
        Caps the lateral distance contribution so offset GEM geometries remain matchable.
    angle_weight : float
        Soft routing cost for local edge/GEM direction mismatch.
    progression_weight : float
        Soft routing cost for backwards movement along the GEM line.
    adaptive_thresholds : bool
        If True, shape/snap acceptance limits are tightened relative to GEM length
        while still respecting shape_max_km and snap_max_km as upper bounds.
    """
    logger.info("gem_graph_match: ENTSOG=%s  GEM=%s  Output=%s", ENTSOG, GEM, Output)

    # ── Load data ─────────────────────────────────────────────────────────────
    with open(ENTSOG, encoding="utf-8") as f:
        entsog_data = json.load(f)
    with open(GEM, encoding="utf-8") as f:
        gem_data = json.load(f)

    features_pipelines = entsog_data["features"]
    features_gem       = gem_data["features"]

    # ── Load node coordinates from nodes file ─────────────────────────────────
    node_coords_input: Optional[Dict[str, Tuple[float, float]]] = None
    if nodes_path and os.path.isfile(nodes_path):
        with open(nodes_path, encoding="utf-8") as f:
            nodes_data = json.load(f)
        node_coords_input = {}
        for feat in nodes_data["features"]:
            if not feat.get("geometry"):
                continue
            nid = feat["properties"].get("id") or feat["properties"].get("ID")
            if not nid:
                continue
            lon, lat = feat["geometry"]["coordinates"][:2]
            node_coords_input[nid] = (float(lon), float(lat))
        logger.info("Loaded %d node positions from %s", len(node_coords_input), nodes_path)

    # ── Build graph and spatial indices ───────────────────────────────────────
    compressor_connections = []
    compressorline_path = os.path.join(
        os.path.dirname(os.path.abspath(ENTSOG)), "compressorlines.geojson")
    if os.path.isfile(compressorline_path):
        with open(compressorline_path, encoding="utf-8") as handle:
            for feature in json.load(handle).get("features", []):
                props = feature.get("properties") or {}
                start, end = props.get("node_start"), props.get("node_end")
                if start is not None and end is not None:
                    compressor_connections.append((str(start), str(end)))

    (G, node_coords, node_ids_list, node_xy_arr, node_tree,
     micro_segs, micro_tree, edge_to_pipe_coords,
     edge_to_all_feat_idxs) = _build_graph(
         features_pipelines, node_coords_input, compressor_connections)

    # Build pipe_size_lookup for routing weight function
    pipe_size_lookup: Dict[str, str] = {}
    for feat in features_pipelines:
        props = feat.get("properties", {})
        pid = props.get("id") or props.get("ID") or ""
        pipe_size_lookup[pid] = (props.get("Size") or props.get("size") or "").strip()

    print(
        f"GEM matching: graph {G.number_of_nodes()} nodes, "
        f"{G.number_of_edges()} edges — "
        f"{len(micro_segs)} micro-segments — "
        f"{len(features_gem)} GEM features"
    )

    # ── Tracking ──────────────────────────────────────────────────────────────
    stats = {
        "matched_segs": 0, "unmatched_segs": 0, "total_segs": 0,
        "cancelled": 0, "edges_enriched": 0,
    }
    # Per-size-class counts: how many newly-assigned diameters are correct /
    # soft / medium / severe mismatches vs ENTSOG Size class.
    # Severity is based on mm distance from the class boundary:
    #   no_error: diameter is within the correct class
    #   soft:     1–100 mm outside class boundary
    #   medium:   101–400 mm outside
    #   severe:   > 400 mm outside
    size_class_stats: Dict[str, Dict[str, int]] = {
        "S":       {"total": 0, "no_error": 0, "soft": 0, "medium": 0, "severe": 0},
        "M":       {"total": 0, "no_error": 0, "soft": 0, "medium": 0, "severe": 0},
        "L":       {"total": 0, "no_error": 0, "soft": 0, "medium": 0, "severe": 0},
        "no_size": {"total": 0, "no_error": 0, "soft": 0, "medium": 0, "severe": 0},
    }
    virt_counter = [0]
    matched_feat_idxs: Dict[int, bool] = {}  # feat_idx → size-compatible; compatible match wins over incompatible
    diagnostics_features: List[Dict] = []  # accepted GEM segment -> actual routed path
    candidate_plot_examples: List[Dict] = []
    candidate_plot_limit = 20

    # ── Main GEM loop ─────────────────────────────────────────────────────────
    for gem_feature_idx, gem_feat in enumerate(tqdm(features_gem, desc="GEM graph matching", unit="feature")):
        if cancel_fn and cancel_fn():
            logger.info("GEM graph matching cancelled.")
            stats["cancelled"] += 1
            break

        geom      = gem_feat.get("geometry") or {}
        gem_props = gem_feat.get("properties") or {}
        gtype     = geom.get("type", "")

        if gtype == "LineString":
            segments = [geom["coordinates"]]
        elif gtype == "MultiLineString":
            # GEM commonly stores one physical pipeline as dozens of adjacent
            # MultiLineString fragments.  Matching every raw fragment
            # independently loses the corridor context and leaves many tiny
            # pieces unmatched.  Merge all exactly connected fragments first;
            # genuinely disconnected or branching corridors remain separate.
            try:
                merged = linemerge(MultiLineString(geom["coordinates"]))
                if merged.geom_type == "LineString":
                    segments = [list(merged.coords)]
                elif merged.geom_type == "MultiLineString":
                    segments = [list(part.coords) for part in merged.geoms]
                else:
                    segments = geom["coordinates"]
            except Exception:
                segments = geom["coordinates"]
        else:
            continue

        # Size preference is evaluated together with the GEM-segment-specific
        # geometric routing cost inside the segment loop below.
        preferred_sizes = _parse_preferred_sizes(gem_props.get("Diameter"))

        for gem_part_idx, seg_coords in enumerate(segments):
            if len(seg_coords) < 2:
                continue
            stats["total_segs"] += 1

            s_lon, s_lat = seg_coords[0][0], seg_coords[0][1]
            e_lon, e_lat = seg_coords[-1][0], seg_coords[-1][1]
            gem_km        = _seg_length_km(seg_coords)
            max_allowed   = max(gem_km * max_path_ratio, 10.0)
            gem_line      = LineString([(float(x), float(y)) for x, y, *_ in seg_coords])

            # Tighten acceptance thresholds relative to segment length, but keep
            # the global function arguments as hard upper bounds. This prevents
            # short GEM segments from accepting very remote paths while still
            # allowing longer/generalized GEM corridors to have realistic offset.
            if adaptive_thresholds:
                effective_shape_max = min(shape_max_km, max(6.0, gem_km * 0.18))
                effective_snap_max  = min(snap_max_km,  max(8.0, gem_km * 0.12))
            else:
                effective_shape_max = shape_max_km
                effective_snap_max  = snap_max_km

            # Penalty cache: keyed by (u, v) direction, reset for every GEM
            # segment.  The same edge is queried many times across the 25
            # start/end projection combos; caching eliminates almost all
            # redundant Shapely distance / bearing computations.
            _penalty_cache: Dict[Tuple, float] = {}

            def _weight_fn(
                u, v, d,
                _pref=preferred_sizes,
                _sl=pipe_size_lookup,
                _sp=size_penalty,
                _gem_line=gem_line,
                _gem_km=gem_km,
                _cache=_penalty_cache,
            ):
                base = float(d.get("weight", 1.0) or 1.0)
                pid  = d.get("pipeline_id", "")
                size = _sl.get(pid, "")

                # Keep compressor / helper bridge edges cheap.
                if pid == "__bridge_AB":
                    return base

                # Virtual node edges connect only to their host pipeline's
                # real endpoints — skip geometric penalty (they carry no
                # independent corridor information).
                if u.startswith("__virt_") or v.startswith("__virt_"):
                    return base

                # Diameter/size preference: graduated penalty by class distance.
                if _pref and pid and not pid.startswith("__") and size:
                    factor = _size_class_routing_factor(_pref, size, _sp)
                    if factor > 1.0:
                        base *= factor

                # Look up cached penalty first — avoids recomputing Shapely
                # distance / bearing for edges already visited this segment.
                _key = (u, v)
                if _key not in _cache:
                    geom_penalty, _ = _geometric_edge_penalty(
                        u, v, node_coords, edge_to_pipe_coords, _gem_line, _gem_km,
                        lateral_weight=lateral_weight,
                        lateral_cap_km=lateral_cap_km,
                        angle_weight=angle_weight,
                        progression_weight=progression_weight,
                    )
                    _cache[_key] = geom_penalty

                return base + _cache[_key]

            weight_arg = _weight_fn

            v_start = v_end = None
            try:
                s_projs = _project_to_n_pipelines(
                    s_lon, s_lat, micro_segs, micro_tree, features_pipelines, n=n_projections)
                e_projs = _project_to_n_pipelines(
                    e_lon, e_lat, micro_segs, micro_tree, features_pipelines, n=n_projections)

                if not s_projs or not e_projs:
                    stats["unmatched_segs"] += 1
                    continue

                best_score  = -float("inf")
                best_result = None
                candidate_results: List[Dict] = []

                for s_proj in s_projs:
                    s_cx, s_cy, s_pipe, s_pipe_fidx, s_seg_i, s_t, s_pcoords = s_proj
                    for e_proj in e_projs:
                        e_cx, e_cy, e_pipe, e_pipe_fidx, e_seg_i, e_t, e_pcoords = e_proj

                        v_start = _add_vnode(G, node_coords, s_cx, s_cy,
                                             s_pipe, s_seg_i, s_t, s_pcoords, virt_counter)
                        v_end   = _add_vnode(G, node_coords, e_cx, e_cy,
                                             e_pipe, e_seg_i, e_t, e_pcoords, virt_counter)

                        if v_start != v_end:
                            try:
                                for path in itertools.islice(
                                    nx.shortest_simple_paths(G, v_start, v_end,
                                                             weight=weight_arg),
                                    n_paths,
                                ):
                                    path_km = sum(
                                        G[path[i]][path[i + 1]]["weight"]
                                        for i in range(len(path) - 1)
                                    )
                                    if path_km > max_allowed:
                                        break
                                    path_geom = _build_path_geometry(
                                        path, node_coords, edge_to_pipe_coords,
                                        s_pcoords, e_pcoords,
                                    )
                                    # Use the geometry that is actually scored
                                    # and plotted as the authoritative length.
                                    # Graph weights may originate from stale or
                                    # rounded stored Length attributes.
                                    path_km = _seg_length_km(path_geom)
                                    if path_km <= 0 or path_km > max_allowed:
                                        continue
                                    score, details = _full_similarity(
                                        seg_coords, path_geom, path_km, gem_km,
                                        s_cx, s_cy, e_cx, e_cy,
                                    )
                                    route_signature = (
                                        int(s_pipe_fidx),
                                        *tuple(
                                            int(G[path[i]][path[i + 1]].get("feat_idx", -1))
                                            for i in range(len(path) - 1)
                                            if int(G[path[i]][path[i + 1]].get("feat_idx", -1)) >= 0
                                        ),
                                        int(e_pipe_fidx),
                                    )
                                    candidate = {
                                        "path_geom": path_geom,
                                        "path_km": path_km,
                                        "score": score,
                                        "route_signature": route_signature,
                                        **details,
                                    }
                                    same_route_idx = next(
                                        (
                                            idx for idx, existing in enumerate(candidate_results)
                                            if existing["route_signature"] == route_signature
                                        ),
                                        None,
                                    )
                                    if same_route_idx is None:
                                        candidate_results.append(candidate)
                                    elif score > candidate_results[same_route_idx]["score"]:
                                        candidate_results[same_route_idx] = candidate
                                    candidate_results.sort(
                                        key=lambda item: item["score"], reverse=True
                                    )
                                    del candidate_results[3:]

                                    if score > best_score:
                                        best_score  = score
                                        best_result = {
                                            "path": path,
                                            "path_geom": path_geom,
                                            "path_km": path_km,
                                            "score": score,
                                            "s_feat_idx": s_pipe_fidx,
                                            "e_feat_idx": e_pipe_fidx,
                                            **details,
                                        }
                            except nx.NetworkXNoPath:
                                pass  # no route between these projections

                        _remove_vnode(G, node_coords, v_start)
                        _remove_vnode(G, node_coords, v_end)
                        v_start = v_end = None

                # ── Threshold check ────────────────────────────────────────
                if best_result is None:
                    stats["unmatched_segs"] += 1
                    continue
                if best_score < sim_threshold:
                    stats["unmatched_segs"] += 1
                    continue
                if (best_result.get("shape_dist_km") or 999.0) > effective_shape_max:
                    stats["unmatched_segs"] += 1
                    continue
                if (best_result.get("snap_dist_km") or 999.0) > effective_snap_max:
                    stats["unmatched_segs"] += 1
                    continue

                # ── Attribute transfer ─────────────────────────────────────
                # Collect all ENTSOG feat_idxs covered by this path:
                #  (a) real inner edges (not involving removed virtual nodes)
                #  (b) the start/end projection pipelines — always included
                #      because the 3-node path [v_start, X, v_end] is shorter
                #      than [v_start, A, B, v_end] so inner real edges may be
                #      skipped by the router even though v_start/v_end were
                #      projected onto those pipelines.
                # Retain up to 20 informative accepted corridors with three
                # distinct alternatives.  The lowest winning scores are kept
                # because these are the most useful ranking decisions to inspect.
                if len(candidate_results) >= 3:
                    source_wkt = LineString(
                        [(float(x), float(y)) for x, y, *_ in seg_coords]
                    ).wkt
                    gem_name = (
                        gem_props.get("PipelineName")
                        or gem_props.get("SegmentName")
                        or gem_props.get("name")
                        or gem_props.get("Name")
                        or ""
                    )
                    example_features = []
                    for rank, candidate_item in enumerate(candidate_results, start=1):
                        example_features.append({
                            "type": "Feature",
                            "properties": {
                                "candidate_rank": rank,
                                "score": candidate_item.get("score"),
                                "path_km": candidate_item.get("path_km"),
                                "bearing_diff": candidate_item.get("bearing_diff"),
                                "length_ratio": candidate_item.get("length_ratio"),
                                "shape_dist_km": candidate_item.get("shape_dist_km"),
                                "snap_dist_km": candidate_item.get("snap_dist_km"),
                                "gem_feature_index": gem_feature_idx,
                                "gem_part_index": gem_part_idx,
                                "gem_name": gem_name,
                                "gem_diameter": gem_props.get("Diameter"),
                                "source_segment_wkt": source_wkt,
                                "accepted_winner": rank == 1,
                            },
                            "geometry": {
                                "type": "LineString",
                                "coordinates": [
                                    [float(x), float(y)]
                                    for x, y in candidate_item["path_geom"]
                                ],
                            },
                        })
                    candidate_plot_examples.append({
                        "score": best_score,
                        "gem_feature_index": gem_feature_idx,
                        "features": example_features,
                    })
                    # Keep only the strongest (lowest-score) segment for each
                    # GEM feature so all exported examples are distinct elements.
                    best_by_feature = {}
                    for example in candidate_plot_examples:
                        key = example["gem_feature_index"]
                        if key not in best_by_feature or example["score"] < best_by_feature[key]["score"]:
                            best_by_feature[key] = example
                    candidate_plot_examples = list(best_by_feature.values())
                    candidate_plot_examples.sort(key=lambda item: item["score"])
                    del candidate_plot_examples[candidate_plot_limit:]

                path = best_result["path"]
                covered_idxs: List[int] = []
                _path_km_per_feat: Dict[int, float] = {}

                _gem_pref_sizes = _parse_preferred_sizes(gem_props.get("Diameter"))

                for i in range(len(path) - 1):
                    u, v = path[i], path[i + 1]
                    if not G.has_edge(u, v):
                        continue
                    pid = G[u][v].get("pipeline_id", "")
                    if not pid or pid.startswith("__"):
                        continue  # bridge or virtual edge — skip

                    edge_km = float(G[u][v].get("weight", 0.0))
                    key_uv = (min(u, v), max(u, v))
                    all_idxs = list(edge_to_all_feat_idxs.get(key_uv, []))
                    primary_idx = G[u][v].get("feat_idx")
                    if primary_idx is not None and primary_idx >= 0:
                        if primary_idx not in all_idxs:
                            all_idxs = [primary_idx] + all_idxs

                    # For parallel edges: when GEM has a size preference and
                    # there are multiple pipes between the same two nodes, only
                    # transfer to those whose Size class matches.  Fall back to
                    # all of them if none match (preserves coverage).
                    if _gem_pref_sizes and len(all_idxs) > 1:
                        class_matched = [
                            fi for fi in all_idxs
                            if (features_pipelines[fi]["properties"].get("Size") or "").strip().upper()
                               in _gem_pref_sizes
                        ]
                        if class_matched:
                            all_idxs = class_matched

                    for fi in all_idxs:
                        _path_km_per_feat[fi] = _path_km_per_feat.get(fi, 0.0) + edge_km
                    covered_idxs.extend(all_idxs)

                # ── Coverage fraction filter ──────────────────────────────────
                # Only attribute ENTSOG segments where the path covers a meaningful
                # share of the segment.  Keeps segments where path covers ≥ 3 km
                # (absolute) OR ≥ 30 % of the segment's total length.
                _cov_filtered: List[int] = []
                for _fi in dict.fromkeys(covered_idxs):
                    _cov_km = _path_km_per_feat.get(_fi, 0.0)
                    if _cov_km >= 3.0:
                        _cov_filtered.append(_fi)
                        continue
                    _f_coords = (
                        (features_pipelines[_fi].get("geometry") or {})
                        .get("coordinates") or []
                    )
                    _f_km = _seg_length_km(_f_coords) if len(_f_coords) >= 2 else 0.0
                    if _f_km <= 0 or _cov_km / _f_km >= 0.30:
                        _cov_filtered.append(_fi)
                covered_idxs = _cov_filtered

                # Add start/end projection pipelines only when their size class
                # matches the GEM diameter within the soft threshold (≤100 mm).
                # Endpoints above that are still used for routing but receive no
                # attribute transfer — they are the most likely source of class
                # pollution when the router snaps onto a wrong-class corridor.
                _gem_diam_str = gem_props.get("Diameter")
                for fi in (best_result.get("s_feat_idx"), best_result.get("e_feat_idx")):
                    if fi is None or fi < 0 or fi in covered_idxs:
                        continue
                    ep_size = (
                        features_pipelines[fi]["properties"].get("Size") or ""
                    ).strip().upper()
                    if _gem_diam_str and ep_size in ("S", "M", "L"):
                        _best_d = _best_diameter_for_size_class(_gem_diam_str, ep_size)
                        try:
                            _ep_err = _diameter_error_mm(
                                float(str(_best_d).split(";")[0].strip()), ep_size
                            )
                        except (ValueError, TypeError):
                            _ep_err = 0.0
                        if _ep_err > 100.0:
                            continue  # medium/severe mismatch → routing only
                    covered_idxs.append(fi)

                newly_enriched_idxs: List[int] = []
                transferred_attributes: Dict[str, List[str]] = {}
                _n_size_violations = 0  # count of size-class-incompatible segments per match
                for feat_idx in covered_idxs:
                    if feat_idx < 0 or feat_idx >= len(features_pipelines):
                        continue
                    entsog_props = features_pipelines[feat_idx]["properties"]
                    if entsog_props.get("Source") == "Pipeline Research":
                        continue  # fully protected
                    if entsog_props.get("_Attr_Protected"):
                        continue  # locked by prior matching step

                    # Read size + pre-transfer diameter BEFORE modifying props
                    entsog_size = (entsog_props.get("Size") or "").strip().upper()
                    _pre_diam   = entsog_props.get("Diameter")

                    # ── Size-class compatibility of the current GEM segment ────
                    # Compute whether this GEM segment's diameter fits the ENTSOG
                    # size class within the soft threshold (≤ 100 mm error).
                    # _new_is_compatible = True means no constraint fires (no size
                    # info, no GEM diameter, or diameter fits the class).
                    _gem_diam_chk = gem_props.get("Diameter")
                    _new_is_compatible = True
                    _pre_err_mm = 0.0
                    if _missing_value(_pre_diam) and _gem_diam_chk and entsog_size in ("S", "M", "L"):
                        _chk_best = _best_diameter_for_size_class(_gem_diam_chk, entsog_size)
                        try:
                            _pre_err_mm = _diameter_error_mm(
                                float(str(_chk_best).split(";")[0].strip()), entsog_size)
                            _new_is_compatible = _pre_err_mm <= 100.0
                        except (ValueError, TypeError):
                            pass

                    # ── Conflict resolution ────────────────────────────────────
                    # A size-compatible match displaces an earlier incompatible
                    # claim (which transferred no attributes).  Among candidates
                    # of equal compatibility the first match wins.
                    if feat_idx in matched_feat_idxs:
                        if matched_feat_idxs[feat_idx] or not _new_is_compatible:
                            continue  # existing compatible, or both incompatible → skip
                        # existing was incompatible (no attrs written); new fits → overwrite

                    matched_feat_idxs[feat_idx] = _new_is_compatible  # claim / upgrade slot

                    # ── Medium/severe diameter mismatch → skip transfer ───────
                    # When the GEM diameter is a poor fit for the ENTSOG size class
                    # (>100 mm outside the class boundary) we do not trust the match
                    # enough to transfer ANY attribute to this pipeline.  The slot is
                    # still claimed (with compatible=False) so only a better-fitting
                    # GEM segment can displace it later.
                    if not _new_is_compatible:
                        _n_size_violations += 1
                        cls_key = entsog_size
                        size_class_stats[cls_key]["total"] += 1
                        size_class_stats[cls_key]["medium" if _pre_err_mm <= 400.0 else "severe"] += 1
                        stats["skipped_mismatch"] = stats.get("skipped_mismatch", 0) + 1
                        continue  # no attribute transfer

                    _before_transfer = dict(entsog_props)
                    _transfer_gem_attrs(entsog_props, gem_props, Attribute, entsog_size)
                    transferred_attributes[str(feat_idx)] = sorted(
                        key for key, value in entsog_props.items()
                        if _before_transfer.get(key) != value
                        and key not in {"Source", "diameter_provenance", "pressure_upper_provenance", "_Attr_Protected"}
                    )
                    newly_enriched_idxs.append(feat_idx)
                    stats["edges_enriched"] += 1

                    # ── Size-class mismatch tracking + protection flag ────
                    # Only fires when a diameter was actually newly assigned.
                    _post_diam = entsog_props.get("Diameter")
                    if _missing_value(_pre_diam) and not _missing_value(_post_diam):
                        cls_key = entsog_size if entsog_size in ("S", "M", "L") else "no_size"
                        size_class_stats[cls_key]["total"] += 1
                        try:
                            _assigned_mm = float(str(_post_diam).split(";")[0].strip())
                            _err = _diameter_error_mm(_assigned_mm, entsog_size)
                            if _err == 0.0:
                                size_class_stats[cls_key]["no_error"] += 1
                            elif _err <= 100.0:
                                size_class_stats[cls_key]["soft"] += 1
                            else:
                                # Should not occur after the pre-check above,
                                # but guard against edge cases (no size / no diam).
                                size_class_stats[cls_key]["medium"] += 1
                        except (ValueError, TypeError):
                            size_class_stats[cls_key]["no_error"] += 1
                        # All remaining diameter assignments are soft or exact → protect.
                        entsog_props["_Attr_Protected"] = True

                # Diagnostics for plotting: store the actual accepted shortest path
                # per GEM segment, including the exact ENTSOG feature indices that
                # received GEM attributes.  This avoids reconstructing matches by
                # a later corridor/buffer query.
                if best_result.get("path_geom") and covered_idxs:
                    diag_props = {
                        "gem_feature_index": gem_feature_idx,
                        "gem_part_index": gem_part_idx,
                        "gem_segment_index": stats["total_segs"],
                        # Preserve the exact GEM part used for scoring.  A GEM
                        # feature can be a very large MultiLineString, while
                        # each part is matched independently.
                        "source_segment_wkt": LineString(
                            [(float(x), float(y)) for x, y, *_ in seg_coords]
                        ).wkt,
                        "gem_name": (gem_props.get("PipelineName")
                                     or gem_props.get("SegmentName")
                                     or gem_props.get("name")
                                     or gem_props.get("Name")
                                     or ""),
                        "gem_diameter": gem_props.get("Diameter"),
                        "score": best_result.get("score"),
                        "bearing_diff": best_result.get("bearing_diff"),
                        "length_ratio": best_result.get("length_ratio"),
                        "shape_dist_km": best_result.get("shape_dist_km"),
                        "snap_dist_km": best_result.get("snap_dist_km"),
                        "shape_rel": best_result.get("shape_rel"),
                        "snap_rel": best_result.get("snap_rel"),
                        "path_km": best_result.get("path_km"),
                        "n_size_violations": _n_size_violations,
                        "effective_shape_max_km": effective_shape_max,
                        "effective_snap_max_km": effective_snap_max,
                        "routing_lateral_weight": lateral_weight,
                        "routing_angle_weight": angle_weight,
                        "routing_progression_weight": progression_weight,
                        "entsog_feat_idxs": sorted(set(int(i) for i in covered_idxs if i is not None and i >= 0)),
                        "enriched_feat_idxs": sorted(set(int(i) for i in newly_enriched_idxs)),
                        "transferred_attributes": transferred_attributes,
                    }
                    diagnostics_features.append({
                        "type": "Feature",
                        "properties": diag_props,
                        "geometry": {
                            "type": "LineString",
                            "coordinates": [[float(x), float(y)] for x, y in best_result["path_geom"]],
                        },
                    })

                stats["matched_segs"] += 1

            except Exception as exc:
                for vn in [v_start, v_end]:
                    if vn is not None:
                        try:
                            _remove_vnode(G, node_coords, vn)
                        except Exception:
                            pass
                logger.debug("GEM segment error: %s", exc)
                stats["unmatched_segs"] += 1

    logger.info(
        "GEM matching complete: segs matched=%d unmatched=%d total=%d "
        "edges_enriched=%d cancelled=%d",
        stats["matched_segs"], stats["unmatched_segs"], stats["total_segs"],
        stats["edges_enriched"], stats["cancelled"],
    )
    print(
        f"GEM matching — segments matched: {stats['matched_segs']} / "
        f"{stats['total_segs']}  |  ENTSOG edges enriched: {stats['edges_enriched']}"
        + (f"  |  skipped (medium/severe mismatch): {stats['skipped_mismatch']}"
           if stats.get('skipped_mismatch') else "")
    )

    # ── Size-class deviation report ───────────────────────────────────────────
    _sc_rows      = [("S", "S (<600 mm)"), ("M", "M (600 to <900 mm)"),
                     ("L", "L (>=900 mm)"), ("no_size", "no Size field")]
    sc_total_all  = sum(v["total"]    for v in size_class_stats.values())
    sc_ok_all     = sum(v["no_error"] for v in size_class_stats.values())
    sc_soft_all   = sum(v["soft"]     for v in size_class_stats.values())
    sc_medium_all = sum(v["medium"]   for v in size_class_stats.values())
    sc_severe_all = sum(v["severe"]   for v in size_class_stats.values())
    sc_wrong_all  = sc_soft_all + sc_medium_all + sc_severe_all
    sc_pct_all    = 100.0 * sc_wrong_all / sc_total_all if sc_total_all else 0.0
    print("\nSize-class diameter deviation (best-fit GEM diameter vs ENTSOG Size):")
    print(f"  {'ENTSOG class':<18} {'Assigned':>9} {'OK':>6} "
          f"{'Soft≤100':>10} {'Med100-400':>11} {'Severe>400':>11}")
    print(f"  {'-'*70}")
    for key, label in _sc_rows:
        s = size_class_stats[key]
        t, ok, soft, med, sev = s["total"], s["no_error"], s["soft"], s["medium"], s["severe"]
        print(f"  {label:<18} {t:>9} {ok:>6} {soft:>10} {med:>11} {sev:>11}")
    print(f"  {'-'*70}")
    print(f"  {'TOTAL':<18} {sc_total_all:>9} {sc_ok_all:>6} "
          f"{sc_soft_all:>10} {sc_medium_all:>11} {sc_severe_all:>11}")
    print(f"  (Total mismatch: {sc_wrong_all}/{sc_total_all} = {sc_pct_all:.1f}%)")
    logger.info(
        "Size-class mismatch: S ok=%d s=%d m=%d sv=%d / M ok=%d s=%d m=%d sv=%d / "
        "L ok=%d s=%d m=%d sv=%d / no_size ok=%d s=%d m=%d sv=%d  total wrong=%d/%d (%.1f%%)",
        size_class_stats["S"]["no_error"],  size_class_stats["S"]["soft"],
        size_class_stats["S"]["medium"],    size_class_stats["S"]["severe"],
        size_class_stats["M"]["no_error"],  size_class_stats["M"]["soft"],
        size_class_stats["M"]["medium"],    size_class_stats["M"]["severe"],
        size_class_stats["L"]["no_error"],  size_class_stats["L"]["soft"],
        size_class_stats["L"]["medium"],    size_class_stats["L"]["severe"],
        size_class_stats["no_size"]["no_error"], size_class_stats["no_size"]["soft"],
        size_class_stats["no_size"]["medium"],   size_class_stats["no_size"]["severe"],
        sc_wrong_all, sc_total_all, sc_pct_all,
    )

    # ── Write output ──────────────────────────────────────────────────────────
    with open(Output, "w", encoding="utf-8") as fout:
        json.dump(entsog_data, fout, ensure_ascii=False, indent=2)
    logger.info("GEM-enriched ENTSOG written to %s", Output)

    if diagnostics_path:
        os.makedirs(os.path.dirname(diagnostics_path), exist_ok=True)
        diag = {
            "type": "FeatureCollection",
            "features": diagnostics_features,
            "metadata": {
                "description": "Accepted GEM shortest-path matches; geometry is the actual routed ENTSOG path used for plotting.",
                "matched_segments": stats["matched_segs"],
                "total_segments": stats["total_segs"],
                "edges_enriched": stats["edges_enriched"],
            },
        }
        with open(diagnostics_path, "w", encoding="utf-8") as fout:
            json.dump(diag, fout, ensure_ascii=False, indent=2)
        logger.info("GEM shortest-path diagnostics written to %s", diagnostics_path)

        candidate_path = os.path.join(
            os.path.dirname(diagnostics_path), "GEM_candidate_routes.geojson"
        )
        candidate_diagnostics_features = []
        for example_rank, example in enumerate(candidate_plot_examples, start=1):
            for feature in example["features"]:
                feature["properties"]["example_rank"] = example_rank
                candidate_diagnostics_features.append(feature)
        candidate_diag = {
            "type": "FeatureCollection",
            "features": candidate_diagnostics_features,
            "metadata": {
                "description": (
                    "Three highest-ranked distinct candidate routes for each of "
                    "20 accepted GEM corridors; candidate rank 1 is selected."
                ),
            },
        }
        with open(candidate_path, "w", encoding="utf-8") as fout:
            json.dump(candidate_diag, fout, ensure_ascii=False, indent=2)
        logger.info("GEM candidate-route diagnostics written to %s", candidate_path)


# =============================================================================
# OSM-SPECIFIC CHAINING AND ATTRIBUTE TRANSFER
# =============================================================================

# OSM reuses the shared route builder but first chains connected OSM ways.
# Its transfer policy remains source-specific and never changes topology IDs.

# ── OSM-specific transfer field set ──────────────────────────────────────────
# These are the OSM tag names (after parse_osm normalisation) that are
# eligible for transfer to ENTSOG features.  'Diameter' is already normalised
# to mm by parse_osm.  'pressure' (lowercase) is mapped to 'Pressure' during
# transfer.  All other keys are copied verbatim into ENTSOG properties.
_OSM_TRANSFER_FIELDS: Set[str] = {
    "name",           # pipeline name
    "official_name",  # official pipeline name
    "ref",            # reference code / number
    "operator",       # operating company
    "Diameter",       # already normalised to mm by parse_osm
    "Pressure",       # capitalised variant (if present)
    "pressure",       # lowercase OSM variant → mapped to Pressure on transfer
    "start_date",     # year of construction
    "type",           # pipeline type
    "usage",          # transmission / distribution / etc.
    "substance",      # natural_gas / gas / oil / etc.
    "location",       # underground / overground / underwater
}


# =============================================================================
# OSM segment chaining
# =============================================================================

def _chain_osm_features(
    features_osm: List[Dict],
    max_gap_km: float = 0.10,
) -> List[Dict]:
    """
    Chain topologically consecutive OSM segments into longer compound features.

    Short OSM segments (typically 1–10 km) often represent sequential pieces
    of the same physical pipeline.  Matching them individually against a
    fractured ENTSOG topology produces poor results because the source geometry
    is too short to discriminate against alternative routes.

    Two segments A and B are considered consecutive if the haversine distance
    between A's last point and B's first point (or B's last point — handles
    reversed OSM ways) is ≤ max_gap_km.  Chaining is greedy: from the current
    chain tail the spatially closest unvisited candidate within tolerance is
    appended.  Reversed segments are flipped automatically.

    Parameters
    ----------
    features_osm : list of GeoJSON feature dicts (LineString or MultiLineString)
    max_gap_km   : endpoint distance tolerance for joining segments (default 100 m)

    Returns
    -------
    List of synthetic GeoJSON feature dicts (all LineString).
    Properties are carried from the first constituent segment; a later named
    segment may overwrite them if the chain starter was anonymous.
    """
    # Flatten all LineString segments from every feature
    raw: List[Tuple[List, Dict]] = []  # (coords, properties)
    for feat in features_osm:
        geom  = feat.get("geometry") or {}
        props = feat.get("properties") or {}
        gtype = geom.get("type", "")
        if gtype == "LineString":
            coords_list = [list(geom["coordinates"])]
        elif gtype == "MultiLineString":
            coords_list = [list(c) for c in geom["coordinates"]]
        else:
            continue
        for coords in coords_list:
            if len(coords) >= 2:
                raw.append((coords, dict(props)))

    n = len(raw)
    if n == 0:
        return []

    starts = np.array([[r[0][0][0],  r[0][0][1]]  for r in raw])
    ends   = np.array([[r[0][-1][0], r[0][-1][1]] for r in raw])

    start_tree = cKDTree(starts)
    end_tree   = cKDTree(ends)

    # The KD-trees are in lon/lat degrees. A degree of longitude shrinks with
    # cos(latitude), so the search radius in degrees is set per query from the
    # longitude scale at the tail (the larger of the two); candidates are then
    # filtered by true haversine distance below.
    def _deg_search_radius(lat_deg: float) -> float:
        km_per_deg_lon = _KM_PER_DEG_LAT * max(math.cos(math.radians(lat_deg)), 0.05)
        return max_gap_km / km_per_deg_lon * 1.05

    used   = [False] * n
    result: List[Dict] = []

    for seed in range(n):
        if used[seed]:
            continue

        chain_coords: List = list(raw[seed][0])
        chain_parts: List[List] = [list(raw[seed][0])]  # original segment coord lists
        chain_props: Dict  = dict(raw[seed][1])
        used[seed] = True

        # Extend the chain forward from its current tail
        while True:
            tail = chain_coords[-1]

            # Candidates: segments whose START is near the tail
            deg_tol = _deg_search_radius(tail[1])
            cand_fwd = start_tree.query_ball_point(tail, deg_tol)
            # Candidates: segments whose END is near the tail (reversed ways)
            cand_rev = end_tree.query_ball_point(tail, deg_tol)

            best_j, best_d, best_rev = None, float("inf"), False
            for j in cand_fwd:
                if used[j]:
                    continue
                d = _haversine_km(tail[0], tail[1], starts[j, 0], starts[j, 1])
                if d < best_d:
                    best_d, best_j, best_rev = d, j, False
            for j in cand_rev:
                if used[j]:
                    continue
                d = _haversine_km(tail[0], tail[1], ends[j, 0], ends[j, 1])
                if d < best_d:
                    best_d, best_j, best_rev = d, j, True

            if best_j is None or best_d > max_gap_km:
                break

            used[best_j] = True
            seg = raw[best_j][0] if not best_rev else list(reversed(raw[best_j][0]))

            # Append; skip duplicate endpoint if coordinates are identical
            if (abs(chain_coords[-1][0] - seg[0][0]) < 1e-9
                    and abs(chain_coords[-1][1] - seg[0][1]) < 1e-9):
                chain_coords.extend(seg[1:])
            else:
                chain_coords.extend(seg)

            # Track original segment for constituent visualization in plots
            chain_parts.append(seg)

            # Carry named properties forward when the chain starter was anonymous
            if not chain_props.get("name") and raw[best_j][1].get("name"):
                chain_props = dict(raw[best_j][1])

        result.append({
            "type": "Feature",
            "properties": {**chain_props, "_parts": chain_parts},
            "geometry": {"type": "LineString", "coordinates": chain_coords},
        })

    return result


# =============================================================================
# Attribute transfer
# =============================================================================

def _transfer_osm_attrs(
    entsog_props: Dict,
    osm_props: Dict,
    attribute: str,
    entsog_size: str = "",
) -> None:
    """
    Copy eligible OSM attributes into *entsog_props* in-place.

    Rules
    -----
    - id / Size / Length are never overwritten.
    - Diameter and Pressure: only written when currently missing.
    - 'pressure' (lowercase) is normalised to 'Pressure' on transfer.
    - Diameter: when OSM supplies multiple semicolon-separated values the one
      that best fits *entsog_size* is chosen via _best_diameter_for_size_class.
    - attribute = "ALL": transfer all _OSM_TRANSFER_FIELDS.
    - attribute = specific key: transfer only that one field.
    """
    keys = _OSM_TRANSFER_FIELDS if attribute == "ALL" else {attribute}
    for key in keys:
        if key in _ENTSOG_PROTECTED:
            continue
        val = osm_props.get(key)
        if val is None:
            continue
        # Normalise lowercase 'pressure' → 'Pressure'
        target_key = "Pressure" if key == "pressure" else key
        # Diameter and Pressure: never overwrite existing non-empty value
        if target_key in ("Diameter", "Pressure"):
            if not _missing_value(entsog_props.get(target_key)):
                continue
        # For Diameter: pick the single value that best matches the ENTSOG size class
        if target_key == "Diameter" and entsog_size:
            val = _best_diameter_for_size_class(val, entsog_size)
        entsog_props[target_key] = val
        # Track which source provided the diameter / pressure
        if target_key == "Diameter":
            entsog_props["diameter_provenance"] = "OSM"
        elif target_key == "Pressure":
            entsog_props["pressure_upper_provenance"] = "OSM"
    entsog_props["Source"] = "Open Street Map"


# =============================================================================
# Main matching function
# =============================================================================

def osm_graph_match(
    ENTSOG: str,
    OSM: str,
    Output: str,
    Attribute: str = "ALL",
    cancel_fn=None,
    nodes_path: Optional[str] = None,
    diagnostics_path: Optional[str] = None,
    chained_path: Optional[str] = None,
    *,
    n_projections: int = 3,
    n_paths: int = 4,
    max_path_ratio: float = 2.0,
    size_penalty: float = SIZE_PENALTY,
    sim_threshold: float = 0.75,
    shape_max_km: float = SHAPE_MAX_KM,
    snap_max_km: float = SNAP_MAX_KM,
    lateral_weight: float = LATERAL_WEIGHT,
    lateral_cap_km: float = LATERAL_CAP_KM,
    angle_weight: float = ANGLE_WEIGHT,
    progression_weight: float = PROGRESSION_WEIGHT,
    adaptive_thresholds: bool = True,
    min_segment_km: float = 0.5,
) -> None:
    """
    Match OSM pipeline features to the ENTSOG reference network.

    Uses the identical virtual-node shortest-path algorithm as gem_graph_match.
    Call this *after* ``reformat_nodes_and_pipelines`` has written
    Start_Node / End_Node to the ENTSOG topology.

    Parameters
    ----------
    ENTSOG : str
        Path to the ENTSOG topology GeoJSON (Start_Node / End_Node required).
    OSM : str
        Path to the parsed OSM GeoJSON (Diameter already normalised by parse_osm).
    Output : str
        Destination path (may equal ENTSOG for in-place update).
    Attribute : str
        "ALL" to transfer all eligible OSM fields; or a single field name.
    cancel_fn : callable, optional
        Zero-argument callable; returns True to abort the loop.
    nodes_path : str, optional
        Path to output/nodes.geojson for accurate node coordinate lookup.
    diagnostics_path : str, optional
        Path to write per-OSM-segment shortest-path diagnostics for plotting.
    n_projections : int
        Number of nearest pipeline projections to try per endpoint (default 3).
    n_paths : int
        Max candidate paths evaluated per start/end projection combo (default 4).
    max_path_ratio : float
        Reject paths longer than OSM_length * max_path_ratio (default 2.0,
        subject to the implementation's additive minimum allowance).
    sim_threshold : float
        Minimum similarity score (default 0.75).
    shape_max_km : float
        Maximum shape distance in km (default 35 km).
    snap_max_km : float
        Maximum snap distance in km (default 35 km).
    lateral_weight : float
        Soft routing cost per km lateral distance from OSM line.
    lateral_cap_km : float
        Caps the lateral distance contribution.
    angle_weight : float
        Soft routing cost for local edge/OSM direction mismatch.
    progression_weight : float
        Soft routing cost for backwards movement along the OSM line.
    adaptive_thresholds : bool
        If True, shape/snap acceptance limits are tightened relative to OSM
        segment length while respecting shape_max_km / snap_max_km as upper
        bounds.
    """
    logger.info("osm_graph_match: ENTSOG=%s  OSM=%s  Output=%s", ENTSOG, OSM, Output)

    # ── Load data ─────────────────────────────────────────────────────────────
    with open(ENTSOG, encoding="utf-8") as f:
        entsog_data = json.load(f)
    with open(OSM, encoding="utf-8") as f:
        osm_data = json.load(f)

    features_pipelines = entsog_data["features"]
    features_osm       = osm_data["features"]

    # ── Load node coordinates from nodes file ─────────────────────────────────
    node_coords_input: Optional[Dict[str, Tuple[float, float]]] = None
    if nodes_path and os.path.isfile(nodes_path):
        with open(nodes_path, encoding="utf-8") as f:
            nodes_data = json.load(f)
        node_coords_input = {}
        for feat in nodes_data["features"]:
            if not feat.get("geometry"):
                continue
            nid = feat["properties"].get("id") or feat["properties"].get("ID")
            if not nid:
                continue
            lon, lat = feat["geometry"]["coordinates"][:2]
            node_coords_input[nid] = (float(lon), float(lat))
        logger.info("Loaded %d node positions from %s", len(node_coords_input), nodes_path)

    # ── Chain consecutive OSM segments into longer compound features ──────────
    # Many OSM pipelines are digitised as many short consecutive segments.
    # Matching them individually against fractured ENTSOG topology gives poor
    # results because the source geometry is too short to discriminate routes.
    # Chaining merges them into longer LineStrings before matching.
    n_osm_before = len(features_osm)
    features_osm = _chain_osm_features(features_osm, max_gap_km=0.10)
    print(
        f"OSM segment chaining: {n_osm_before} original segments → "
        f"{len(features_osm)} compound features"
    )

    # ── Build graph and spatial indices ───────────────────────────────────────
    (G, node_coords, node_ids_list, node_xy_arr, node_tree,
     micro_segs, micro_tree, edge_to_pipe_coords,
     edge_to_all_feat_idxs) = _build_graph(features_pipelines, node_coords_input)

    # Build pipe_size_lookup for routing weight function
    pipe_size_lookup: Dict[str, str] = {}
    for feat in features_pipelines:
        props = feat.get("properties", {})
        pid = props.get("id") or props.get("ID") or ""
        pipe_size_lookup[pid] = (props.get("Size") or props.get("size") or "").strip()

    print(
        f"OSM graph matching: graph {G.number_of_nodes()} nodes, "
        f"{G.number_of_edges()} edges — "
        f"{len(micro_segs)} micro-segments — "
        f"{len(features_osm)} compound OSM features"
    )

    # ── Tracking ──────────────────────────────────────────────────────────────
    stats = {
        "matched_segs": 0, "unmatched_segs": 0, "total_segs": 0,
        "cancelled": 0, "edges_enriched": 0,
    }
    size_class_stats: Dict[str, Dict[str, int]] = {
        "S":       {"total": 0, "no_error": 0, "soft": 0, "medium": 0, "severe": 0},
        "M":       {"total": 0, "no_error": 0, "soft": 0, "medium": 0, "severe": 0},
        "L":       {"total": 0, "no_error": 0, "soft": 0, "medium": 0, "severe": 0},
        "no_size": {"total": 0, "no_error": 0, "soft": 0, "medium": 0, "severe": 0},
    }
    virt_counter = [0]
    matched_feat_idxs: Dict[int, bool] = {}  # feat_idx → size-compatible; compatible match wins over incompatible
    diagnostics_features: List[Dict] = []

    # ── Main OSM loop ─────────────────────────────────────────────────────────
    for osm_feature_idx, osm_feat in enumerate(tqdm(features_osm, desc="OSM graph matching", unit="feature")):
        if cancel_fn and cancel_fn():
            logger.info("OSM graph matching cancelled.")
            stats["cancelled"] += 1
            break

        geom      = osm_feat.get("geometry") or {}
        osm_props = osm_feat.get("properties") or {}
        gtype     = geom.get("type", "")

        if gtype == "LineString":
            segments = [geom["coordinates"]]
        elif gtype == "MultiLineString":
            segments = geom["coordinates"]
        else:
            continue

        preferred_sizes = _parse_preferred_sizes(osm_props.get("Diameter"))

        for seg_coords in segments:
            if len(seg_coords) < 2:
                continue
            stats["total_segs"] += 1

            s_lon, s_lat = seg_coords[0][0], seg_coords[0][1]
            e_lon, e_lat = seg_coords[-1][0], seg_coords[-1][1]
            osm_km       = _seg_length_km(seg_coords)

            # Skip very short OSM fragments — too small for reliable graph matching
            if osm_km < min_segment_km:
                stats["unmatched_segs"] += 1
                continue

            # Hard cap: path can be at most max_path_ratio × OSM length, but
            # the absolute floor scales with segment length (not a fixed 10 km)
            # so short OSM segments cannot match very long ENTSOG paths.
            max_allowed  = max(osm_km * max_path_ratio, osm_km + 2.0)

            from shapely.geometry import LineString as _LS
            osm_line = _LS([(float(x), float(y)) for x, y, *_ in seg_coords])

            if adaptive_thresholds:
                # OSM features are typically far shorter than GEM; use tight
                # floors so short segments don't get loose acceptance windows.
                # shape: 35 % of segment length, minimum 2 km
                # snap:  25 % of segment length, minimum 2.5 km
                effective_shape_max = min(shape_max_km, max(2.0, osm_km * 0.35))
                effective_snap_max  = min(snap_max_km,  max(2.5, osm_km * 0.25))
            else:
                effective_shape_max = shape_max_km
                effective_snap_max  = snap_max_km

            _penalty_cache: Dict[Tuple, float] = {}

            def _weight_fn(
                u, v, d,
                _pref=preferred_sizes,
                _sl=pipe_size_lookup,
                _sp=size_penalty,
                _osm_line=osm_line,
                _osm_km=osm_km,
                _cache=_penalty_cache,
            ):
                base = float(d.get("weight", 1.0) or 1.0)
                pid  = d.get("pipeline_id", "")
                size = _sl.get(pid, "")

                if pid == "__bridge_AB":
                    return base

                if u.startswith("__virt_") or v.startswith("__virt_"):
                    return base

                if _pref and pid and not pid.startswith("__") and size:
                    factor = _size_class_routing_factor(_pref, size, _sp)
                    if factor > 1.0:
                        base *= factor

                _key = (u, v)
                if _key not in _cache:
                    geom_penalty, _ = _geometric_edge_penalty(
                        u, v, node_coords, edge_to_pipe_coords, _osm_line, _osm_km,
                        lateral_weight=lateral_weight,
                        lateral_cap_km=lateral_cap_km,
                        angle_weight=angle_weight,
                        progression_weight=progression_weight,
                    )
                    _cache[_key] = geom_penalty

                return base + _cache[_key]

            weight_arg = _weight_fn

            v_start = v_end = None
            try:
                s_projs = _project_to_n_pipelines(
                    s_lon, s_lat, micro_segs, micro_tree, features_pipelines, n=n_projections)
                e_projs = _project_to_n_pipelines(
                    e_lon, e_lat, micro_segs, micro_tree, features_pipelines, n=n_projections)

                if not s_projs or not e_projs:
                    stats["unmatched_segs"] += 1
                    continue

                best_score  = -float("inf")
                best_result = None

                for s_proj in s_projs:
                    s_cx, s_cy, s_pipe, s_pipe_fidx, s_seg_i, s_t, s_pcoords = s_proj
                    for e_proj in e_projs:
                        e_cx, e_cy, e_pipe, e_pipe_fidx, e_seg_i, e_t, e_pcoords = e_proj

                        v_start = _add_vnode(G, node_coords, s_cx, s_cy,
                                             s_pipe, s_seg_i, s_t, s_pcoords, virt_counter)
                        v_end   = _add_vnode(G, node_coords, e_cx, e_cy,
                                             e_pipe, e_seg_i, e_t, e_pcoords, virt_counter)

                        if v_start != v_end:
                            try:
                                for path in itertools.islice(
                                    nx.shortest_simple_paths(G, v_start, v_end,
                                                             weight=weight_arg),
                                    n_paths,
                                ):
                                    path_km = sum(
                                        G[path[i]][path[i + 1]]["weight"]
                                        for i in range(len(path) - 1)
                                    )
                                    if path_km > max_allowed:
                                        break
                                    path_geom = _build_path_geometry(
                                        path, node_coords, edge_to_pipe_coords,
                                        s_pcoords, e_pcoords,
                                    )
                                    path_km = _seg_length_km(path_geom)
                                    if path_km <= 0 or path_km > max_allowed:
                                        continue
                                    score, details = _full_similarity(
                                        seg_coords, path_geom, path_km, osm_km,
                                        s_cx, s_cy, e_cx, e_cy,
                                    )
                                    if score > best_score:
                                        best_score  = score
                                        best_result = {
                                            "path": path,
                                            "path_geom": path_geom,
                                            "path_km": path_km,
                                            "score": score,
                                            "s_feat_idx": s_pipe_fidx,
                                            "e_feat_idx": e_pipe_fidx,
                                            **details,
                                        }
                            except nx.NetworkXNoPath:
                                pass

                        _remove_vnode(G, node_coords, v_start)
                        _remove_vnode(G, node_coords, v_end)
                        v_start = v_end = None

                # ── Threshold check ────────────────────────────────────────
                if best_result is None:
                    stats["unmatched_segs"] += 1
                    continue
                if best_score < sim_threshold:
                    stats["unmatched_segs"] += 1
                    continue
                if (best_result.get("shape_dist_km") or 999.0) > effective_shape_max:
                    stats["unmatched_segs"] += 1
                    continue
                if (best_result.get("snap_dist_km") or 999.0) > effective_snap_max:
                    stats["unmatched_segs"] += 1
                    continue

                # ── Collect all ENTSOG feat_idxs covered by this path ─────
                path = best_result["path"]
                covered_idxs: List[int] = []
                # Track how many km of each ENTSOG feature are actually on the
                # routed path (graph edge weights are in km).
                _path_km_per_feat: Dict[int, float] = {}

                _osm_pref_sizes = _parse_preferred_sizes(osm_props.get("Diameter"))

                for i in range(len(path) - 1):
                    u, v = path[i], path[i + 1]
                    if not G.has_edge(u, v):
                        continue
                    pid = G[u][v].get("pipeline_id", "")
                    if not pid or pid.startswith("__"):
                        continue

                    edge_km = float(G[u][v].get("weight", 0.0))
                    key_uv = (min(u, v), max(u, v))
                    all_idxs = list(edge_to_all_feat_idxs.get(key_uv, []))
                    primary_idx = G[u][v].get("feat_idx")
                    if primary_idx is not None and primary_idx >= 0:
                        if primary_idx not in all_idxs:
                            all_idxs = [primary_idx] + all_idxs

                    if _osm_pref_sizes and len(all_idxs) > 1:
                        class_matched = [
                            fi for fi in all_idxs
                            if (features_pipelines[fi]["properties"].get("Size") or "").strip().upper()
                               in _osm_pref_sizes
                        ]
                        if class_matched:
                            all_idxs = class_matched

                    for fi in all_idxs:
                        _path_km_per_feat[fi] = _path_km_per_feat.get(fi, 0.0) + edge_km
                    covered_idxs.extend(all_idxs)

                # ── Coverage fraction filter ──────────────────────────────────
                # Only attribute ENTSOG segments where the path covers a meaningful
                # share of the segment.  This prevents short OSM features from
                # attributing entire long ENTSOG segments where only a tiny portion
                # of that segment is actually on the routed path.
                # Rule: keep if path_km_on_segment ≥ 3 km (absolute floor)
                #       OR path_km_on_segment / segment_total_km ≥ 30 %.
                _cov_filtered: List[int] = []
                for _fi in dict.fromkeys(covered_idxs):  # deduplicate, preserve order
                    _cov_km = _path_km_per_feat.get(_fi, 0.0)
                    if _cov_km >= 3.0:
                        _cov_filtered.append(_fi)
                        continue
                    _f_coords = (
                        (features_pipelines[_fi].get("geometry") or {})
                        .get("coordinates") or []
                    )
                    _f_km = _seg_length_km(_f_coords) if len(_f_coords) >= 2 else 0.0
                    if _f_km <= 0 or _cov_km / _f_km >= 0.30:
                        _cov_filtered.append(_fi)
                covered_idxs = _cov_filtered

                # Add start/end projection pipelines when size-compatible
                _osm_diam_str = osm_props.get("Diameter")
                for fi in (best_result.get("s_feat_idx"), best_result.get("e_feat_idx")):
                    if fi is None or fi < 0 or fi in covered_idxs:
                        continue
                    ep_size = (
                        features_pipelines[fi]["properties"].get("Size") or ""
                    ).strip().upper()
                    if _osm_diam_str and ep_size in ("S", "M", "L"):
                        _best_d = _best_diameter_for_size_class(_osm_diam_str, ep_size)
                        try:
                            _ep_err = _diameter_error_mm(
                                float(str(_best_d).split(";")[0].strip()), ep_size
                            )
                        except (ValueError, TypeError):
                            _ep_err = 0.0
                        if _ep_err > 100.0:
                            continue
                    covered_idxs.append(fi)

                # ── Attribute transfer ─────────────────────────────────────
                newly_enriched_idxs: List[int] = []
                transferred_attributes: Dict[str, List[str]] = {}
                _n_size_violations = 0  # count of size-class-incompatible segments per match
                for feat_idx in covered_idxs:
                    if feat_idx < 0 or feat_idx >= len(features_pipelines):
                        continue
                    entsog_props = features_pipelines[feat_idx]["properties"]
                    if entsog_props.get("Source") == "Pipeline Research":
                        continue  # fully protected
                    if entsog_props.get("_Attr_Protected"):
                        # Diameter is fully locked by a prior GEM match.
                        # Pressure can still fill a gap if OSM provides it and
                        # the ENTSOG segment is still missing it.
                        osm_pressure = osm_props.get("Pressure") or osm_props.get("pressure")
                        if osm_pressure and _missing_value(entsog_props.get("Pressure")):
                            entsog_props["Pressure"] = osm_pressure
                            entsog_props["pressure_upper_provenance"] = "OSM"
                            newly_enriched_idxs.append(feat_idx)
                            transferred_attributes[str(feat_idx)] = ["Pressure"]
                        continue  # no other OSM attrs overwrite GEM-enriched segment

                    entsog_size = (entsog_props.get("Size") or "").strip().upper()
                    _pre_diam   = entsog_props.get("Diameter")

                    # ── Size-class compatibility of the current OSM segment ──
                    _osm_diam_chk = osm_props.get("Diameter")
                    _new_is_compatible = True
                    _pre_err_mm = 0.0
                    if _missing_value(_pre_diam) and _osm_diam_chk and entsog_size in ("S", "M", "L"):
                        _chk_best = _best_diameter_for_size_class(_osm_diam_chk, entsog_size)
                        try:
                            _pre_err_mm = _diameter_error_mm(
                                float(str(_chk_best).split(";")[0].strip()), entsog_size)
                            _new_is_compatible = _pre_err_mm <= 100.0
                        except (ValueError, TypeError):
                            pass

                    # ── Conflict resolution ─────────────────────────────────
                    if feat_idx in matched_feat_idxs:
                        if matched_feat_idxs[feat_idx] or not _new_is_compatible:
                            continue  # existing compatible, or both incompatible → skip
                        # existing was incompatible; new fits → overwrite

                    matched_feat_idxs[feat_idx] = _new_is_compatible

                    # ── Medium/severe diameter mismatch → skip transfer ─────
                    if not _new_is_compatible:
                        _n_size_violations += 1
                        cls_key = entsog_size
                        size_class_stats[cls_key]["total"] += 1
                        size_class_stats[cls_key]["medium" if _pre_err_mm <= 400.0 else "severe"] += 1
                        stats["skipped_mismatch"] = stats.get("skipped_mismatch", 0) + 1
                        continue

                    _before_transfer = dict(entsog_props)
                    _transfer_osm_attrs(entsog_props, osm_props, Attribute, entsog_size)
                    transferred_attributes[str(feat_idx)] = sorted(
                        key for key, value in entsog_props.items()
                        if _before_transfer.get(key) != value
                        and key not in {"Source", "diameter_provenance", "pressure_upper_provenance", "_Attr_Protected"}
                    )
                    newly_enriched_idxs.append(feat_idx)
                    stats["edges_enriched"] += 1

                    # ── Size-class mismatch tracking + protection flag ──────
                    _post_diam = entsog_props.get("Diameter")
                    if _missing_value(_pre_diam) and not _missing_value(_post_diam):
                        cls_key = entsog_size if entsog_size in ("S", "M", "L") else "no_size"
                        size_class_stats[cls_key]["total"] += 1
                        try:
                            _assigned_mm = float(str(_post_diam).split(";")[0].strip())
                            _err = _diameter_error_mm(_assigned_mm, entsog_size)
                            if _err == 0.0:
                                size_class_stats[cls_key]["no_error"] += 1
                            elif _err <= 100.0:
                                size_class_stats[cls_key]["soft"] += 1
                            else:
                                size_class_stats[cls_key]["medium"] += 1
                        except (ValueError, TypeError):
                            size_class_stats[cls_key]["no_error"] += 1
                        entsog_props["_Attr_Protected"] = True

                # ── Diagnostics ────────────────────────────────────────────
                if best_result.get("path_geom") and covered_idxs:
                    diag_props = {
                        "osm_feature_index": osm_feature_idx,
                        "osm_segment_index": stats["total_segs"],
                        "osm_name": (osm_props.get("name")
                                     or osm_props.get("official_name")
                                     or osm_props.get("ref")
                                     or ""),
                        "osm_diameter": osm_props.get("Diameter"),
                        "score": best_result.get("score"),
                        "bearing_diff": best_result.get("bearing_diff"),
                        "length_ratio": best_result.get("length_ratio"),
                        "shape_dist_km": best_result.get("shape_dist_km"),
                        "snap_dist_km": best_result.get("snap_dist_km"),
                        "shape_rel": best_result.get("shape_rel"),
                        "snap_rel": best_result.get("snap_rel"),
                        "path_km": best_result.get("path_km"),
                        "n_size_violations": _n_size_violations,
                        "effective_shape_max_km": effective_shape_max,
                        "effective_snap_max_km": effective_snap_max,
                        "entsog_feat_idxs": sorted(set(int(i) for i in covered_idxs if i is not None and i >= 0)),
                        "enriched_feat_idxs": sorted(set(int(i) for i in newly_enriched_idxs)),
                        "transferred_attributes": transferred_attributes,
                    }
                    diagnostics_features.append({
                        "type": "Feature",
                        "properties": diag_props,
                        "geometry": {
                            "type": "LineString",
                            "coordinates": [[float(x), float(y)] for x, y in best_result["path_geom"]],
                        },
                    })

                stats["matched_segs"] += 1

            except Exception as exc:
                logger.warning("OSM segment %d error: %s", stats["total_segs"], exc, exc_info=True)
                for vn in (v_start, v_end):
                    if vn is not None:
                        _remove_vnode(G, node_coords, vn)
                v_start = v_end = None
                stats["unmatched_segs"] += 1
                continue

    # ── Summary ───────────────────────────────────────────────────────────────
    print(
        f"\nOSM graph matching complete: "
        f"{stats['matched_segs']}/{stats['total_segs']} segments matched  |  "
        f"{stats['edges_enriched']} ENTSOG edges enriched"
        + (f"  |  skipped (medium/severe mismatch): {stats['skipped_mismatch']}"
           if stats.get("skipped_mismatch") else "")
    )

    _sc_rows = [("S", "S (<600 mm)"), ("M", "M (600 to <900 mm)"),
                ("L", "L (>=900 mm)"), ("no_size", "no Size field")]
    sc_total_all  = sum(v["total"]    for v in size_class_stats.values())
    sc_ok_all     = sum(v["no_error"] for v in size_class_stats.values())
    sc_soft_all   = sum(v["soft"]     for v in size_class_stats.values())
    sc_medium_all = sum(v["medium"]   for v in size_class_stats.values())
    sc_severe_all = sum(v["severe"]   for v in size_class_stats.values())
    sc_wrong_all  = sc_soft_all + sc_medium_all + sc_severe_all
    sc_pct_all    = 100.0 * sc_wrong_all / sc_total_all if sc_total_all else 0.0
    print("\nSize-class diameter deviation (best-fit OSM diameter vs ENTSOG Size):")
    print(f"  {'ENTSOG class':<18} {'Assigned':>9} {'OK':>6} "
          f"{'Soft≤100':>10} {'Med100-400':>11} {'Severe>400':>11}")
    print(f"  {'-'*70}")
    for key, label in _sc_rows:
        s = size_class_stats[key]
        t, ok, soft, med, sev = s["total"], s["no_error"], s["soft"], s["medium"], s["severe"]
        print(f"  {label:<18} {t:>9} {ok:>6} {soft:>10} {med:>11} {sev:>11}")
    print(f"  {'-'*70}")
    print(f"  {'TOTAL':<18} {sc_total_all:>9} {sc_ok_all:>6} "
          f"{sc_soft_all:>10} {sc_medium_all:>11} {sc_severe_all:>11}")
    print(f"  (Total mismatch: {sc_wrong_all}/{sc_total_all} = {sc_pct_all:.1f}%)")
    logger.info(
        "OSM size-class mismatch: wrong=%d/%d (%.1f%%)",
        sc_wrong_all, sc_total_all, sc_pct_all,
    )

    # ── Write output ──────────────────────────────────────────────────────────
    with open(Output, "w", encoding="utf-8") as fout:
        json.dump(entsog_data, fout, ensure_ascii=False, indent=2)
    logger.info("OSM-enriched ENTSOG written to %s", Output)

    if diagnostics_path:
        os.makedirs(os.path.dirname(diagnostics_path) or ".", exist_ok=True)
        diag = {
            "type": "FeatureCollection",
            "features": diagnostics_features,
            "metadata": {
                "description": "Accepted OSM shortest-path matches; geometry is the actual routed ENTSOG path.",
                "matched_segments": stats["matched_segs"],
                "total_segments": stats["total_segs"],
                "edges_enriched": stats["edges_enriched"],
            },
        }
        with open(diagnostics_path, "w", encoding="utf-8") as fout:
            json.dump(diag, fout, ensure_ascii=False, indent=2)
        logger.info("OSM shortest-path diagnostics written to %s", diagnostics_path)

    # Save chained compound features AFTER matching so only matched features are
    # written (not all 13 000+ compound features).  Each feature carries its
    # osm_feature_index as a property for reliable lookup in plot_matching_results.
    if chained_path:
        _matched_osm_idxs = {
            d["properties"]["osm_feature_index"] for d in diagnostics_features
        }
        _chained_features = []
        for _ci in sorted(_matched_osm_idxs):
            if _ci < len(features_osm):
                _f = features_osm[_ci]
                _props = {k: v for k, v in _f["properties"].items() if k != "_parts"}
                _props["osm_feature_index"] = _ci  # explicit index for plot lookup
                _chained_features.append({
                    "type": "Feature",
                    "properties": _props,
                    "geometry": _f["geometry"],
                })
        try:
            os.makedirs(os.path.dirname(chained_path) or ".", exist_ok=True)
            with open(chained_path, "w", encoding="utf-8") as _cf:
                json.dump({"type": "FeatureCollection", "features": _chained_features}, _cf)
            print(f"OSM chained file: {len(_chained_features)} matched compound features → {chained_path}")
        except Exception as _ce:
            print(f"OSM chained file could not be saved: {_ce}")


# =============================================================================
# INET-SPECIFIC GAP-FILLING AND ATTRIBUTE TRANSFER
# =============================================================================

# INET reuses the shared route builder only for missing diameter or pressure
# values; unlike GEM and OSM, it is intentionally a gap-filling source.

# ── INET → ENTSOG attribute mapping ─────────────────────────────────────────
_INET_PARAM_MAP: Dict[str, str] = {
    "diameter_mm":      "Diameter",
    "max_pressure_bar": "Pressure",
    "end_year":         "year_end",
}


def _needs_enrichment(props: Dict) -> bool:
    """Return True when the ENTSOG feature is still missing Diameter OR Pressure."""
    diam_missing = all(
        _missing_value(props.get(k))
        for k in ("Diameter", "diameter_mm", "diameter", "pipeline:diameter")
    )
    pres_missing = all(
        _missing_value(props.get(k))
        for k in ("Pressure", "pressure_bar", "pressure", "pipeline:pressure")
    )
    return diam_missing or pres_missing


def _transfer_inet_attrs(entsog_props: Dict, inet_param: Dict) -> None:
    """
    Write mapped INET param values into entsog_props in-place.
    Only fills missing fields — never overwrites existing non-empty values.
    Protected fields (id, Size, Length) are skipped.
    """
    for inet_key, target_key in _INET_PARAM_MAP.items():
        if target_key in _ENTSOG_PROTECTED:
            continue
        if not _missing_value(entsog_props.get(target_key)):
            continue  # already has a value — don't overwrite
        val = inet_param.get(inet_key)
        if val is None:
            continue
        entsog_props[target_key] = val
        # Track which source provided the diameter / pressure
        if target_key == "Diameter":
            entsog_props["diameter_provenance"] = "INET"
        elif target_key == "Pressure":
            entsog_props["pressure_upper_provenance"] = "INET"


def _load_inet_features(data: Dict) -> List[Dict]:
    """
    Load INET GeoJSON features, extracting geometry and param dict.

    If path_lat / path_long are available in the param dict they are used
    to reconstruct a more detailed geometry (the raw geometry often has
    only the two endpoint coordinates).

    Each returned dict includes ``orig_idx`` — the 0-based index of the
    feature in the original GeoJSON FeatureCollection.  This is used when
    writing diagnostics so plot code can map back to the source GeoDataFrame.
    """
    from shapely.geometry import shape as _shape

    out = []
    for orig_idx, feat in enumerate(data.get("features", [])):
        if not feat.get("geometry"):
            continue
        props = feat.get("properties") or {}
        param = props.get("param") or {}

        # Prefer detailed path geometry from param when available
        path_lat = param.get("path_lat") or []
        path_lon = param.get("path_long") or []
        if len(path_lat) >= 2 and len(path_lon) == len(path_lat):
            coords = list(zip(path_lon, path_lat))
        else:
            try:
                raw = _shape(feat["geometry"])
                if raw.geom_type == "LineString":
                    coords = list(raw.coords)
                elif raw.geom_type == "MultiLineString":
                    coords = []
                    for part in raw.geoms:
                        coords.extend(part.coords)
                else:
                    coords = list(raw.coords)
            except Exception:
                continue

        if len(coords) < 2:
            continue

        out.append({
            "coords":    [(c[0], c[1]) for c in coords],
            "param":     param,
            "orig_idx":  orig_idx,
        })
    return out


def inet_graph_match(
    ENTSOG: str,
    INET: str,
    Output: str,
    cancel_fn=None,
    nodes_path: Optional[str] = None,
    diagnostics_path: Optional[str] = None,
    *,
    n_projections: int = 5,
    n_paths: int = 4,
    max_path_ratio: float = 3.0,
    size_penalty: float = SIZE_PENALTY,
    sim_threshold: float = SIM_THRESHOLD,
    shape_max_km: float = SHAPE_MAX_KM,
    snap_max_km: float = SNAP_MAX_KM,
    lateral_weight: float = LATERAL_WEIGHT,
    lateral_cap_km: float = LATERAL_CAP_KM,
    angle_weight: float = ANGLE_WEIGHT,
    progression_weight: float = PROGRESSION_WEIGHT,
) -> None:
    """
    Match SciGRID INET features to ENTSOG and fill missing diameter/pressure.

    Uses the same virtual-node shortest-path algorithm as gem_graph_match.
    Only ENTSOG edges that are currently missing Diameter OR Pressure are
    eligible for enrichment.  The result is written to *Output*.

    Parameters
    ----------
    ENTSOG : str
        Path to the (already GEM/OSM enriched) ENTSOG pipeline GeoJSON.
    INET : str
        Path to INET_pipelines.geojson.
    Output : str
        Destination path (may equal ENTSOG).
    cancel_fn : callable, optional
        Returns True to abort.
    nodes_path : str, optional
        Path to input/initial/topology/nodes.geojson for accurate node coordinate lookup.
    """
    logger.info("inet_graph_match: ENTSOG=%s  INET=%s  Output=%s", ENTSOG, INET, Output)

    # ── Load data ─────────────────────────────────────────────────────────────
    with open(ENTSOG, encoding="utf-8") as f:
        entsog_data = json.load(f)
    with open(INET, encoding="utf-8") as f:
        inet_raw = json.load(f)

    features_pipelines = entsog_data["features"]
    features_inet      = _load_inet_features(inet_raw)

    # Eligibility mask: only enrich features missing Diameter or Pressure
    needs_mask = [_needs_enrichment(f.get("properties") or {})
                  for f in features_pipelines]
    eligible_count = sum(needs_mask)

    logger.info(
        "Loaded %d ENTSOG (%d eligible) and %d INET features.",
        len(features_pipelines), eligible_count, len(features_inet),
    )
    print(
        f"INET matching: {eligible_count} / {len(features_pipelines)} ENTSOG edges "
        f"eligible (missing Diameter or Pressure)."
    )

    if eligible_count == 0:
        logger.info("No ENTSOG features need enrichment — writing unchanged output.")
        with open(Output, "w", encoding="utf-8") as fout:
            json.dump(entsog_data, fout, ensure_ascii=False, indent=2)
        return

    # ── Load node coordinates from nodes file ─────────────────────────────────
    node_coords_input: Optional[Dict[str, Tuple[float, float]]] = None
    if nodes_path and os.path.isfile(nodes_path):
        with open(nodes_path, encoding="utf-8") as f:
            nodes_data = json.load(f)
        node_coords_input = {}
        for feat in nodes_data["features"]:
            if not feat.get("geometry"):
                continue
            nid = (feat["properties"].get("id")
                   or feat["properties"].get("ID"))
            if not nid:
                continue
            lon, lat = feat["geometry"]["coordinates"][:2]
            node_coords_input[nid] = (float(lon), float(lat))

    # ── Build graph and spatial indices ───────────────────────────────────────
    (G, node_coords, node_ids_list, node_xy_arr, node_tree,
     micro_segs, micro_tree, edge_to_pipe_coords,
     edge_to_all_feat_idxs) = _build_graph(features_pipelines, node_coords_input)

    # Size lookup for routing weight function
    pipe_size_lookup: Dict[str, str] = {}
    for feat in features_pipelines:
        props = feat.get("properties") or {}
        pid = props.get("id") or props.get("ID") or ""
        pipe_size_lookup[pid] = (props.get("Size") or "").strip()

    print(
        f"INET matching: graph {G.number_of_nodes()} nodes, "
        f"{G.number_of_edges()} edges — {len(features_inet)} INET features"
    )

    # ── Tracking ──────────────────────────────────────────────────────────────
    stats = {
        "matched_segs": 0, "unmatched_segs": 0, "total_segs": 0,
        "cancelled": 0, "edges_enriched": 0,
    }
    size_class_stats: Dict[str, Dict[str, int]] = {
        "S":       {"total": 0, "no_error": 0, "soft": 0, "medium": 0, "severe": 0},
        "M":       {"total": 0, "no_error": 0, "soft": 0, "medium": 0, "severe": 0},
        "L":       {"total": 0, "no_error": 0, "soft": 0, "medium": 0, "severe": 0},
        "no_size": {"total": 0, "no_error": 0, "soft": 0, "medium": 0, "severe": 0},
    }
    virt_counter   = [0]
    matched_idxs: Set[int] = set()
    diagnostics_features: List[Dict] = []

    # ── Main INET loop ─────────────────────────────────────────────────────────
    for inet_feat in tqdm(features_inet, desc="INET graph matching", unit="feature"):
        if cancel_fn and cancel_fn():
            logger.info("INET graph matching cancelled.")
            stats["cancelled"] += 1
            break

        seg_coords = inet_feat["coords"]
        inet_param = inet_feat["param"]

        if len(seg_coords) < 2:
            stats["unmatched_segs"] += 1
            continue
        stats["total_segs"] += 1

        s_lon, s_lat = seg_coords[0][0], seg_coords[0][1]
        e_lon, e_lat = seg_coords[-1][0], seg_coords[-1][1]
        inet_km       = _seg_length_km(seg_coords)
        max_allowed   = max(inet_km * max_path_ratio, 10.0)

        # Size preference from INET diameter
        try:
            diam_mm = float(inet_param.get("diameter_mm") or 0)
        except (TypeError, ValueError):
            diam_mm = 0.0
        if diam_mm > 0:
            if diam_mm < 600:
                _preferred_sizes: Set[str] = {"S"}
            elif diam_mm < 900:
                _preferred_sizes = {"M"}
            else:
                _preferred_sizes = {"L"}
        else:
            _preferred_sizes = set()

        # Adaptive thresholds (same scaling as GEM)
        effective_shape_max = min(shape_max_km, max(6.0, inet_km * 0.18))
        effective_snap_max  = min(snap_max_km,  max(8.0, inet_km * 0.12))

        # INET segment as LineString for geometric edge penalty
        inet_line = _InetLineString([(c[0], c[1]) for c in seg_coords])

        # Per-segment penalty cache (avoids recomputing geometry per path candidate)
        _penalty_cache: Dict[Tuple, float] = {}

        def _weight_fn(
            u, v, d,
            _pref=_preferred_sizes,
            _sl=pipe_size_lookup,
            _sp=size_penalty,
            _line=inet_line,
            _km=inet_km,
            _cache=_penalty_cache,
            _lw=lateral_weight,
            _lc=lateral_cap_km,
            _aw=angle_weight,
            _pw=progression_weight,
        ):
            base = float(d.get("weight", 1.0) or 1.0)
            pid  = d.get("pipeline_id", "")
            size = _sl.get(pid, "")
            if pid == "__bridge_AB":
                return base
            if u.startswith("__virt_") or v.startswith("__virt_"):
                return base
            if _pref and pid and not pid.startswith("__") and size:
                factor = _size_class_routing_factor(_pref, size, _sp)
                if factor > 1.0:
                    base *= factor
            _key = (u, v)
            if _key not in _cache:
                geom_penalty, _ = _geometric_edge_penalty(
                    u, v, node_coords, edge_to_pipe_coords, _line, _km,
                    lateral_weight=_lw,
                    lateral_cap_km=_lc,
                    angle_weight=_aw,
                    progression_weight=_pw,
                )
                _cache[_key] = geom_penalty
            return base + _cache[_key]

        v_start = v_end = None
        try:
            s_projs = _project_to_n_pipelines(
                s_lon, s_lat, micro_segs, micro_tree, features_pipelines, n=n_projections)
            e_projs = _project_to_n_pipelines(
                e_lon, e_lat, micro_segs, micro_tree, features_pipelines, n=n_projections)

            if not s_projs or not e_projs:
                stats["unmatched_segs"] += 1
                continue

            best_score  = -float("inf")
            best_result = None

            for s_proj in s_projs:
                s_cx, s_cy, s_pipe, s_pipe_fidx, s_seg_i, s_t, s_pcoords = s_proj
                for e_proj in e_projs:
                    e_cx, e_cy, e_pipe, e_pipe_fidx, e_seg_i, e_t, e_pcoords = e_proj

                    v_start = _add_vnode(G, node_coords, s_cx, s_cy,
                                         s_pipe, s_seg_i, s_t, s_pcoords, virt_counter)
                    v_end   = _add_vnode(G, node_coords, e_cx, e_cy,
                                         e_pipe, e_seg_i, e_t, e_pcoords, virt_counter)

                    if v_start != v_end:
                        try:
                            for path in itertools.islice(
                                nx.shortest_simple_paths(G, v_start, v_end,
                                                         weight=_weight_fn),
                                n_paths,
                            ):
                                path_km = sum(
                                    G[path[i]][path[i + 1]]["weight"]
                                    for i in range(len(path) - 1)
                                )
                                if path_km > max_allowed:
                                    break
                                path_geom = _build_path_geometry(
                                    path, node_coords, edge_to_pipe_coords,
                                    s_pcoords, e_pcoords,
                                )
                                path_km = _seg_length_km(path_geom)
                                if path_km <= 0 or path_km > max_allowed:
                                    continue
                                score, details = _full_similarity(
                                    seg_coords, path_geom, path_km, inet_km,
                                    s_cx, s_cy, e_cx, e_cy,
                                )
                                if score > best_score:
                                    best_score  = score
                                    best_result = {
                                        "path":      path,
                                        "path_geom": path_geom,
                                        "path_km":   path_km,
                                        "score":     score,
                                        "s_feat_idx": s_pipe_fidx,
                                        "e_feat_idx": e_pipe_fidx,
                                        **details,
                                    }
                        except nx.NetworkXNoPath:
                            pass

                    _remove_vnode(G, node_coords, v_start)
                    _remove_vnode(G, node_coords, v_end)
                    v_start = v_end = None

            # ── Threshold check ────────────────────────────────────────────
            if best_result is None:
                stats["unmatched_segs"] += 1
                continue
            if best_score < sim_threshold:
                stats["unmatched_segs"] += 1
                continue
            if (best_result.get("shape_dist_km") or 999.0) > effective_shape_max:
                stats["unmatched_segs"] += 1
                continue
            if (best_result.get("snap_dist_km") or 999.0) > effective_snap_max:
                stats["unmatched_segs"] += 1
                continue

            # ── Attribute transfer ─────────────────────────────────────────
            path = best_result["path"]
            covered_idxs: List[int] = []
            newly_enriched_idxs: List[int] = []
            transferred_attributes: Dict[str, List[str]] = {}

            for i in range(len(path) - 1):
                u, v = path[i], path[i + 1]
                if not G.has_edge(u, v):
                    continue
                pid = G[u][v].get("pipeline_id", "")
                if not pid or pid.startswith("__"):
                    continue

                key_uv   = (min(u, v), max(u, v))
                all_idxs = list(edge_to_all_feat_idxs.get(key_uv, []))
                prim_idx = G[u][v].get("feat_idx")
                if prim_idx is not None and prim_idx >= 0:
                    if prim_idx not in all_idxs:
                        all_idxs = [prim_idx] + all_idxs
                # Parallel-edge class filter: prefer pipes matching INET size class
                if _preferred_sizes and len(all_idxs) > 1:
                    class_matched = [
                        fi for fi in all_idxs
                        if (features_pipelines[fi]["properties"].get("Size") or "").strip().upper()
                           in _preferred_sizes
                    ]
                    if class_matched:
                        all_idxs = class_matched
                covered_idxs.extend(all_idxs)

            # Endpoint guard: only include start/end projection pipes when the
            # diameter error is ≤100 mm (soft).  Higher errors → routing only.
            for fi in (best_result.get("s_feat_idx"), best_result.get("e_feat_idx")):
                if fi is None or fi < 0 or fi in covered_idxs:
                    continue
                ep_size = (
                    features_pipelines[fi]["properties"].get("Size") or ""
                ).strip().upper()
                if diam_mm > 0 and ep_size in ("S", "M", "L"):
                    _ep_err = _diameter_error_mm(diam_mm, ep_size)
                    if _ep_err > 100.0:
                        continue  # medium/severe mismatch → routing only
                covered_idxs.append(fi)

            for feat_idx in covered_idxs:
                if feat_idx < 0 or feat_idx >= len(features_pipelines):
                    continue
                entsog_props = features_pipelines[feat_idx]["properties"]
                if entsog_props.get("Source") == "Pipeline Research":
                    continue
                if entsog_props.get("_Attr_Protected"):
                    # Diameter is fully locked by a prior GEM match.
                    # Pressure can still fill a gap if INET provides it and
                    # the ENTSOG segment is still missing it.
                    inet_pressure = inet_param.get("max_pressure_bar")
                    if inet_pressure and _missing_value(entsog_props.get("Pressure")):
                        entsog_props["Pressure"] = inet_pressure
                        entsog_props["pressure_upper_provenance"] = "INET"
                        newly_enriched_idxs.append(feat_idx)
                        transferred_attributes[str(feat_idx)] = ["Pressure"]
                    continue  # no other INET attrs overwrite GEM-enriched segment
                if feat_idx in matched_idxs:
                    continue
                matched_idxs.add(feat_idx)  # claim slot — prevents double-matching
                entsog_size = (entsog_props.get("Size") or "").strip().upper()
                _pre_diam   = entsog_props.get("Diameter")

                # ── Medium/severe diameter mismatch → skip transfer ───────
                # When the INET diameter is a poor fit for the ENTSOG size class
                # (>100 mm outside the class boundary) we do not transfer ANY
                # attributes.  The slot is still claimed above.
                if _missing_value(_pre_diam) and diam_mm > 0 and entsog_size in ("S", "M", "L"):
                    _pre_err = _diameter_error_mm(diam_mm, entsog_size)
                    if _pre_err > 100.0:
                        cls_key = entsog_size
                        size_class_stats[cls_key]["total"] += 1
                        size_class_stats[cls_key]["medium" if _pre_err <= 400.0 else "severe"] += 1
                        stats["skipped_mismatch"] = stats.get("skipped_mismatch", 0) + 1
                        continue  # no attribute transfer

                _before_transfer = dict(entsog_props)
                _transfer_inet_attrs(entsog_props, inet_param)
                # Mark source attribution
                if _missing_value(entsog_props.get("Source")):
                    entsog_props["Source"] = "SciGRID INET"
                transferred_attributes[str(feat_idx)] = sorted(
                    key for key, value in entsog_props.items()
                    if _before_transfer.get(key) != value
                    and key not in {"Source", "diameter_provenance", "pressure_upper_provenance", "_Attr_Protected"}
                )
                stats["edges_enriched"] += 1
                needs_mask[feat_idx] = _needs_enrichment(entsog_props)
                newly_enriched_idxs.append(feat_idx)

                # ── Size-class mismatch tracking + protection flag ────────
                _post_diam = entsog_props.get("Diameter")
                if _missing_value(_pre_diam) and not _missing_value(_post_diam):
                    cls_key = entsog_size if entsog_size in ("S", "M", "L") else "no_size"
                    size_class_stats[cls_key]["total"] += 1
                    try:
                        _assigned_mm = float(str(_post_diam).split(";")[0].strip())
                        _err = _diameter_error_mm(_assigned_mm, entsog_size)
                        if _err == 0.0:
                            size_class_stats[cls_key]["no_error"] += 1
                        elif _err <= 100.0:
                            size_class_stats[cls_key]["soft"] += 1
                        else:
                            # Should not occur after the pre-check above,
                            # but guard against edge cases (no size / no diam).
                            size_class_stats[cls_key]["medium"] += 1
                    except (ValueError, TypeError):
                        size_class_stats[cls_key]["no_error"] += 1
                    # All remaining diameter assignments are soft or exact → protect.
                    entsog_props["_Attr_Protected"] = True

            # ── Diagnostics for plotting ───────────────────────────────────
            if best_result.get("path_geom") and covered_idxs:
                diag_props = {
                    "inet_feature_index": inet_feat.get("orig_idx", -1),
                    "inet_segment_index": stats["total_segs"],
                    "inet_diameter_mm":   inet_param.get("diameter_mm"),
                    "inet_pressure_bar":  inet_param.get("max_pressure_bar"),
                    "score":              best_result.get("score"),
                    "path_km":            best_result.get("path_km"),
                    "shape_dist_km":      best_result.get("shape_dist_km"),
                    "snap_dist_km":       best_result.get("snap_dist_km"),
                    "shape_rel":          best_result.get("shape_rel"),
                    "snap_rel":           best_result.get("snap_rel"),
                    "length_ratio":       best_result.get("length_ratio"),
                    "entsog_feat_idxs":   sorted(set(int(i) for i in covered_idxs
                                                     if i is not None and i >= 0)),
                    "enriched_feat_idxs": sorted(set(int(i) for i in newly_enriched_idxs)),
                    "transferred_attributes": transferred_attributes,
                }
                diagnostics_features.append({
                    "type": "Feature",
                    "properties": diag_props,
                    "geometry": {
                        "type": "LineString",
                        "coordinates": [[float(x), float(y)]
                                        for x, y in best_result["path_geom"]],
                    },
                })

            stats["matched_segs"] += 1

        except Exception as exc:
            for vn in [v_start, v_end]:
                if vn is not None:
                    try:
                        _remove_vnode(G, node_coords, vn)
                    except Exception:
                        pass
            logger.debug("INET segment error: %s", exc)
            stats["unmatched_segs"] += 1

    logger.info(
        "INET matching complete: segs matched=%d unmatched=%d total=%d "
        "edges_enriched=%d cancelled=%d",
        stats["matched_segs"], stats["unmatched_segs"], stats["total_segs"],
        stats["edges_enriched"], stats["cancelled"],
    )
    print(
        f"INET matching — segments matched: {stats['matched_segs']} / "
        f"{stats['total_segs']}  |  ENTSOG edges enriched: {stats['edges_enriched']} "
        f"/ {eligible_count} eligible"
        + (f"  |  skipped (medium/severe mismatch): {stats['skipped_mismatch']}"
           if stats.get('skipped_mismatch') else "")
    )

    # ── Size-class deviation report ───────────────────────────────────────────
    _sc_rows      = [("S", "S (<600 mm)"), ("M", "M (600 to <900 mm)"),
                     ("L", "L (>=900 mm)"), ("no_size", "no Size field")]
    sc_total_all  = sum(v["total"]    for v in size_class_stats.values())
    sc_ok_all     = sum(v["no_error"] for v in size_class_stats.values())
    sc_soft_all   = sum(v["soft"]     for v in size_class_stats.values())
    sc_medium_all = sum(v["medium"]   for v in size_class_stats.values())
    sc_severe_all = sum(v["severe"]   for v in size_class_stats.values())
    sc_wrong_all  = sc_soft_all + sc_medium_all + sc_severe_all
    sc_pct_all    = 100.0 * sc_wrong_all / sc_total_all if sc_total_all else 0.0
    print("\nSize-class diameter deviation (assigned INET diameter vs ENTSOG Size):")
    print(f"  {'ENTSOG class':<18} {'Assigned':>9} {'OK':>6} "
          f"{'Soft≤100':>10} {'Med100-400':>11} {'Severe>400':>11}")
    print(f"  {'-'*70}")
    for key, label in _sc_rows:
        s = size_class_stats[key]
        t, ok, soft, med, sev = s["total"], s["no_error"], s["soft"], s["medium"], s["severe"]
        print(f"  {label:<18} {t:>9} {ok:>6} {soft:>10} {med:>11} {sev:>11}")
    print(f"  {'-'*70}")
    print(f"  {'TOTAL':<18} {sc_total_all:>9} {sc_ok_all:>6} "
          f"{sc_soft_all:>10} {sc_medium_all:>11} {sc_severe_all:>11}")
    print(f"  (Total mismatch: {sc_wrong_all}/{sc_total_all} = {sc_pct_all:.1f}%)")
    logger.info(
        "INET size-class mismatch: S ok=%d s=%d m=%d sv=%d / M ok=%d s=%d m=%d sv=%d / "
        "L ok=%d s=%d m=%d sv=%d / no_size ok=%d s=%d m=%d sv=%d  total wrong=%d/%d (%.1f%%)",
        size_class_stats["S"]["no_error"],  size_class_stats["S"]["soft"],
        size_class_stats["S"]["medium"],    size_class_stats["S"]["severe"],
        size_class_stats["M"]["no_error"],  size_class_stats["M"]["soft"],
        size_class_stats["M"]["medium"],    size_class_stats["M"]["severe"],
        size_class_stats["L"]["no_error"],  size_class_stats["L"]["soft"],
        size_class_stats["L"]["medium"],    size_class_stats["L"]["severe"],
        size_class_stats["no_size"]["no_error"], size_class_stats["no_size"]["soft"],
        size_class_stats["no_size"]["medium"],   size_class_stats["no_size"]["severe"],
        sc_wrong_all, sc_total_all, sc_pct_all,
    )

    # ── Write diagnostics ─────────────────────────────────────────────────────
    if diagnostics_path and diagnostics_features:
        diag_dir = os.path.dirname(diagnostics_path)
        if diag_dir:
            os.makedirs(diag_dir, exist_ok=True)
        diag = {
            "type": "FeatureCollection",
            "features": diagnostics_features,
            "metadata": {
                "description": (
                    "Accepted INET shortest-path matches; geometry is the actual "
                    "routed ENTSOG path used for plotting."
                ),
                "matched_segments": stats["matched_segs"],
                "total_segments":   stats["total_segs"],
                "edges_enriched":   stats["edges_enriched"],
            },
        }
        with open(diagnostics_path, "w", encoding="utf-8") as fout:
            json.dump(diag, fout, ensure_ascii=False, indent=2)
        logger.info("INET shortest-path diagnostics written to %s", diagnostics_path)

    # ── Write output ──────────────────────────────────────────────────────────
    with open(Output, "w", encoding="utf-8") as fout:
        json.dump(entsog_data, fout, ensure_ascii=False, indent=2)
    logger.info("INET-enriched ENTSOG written to %s", Output)


# =============================================================================
# GENERAL CORRIDOR UTILITIES, FORMATTING, AND MATCHING DIAGNOSTICS
# =============================================================================

# Formatting canonicalizes provider aliases after matching. Diagnostics read
# accepted-route audit records and do not influence matching decisions.
# =============================================================================
# 2. Post-matching output reformatter
# =============================================================================

def reformat_geojson(input_path, output_path):
    """
    Standardise column names and structure of the matched pipeline GeoJSON.

    Alternative column names are merged into canonical target columns, unused
    columns are dropped, and the attribute order is fixed for downstream
    processing.  Diagnostic subsets (matched by name, diameter, pressure,
    source) are additionally written to the Temporal Files/ directory.

    Parameters
    ----------
    input_path : str
        Path to the matched pipeline GeoJSON produced by a provider matcher.
    output_path : str
        Destination path for the reformatted GeoJSON.
    """
    gdf = gpd.read_file(input_path)

    # Matching-workspace column -> accepted provider aliases (first non-null
    # wins). Provider spellings are consolidated here at the import boundary;
    # the public output schema is applied later by structure_final_output.
    COLUMN_MAP = {
        "id":                 [],
        "Size":               [],
        "Length":             [],
        "Name":               ["PipelineName", "name"],
        "Owner":              [],
        "Parent":             [],
        "StartYear1":         ["Start Year"],
        "Capacity":           [],
        "CapacityUnits":      [],
        "Diameter":           ["diameter", "pipeline:diameter", "Diameter (mm)"],
        "DiameterUnits":      [],
        "overlap_length":     [],
        "overlap_percentage": [],
        "Operator":           ["operator"],
        "Pressure":           [
            "pressure", "pipeline:pressure", "Pressure (bar)",
            "Maximum Operating Pressure (bar)",
        ],
        "Pressure_min":       [
            "pressure_min", "pressure_min_bar",
            "Minimum Operating Pressure (bar)",
        ],
        "year_end":           ["StopYear", "stop_year", "ShelvedYear"],
        "Source":             [],
        "Link 1":             ["source", "Link 1, Wiki"],
        "Link 2":             [],
        "Link 3":             [],
        "Bidirectional":      [],
    }

    merged = {}
    for target, aliases in COLUMN_MAP.items():
        candidates = [c for c in [target] + aliases if c in gdf.columns]
        if candidates:
            col = gdf[candidates[0]].copy()
            for extra in candidates[1:]:
                col = col.combine_first(gdf[extra])
            merged[target] = col
        else:
            merged[target] = None

    out = gpd.GeoDataFrame(merged, geometry=gdf.geometry, crs=gdf.crs)

    # Enforce canonical column order
    col_order = [
        "id", "Name", "Size", "Diameter", "DiameterUnits",
        "Pressure", "Pressure_min", "Length", "Capacity", "CapacityUnits",
        "Operator", "Owner", "Parent",
        "StartYear1", "year_end", "overlap_length", "overlap_percentage",
        "Link 1", "Link 2", "Link 3", "Source",
        "geometry", "Bidirectional",
    ]
    out = out[col_order]
    out.to_file(output_path, driver="GeoJSON")

    # Write diagnostic subsets next to the temporal workflow files.
    temporal_dir = os.path.dirname(output_path) or "."
    os.makedirs(temporal_dir, exist_ok=True)

    subsets = {
        "Name_Only.geojson":            out["Name"].notna()     & (out["Name"]     != ""),
        "Diameter_Only.geojson":        out["Diameter"].notna() & (out["Diameter"] != ""),
        "Pressure_Only.geojson":        out["Pressure"].notna() & (out["Pressure"] != ""),
        "Pipeline_Research_Only.geojson": out["Source"] == "Pipeline Research",
        "OSM_Only.geojson":             out["Source"] == "Open Street Map",
        "GEM_Only.geojson":             out["Source"] == "Global Energy Monitor",
        "INET_Only.geojson":            out["Source"] == "SciGRID INET",
    }
    for filename, mask in subsets.items():
        out[mask].to_file(os.path.join(temporal_dir, filename), driver="GeoJSON")


# =============================================================================
# 3. Matching visualisation
# =============================================================================



def _plot_ranked_accepted_match_grids(
    entsog_matched_path: str,
    source_configs: list,
    output_dir: str,
) -> None:
    """Create only three best and three worst 3x3 accepted-match grids."""
    import math as _math
    import shutil
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from shapely import wkt as _shapely_wkt

    os.makedirs(output_dir, exist_ok=True)
    for entry in os.scandir(output_dir):
        if entry.is_dir():
            shutil.rmtree(entry.path)
        elif entry.is_file():
            os.remove(entry.path)

    entsog_gdf = gpd.read_file(entsog_matched_path).to_crs(MATCHING_CRS)
    accepted = []
    for source_path, source_label, diagnostics_path in source_configs:
        if not source_path or not diagnostics_path:
            continue
        if not os.path.isfile(source_path) or not os.path.isfile(diagnostics_path):
            continue
        source_gdf = gpd.read_file(source_path).to_crs(MATCHING_CRS)
        diagnostics = gpd.read_file(diagnostics_path).to_crs(MATCHING_CRS)
        osm_compound_geometries = {}
        if source_label == "OSM":
            chained_path = os.path.join(
                os.path.dirname(diagnostics_path), "OSM_chained.geojson"
            )
            if os.path.isfile(chained_path):
                chained = gpd.read_file(chained_path).to_crs(MATCHING_CRS)
                for chained_index, chained_row in chained.iterrows():
                    try:
                        source_index = int(
                            chained_row.get("osm_feature_index", chained_index)
                        )
                    except (TypeError, ValueError):
                        continue
                    geometry = chained_row.geometry
                    if geometry is not None and not geometry.is_empty:
                        osm_compound_geometries[source_index] = geometry
        feature_index_column = next(
            (
                column for column in (
                    "gem_feature_index", "osm_feature_index",
                    "inet_feature_index", "feature_index",
                )
                if column in diagnostics.columns
            ),
            None,
        )
        if feature_index_column is None or "score" not in diagnostics.columns:
            continue
        for _, row in diagnostics.iterrows():
            path_geometry = row.geometry
            try:
                feature_index = int(row.get(feature_index_column))
                score = float(row.get("score"))
            except (TypeError, ValueError):
                continue
            if (
                not np.isfinite(score)
                or path_geometry is None
                or path_geometry.is_empty
                or not 0 <= feature_index < len(source_gdf)
            ):
                continue
            source_geometry = None
            source_wkt = row.get("source_segment_wkt")
            if isinstance(source_wkt, str) and source_wkt.strip():
                try:
                    source_geometry = gpd.GeoSeries(
                        [_shapely_wkt.loads(source_wkt)], crs="EPSG:4326"
                    ).to_crs(MATCHING_CRS).iloc[0]
                except Exception:
                    source_geometry = None
            if source_geometry is None:
                source_geometry = osm_compound_geometries.get(
                    feature_index, source_gdf.geometry.iloc[feature_index]
                )
            if source_geometry is None or source_geometry.is_empty:
                continue
            local_radius = max(
                5_000.0,
                min(30_000.0, float(path_geometry.length) * 0.25),
            )
            local_source_geometry = source_geometry.intersection(
                path_geometry.buffer(local_radius)
            )
            if (
                local_source_geometry is not None
                and not local_source_geometry.is_empty
            ):
                source_geometry = local_source_geometry
            source_row = source_gdf.iloc[feature_index]
            name = next(
                (
                    source_row.get(column)
                    for column in (
                        "PipelineName", "name", "Name", "SegmentName",
                    )
                    if source_row.get(column) not in (None, "")
                ),
                f"Feature {feature_index}",
            )
            accepted.append({
                "source": source_label,
                "name": str(name),
                "score": score,
                "source_geometry": source_geometry,
                "path_geometry": path_geometry,
            })

    if not accepted:
        print("  No scored accepted diagnostics available for matching grids.")
        return

    accepted.sort(key=lambda item: item["score"], reverse=True)
    ranked_groups = (
        ("best", accepted[:27]),
        ("worst", list(reversed(accepted[-27:]))),
    )
    for ranking_name, records in ranked_groups:
        page_count = min(3, _math.ceil(len(records) / 9))
        for page_index in range(page_count):
            page_records = records[page_index * 9:(page_index + 1) * 9]
            fig, axes = plt.subplots(3, 3, figsize=(15, 15), dpi=140)
            axes = axes.ravel()
            for axis in axes:
                axis.set_aspect("equal")
                axis.set_box_aspect(1)
                axis.set_axis_off()
            for axis, record in zip(axes, page_records):
                # Centre the panel on the accepted route. Some source records
                # are multipart collections with remote fragments that would
                # otherwise force a continent-scale viewport.
                bounds = gpd.GeoSeries(
                    [record["path_geometry"]], crs=MATCHING_CRS
                ).total_bounds
                dx = max(bounds[2] - bounds[0], 8_000.0)
                dy = max(bounds[3] - bounds[1], 8_000.0)
                xlim = (bounds[0] - dx * 0.28, bounds[2] + dx * 0.28)
                ylim = (bounds[1] - dy * 0.28, bounds[3] + dy * 0.28)
                context = entsog_gdf.cx[xlim[0]:xlim[1], ylim[0]:ylim[1]]
                if not context.empty:
                    context.plot(
                        ax=axis, color="#B8B8B8", linewidth=0.8, zorder=1
                    )
                gpd.GeoSeries(
                    [record["path_geometry"]], crs=MATCHING_CRS
                ).plot(
                    ax=axis, color="#D81B60", linewidth=4.5, zorder=4
                )
                gpd.GeoSeries(
                    [record["source_geometry"]], crs=MATCHING_CRS
                ).plot(
                    ax=axis, color="#00A6D6", linewidth=4.0,
                    linestyle="--", zorder=5,
                )
                axis.set_xlim(xlim)
                axis.set_ylim(ylim)
                axis.set_title(
                    f"{record['source']} · score {record['score']:.4f}\n"
                    f"{record['name'][:45]}",
                    fontsize=9, fontweight="bold", pad=5,
                )
            for axis in axes[len(page_records):]:
                axis.set_visible(False)
            fig.legend(
                handles=[
                    Line2D(
                        [0], [0], color="#00A6D6", lw=4.0,
                        linestyle="--", label="Source element",
                    ),
                    Line2D(
                        [0], [0], color="#D81B60", lw=4.5,
                        label="Accepted ENTSOG route",
                    ),
                    Line2D(
                        [0], [0], color="#B8B8B8", lw=1.5,
                        label="ENTSOG context",
                    ),
                ],
                loc="lower center", ncol=3, framealpha=0.95,
            )
            fig.suptitle(
                f"{ranking_name.title()} accepted matches · "
                f"{page_index * 9 + 1}–{page_index * 9 + len(page_records)}",
                fontsize=16, fontweight="bold", y=0.99,
            )
            fig.tight_layout(rect=(0, 0.035, 1, 0.97), pad=0.8)
            output_path = os.path.join(
                output_dir,
                f"{ranking_name}_accepted_{page_index + 1:02d}.png",
            )
            fig.savefig(output_path, bbox_inches="tight")
            plt.close(fig)
            print(f"  Matching grid saved: {output_path}")


def plot_matching_results(
    entsog_matched_path: str,
    gem_source_path: str,
    osm_source_path: str,
    output_dir: str,
    inet_source_path: str = None,
    n_singles: int = 45,
    gem_diagnostics_path: str = None,
    gem_n_singles: int = 45,
    inet_diagnostics_path: str = None,
    osm_diagnostics_path: str = None,
    n_worst_accepted: int = 5,
) -> None:
    """Write three best and three worst accepted-match grid pages.

    Ranking uses accepted GEM, OSM, and INET diagnostics only.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
    except ImportError:
        print("matplotlib is not installed; matching plots were skipped.")
        return

    _plot_ranked_accepted_match_grids(
        entsog_matched_path=entsog_matched_path,
        source_configs=[
            (gem_source_path, "GEM", gem_diagnostics_path),
            (osm_source_path, "OSM", osm_diagnostics_path),
            (inet_source_path, "INET", inet_diagnostics_path),
        ],
        output_dir=output_dir,
    )
