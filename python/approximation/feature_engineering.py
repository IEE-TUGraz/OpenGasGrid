# =============================================================================
# OpenGasGrid RESEARCH SOFTWARE - MODULE INFORMATION
# File: feature_engineering.py
# Module role: Leakage-aware construction of geometric, network, and country model features.
# Top-level functions: _haversine_km, _to_float, _has, _fill, _safe_le_transform,
#                      build_pipeline_graph, compute_topology_features, _build_seg_diam_map,
#                      compute_neighbor_diameter_features, _neighbor_segments,
#                      _neighbor_diameter_stats, _exit_bearing,
#                      compute_pipeline_chains, _hav_dist_vec, compute_parallel_pipelines
# Classes: FeatureBuilder
# Class methods: FeatureBuilder.__init__, FeatureBuilder._fit_encoders, FeatureBuilder._le,
#                FeatureBuilder._compute_country_agg, FeatureBuilder._compute_size_agg,
#                FeatureBuilder._compute_nuts3_agg, FeatureBuilder._compute_country_len_agg,
#                FeatureBuilder._compute_size_len_agg, FeatureBuilder._compute_chain_diam_agg,
#                FeatureBuilder._compute_parallel_diam_agg, FeatureBuilder._basic_array,
#                FeatureBuilder._engineered_array,
#                FeatureBuilder.basic_features, FeatureBuilder.engineered_features,
#                FeatureBuilder._hide_groups, FeatureBuilder.masked_engineered_features,
#                FeatureBuilder.information_levels,
#                FeatureBuilder.engineered_feature_names
#
# Authors: Marco Quantschnig, Yannick Werner, Sonja Wogrin, Thomas Klatzer
# Institution: Graz University of Technology (TU Graz)
# Institute: Institute of Electricity Economics and Energy Innovation
# Software category: Academic research software
# Version: 1.0
# Revision date: 2026-12-02
# Python compatibility: Python 3.10 or newer
# =============================================================================
"""feature_engineering.py — Feature construction for pipeline diameter prediction.

Two feature tiers:
  1. Basic Features       — size, country, length, pressure, coordinates
  2. Engineered Features  — geometry, network topology, neighbor diameters,
                            country aggregations, opportunistic metadata

All diameter-based aggregations are computed from training data only.
"""
from __future__ import annotations

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MISSING_TOKEN = "__missing__"


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------

def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in km between two (lat, lon) points."""
    R = 6371.0
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi    = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2) ** 2
    return 2.0 * R * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))



def _to_float(series: pd.Series, default: float = 0.0) -> np.ndarray:
    """Convert a value to a finite float or return NaN."""
    return pd.to_numeric(series, errors="coerce").fillna(default).to_numpy(dtype=float)


def _has(series: pd.Series) -> np.ndarray:
    """Return a numeric presence mask for the supplied series."""
    return series.notna().astype(float).values


def _fill(series: pd.Series, token: str = MISSING_TOKEN) -> pd.Series:
    """Convert a series to numeric values and fill missing entries."""
    return series.fillna(token).astype(str)


def _safe_le_transform(le: LabelEncoder, series: pd.Series) -> np.ndarray:
    """Encode labels while mapping unseen values to the unknown code."""
    known = set(le.classes_)
    mapped = _fill(series).map(lambda x: x if x in known else MISSING_TOKEN)
    return le.transform(mapped).astype(float)




# ---------------------------------------------------------------------------
# Network topology (computed once on the full dataset)
# ---------------------------------------------------------------------------

def build_pipeline_graph(gdf: gpd.GeoDataFrame) -> nx.Graph:
    """Build an undirected graph from node_start / node_end columns."""
    G = nx.Graph()
    for _, row in gdf.iterrows():
        ns = str(row.get("node_start", "")) if pd.notna(row.get("node_start")) else None
        ne = str(row.get("node_end",   "")) if pd.notna(row.get("node_end"))   else None
        seg = row.name
        G.add_node(seg)
        if ns:
            G.add_node(ns)
            G.add_edge(seg, ns)
        if ne:
            G.add_node(ne)
            G.add_edge(seg, ne)
    return G


def compute_topology_features(gdf: gpd.GeoDataFrame) -> tuple[pd.DataFrame, nx.Graph]:
    """Compute geometry and network topology features for the full GeoDataFrame.

    Topology is safe to compute on the full dataset (no diameter information used).
    Returns (topology_df, G) where topology_df is indexed like gdf.
    """
    G = build_pipeline_graph(gdf)

    # Junction-only graph: nodes = junctions, edges = pipelines
    # Used for PageRank, real clustering coefficients, and component sizes.
    J: nx.Graph = nx.Graph()
    for _, row in gdf.iterrows():
        ns = str(row.get("node_start", "")) if pd.notna(row.get("node_start")) else None
        ne = str(row.get("node_end",   "")) if pd.notna(row.get("node_end"))   else None
        if ns and ne:
            J.add_edge(ns, ne)
        elif ns:
            J.add_node(ns)
        elif ne:
            J.add_node(ne)

    try:
        pagerank: dict[str, float] = nx.pagerank(J, max_iter=300, tol=1e-5)
    except Exception:
        pagerank = {}

    try:
        j_clustering: dict[str, float] = nx.clustering(J)
    except Exception:
        j_clustering = {}

    comp_sizes: dict[str, int] = {}
    for comp in nx.connected_components(J):
        sz = len(comp)
        for node in comp:
            comp_sizes[node] = sz

    records = []
    for idx, row in gdf.iterrows():
        geom = row.geometry
        rec: dict[str, float] = {}

        # ---- Geometry ---------------------------------------------------
        if geom is not None and not geom.is_empty:
            try:
                coords = list(geom.coords) if hasattr(geom, "coords") else []
                if not coords and hasattr(geom, "geoms"):
                    coords = [c for g in geom.geoms for c in g.coords]

                rec["coordinate_count"] = float(len(coords))
                if len(coords) >= 2:
                    lons = [c[0] for c in coords]
                    lats = [c[1] for c in coords]
                    rec["start_longitude"]   = lons[0]
                    rec["start_latitude"]    = lats[0]
                    rec["end_longitude"]     = lons[-1]
                    rec["end_latitude"]      = lats[-1]
                    rec["center_longitude"]  = float(np.mean(lons))
                    rec["center_latitude"]   = float(np.mean(lats))
                    rec["longitude_range"]   = max(lons) - min(lons)
                    rec["latitude_range"]    = max(lats) - min(lats)
                    rec["direction_lon"]     = lons[-1] - lons[0]
                    rec["direction_lat"]     = lats[-1] - lats[0]

                    # Length in km along the polyline: sum of great-circle
                    # (haversine) distances between consecutive vertices.
                    lon_arr = np.asarray(lons, dtype=float)
                    lat_arr = np.asarray(lats, dtype=float)
                    seg_lengths = _hav_dist_vec(
                        lat_arr[:-1], lon_arr[:-1], lat_arr[1:], lon_arr[1:]
                    )
                    rec["calculated_length_km"] = float(seg_lengths.sum())

                    # Haversine (great-circle) distance between endpoints
                    rec["haversine_km"] = _haversine_km(lats[0], lons[0], lats[-1], lons[-1])

                    # Route complexity: route length / endpoint great-circle distance
                    rec["route_complexity"] = float(
                        rec["calculated_length_km"] / (rec["haversine_km"] + 1e-9)
                    )

                    # Bearing changes between consecutive segments
                    diffs = np.diff(np.column_stack([lon_arr, lat_arr]), axis=0)
                    if len(coords) >= 3:
                        bearings = np.arctan2(diffs[:, 0], diffs[:, 1])
                        bearing_changes = np.abs(np.diff(bearings))
                        bearing_changes = np.minimum(bearing_changes, 2 * np.pi - bearing_changes)
                        rec["avg_bearing_change"] = float(np.mean(bearing_changes))
                        rec["max_bearing_change"] = float(np.max(bearing_changes))
                    else:
                        rec["avg_bearing_change"] = 0.0
                        rec["max_bearing_change"] = 0.0
                else:
                    for k in ("start_longitude", "start_latitude", "end_longitude",
                              "end_latitude", "center_longitude", "center_latitude",
                              "longitude_range", "latitude_range", "direction_lon",
                              "direction_lat", "calculated_length_km", "route_complexity",
                              "haversine_km", "avg_bearing_change", "max_bearing_change"):
                        rec[k] = 0.0
            except Exception:
                for k in ("coordinate_count", "start_longitude", "start_latitude",
                          "end_longitude", "end_latitude", "center_longitude",
                          "center_latitude", "longitude_range", "latitude_range",
                          "direction_lon", "direction_lat", "calculated_length_km",
                          "route_complexity", "haversine_km", "avg_bearing_change",
                          "max_bearing_change"):
                    rec[k] = 0.0
        else:
            for k in ("coordinate_count", "start_longitude", "start_latitude",
                      "end_longitude", "end_latitude", "center_longitude",
                      "center_latitude", "longitude_range", "latitude_range",
                      "direction_lon", "direction_lat", "calculated_length_km",
                      "route_complexity", "haversine_km", "avg_bearing_change",
                      "max_bearing_change"):
                rec[k] = 0.0

        # ---- Network topology -------------------------------------------
        ns_key = str(row.get("node_start", ""))
        ne_key = str(row.get("node_end",   ""))
        ns_deg = G.degree(ns_key) if ns_key in G else 0
        ne_deg = G.degree(ne_key) if ne_key in G else 0

        rec["start_degree"]     = float(ns_deg)
        rec["end_degree"]       = float(ne_deg)
        rec["avg_degree"]       = float((ns_deg + ne_deg) / 2)
        rec["max_degree"]       = float(max(ns_deg, ne_deg))
        rec["min_degree"]       = float(min(ns_deg, ne_deg))
        rec["degree_asymmetry"] = float(abs(ns_deg - ne_deg))
        rec["degree_ratio"]     = float(max(ns_deg, ne_deg) / (min(ns_deg, ne_deg) + 1))
        rec["log_start_degree"] = float(np.log1p(ns_deg))
        rec["log_end_degree"]   = float(np.log1p(ne_deg))

        # Real clustering coefficients from junction graph (not bipartite G)
        rec["start_clustering"] = float(j_clustering.get(ns_key, 0.0))
        rec["end_clustering"]   = float(j_clustering.get(ne_key, 0.0))
        rec["avg_clustering"]   = float((rec["start_clustering"] + rec["end_clustering"]) / 2)

        # PageRank: importance of endpoint junctions in the network
        rec["start_pagerank"] = float(pagerank.get(ns_key, 0.0))
        rec["end_pagerank"]   = float(pagerank.get(ne_key, 0.0))
        rec["avg_pagerank"]   = float((rec["start_pagerank"] + rec["end_pagerank"]) / 2)
        rec["max_pagerank"]   = float(max(rec["start_pagerank"], rec["end_pagerank"]))

        # Connected component size (how large is the sub-network this pipeline belongs to)
        rec["component_size"] = float(max(
            comp_sizes.get(ns_key, 1),
            comp_sizes.get(ne_key, 1),
        ))

        records.append(rec)

    topo_df = pd.DataFrame(records, index=gdf.index)
    return topo_df, G


# ---------------------------------------------------------------------------
# Neighbor diameter features (leakage-free)
# ---------------------------------------------------------------------------

def _build_seg_diam_map(gdf: gpd.GeoDataFrame) -> dict:
    """Map segment_index → known diameter (training set only)."""
    return {idx: float(row["diameter_mm"]) for idx, row in gdf.iterrows()}


def compute_neighbor_diameter_features(
    df: gpd.GeoDataFrame,
    G: nx.Graph,
    seg_diam_map: dict,
    global_mean: float,
) -> pd.DataFrame:
    """Compute 1-hop and 2-hop neighbor diameter statistics.

    G connects segment indices ↔ junction strings.
    G.neighbors(junction_str) → segment indices of pipelines at that junction.
    seg_diam_map maps segment_index → diameter.

    Pass the training seg_diam_map.
    """
    records = []
    for idx, row in df.iterrows():
        hop1_segs, hop2_segs = _neighbor_segments(G, idx, row)
        records.append(_neighbor_diameter_stats(
            [seg_diam_map[s] for s in hop1_segs if s in seg_diam_map],
            [seg_diam_map[s] for s in hop2_segs if s in seg_diam_map],
            global_mean,
        ))

    return pd.DataFrame(records, index=df.index)


NEIGHBOR_FEATURE_NAMES: list[str] = [
    "neighbor_mean_diameter", "neighbor_median_diameter",
    "neighbor_min_diameter", "neighbor_max_diameter",
    "neighbor_std_diameter", "neighbor_count_known",
    "hop2_mean_diameter", "hop2_median_diameter",
    "hop2_std_diameter", "hop2_count_known",
]


def _neighbor_segments(G: nx.Graph, idx, row) -> tuple[set, set]:
    """Return the 1-hop and 2-hop neighbour segment indices of one pipeline.

    1-hop neighbours share the start or end junction; 2-hop neighbours share a
    junction with a 1-hop neighbour (excluding the pipeline's own junctions).
    """
    ns = str(row.get("node_start", "")) if pd.notna(row.get("node_start")) else ""
    ne = str(row.get("node_end",   "")) if pd.notna(row.get("node_end"))   else ""

    hop1_segs: set = set()
    for n in (ns, ne):
        if n and n in G:
            hop1_segs.update(G.neighbors(n))
    hop1_segs.discard(idx)  # remove self by segment index

    hop2_segs: set = set()
    for seg_s in hop1_segs:
        for j2 in G.neighbors(seg_s):          # j2 = junction string of that pipeline
            if isinstance(j2, str) and j2 not in (ns, ne):
                hop2_segs.update(G.neighbors(j2))
    hop2_segs -= hop1_segs
    hop2_segs.discard(idx)
    return hop1_segs, hop2_segs


def _neighbor_diameter_stats(
    diams_1: list[float],
    diams_2: list[float],
    global_mean: float,
) -> dict:
    """Neighbour diameter statistics in the order of NEIGHBOR_FEATURE_NAMES."""
    if diams_1:
        arr = np.array(diams_1, dtype=float)
        rec: dict = {
            "neighbor_mean_diameter":   float(arr.mean()),
            "neighbor_median_diameter": float(np.median(arr)),
            "neighbor_min_diameter":    float(arr.min()),
            "neighbor_max_diameter":    float(arr.max()),
            "neighbor_std_diameter":    float(arr.std()),
            "neighbor_count_known":     float(len(arr)),
        }
    else:
        rec = {
            "neighbor_mean_diameter":   global_mean,
            "neighbor_median_diameter": global_mean,
            "neighbor_min_diameter":    global_mean,
            "neighbor_max_diameter":    global_mean,
            "neighbor_std_diameter":    0.0,
            "neighbor_count_known":     0.0,
        }

    if diams_2:
        arr2 = np.array(diams_2, dtype=float)
        rec["hop2_mean_diameter"]   = float(arr2.mean())
        rec["hop2_median_diameter"] = float(np.median(arr2))
        rec["hop2_std_diameter"]    = float(arr2.std())
        rec["hop2_count_known"]     = float(len(arr2))
    else:
        rec["hop2_mean_diameter"]   = global_mean
        rec["hop2_median_diameter"] = global_mean
        rec["hop2_std_diameter"]    = 0.0
        rec["hop2_count_known"]     = 0.0
    return rec


# ---------------------------------------------------------------------------
# Pipeline chain detection (angle-based corridor grouping)
# ---------------------------------------------------------------------------

def _exit_bearing(gdf: gpd.GeoDataFrame, seg_idx, junction_str: str) -> float:
    """Bearing (degrees, 0 = North) leaving junction_str along segment seg_idx."""
    try:
        row  = gdf.loc[seg_idx]
        geom = row.geometry
        if geom is None or geom.is_empty:
            return 0.0
        coords = list(geom.coords) if hasattr(geom, "coords") else []
        if not coords and hasattr(geom, "geoms"):
            coords = [c for g2 in geom.geoms for c in g2.coords]
        if len(coords) < 2:
            return 0.0
        ns_str = str(row.get("node_start", "")) if pd.notna(row.get("node_start")) else ""
        if junction_str == ns_str:
            p1, p2 = coords[0], coords[1]     # exits towards the end
        else:
            p1, p2 = coords[-1], coords[-2]   # exits backwards from the end node
        dlat = p2[1] - p1[1]
        dlon = p2[0] - p1[0]
        return float(np.degrees(np.arctan2(dlon, dlat)))
    except Exception:
        return 0.0


def compute_pipeline_chains(
    gdf: gpd.GeoDataFrame,
    G: nx.Graph,
    angle_threshold_deg: float = 30.0,
) -> pd.DataFrame:
    """Identify corridors of co-directional, same-size pipelines.

    At each junction, if exactly 2 pipelines of the **same** size (L or M)
    connect, and the bearing deviation from 180° is < angle_threshold_deg,
    that junction is a 'pass-through'.  Connected groups of segments linked
    by pass-through junctions form a *chain*.

    Only L and M are considered; size classes are never mixed.
    Size L chains get full weight (1.0), size M chains get 0.5.
    S pipelines always get chain_id = -1 and weight = 0.0.

    Returns
    -------
    pd.DataFrame indexed like gdf with columns:
        chain_id             int  (-1 = not in any chain)
        chain_n_segments     float
        chain_total_len_km   float
        chain_is_endpoint    float (0 / 1)
        chain_pos_frac       float (0 = one end, 1 = other end)
        chain_straightness   float (end-to-end haversine / sum of lengths)
        chain_size_weight    float (1.0=L, 0.5=M, 0.0=not chained)
    """
    # Precompute junction → {size: [seg_indices]} from G
    # G nodes: segment indices (ints) ↔ junction strings
    lkm_map = {idx: float(v) for idx, v in
               (gdf["length_km"] if "length_km" in gdf.columns
                else pd.Series(0.0, index=gdf.index)).items()}

    chain_adj: dict = {}   # seg_idx → set of directly chained seg_idx

    for node in G.nodes():
        if not isinstance(node, str):
            continue   # only junction string nodes
        segs = [s for s in G.neighbors(node) if not isinstance(s, str)]
        if len(segs) < 2:
            continue
        # Group by size — no mixing
        by_size: dict[str, list] = {}
        for s in segs:
            try:
                sz = gdf.loc[s, "size"] if s in gdf.index else None
            except Exception:
                continue
            if sz in ("L", "M"):
                by_size.setdefault(str(sz), []).append(s)

        for sz, sz_segs in by_size.items():
            if len(sz_segs) != 2:
                # More than 2 same-size pipelines → not a simple pass-through
                continue
            s1, s2 = sz_segs
            b1 = _exit_bearing(gdf, s1, node)
            b2 = _exit_bearing(gdf, s2, node)
            diff = abs(b1 - b2) % 360.0
            deflection = abs(min(diff, 360.0 - diff) - 180.0)
            if deflection < angle_threshold_deg:
                chain_adj.setdefault(s1, set()).add(s2)
                chain_adj.setdefault(s2, set()).add(s1)

    # BFS to collect connected components in chain_adj → chains
    visited: set = set()
    chain_of: dict = {}   # seg_idx → chain_id (int)
    chains: list[list] = []

    for start in chain_adj:
        if start in visited:
            continue
        members: list = []
        queue = [start]
        while queue:
            cur = queue.pop()
            if cur in visited:
                continue
            visited.add(cur)
            members.append(cur)
            queue.extend(nb for nb in chain_adj.get(cur, set()) if nb not in visited)
        if len(members) > 1:
            cid = len(chains)
            chains.append(members)
            for m in members:
                chain_of[m] = cid

    # Compute per-chain features
    size_weight_map = {"L": 1.0, "M": 0.5}
    records: dict = {}

    for cid, members in enumerate(chains):
        member_set = set(members)
        total_len = sum(lkm_map.get(m, 0.0) for m in members)
        n = len(members)

        try:
            sz = gdf.loc[members[0], "size"]
            sw = size_weight_map.get(str(sz), 0.0)
        except Exception:
            sw = 0.0

        # Endpoints: segments with exactly 1 chain-neighbour
        endpoints = {m for m in members
                     if len(chain_adj.get(m, set()) & member_set) == 1}

        # Order chain as a path (BFS from one endpoint → the other)
        if endpoints:
            ep = next(iter(endpoints))
            ordered: list = []
            prev, cur = None, ep
            while cur is not None:
                ordered.append(cur)
                nxt = next(
                    (nb for nb in chain_adj.get(cur, set()) & member_set if nb != prev),
                    None,
                )
                prev, cur = cur, nxt
        else:
            ordered = members  # ring (rare edge case)

        # Chain straightness: end-to-end haversine / total arc length
        try:
            g0 = gdf.loc[ordered[0],  "geometry"]
            g1 = gdf.loc[ordered[-1], "geometry"]
            c0 = list(g0.coords) if hasattr(g0, "coords") else []
            c1 = list(g1.coords) if hasattr(g1, "coords") else []
            if c0 and c1:
                lat0, lon0 = c0[0][1],  c0[0][0]
                lat1, lon1 = c1[-1][1], c1[-1][0]
                chain_hav = _haversine_km(lat0, lon0, lat1, lon1)
                straightness = chain_hav / (total_len + 1e-9)
            else:
                straightness = 1.0
        except Exception:
            straightness = 1.0

        for pos, m in enumerate(ordered):
            is_ep    = 1.0 if m in endpoints else 0.0
            pos_frac = float(pos / (n - 1)) if n > 1 else 0.5
            records[m] = {
                "chain_id":           cid,
                "chain_n_segments":   float(n),
                "chain_total_len_km": total_len,
                "chain_is_endpoint":  is_ep,
                "chain_pos_frac":     pos_frac,
                "chain_straightness": min(straightness, 5.0),   # cap outliers
                "chain_size_weight":  sw,
            }

    # Build result DataFrame — defaults for non-chained segments
    default = {
        "chain_id":           -1,
        "chain_n_segments":   1.0,
        "chain_total_len_km": 0.0,
        "chain_is_endpoint":  1.0,
        "chain_pos_frac":     0.5,
        "chain_straightness": 1.0,
        "chain_size_weight":  0.0,
    }
    rows = [records.get(idx, dict(default)) for idx in gdf.index]
    return pd.DataFrame(rows, index=gdf.index)


# ---------------------------------------------------------------------------
# Parallel pipeline detection
# ---------------------------------------------------------------------------

def _hav_dist_vec(
    lat1: np.ndarray, lon1: np.ndarray,
    lat2: np.ndarray, lon2: np.ndarray,
) -> np.ndarray:
    """Vectorised haversine distance in km."""
    R = 6371.0
    phi1 = np.radians(lat1); phi2 = np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlam = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlam / 2) ** 2
    return 2.0 * R * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))


def compute_parallel_pipelines(
    gdf: gpd.GeoDataFrame,
    topo_df: pd.DataFrame,
    sizes: tuple[str, ...] = ("L", "M"),
    angle_threshold_deg: float = 10.0,
    length_ratio_min: float = 0.55,
    endpoint_dist_km: float = 10.0,
    endpoint_symm_ratio: float = 0.15,
    centroid_dist_km: float = 250.0,
    min_length_km: float = 5.0,
) -> pd.DataFrame:
    """Detect pipeline segments running parallel to each other.

    Two segments are classed as **parallel** when they share the same size
    class (no mixing) and all of the following hold:

    1. Both start nodes AND both end nodes are within ``endpoint_dist_km`` km
       of each other in the best orientation (forward or reverse).
       A mild symmetry guard (``endpoint_symm_ratio``) rejects exact shared-node
       serial pairs where one endpoint distance is ~0 and the other is large.
    2. The direct start→end bearing differs by < ``angle_threshold_deg``.
    3. Arc lengths are within a ratio of ``length_ratio_min``.
    4. Haversine (chord) lengths are within the same ratio.

    Only sizes in *sizes* are considered; S pipelines always get group_id=-1.
    Segments shorter than ``min_length_km`` are excluded.
    L groups get ``parallel_size_wt=1.0``, M groups get ``0.5``.

    Returns
    -------
    pd.DataFrame indexed like gdf with columns:
        parallel_group_id   int   (-1 = no parallel group)
        n_parallel          float (1.0 for ungrouped)
        parallel_size_wt    float (1.0=L, 0.5=M, 0.0=ungrouped)
    """
    required = {"start_latitude", "start_longitude", "end_latitude",
                "end_longitude", "haversine_km"}
    if not required.issubset(topo_df.columns):
        return pd.DataFrame(
            {"parallel_group_id": -1, "n_parallel": 1.0, "parallel_size_wt": 0.0},
            index=gdf.index,
        )

    size_wt_map = {"L": 1.0, "M": 0.5}

    # Union-Find helpers
    parent: dict = {}

    def _find(x: int) -> int:
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    def _union(x: int, y: int) -> None:
        px, py = _find(x), _find(y)
        if px != py:
            parent[px] = py

    group_of: dict = {}
    group_lists: list[list] = []
    group_sz: dict = {}

    for sz in sizes:
        mask = (gdf["size"] == sz) if "size" in gdf.columns else pd.Series(False, index=gdf.index)
        idx = np.array(gdf.index[mask].tolist())
        n = len(idx)
        if n < 2:
            continue

        td = topo_df.reindex(idx)

        lkm_all = (gdf.reindex(idx)["length_km"].fillna(0.0).to_numpy(dtype=float)
                   if "length_km" in gdf.columns else np.zeros(n))

        # Exclude very short segments
        long_mask = lkm_all >= min_length_km
        if long_mask.sum() < 2:
            continue
        idx     = idx[long_mask]
        td      = td.iloc[long_mask]
        n       = len(idx)
        lkm_all = lkm_all[long_mask]

        sl  = td["start_latitude"].fillna(0.0).to_numpy(dtype=float)
        slo = td["start_longitude"].fillna(0.0).to_numpy(dtype=float)
        el  = td["end_latitude"].fillna(0.0).to_numpy(dtype=float)
        elo = td["end_longitude"].fillna(0.0).to_numpy(dtype=float)
        lkm = lkm_all
        hav = td["haversine_km"].fillna(0.0).to_numpy(dtype=float)

        # Direct start→end bearing (normalised to 0–180°)
        dlat    = el - sl
        dlon    = elo - slo
        bearing = np.degrees(np.arctan2(dlon, dlat))

        # Centroid for coarse pre-filter
        clat = (sl + el) / 2.0
        clon = (slo + elo) / 2.0

        ii, jj = np.triu_indices(n, k=1)

        # 1. Centroid pre-filter
        cdist = _hav_dist_vec(clat[ii], clon[ii], clat[jj], clon[jj])
        pre   = cdist < centroid_dist_km
        if not pre.any():
            continue
        ii, jj = ii[pre], jj[pre]

        # 2. Bearing similarity
        bd = np.abs(bearing[ii] - bearing[jj]) % 180.0
        bd = np.minimum(bd, 180.0 - bd)
        ok = bd < angle_threshold_deg

        # 3. Endpoint proximity (best of forward / reverse orientation)
        #    Both start nodes AND both end nodes must be within endpoint_dist_km.
        #    Mild symmetry guard: min/max ratio > endpoint_symm_ratio catches
        #    exact shared-node serial pairs (one dist≈0, other large).
        d_ss = _hav_dist_vec(sl[ii], slo[ii], sl[jj], slo[jj])
        d_ee = _hav_dist_vec(el[ii], elo[ii], el[jj], elo[jj])
        d_se = _hav_dist_vec(sl[ii], slo[ii], el[jj], elo[jj])
        d_es = _hav_dist_vec(el[ii], elo[ii], sl[jj], slo[jj])

        fwd_max = np.maximum(d_ss, d_ee)
        rev_max = np.maximum(d_se, d_es)

        use_fwd  = fwd_max <= rev_max
        best_max = np.where(use_fwd, fwd_max, rev_max)
        best_d1  = np.where(use_fwd, d_ss, d_se)
        best_d2  = np.where(use_fwd, d_ee, d_es)

        ok &= best_max < endpoint_dist_km
        best_min = np.minimum(best_d1, best_d2)
        ok &= best_min / (best_max + 1e-3) > endpoint_symm_ratio

        # 4. Similar arc length
        lkm_min = np.minimum(lkm[ii], lkm[jj])
        lkm_max = np.maximum(lkm[ii], lkm[jj]) + 1e-9
        ok &= (lkm_min / lkm_max) > length_ratio_min

        # 5. Similar haversine (chord) length
        hav_min = np.minimum(hav[ii], hav[jj])
        hav_max = np.maximum(hav[ii], hav[jj]) + 1e-9
        ok &= (hav_min / hav_max) > length_ratio_min

        # Build union-find
        for i_seg in idx:
            parent.setdefault(int(i_seg), int(i_seg))
        for pi, pj in zip(idx[ii[ok]], idx[jj[ok]]):
            _union(int(pi), int(pj))

        # Collect connected components
        comps: dict = {}
        for i_seg in idx:
            root = _find(int(i_seg))
            comps.setdefault(root, []).append(int(i_seg))

        for members in comps.values():
            if len(members) < 2:
                continue
            gid = len(group_lists)
            group_lists.append(members)
            group_sz[gid] = sz
            for m in members:
                group_of[m] = gid

    # Build result DataFrame
    default = {"parallel_group_id": -1, "n_parallel": 1.0, "parallel_size_wt": 0.0}
    rows = []
    for idx_val in gdf.index:
        gid = group_of.get(int(idx_val), -1)
        if gid >= 0:
            rows.append({
                "parallel_group_id": gid,
                "n_parallel":        float(len(group_lists[gid])),
                "parallel_size_wt":  size_wt_map.get(group_sz.get(gid, ""), 0.0),
            })
        else:
            rows.append(dict(default))
    return pd.DataFrame(rows, index=gdf.index)


class FeatureBuilder:
    """Builds all feature sets, ensuring leakage-free diameter aggregations.

    Usage (per split):
        fb = FeatureBuilder(train_gdf, test_gdf, topology_df, G)
        X_tr_basic, X_te_basic = fb.basic_features()
        X_tr_eng,   X_te_eng   = fb.engineered_features()
    """

    def __init__(
        self,
        train_gdf: gpd.GeoDataFrame,
        test_gdf:  gpd.GeoDataFrame,
        topology_df: pd.DataFrame,
        G: nx.Graph,
        chain_df: pd.DataFrame | None = None,
        parallel_df: pd.DataFrame | None = None,
    ) -> None:
        self.train = train_gdf
        self.test  = test_gdf
        self.topo  = topology_df
        self.G     = G
        self.chain_df    = chain_df    if chain_df    is not None else pd.DataFrame(index=pd.concat([train_gdf, test_gdf]).index)
        self.parallel_df = parallel_df if parallel_df is not None else pd.DataFrame(index=pd.concat([train_gdf, test_gdf]).index)

        self.global_mean   = float(train_gdf["diameter_mm"].mean())
        self.global_median = float(train_gdf["diameter_mm"].median())

        # Fit label encoders on train (unknown test values → MISSING_TOKEN)
        self._le_cache: dict[str, LabelEncoder] = {}
        self._fit_encoders()

        # Train-only diameter aggregations
        self._country_agg  = self._compute_country_agg()
        self._size_agg     = self._compute_size_agg()
        self._nuts3_agg    = self._compute_nuts3_agg()

        # Train-only length context (z-score / ratio features)
        self._country_len_agg = self._compute_country_len_agg()
        self._size_len_agg    = self._compute_size_len_agg()

        # Train-only chain diameter aggregations (mean/median/std per chain_id)
        self._chain_diam_agg    = self._compute_chain_diam_agg()

        # Train-only parallel-group diameter aggregations
        self._parallel_diam_agg = self._compute_parallel_diam_agg()

        # Segment → diameter map (train only; used for leakage-free neighbor features)
        self.train_seg_diam_map = _build_seg_diam_map(train_gdf)

    # ------------------------------------------------------------------ #
    #  Encoder fitting                                                     #
    # ------------------------------------------------------------------ #

    def _fit_encoders(self) -> None:
        for col in ("size", "country_start", "country_end",
                    "nuts3_start", "nuts3_end"):
            if col in self.train.columns:
                vals = pd.concat([
                    _fill(self.train[col]),
                    _fill(self.test[col]) if col in self.test.columns else pd.Series(dtype=str),
                    pd.Series([MISSING_TOKEN]),
                ])
                le = LabelEncoder().fit(vals.unique())
                self._le_cache[col] = le

    def _le(self, df: gpd.GeoDataFrame, col: str) -> np.ndarray:
        if col not in self._le_cache or col not in df.columns:
            return np.zeros(len(df), dtype=float)
        return _safe_le_transform(self._le_cache[col], df[col])

    # ------------------------------------------------------------------ #
    #  Train-only diameter aggregations                                    #
    # ------------------------------------------------------------------ #

    def _compute_country_agg(self) -> pd.DataFrame:
        if "country_start" not in self.train.columns:
            return pd.DataFrame()
        return self.train.groupby("country_start")["diameter_mm"].agg(["mean", "median"])

    def _compute_size_agg(self) -> pd.DataFrame:
        if "size" not in self.train.columns:
            return pd.DataFrame()
        return self.train.groupby("size")["diameter_mm"].agg(["mean", "median"])

    def _compute_nuts3_agg(self) -> dict[str, pd.DataFrame]:
        agg: dict[str, pd.DataFrame] = {}
        for col in ("nuts3_start", "nuts3_end"):
            if col in self.train.columns:
                agg[col] = self.train.groupby(col)["diameter_mm"].agg(["mean", "median"])
        return agg

    def _compute_country_len_agg(self) -> pd.DataFrame:
        """Mean/std of length_km per country_start (train only) — for z-score context."""
        if "country_start" not in self.train.columns or "length_km" not in self.train.columns:
            return pd.DataFrame()
        return self.train.groupby("country_start")["length_km"].agg(["mean", "std", "median"]).fillna(0.0)

    def _compute_size_len_agg(self) -> pd.DataFrame:
        """Mean/std of length_km per size (train only) — for z-score context."""
        if "size" not in self.train.columns or "length_km" not in self.train.columns:
            return pd.DataFrame()
        return self.train.groupby("size")["length_km"].agg(["mean", "std", "median"]).fillna(0.0)

    def _compute_chain_diam_agg(self) -> pd.DataFrame:
        """Mean/median/std of diameter_mm per chain_id (train only, chain_id >= 0)."""
        if self.chain_df.empty or "chain_id" not in self.chain_df.columns:
            return pd.DataFrame()
        # Join chain_id onto training indices
        train_chain_ids = self.chain_df.reindex(self.train.index)["chain_id"]
        tmp = self.train.copy()
        tmp["_chain_id"] = train_chain_ids.values
        chained = tmp[tmp["_chain_id"] >= 0]
        if chained.empty:
            return pd.DataFrame()
        return chained.groupby("_chain_id")["diameter_mm"].agg(["mean", "median", "std"]).fillna(0.0)

    def _compute_parallel_diam_agg(self) -> pd.DataFrame:
        """Mean/median/std of diameter_mm per parallel_group_id (train only)."""
        if self.parallel_df.empty or "parallel_group_id" not in self.parallel_df.columns:
            return pd.DataFrame()
        train_gids = self.parallel_df.reindex(self.train.index)["parallel_group_id"]
        tmp = self.train.copy()
        tmp["_pgid"] = train_gids.values
        grouped = tmp[tmp["_pgid"] >= 0]
        if grouped.empty:
            return pd.DataFrame()
        return grouped.groupby("_pgid")["diameter_mm"].agg(["mean", "median", "std"]).fillna(0.0)

    # ------------------------------------------------------------------ #
    #  Feature group builders                                              #
    # ------------------------------------------------------------------ #

    def _basic_array(self, df: gpd.GeoDataFrame) -> np.ndarray:
        parts: list[np.ndarray] = []

        # Numeric basics
        for col in ("length_km",):
            parts.append(_to_float(df[col] if col in df.columns else pd.Series([0.0] * len(df))).reshape(-1, 1))

        # Size as independent indicators. Ordinal/min/max variants encode the
        # same information redundantly and are unnecessary for ExtraTrees.
        sz = _fill(df["size"] if "size" in df.columns else pd.Series(["M"] * len(df)))
        parts.append((sz == "S").to_numpy(dtype=float).reshape(-1, 1))
        parts.append((sz == "M").to_numpy(dtype=float).reshape(-1, 1))
        parts.append((sz == "L").to_numpy(dtype=float).reshape(-1, 1))

        # Country (label encoded)
        parts.append(self._le(df, "country_start").reshape(-1, 1))
        parts.append(self._le(df, "country_end").reshape(-1, 1))

        return np.hstack(parts)

    def _engineered_array(self, df: gpd.GeoDataFrame) -> np.ndarray:
        parts: list[np.ndarray] = []

        # Geometry features from precomputed topology
        topo_cols = [
            "coordinate_count", "calculated_length_km", "longitude_range", "latitude_range",
            "start_longitude", "start_latitude", "end_longitude", "end_latitude",
            "center_longitude", "center_latitude", "direction_lon", "direction_lat",
            "route_complexity", "haversine_km", "avg_bearing_change", "max_bearing_change",
        ]
        for col in topo_cols:
            if col in self.topo.columns:
                vals = self.topo.loc[df.index, col].fillna(0.0).to_numpy(dtype=float)
            else:
                vals = np.zeros(len(df), dtype=float)
            parts.append(vals.reshape(-1, 1))

        # Network topology — degree (raw + log + asymmetry) + clustering + PageRank + component
        net_cols = [
            "start_degree", "end_degree", "avg_degree", "max_degree", "min_degree",
            "degree_asymmetry", "degree_ratio",
            "start_clustering", "end_clustering", "avg_clustering",
            "start_pagerank", "end_pagerank", "avg_pagerank", "max_pagerank",
            "component_size",
        ]
        for col in net_cols:
            if col in self.topo.columns:
                vals = self.topo.loc[df.index, col].fillna(0.0).to_numpy(dtype=float)
            else:
                vals = np.zeros(len(df), dtype=float)
            parts.append(vals.reshape(-1, 1))

        # Derived geographic/structural flags
        if "country_start" in df.columns and "country_end" in df.columns:
            cs = _fill(df["country_start"])
            ce = _fill(df["country_end"])
            parts.append((cs != ce).to_numpy(dtype=float).reshape(-1, 1))   # cross-border
        else:
            parts.append(np.zeros((len(df), 1), dtype=float))

        if "nuts3_start" in df.columns and "nuts3_end" in df.columns:
            n3s = _fill(df["nuts3_start"])
            n3e = _fill(df["nuts3_end"])
            parts.append((n3s == n3e).to_numpy(dtype=float).reshape(-1, 1))  # same nuts3
        else:
            parts.append(np.zeros((len(df), 1), dtype=float))

        # Country-level diameter stats (train-only, start + end)
        for ccol in ("country_start", "country_end"):
            if not self._country_agg.empty and ccol in df.columns:
                cc = _fill(df[ccol])
                parts.append(cc.map(
                    lambda c: self._country_agg["mean"].get(c, self.global_mean)
                ).to_numpy(dtype=float).reshape(-1, 1))
                parts.append(cc.map(
                    lambda c: self._country_agg["median"].get(c, self.global_median)
                ).to_numpy(dtype=float).reshape(-1, 1))
            else:
                parts.append(np.full((len(df), 2), self.global_mean, dtype=float))

        # Size-level diameter stats (train-only)
        if not self._size_agg.empty and "size" in df.columns:
            sz_f = _fill(df["size"])
            parts.append(sz_f.map(
                lambda s: self._size_agg["mean"].get(s, self.global_mean)
            ).to_numpy(dtype=float).reshape(-1, 1))
            parts.append(sz_f.map(
                lambda s: self._size_agg["median"].get(s, self.global_median)
            ).to_numpy(dtype=float).reshape(-1, 1))
        else:
            parts.append(np.full((len(df), 2), self.global_mean, dtype=float))

        # Length context features (train-only): deviations and ratios versus
        # country/size distributions. The monotonic log transform of length is
        # redundant for trees and is intentionally omitted.
        lkm = _to_float(df["length_km"] if "length_km" in df.columns else pd.Series([0.0] * len(df)))

        if not self._country_len_agg.empty and "country_start" in df.columns:
            cs = _fill(df["country_start"])
            c_mean = cs.map(lambda c: self._country_len_agg["mean"].get(c, lkm.mean()))
            c_std  = cs.map(lambda c: max(self._country_len_agg["std"].get(c, 1.0), 1.0))
            c_med  = cs.map(lambda c: self._country_len_agg["median"].get(c, lkm.mean()))
            parts.append(((lkm - c_mean.to_numpy(dtype=float)) / c_std.to_numpy(dtype=float)).reshape(-1, 1))
            parts.append((lkm / (c_med.to_numpy(dtype=float) + 1e-9)).reshape(-1, 1))
        else:
            parts.append(np.zeros((len(df), 2), dtype=float))

        if not self._size_len_agg.empty and "size" in df.columns:
            sz_f  = _fill(df["size"])
            s_mean = sz_f.map(lambda s: self._size_len_agg["mean"].get(s, lkm.mean()))
            s_std  = sz_f.map(lambda s: max(self._size_len_agg["std"].get(s, 1.0), 1.0))
            parts.append(((lkm - s_mean.to_numpy(dtype=float)) / s_std.to_numpy(dtype=float)).reshape(-1, 1))
        else:
            parts.append(np.zeros((len(df), 1), dtype=float))

        # Neighbor diameter features 1-hop + 2-hop (train-only seg_diam_map)
        nbr_df = compute_neighbor_diameter_features(
            df, self.G, self.train_seg_diam_map, self.global_mean
        )
        parts.append(nbr_df.to_numpy(dtype=float))

        # nuts3-level diameter stats + label encoding (train-only, start + end)
        nuts3_means: list[float] = []
        for col in ("nuts3_start", "nuts3_end"):
            parts.append(self._le(df, col).reshape(-1, 1))
            if col in self._nuts3_agg and col in df.columns:
                n3 = _fill(df[col])
                agg = self._nuts3_agg[col]
                n3_mean = n3.map(lambda v: agg["mean"].get(v, self.global_mean)).to_numpy(dtype=float)
                n3_med  = n3.map(lambda v: agg["median"].get(v, self.global_median)).to_numpy(dtype=float)
                parts.append(n3_mean.reshape(-1, 1))
                parts.append(n3_med.reshape(-1, 1))
                nuts3_means.append(n3_mean)
            else:
                parts.append(np.full((len(df), 2), self.global_mean, dtype=float))
                nuts3_means.append(np.full(len(df), self.global_mean, dtype=float))

        # Combined nuts3 mean (average of start + end nuts3 diameter means)
        if nuts3_means:
            parts.append(np.mean(np.column_stack(nuts3_means), axis=1).reshape(-1, 1))
        else:
            parts.append(np.full((len(df), 1), self.global_mean, dtype=float))

        # Missingness flags for nuts3
        for col in ("nuts3_start", "nuts3_end"):
            if col in df.columns:
                flag = _has(df[col]).reshape(-1, 1)
            else:
                flag = np.zeros((len(df), 1), dtype=float)
            parts.append(flag)

        # Chain features (angle-based corridor grouping, L=full / M=half weight)
        if not self.chain_df.empty and "chain_n_segments" in self.chain_df.columns:
            ch = self.chain_df.reindex(df.index).fillna({
                "chain_id":           -1,
                "chain_n_segments":   1.0,
                "chain_total_len_km": 0.0,
                "chain_is_endpoint":  1.0,
                "chain_pos_frac":     0.5,
                "chain_straightness": 1.0,
                "chain_size_weight":  0.0,
            })
            sw = ch["chain_size_weight"].to_numpy(dtype=float)

            # Raw chain structural features, scaled by size_weight
            for col in ("chain_n_segments", "chain_total_len_km",
                        "chain_is_endpoint", "chain_pos_frac", "chain_straightness"):
                raw = ch[col].to_numpy(dtype=float)
                parts.append((raw * sw).reshape(-1, 1))

            parts.append(sw.reshape(-1, 1))  # size weight itself as feature

            # Train-only chain diameter stats (mean/median/std within the corridor)
            if not self._chain_diam_agg.empty:
                chain_ids = ch["chain_id"].to_numpy(dtype=float).astype(int)
                for stat in ("mean", "median", "std"):
                    vals = np.array([
                        self._chain_diam_agg[stat].get(cid, self.global_mean)
                        if cid >= 0 else self.global_mean
                        for cid in chain_ids
                    ], dtype=float)
                    parts.append((vals * sw).reshape(-1, 1))
            else:
                parts.append(np.zeros((len(df), 3), dtype=float))
        else:
            parts.append(np.zeros((len(df), 9), dtype=float))

        # Parallel pipeline features (L=full / M=half weight, no size mixing)
        if not self.parallel_df.empty and "parallel_group_id" in self.parallel_df.columns:
            pf = self.parallel_df.reindex(df.index).fillna({
                "parallel_group_id": -1.0,
                "n_parallel":         1.0,
                "parallel_size_wt":   0.0,
            })
            psw   = pf["parallel_size_wt"].to_numpy(dtype=float)
            n_par = pf["n_parallel"].to_numpy(dtype=float)
            parts.append((n_par * psw).reshape(-1, 1))
            parts.append(psw.reshape(-1, 1))

            if not self._parallel_diam_agg.empty:
                pgids = pf["parallel_group_id"].to_numpy(dtype=float).astype(int)
                for stat in ("mean", "median", "std"):
                    vals = np.array([
                        self._parallel_diam_agg[stat].get(gid, self.global_mean)
                        if gid >= 0 else self.global_mean
                        for gid in pgids
                    ], dtype=float)
                    parts.append((vals * psw).reshape(-1, 1))
            else:
                parts.append(np.zeros((len(df), 3), dtype=float))
        else:
            parts.append(np.zeros((len(df), 5), dtype=float))

        return np.hstack(parts)

    # ------------------------------------------------------------------ #
    #  Public API                                                          #
    # ------------------------------------------------------------------ #

    def basic_features(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (X_train_basic, X_test_basic) — no diameter-based info."""
        X_tr = np.nan_to_num(self._basic_array(self.train), nan=0.0)
        X_te = np.nan_to_num(self._basic_array(self.test),  nan=0.0)
        return X_tr, X_te

    def engineered_features(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (X_train_eng, X_test_eng) — basic + all engineered features."""
        b_tr, b_te = self.basic_features()
        e_tr = np.nan_to_num(self._engineered_array(self.train), nan=0.0)
        e_te = np.nan_to_num(self._engineered_array(self.test),  nan=0.0)
        X_tr = np.hstack([b_tr, e_tr])
        X_te = np.hstack([b_te, e_te])
        return X_tr, X_te

    # ------------------------------------------------------------------ #
    #  Neighbour-information masking                                       #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _hide_groups(agg: pd.DataFrame) -> pd.DataFrame:
        """Return a group aggregation without any group, but still non-empty.

        A non-empty table makes ``_engineered_array`` use the same fallback
        as for a corridor/parallel group without known diameters (global
        mean), rather than the all-zero branch of a missing table.
        """
        if agg.empty:
            return agg
        return agg.iloc[:0].reindex([-999])

    def masked_engineered_features(
        self, df: gpd.GeoDataFrame, level: int
    ) -> np.ndarray:
        """Engineered features of ``df`` with neighbour information hidden.

        Levels (each includes the previous ones):
          1  diameters of 1-hop neighbours hidden
          2  diameters of 2-hop neighbours hidden
          3  corridor and parallel-group diameter statistics hidden

        Masking is applied per row: each pipeline loses the diameters of its
        own neighbours, corridor, and parallel group. Country, size, and
        NUTS-3 statistics are kept.
        """
        if level <= 0:
            b = np.nan_to_num(self._basic_array(df), nan=0.0)
            e = np.nan_to_num(self._engineered_array(df), nan=0.0)
            return np.hstack([b, e])

        cache_key = (id(df), len(df), level)
        cache = self.__dict__.setdefault("_masked_cache", {})
        if cache_key in cache:
            return cache[cache_key]

        saved = self._chain_diam_agg, self._parallel_diam_agg
        if level >= 3:
            self._chain_diam_agg = self._hide_groups(saved[0])
            self._parallel_diam_agg = self._hide_groups(saved[1])
        try:
            b = np.nan_to_num(self._basic_array(df), nan=0.0)
            e = np.nan_to_num(self._engineered_array(df), nan=0.0)
        finally:
            self._chain_diam_agg, self._parallel_diam_agg = saved
        X = np.hstack([b, e])

        names = self.engineered_feature_names()
        columns = [names.index(name) for name in NEIGHBOR_FEATURE_NAMES]
        diam_map = self.train_seg_diam_map
        for row_pos, (idx, row) in enumerate(df.iterrows()):
            hop1, hop2 = _neighbor_segments(self.G, idx, row)
            hidden = hop1 if level == 1 else (hop1 | hop2)
            stats = _neighbor_diameter_stats(
                [diam_map[s] for s in hop1 if s in diam_map and s not in hidden],
                [diam_map[s] for s in hop2 if s in diam_map and s not in hidden],
                self.global_mean,
            )
            X[row_pos, columns] = [stats[name] for name in NEIGHBOR_FEATURE_NAMES]
        cache[cache_key] = X
        return X

    def information_levels(self, df: gpd.GeoDataFrame) -> pd.Series:
        """Classify pipelines by the nearest available known diameter.

        0 known 1-hop neighbour, 1 known 2-hop neighbour only, 2 known
        corridor or parallel-group diameter only, 3 none of these. Known
        diameters are those of the training rows of this builder.
        """
        diam_map = self.train_seg_diam_map
        chain_ids = (
            self.chain_df.reindex(df.index)["chain_id"].fillna(-1).astype(int)
            if "chain_id" in self.chain_df.columns
            else pd.Series(-1, index=df.index)
        )
        group_ids = (
            self.parallel_df.reindex(df.index)["parallel_group_id"].fillna(-1).astype(int)
            if "parallel_group_id" in self.parallel_df.columns
            else pd.Series(-1, index=df.index)
        )
        known_chains = set(self._chain_diam_agg.index) if not self._chain_diam_agg.empty else set()
        known_groups = set(self._parallel_diam_agg.index) if not self._parallel_diam_agg.empty else set()

        levels = []
        for idx, row in df.iterrows():
            hop1, hop2 = _neighbor_segments(self.G, idx, row)
            if any(s in diam_map for s in hop1):
                levels.append(0)
            elif any(s in diam_map for s in hop2):
                levels.append(1)
            elif (chain_ids[idx] >= 0 and chain_ids[idx] in known_chains) or (
                group_ids[idx] >= 0 and group_ids[idx] in known_groups
            ):
                levels.append(2)
            else:
                levels.append(3)
        return pd.Series(levels, index=df.index, name="information_level")

    def engineered_feature_names(self) -> list[str]:
        """Names in the exact column order returned by engineered_features()."""
        basic = ["length_km", "size_S", "size_M", "size_L",
                 "country_start_encoded", "country_end_encoded"]
        topology = [
            "coordinate_count", "calculated_length_km", "longitude_range",
            "latitude_range", "start_longitude", "start_latitude",
            "end_longitude", "end_latitude", "center_longitude",
            "center_latitude", "direction_lon", "direction_lat",
            "route_complexity", "haversine_km", "avg_bearing_change",
            "max_bearing_change",
        ]
        network = [
            "start_degree", "end_degree", "avg_degree", "max_degree",
            "min_degree", "degree_asymmetry", "degree_ratio",
            "start_clustering", "end_clustering", "avg_clustering",
            "start_pagerank", "end_pagerank", "avg_pagerank",
            "max_pagerank", "component_size",
        ]
        context = [
            "cross_border", "same_nuts3",
            "country_start_diameter_mean", "country_start_diameter_median",
            "country_end_diameter_mean", "country_end_diameter_median",
            "size_diameter_mean", "size_diameter_median",
            "length_country_zscore", "length_country_median_ratio",
            "length_size_zscore",
        ]
        neighbors = [
            "neighbor_mean_diameter", "neighbor_median_diameter",
            "neighbor_min_diameter", "neighbor_max_diameter",
            "neighbor_std_diameter", "neighbor_count_known",
            "hop2_mean_diameter", "hop2_median_diameter",
            "hop2_std_diameter", "hop2_count_known",
        ]
        nuts = [
            "nuts3_start_encoded", "nuts3_start_diameter_mean",
            "nuts3_start_diameter_median", "nuts3_end_encoded",
            "nuts3_end_diameter_mean", "nuts3_end_diameter_median",
            "nuts3_combined_diameter_mean", "nuts3_start_present",
            "nuts3_end_present",
        ]
        chain = [
            "chain_n_segments_weighted", "chain_total_len_km_weighted",
            "chain_is_endpoint_weighted", "chain_pos_frac_weighted",
            "chain_straightness_weighted", "chain_size_weight",
            "chain_diameter_mean_weighted", "chain_diameter_median_weighted",
            "chain_diameter_std_weighted",
        ]
        parallel = [
            "parallel_count_weighted", "parallel_size_weight",
            "parallel_diameter_mean_weighted",
            "parallel_diameter_median_weighted",
            "parallel_diameter_std_weighted",
        ]
        return basic + topology + network + context + neighbors + nuts + chain + parallel

