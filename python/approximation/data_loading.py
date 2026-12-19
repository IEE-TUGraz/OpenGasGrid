# =============================================================================
# OpenGasGrid RESEARCH SOFTWARE - MODULE INFORMATION
# File: data_loading.py
# Module role: GeoJSON loading, schema normalization, and training-data preparation.
# Top-level functions: _normalise_columns, load_geojson, _format_diameter_classes,
#                      load_allowed_diameters, snap_known_diameters_to_allowed, load_geojson_full,
#                      summarise_dataset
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
"""data_loading.py — Load and preprocess pipeline GeoJSON data."""
from __future__ import annotations

import warnings
from pathlib import Path
import re
import sys

import geopandas as gpd
import numpy as np
import pandas as pd

try:
    from python.geojson_io import install_geopandas_geojson_io
except ModuleNotFoundError:
    # ``main.py`` is also launched directly with its working directory set to
    # python/approximation, in which case the repository root is not on sys.path.
    python_dir = str(Path(__file__).resolve().parents[1])
    if python_dir not in sys.path:
        sys.path.insert(0, python_dir)
    from geojson_io import install_geopandas_geojson_io

install_geopandas_geojson_io()


# ---------------------------------------------------------------------------
# Column name normalisation map
# ---------------------------------------------------------------------------
_COL_MAP: dict[str, str] = {
    "diameter_mm":    "diameter_mm",
    "Diameter_mm":    "diameter_mm",
    "Diameter_MM":    "diameter_mm",
    "DIAMETER_MM":    "diameter_mm",
    "diameter":       "diameter_mm",
    "size":           "size",
    "Size":           "size",
    "SIZE":           "size",
    "Country_Start":  "country_start",
    "Country_start":  "country_start",
    "COUNTRY_START":  "country_start",
    "Country_End":    "country_end",
    "Country_end":    "country_end",
    "COUNTRY_END":    "country_end",
    "bidirectional":  "bidirectional_perc",
    "Length_km":      "length_km",
    "Length_Km":      "length_km",
    "LENGTH_KM":      "length_km",
    "length":         "length_km",
}


def _normalise_columns(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Rename columns according to normalisation map."""
    diameter_columns = [
        column
        for column in (
            "diameter_mm",
            "Diameter_mm",
            "Diameter_MM",
            "DIAMETER_MM",
            "Diameter",
            "diameter",
        )
        if column in gdf.columns
    ]
    diameter_values = None
    for column in diameter_columns:
        values = pd.to_numeric(gdf[column], errors="coerce")
        diameter_values = (
            values
            if diameter_values is None
            else diameter_values.combine_first(values)
        )
    rename = {
        column: _COL_MAP[column]
        for column in gdf.columns
        if column in _COL_MAP and column not in diameter_columns
    }
    out = gdf.drop(columns=diameter_columns).rename(columns=rename)
    for internal, aliases in (
        (
            "pressure_bar",
            ("pressure_upper", "pressure_bar", "Pressure_bar", "Pressure_Bar", "PRESSURE_BAR", "Pressure"),
        ),
        (
            "pressure_min_bar",
            ("pressure_lower", "pressure_min_bar", "Pressure_min_bar", "Pressure_min", "pressure_min"),
        ),
    ):
        candidates = [column for column in aliases if column in out.columns]
        if candidates:
            values = pd.to_numeric(out[candidates[0]], errors="coerce")
            for column in candidates[1:]:
                values = values.combine_first(
                    pd.to_numeric(out[column], errors="coerce")
                )
            out = out.drop(columns=candidates)
            out[internal] = values
    if diameter_values is not None:
        out["diameter_mm"] = diameter_values
    if "diameter_raw" in out.columns:
        raw_diameter = pd.to_numeric(out["diameter_raw"], errors="coerce")
        if "diameter_mm" in out.columns:
            out["diameter_mm"] = pd.to_numeric(
                out["diameter_mm"], errors="coerce"
            ).combine_first(raw_diameter)
        else:
            out["diameter_mm"] = raw_diameter
    return out


def _read_network_layers(path: Path) -> gpd.GeoDataFrame:
    """Load the combined pipeline network topology."""
    pipelines = gpd.read_file(path)
    return _collapse_infrastructure_nodes_for_topology(pipelines, path.parent)


def _collapse_infrastructure_nodes_for_topology(
    network: gpd.GeoDataFrame,
    layer_dir: Path,
) -> gpd.GeoDataFrame:
    """Temporarily merge hydraulically connected infrastructure nodes for FE.

    Node compressors contact all of their ports. Loop compressors contact
    only the two ports belonging to the same pipeline (A-B, C-D, E-F, ...).
    """
    parent: dict[str, str] = {}

    def find(node: str) -> str:
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(first: str, second: str) -> None:
        root_first, root_second = find(first), find(second)
        if root_first != root_second:
            # Lexical choice makes the canonical topology stable across runs.
            keep, replace = sorted((root_first, root_second))
            parent[replace] = keep

    compressor_types: dict[str, str] = {}
    compressors_path = layer_dir / "compressorstations.geojson"
    if compressors_path.exists():
        compressors = gpd.read_file(compressors_path)
        for _, row in compressors.iterrows():
            compressor_id = row.get("id")
            if pd.notna(compressor_id):
                # Final layers call it station_type; topology files compressor_type.
                station_type = next(
                    (
                        row.get(column) for column in ("station_type", "compressor_type")
                        if column in row.index and pd.notna(row.get(column))
                    ),
                    "",
                )
                compressor_types[str(compressor_id)] = str(station_type).strip().lower()

    compressorline_path = layer_dir / "compressorlines.geojson"
    if compressorline_path.exists():
        compressorlines = gpd.read_file(compressorline_path)
        ports_by_compressor: dict[str, set[str]] = {}
        compressor_ids = set(compressor_types)
        for _, row in compressorlines.iterrows():
            start, end = row.get("node_start"), row.get("node_end")
            if pd.isna(start) or pd.isna(end):
                continue
            start, end = str(start), str(end)
            if start in compressor_ids and end not in compressor_ids:
                ports_by_compressor.setdefault(start, set()).add(end)
            elif end in compressor_ids and start not in compressor_ids:
                ports_by_compressor.setdefault(end, set()).add(start)

        def port_order(port_id: str) -> tuple[int, str]:
            suffix_match = re.search(r"_([A-Z]+)$", port_id.upper())
            if not suffix_match:
                return (10**9, port_id)
            value = 0
            for character in suffix_match.group(1):
                value = value * 26 + ord(character) - ord("A") + 1
            return (value, port_id)

        for compressor_id, ports in ports_by_compressor.items():
            ordered_ports = sorted(ports, key=port_order)
            if compressor_types.get(compressor_id) == "loop":
                if len(ordered_ports) % 2:
                    warnings.warn(
                        f"Loop compressor {compressor_id} has an odd number "
                        f"of ports ({len(ordered_ports)}); its last port remains isolated.",
                        stacklevel=2,
                    )
                for offset in range(0, len(ordered_ports) - 1, 2):
                    union(ordered_ports[offset], ordered_ports[offset + 1])
            else:
                for port_id in ordered_ports:
                    union(compressor_id, port_id)

    for filename in ("shortpipes.geojson", "controlvalves.geojson"):
        infrastructure_path = layer_dir / filename
        if not infrastructure_path.exists():
            continue
        infrastructure = gpd.read_file(infrastructure_path)
        for _, row in infrastructure.iterrows():
            start, end = row.get("node_start"), row.get("node_end")
            if pd.notna(start) and pd.notna(end) and str(start) and str(end):
                union(str(start), str(end))

    if not parent or "node_start" not in network.columns or "node_end" not in network.columns:
        return network
    out = network.copy()
    out["_original_node_start"] = out["node_start"]
    out["_original_node_end"] = out["node_end"]
    for column in ("node_start", "node_end"):
        out[column] = out[column].map(
            lambda value: find(str(value)) if pd.notna(value) and str(value) in parent else value
        )
    return out


def load_geojson(path: Path | str) -> gpd.GeoDataFrame:
    """Load pipeline GeoJSON, normalise columns, filter invalid diameters.

    Returns a GeoDataFrame with a clean ``diameter_mm`` column and reset index.
    Optional columns are left as-is if absent.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    gdf = _read_network_layers(path)
    gdf = _normalise_columns(gdf)

    # Ensure diameter_mm present
    if "diameter_mm" not in gdf.columns:
        raise ValueError(
            "No 'diameter_mm' column found after normalisation. "
            f"Available columns: {list(gdf.columns)}"
        )

    # Coerce numerics
    gdf["diameter_mm"] = pd.to_numeric(gdf["diameter_mm"], errors="coerce")
    for col in ("length_km", "pressure_bar", "bidirectional_perc", "year_start", "year_end"):
        if col in gdf.columns:
            gdf[col] = pd.to_numeric(gdf[col], errors="coerce")

    # Filter valid diameters
    n_before = len(gdf)
    gdf = gdf[gdf["diameter_mm"].notna() & (gdf["diameter_mm"] > 0)].copy()
    n_after = len(gdf)
    if n_before > n_after:
        warnings.warn(
            f"Removed {n_before - n_after} rows with invalid diameter_mm "
            f"({n_after} remain).",
            stacklevel=2,
        )

    gdf = gdf.reset_index(drop=True)
    return gdf


def _format_diameter_classes(diameters: np.ndarray) -> list[int | float]:
    """Format diameter classes for readable console output."""
    formatted: list[int | float] = []
    for diameter in diameters:
        value = float(diameter)
        formatted.append(int(value) if value.is_integer() else value)
    return formatted


def load_allowed_diameters(path: Path | str, train_diameters: np.ndarray | None = None) -> np.ndarray:
    """Load the exclusive allowed diameter classes from Excel."""
    path = Path(path)
    if path.exists():
        try:
            df = pd.read_excel(path, header=None)
            diams = pd.to_numeric(df.values.ravel(), errors="coerce")
            diams = diams[~np.isnan(diams)].astype(float)
            diams = np.sort(np.unique(diams[diams > 0]))
            if len(diams) > 0:
                if train_diameters is not None:
                    train_values = pd.to_numeric(
                        np.asarray(train_diameters).ravel(), errors="coerce"
                    )
                    train_values = train_values[~np.isnan(train_values)].astype(float)
                    off_grid = np.setdiff1d(np.unique(train_values[train_values > 0]), diams)
                    if len(off_grid) > 0:
                        warnings.warn(
                            "Training diameters contain values outside candidate_diameters.xlsx; "
                            "they are mapped to the nearest Excel DN class for classification. "
                            f"Off-grid examples: {_format_diameter_classes(off_grid[:10])}",
                            stacklevel=2,
                        )
                return diams
        except Exception as exc:
            warnings.warn(f"Could not read allowed diameters from {path}: {exc}", stacklevel=2)

    raise FileNotFoundError(
        f"Allowed diameter class file is required for DN classification: {path}"
    )


def snap_known_diameters_to_allowed(
    gdf: gpd.GeoDataFrame,
    allowed_diameters: np.ndarray,
) -> gpd.GeoDataFrame:
    """Snap known diameters and keep their size class consistent with the DN."""
    if "diameter_mm" not in gdf.columns or len(allowed_diameters) == 0:
        return gdf

    out = gdf.copy()
    raw = pd.to_numeric(out["diameter_mm"], errors="coerce")
    if "diameter_raw" not in out.columns:
        out["diameter_raw"] = raw
    else:
        out["diameter_raw"] = pd.to_numeric(
            out["diameter_raw"], errors="coerce"
        ).combine_first(raw)

    mask = raw.notna() & (raw > 0)
    if mask.any():
        values = raw.loc[mask].to_numpy(dtype=float)
        nearest_idx = np.abs(values[:, None] - allowed_diameters[None, :]).argmin(axis=1)
        snapped = allowed_diameters[nearest_idx]
        out.loc[mask, "diameter_mm"] = snapped
        if "size" in out.columns:
            out.loc[mask, "size"] = np.select(
                [snapped < 600.0, snapped < 900.0],
                ["S", "M"],
                default="L",
            )

    if "diameter_known" in out.columns:
        out["diameter_known"] = raw.notna() & (raw > 0)
    return out


def load_geojson_full(path: Path | str) -> gpd.GeoDataFrame:
    """Load the complete network and mark rows with originally known diameters."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    gdf = _read_network_layers(path)
    gdf = _normalise_columns(gdf)

    if "diameter_mm" not in gdf.columns:
        gdf["diameter_mm"] = np.nan

    gdf["diameter_mm"] = pd.to_numeric(gdf["diameter_mm"], errors="coerce")
    if "diameter_provenance" in gdf.columns:
        invalid_diameter = gdf["diameter_mm"].isna() | (gdf["diameter_mm"] <= 0)
        gdf.loc[invalid_diameter, "diameter_provenance"] = None
    for col in ("length_km", "pressure_bar", "bidirectional_perc", "year_start", "year_end"):
        if col in gdf.columns:
            gdf[col] = pd.to_numeric(gdf[col], errors="coerce")

    gdf["diameter_known"] = gdf["diameter_mm"].notna() & (gdf["diameter_mm"] > 0)
    gdf = gdf.reset_index(drop=True)
    return gdf


def summarise_dataset(gdf: gpd.GeoDataFrame) -> None:
    """Print a concise dataset summary."""
    print(f"  Rows (valid diameter): {len(gdf)}")
    print(f"  Diameter range: {gdf['diameter_mm'].min():.0f}–{gdf['diameter_mm'].max():.0f} mm")
    print(f"  Unique diameters: {gdf['diameter_mm'].nunique()}")
    if "size" in gdf.columns:
        print(f"  Size distribution:\n{gdf['size'].value_counts().to_string()}")
    print(f"  CRS: {gdf.crs}")
    print(f"  Has geometry: {not gdf.geometry.isna().all()}")
