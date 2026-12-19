"""GeoJSON I/O without the optional compiled GDAL backends."""

from __future__ import annotations

import json
import os
from pathlib import Path


def _is_geojson(path, driver=None):
    """Return whether a path or driver request targets GeoJSON."""
    if driver and str(driver).lower() in {"geojson", "json"}:
        return True
    try:
        return Path(os.fspath(path)).suffix.lower() in {".geojson", ".json"}
    except TypeError:
        return False


def _document_crs(document):
    """Return a CRS suitable for writing into a GeoJSON document."""
    crs = document.get("crs") or {}
    if crs.get("type") == "name":
        return (crs.get("properties") or {}).get("name") or "EPSG:4326"
    return "EPSG:4326"


def install_geopandas_geojson_io():
    """Use standard JSON I/O for GeoJSON; leave every other format unchanged."""
    import geopandas as gpd

    if getattr(gpd, "_dataset_geojson_io_installed", False):
        return

    original_read_file = gpd.read_file
    original_to_file = gpd.GeoDataFrame.to_file

    def read_file(path, *args, **kwargs):
        if not _is_geojson(path, kwargs.get("driver")):
            return original_read_file(path, *args, **kwargs)
        if args or any(key in kwargs for key in ("bbox", "mask", "rows", "where", "columns")):
            return original_read_file(path, *args, **kwargs)
        with open(os.fspath(path), encoding=kwargs.get("encoding") or "utf-8") as handle:
            document = json.load(handle)
        return gpd.GeoDataFrame.from_features(
            document.get("features", []), crs=_document_crs(document)
        )

    def to_file(frame, filename, *args, **kwargs):
        if not _is_geojson(filename, kwargs.get("driver")):
            return original_to_file(frame, filename, *args, **kwargs)
        if args or kwargs.get("mode", "w") != "w":
            return original_to_file(frame, filename, *args, **kwargs)
        document = json.loads(frame.to_json(drop_id=True, to_wgs84=False))
        if frame.crs is not None:
            document["crs"] = {
                "type": "name",
                "properties": {"name": frame.crs.to_string()},
            }
        with open(os.fspath(filename), "w", encoding=kwargs.get("encoding") or "utf-8") as handle:
            json.dump(document, handle, ensure_ascii=False, separators=(",", ":"))

    gpd.read_file = read_file
    gpd.GeoDataFrame.to_file = to_file
    gpd._dataset_geojson_io_installed = True


