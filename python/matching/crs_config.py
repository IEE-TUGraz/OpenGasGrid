# -*- coding: utf-8 -*-
# =============================================================================
# OpenGasGrid RESEARCH SOFTWARE - MODULE INFORMATION
# File: crs_config.py
# Module role: Central coordinate-reference-system definitions and validation helpers for spatial processing.
# Top-level functions: ensure_crs, reproject_for_postprocessing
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
"""
CRS configuration for the Pipeline Dataset Creation workflow.

This module defines the coordinate reference systems used at different
stages of the workflow and provides helper functions for reprojection and
CRS validation.

Which coordinate system is used where?
--------------------------------------

Route-based matching (GEM, OSM, INET) and the ODRE size transfer
    Work directly on WGS84 longitude/latitude coordinates (EPSG:4326). All
    distances (search radius, shape and snap distances, chaining gaps) are
    great-circle (haversine) distances on a sphere with R = 6371 km; the
    error relative to the WGS84 ellipsoid is below 0.5 %.

MATCHING_CRS = EPSG:32632 (UTM Zone 32N)
    Only used to draw the match-diagnostic plots in a metric map projection.
    Linear scale error is about 0.04 % near 9 deg E but grows away from the
    zone's central meridian (about 3 % at 30 deg E or 10 deg W), so it is
    not used for any distance threshold.

POSTPROCESSING_CRS = EPSG:3857 (Web Mercator)
    Used for topology operations: compressor snapping, exact pipeline
    splitting via shapely ``substring``, and node assignment. These steps
    only need a consistent planar coordinate space. Web Mercator distances
    are stretched by 1 / cos(latitude) (about 1.56 at 50 deg N), so any
    threshold in metres is converted to a true distance before it is applied
    (see ``_repair_dangling_pipeline_endpoints`` in postprocessing.py).

Pipeline lengths
    Computed as geodesic lengths on the WGS84 ellipsoid (EPSG:7030) with
    ``pyproj.Geod`` (Karney's algorithm), from EPSG:4326 coordinates.

OUTPUT_CRS = EPSG:4326 (WGS84 geographic)
    All output GeoJSON files are written in WGS84 for broad compatibility
    with GIS tools and the GeoJSON standard (RFC 7946).

Configurability
---------------
Change the module-level constants below to switch the entire pipeline to a
different CRS pair without modifying any other module.

Logging
-------
Every CRS assignment or reprojection performed by the helpers in this module
is recorded at the ``logging.INFO`` level under the logger
``"modules.crs_config"``.  Configure a handler on that logger (or on the
root logger) to see these messages at runtime.

Created on August 7, 2025
@author: Marco Quantschnig BSc.  (some parts are AI-generated, Claude Sonnet 4)
"""

import logging
from typing import Optional

import geopandas as gpd
from pyproj import CRS as ProjCRS

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# CRS constants — edit here to reconfigure the whole pipeline.
# ---------------------------------------------------------------------------

#: Projection used for the match-diagnostic plots only.
#: EPSG:32632 = UTM Zone 32N.
MATCHING_CRS: str = "EPSG:32632"

#: Projection used for postprocessing topology operations (snap, split ...).
#: EPSG:3857 = Web Mercator; distances scale with 1 / cos(latitude).
POSTPROCESSING_CRS: str = "EPSG:3857"

#: Projection written to all output GeoJSON files.
#: EPSG:4326 = WGS84 geographic, required by RFC 7946.
OUTPUT_CRS: str = "EPSG:4326"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def ensure_crs(
    gdf: gpd.GeoDataFrame,
    target_crs: str,
    source_crs: Optional[str] = None,
) -> gpd.GeoDataFrame:
    """
    Ensure *gdf* is in *target_crs*, reprojecting only when the current CRS
    differs.

    Parameters
    ----------
    gdf : GeoDataFrame
        Input layer.
    target_crs : str
        Target CRS string, e.g. ``"EPSG:32632"``.
    source_crs : str, optional
        CRS to assign when *gdf* has no CRS set.  If ``None`` **and** the
        frame has no CRS, a :exc:`ValueError` is raised.

    Returns
    -------
    GeoDataFrame
        Frame in *target_crs*.  Returns the original object unchanged when it
        is already in *target_crs*.

    Raises
    ------
    ValueError
        When *gdf* has no CRS and *source_crs* was not supplied.
    """
    _target = ProjCRS.from_user_input(target_crs)

    if gdf.crs is None:
        if source_crs is None:
            raise ValueError(
                "GeoDataFrame has no CRS.  "
                f"Supply source_crs=... so the frame can be assigned a CRS "
                f"before reprojecting to {target_crs}."
            )
        logger.info(
            "CRS: assigning source CRS '%s' to frame with no CRS.", source_crs
        )
        gdf = gdf.set_crs(source_crs)

    if not gdf.crs.equals(_target):
        logger.info(
            "CRS: reprojecting from '%s' to '%s'.",
            gdf.crs.to_string(),
            target_crs,
        )
        return gdf.to_crs(target_crs)

    return gdf


def reproject_for_postprocessing(
    gdf: gpd.GeoDataFrame,
    source_crs: Optional[str] = None,
) -> gpd.GeoDataFrame:
    """
    Reproject *gdf* to :data:`POSTPROCESSING_CRS` (EPSG:3857, Web Mercator).

    Use this before any topology operation (compressor snapping, pipeline
    splitting, nearest-point projection) that requires a flat metric
    coordinate space.

    Parameters
    ----------
    gdf : GeoDataFrame
        Input layer.
    source_crs : str, optional
        Assigned when the frame has no CRS (see :func:`ensure_crs`).

    Returns
    -------
    GeoDataFrame
        Frame reprojected to :data:`POSTPROCESSING_CRS`.
    """
    return ensure_crs(gdf, POSTPROCESSING_CRS, source_crs=source_crs)
