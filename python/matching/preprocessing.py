# -*- coding: utf-8 -*-
# =============================================================================
# OpenGasGrid RESEARCH SOFTWARE - MODULE INFORMATION
# File: preprocessing.py
# Module role: Input conversion, manual-data integration, and source-attribute normalization.
# Top-level functions: convert_excel_to_geojson, convert_gem_productions_to_geojson,
#                      add_manual_input, filter_points_to_bbox, _parse_osm_diameter,
#                      _parse_gem_diameter, parse_osm, parse_gem
# Classes: None
# Class methods: None
#
# Authors: Marco Quantschnig, Yannick Werner, Sonja Wogrin, Thomas Klatzer
# Institution: Graz University of Technology (TU Graz)
# Institute: Institute of Electricity Economics and Energy Innovation
# Software category: Academic research software
# Version: 1.0
# Revision date: 2026-12-04
# Python compatibility: Python 3.10 or newer
# =============================================================================
"""
Preprocessing module for the Pipeline Dataset Creation workflow.

This module handles all data preparation steps prior to geographical matching:

  1. Converting compressor, storage, and GEM production Excel tables to
     GeoJSON point features.
  2. Integrating manually researched pipeline attributes from Excel into the
     ENTSOG topology GeoJSON.
  3. Parsing and normalising diameter values in the OSM and GEM source files
     (unit detection: mm, cm, m, inch, DN) and reformatting to a consistent
     millimetre representation.

Functions
---------
convert_excel_to_geojson(excel_path, output_path)
    Convert an Excel file with coordinate columns to a GeoJSON FeatureCollection.

add_manual_input(pipelines_path, manual_excel_path, output_path)
    Merge manual pipeline attributes from Excel into the ENTSOG GeoJSON.

parse_osm(input_osm, output_osm) / parse_gem(input_gem, output_gem)
    Normalize provider diameter values and write one parsed source file.

Created on August 7, 2025
@author: Marco Quantschnig BSc.  (some parts are AI-generated, Claude Sonnet 4)
"""

import json
import os
import re

import geopandas as gpd
import pandas as pd


# =============================================================================
# 1. Excel -> GeoJSON conversion
# =============================================================================

def convert_excel_to_geojson(excel_path: str, output_path: str) -> None:
    """
    Convert an Excel file containing infrastructure data with geographic
    coordinates into a GeoJSON FeatureCollection of Point geometries.

    The function supports two coordinate formats in the input table:

    - Separate *lat* / *lon* columns (multiple case-insensitive variants).
    - A combined ``Coordinates`` column formatted as ``"lat, lon"``.

    Only rows with valid, parseable coordinates are included in the output.

    Parameters
    ----------
    excel_path : str
        Path to the source Excel workbook (first sheet is used).
    output_path : str
        Destination path for the resulting GeoJSON file.

    Raises
    ------
    ValueError
        If neither separate lat/lon columns nor a ``Coordinates`` column are
        found in the workbook.
    """
    df = pd.read_excel(excel_path, sheet_name=0)

    # Detect coordinate columns (case-insensitive search)
    lat_col = next(
        (c for c in ["lat", "latitude", "Lat", "Latitude", "LAT", "LATITUDE"]
         if c in df.columns),
        None,
    )
    lon_col = next(
        (c for c in ["lon", "longitude", "Lon", "Longitude", "LON", "LONGITUDE"]
         if c in df.columns),
        None,
    )
    coord_col = "Coordinates"

    if lat_col and lon_col:
        df["lat"] = pd.to_numeric(df[lat_col], errors="coerce")
        df["lon"] = pd.to_numeric(df[lon_col], errors="coerce")
        df = df.dropna(subset=["lat", "lon"])

    elif coord_col in df.columns:
        df = df[df[coord_col].notna() & df[coord_col].str.contains(",", na=False)]

        def _parse(coord_str):
            try:
                a, b = coord_str.split(",")
                return pd.Series([float(a.strip()), float(b.strip())])
            except Exception:
                return pd.Series([None, None])

        df[["lat", "lon"]] = df[coord_col].apply(_parse)
        df = df.dropna(subset=["lat", "lon"])

    else:
        raise ValueError(
            f"Neither separate lat/lon columns nor a '{coord_col}' column "
            "were found in the Excel file."
        )

    # Build GeoJSON features, excluding raw coordinate columns from properties
    exclude = {c for c in {lat_col, lon_col, coord_col, "lat", "lon"} if c}
    features = []
    for _, row in df.iterrows():
        props = {
            k: (None if pd.isna(v) else v)
            for k, v in row.drop(
                [c for c in exclude if c in row.index], errors="ignore"
            ).items()
        }
        features.append({
            "type": "Feature",
            "geometry": {
                "type": "Point",
                "coordinates": [float(row["lon"]), float(row["lat"])],
            },
            "properties": props,
        })

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump({
            "type": "FeatureCollection",
            "features": features,
        }, fh, ensure_ascii=False, indent=2)

    print(f"SUCCESS: {len(features)} features written to '{output_path}'")


def convert_gem_productions_to_geojson(
    excel_path: str,
    pipelines_path: str,
    output_path: str,
) -> None:
    """Convert GEM field data to the project's European production layer."""
    main = pd.read_excel(excel_path, sheet_name="Field-level main data")
    production = pd.read_excel(excel_path, sheet_name="Field-level production data")

    required_main = {
        "Unit ID", "Unit Name", "Country/Area", "Status", "Operator",
        "Wiki URL (field)", "Latitude", "Longitude", "Onshore/Offshore",
    }
    missing = sorted(required_main - set(main.columns))
    if missing:
        raise ValueError(f"GEM main-data sheet is missing columns: {missing}")

    required_production = {"Unit ID", "Fuel description", "Quantity (converted)", "Units (converted)", "Data Year"}
    missing = sorted(required_production - set(production.columns))
    if missing:
        raise ValueError(f"GEM production-data sheet is missing columns: {missing}")

    # Keep raw production data; filtering, unit conversion, and status selection
    # are performed in postprocessing.
    production = production.copy()
    production_rows = production[
        ["Unit ID", "Quantity (converted)", "Fuel description", "Units (converted)", "Data Year"]
    ].rename(columns={"Quantity (converted)": "_quantity", "Units (converted)": "_units", "Data Year": "_data_year"})

    main = main.merge(production_rows, on="Unit ID", how="left")
    main["_lat"] = pd.to_numeric(main["Latitude"], errors="coerce")
    main["_lon"] = pd.to_numeric(main["Longitude"], errors="coerce")
    main = main.dropna(subset=["_lat", "_lon"])

    # The pipeline extent defines the normal permitted map window. Russia gets
    # a dedicated western-Russia / western-Siberia window matching the intended
    # map excerpt, without opening the layer to fields farther east in Russia.
    pipelines = gpd.read_file(pipelines_path).to_crs("EPSG:4326")
    min_lon, min_lat, max_lon, max_lat = pipelines.total_bounds
    within_latitude = main["_lat"].between(min_lat, max_lat)
    within_pipeline_extent = (
        main["_lon"].between(min_lon, max_lon) & within_latitude
    )
    within_russia_extension = (
        main["Country/Area"].eq("Russia")
        & main["_lon"].between(min_lon, 82.0)
        & main["_lat"].between(min_lat, 75.0)
    )
    main = main.loc[
        within_pipeline_extent | within_russia_extension
    ].copy()

    country_codes = {
        "Albania": "AL", "Austria": "AT", "Belgium": "BE",
        "Bosnia and Herzegovina": "BA", "Bulgaria": "BG", "Croatia": "HR",
        "Cyprus": "CY", "Czech Republic": "CZ", "Czechia": "CZ",
        "Denmark": "DK", "Estonia": "EE", "Finland": "FI", "France": "FR",
        "Germany": "DE", "Greece": "GR", "Hungary": "HU", "Iceland": "IS",
        "Ireland": "IE", "Italy": "IT", "Kosovo": "XK", "Latvia": "LV",
        "Liechtenstein": "LI", "Lithuania": "LT", "Luxembourg": "LU",
        "Malta": "MT", "Moldova": "MD", "Montenegro": "ME",
        "Netherlands": "NL", "North Macedonia": "MK", "Norway": "NO",
        "Poland": "PL", "Portugal": "PT", "Romania": "RO", "Serbia": "RS",
        "Slovakia": "SK", "Slovenia": "SI", "Spain": "ES", "Sweden": "SE",
        "Switzerland": "CH", "Türkiye": "TR", "Turkey": "TR", "Ukraine": "UA",
        "United Kingdom": "GB",
        # Supply regions immediately adjoining the European network. Their
        # records remain spatially constrained above, so only western Russia
        # and the northern part of Africa are retained.
        "Russia": "RU", "Morocco": "MA", "Algeria": "DZ", "Tunisia": "TN",
        "Libya": "LY", "Egypt": "EG",
    }
    main["_country"] = main["Country/Area"].map(country_codes)
    main = main.dropna(subset=["_country"])

    features = []
    for _, row in main.iterrows():
        def clean(value):
            return None if pd.isna(value) else value

        features.append({
            "type": "Feature",
            "geometry": {
                "type": "Point",
                "coordinates": [float(row["_lon"]), float(row["_lat"])],
            },
            "properties": {
                "unit_id": clean(row["Unit ID"]),
                "name": clean(row["Unit Name"]),
                "fueltype": row["Fuel description"],
                "country": row["_country"],
                "status": clean(row["Status"]),
                "year_start": clean(row["Production start year"]),
                "operator": clean(row["Operator"]),
                "source_url": clean(row["Wiki URL (field)"]),
                "source": "Global Energy Monitor",
                "environment": clean(row["Onshore/Offshore"]),
                "capacity": clean(row["_quantity"]),
                "capacity_unit": clean(row["_units"]),
                "data_year": clean(row["_data_year"]),
            },
        })

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump({"type": "FeatureCollection", "features": features}, fh,
                  ensure_ascii=False, indent=2)
    print(f"SUCCESS: {len(features)} GEM productions written to '{output_path}'")


# =============================================================================
# 2. Manual pipeline input
# =============================================================================

def add_manual_input(pipelines_path: str, manual_excel_path: str, output_path: str) -> None:
    """
    Merge manually researched pipeline attributes from an Excel file into the
    ENTSOG topology GeoJSON.

    The merge is performed on the ``id`` column.  A ``Source`` attribute is
    added to each feature: rows that received at least one non-null value from
    the Excel table are labelled ``"Pipeline Research"``; all others receive an
    empty string.

    Parameters
    ----------
    pipelines_path : str
        Path to the ENTSOG pipeline GeoJSON file.
    manual_excel_path : str
        Path to the Excel file containing manually researched attributes.
        Must contain an ``id`` column matching the pipeline identifiers.
    output_path : str
        Destination path for the merged GeoJSON file.
    """
    gdf = gpd.read_file(pipelines_path)
    df  = pd.read_excel(manual_excel_path)

    if "id" not in df.columns:
        raise ValueError("Manual pipeline input must contain an 'id' column.")
    duplicate_rows = df[df["id"].duplicated(keep=False)].copy()
    if not duplicate_rows.empty:
        duplicate_ids = list(dict.fromkeys(duplicate_rows["id"].tolist()))
        for pipeline_id in duplicate_ids:
            conflicts = duplicate_rows.loc[
                duplicate_rows["id"] == pipeline_id, "Name"
            ].dropna().astype(str).tolist()
            print(
                "  Manual pipeline ID correction: "
                f"{pipeline_id} -> keeping last row; discarded earlier "
                f"record(s): {conflicts[:-1]}"
            )
        # Duplicate IDs represent corrections to the same source geometry,
        # not additional parallel pipeline features. Keeping the last row
        # prevents pandas' one-to-many merge from cloning geometries.
        df = df.drop_duplicates(subset="id", keep="last").copy()

    merged = gdf.merge(df, on="id", how="left")

    excel_cols = df.columns.drop("id")
    has_manual_data = merged[excel_cols].notna().any(axis=1)
    merged["manual_source_id"] = merged["id"].where(has_manual_data)
    merged["Source"] = (
        has_manual_data
        .map({True: "Pipeline Research", False: ""})
    )

    merged.to_file(output_path, driver="GeoJSON")
    print("Manual input data transferred to GeoJSON successfully.")


# Study area (south, west, north, east) in WGS 84 degrees: the Overpass query
# box of OSM_pipelines.geojson. Point infrastructure and GEM pipelines outside
# it are removed (see also input_preparation.py).
STUDY_AREA_BBOX = (27.0, -11.0, 72.0, 59.0)


def filter_points_to_bbox(
    input_path: str,
    output_path: str,
    bbox: tuple[float, float, float, float] = STUDY_AREA_BBOX,
) -> tuple[int, int]:
    """
    Write the features of *input_path* that lie inside *bbox* to *output_path*.

    *bbox* is ``(south, west, north, east)`` in WGS 84 degrees (bounds
    included). Point features are tested by their coordinates, other
    geometries by a representative point; features without geometry are
    removed. Properties are copied unchanged. Returns ``(kept, removed)``.
    """
    from shapely.geometry import shape

    south, west, north, east = bbox
    with open(input_path, encoding="utf-8-sig") as handle:
        data = json.load(handle)

    def inside(feature) -> bool:
        geometry = feature.get("geometry")
        if not geometry:
            return False
        if geometry.get("type") == "Point":
            lon, lat = geometry["coordinates"][:2]
        else:
            point = shape(geometry).representative_point()
            lon, lat = point.x, point.y
        return south <= float(lat) <= north and west <= float(lon) <= east

    features = data.get("features", [])
    kept = [feature for feature in features if inside(feature)]
    data["features"] = kept
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False)
    return len(kept), len(features) - len(kept)


# =============================================================================
# 3. OSM / GEM diameter normalisation
# =============================================================================

def _is_osm_low_pressure(value) -> bool:
    """Return True for OSM pressure ``low``, values < 1 MPa, or unitless < 10."""
    if value is None:
        return False
    s = str(value).strip().lower().replace(",", ".")
    if s == "low":
        return True
    mpa = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)\s*mpa", s)
    if mpa:
        return float(mpa.group(1)) < 1
    unitless = re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", s)
    if unitless:
        return float(s) < 10
    return False


def _parse_osm_pressure(value, reasons=None):
    """
    Normalise a raw OSM pressure value.

    Conversions: ``,`` becomes ``.``; ``PN<n>`` and ``<n> bar`` become ``<n>``
    if n >= 10; ``<n> MPa`` becomes ``<10 n>`` (bar) if n >= 1.  Afterwards, values are filtered out (``None``) that contain
    ``~``, start with ``0.``, are < 1 MPa, or are unitless and < 10 or > 300.
    Other values are returned as converted; non-numeric values (e.g. ``low``)
    are dropped later by the numeric conversion in postprocessing.

    Parameters
    ----------
    value :
        Raw pressure value from an OSM property (string, number, or None).
    reasons : list, optional
        If given, the reason of a filtered value is appended to it.

    Returns
    -------
    str or None
        Converted value, or ``None`` if filtered out.
    """
    if value is None:
        return None

    def _drop(reason: str) -> None:
        if reasons is not None:
            reasons.append(reason)

    s = str(value).strip().replace(",", ".")
    number = r"([0-9]+(?:\.[0-9]+)?)"

    pn = re.fullmatch(r"(?i)pn\s*" + number, s)
    if pn and float(pn.group(1)) >= 10:
        s = pn.group(1)
    bar = re.fullmatch(number + r"\s*(?i:bar)", s)
    if bar and float(bar.group(1)) >= 10:
        s = bar.group(1)
    mpa_value = re.fullmatch(number + r"\s*(?i:mpa)", s)
    if mpa_value and float(mpa_value.group(1)) >= 1:
        s = f"{float(mpa_value.group(1)) * 10:g}"

    if "~" in s:
        _drop("contains ~")
        return None
    if s.startswith("0."):
        _drop("starts with 0.")
        return None
    mpa = re.fullmatch(number + r"\s*(?i:mpa)", s)
    if mpa and float(mpa.group(1)) < 1:
        _drop("< 1 MPa")
        return None
    if re.fullmatch(number, s):
        if float(s) < 10:
            _drop("unitless < 10")
            return None
        if float(s) > 300:
            _drop("unitless > 300")
            return None
    return s


def _osm_feature_length_km(geometry) -> "float | None":
    """Geodesic length (km, WGS 84) of a LineString or MultiLineString."""
    from pyproj import Geod

    geometry = geometry or {}
    gtype = geometry.get("type")
    if gtype == "LineString":
        parts = [geometry.get("coordinates") or []]
    elif gtype == "MultiLineString":
        parts = geometry.get("coordinates") or []
    else:
        return None
    geod = Geod(ellps="WGS84")
    return sum(
        geod.line_length([p[0] for p in part], [p[1] for p in part])
        for part in parts
        if len(part) >= 2
    ) / 1000.0


def _parse_osm_diameter(
    value, usage=None, reasons=None, pressure=None, length_km=None,
) -> "str | None":
    """
    Normalise a raw OSM diameter string to a semicolon-separated list of
    integer millimetre values.

    Recognises the following units: mm, cm, dm/dcm, m, inch/in/double-prime
    and the DN notation.  A comma is read as decimal point.  Multiple values
    separated by ``/`` or ``:`` are each converted and recombined with ``;``.

    Values that cannot belong to a transmission pipeline are filtered out:

    - the whole value if it contains ``;``;
    - DN 160;
    - inch values <= 3";
    - mm values < 100 mm;
    - metre values < 0.1 m (also unitless values < 0.1, read as metres);
    - unitless values > 50 and < 100 (read as mm);
    - unitless values < 100 of pipelines with ``usage=distribution``;
    - unitless values > 1.4 and < 50 of pipelines shorter than 0.1 km with
      low pressure (``low``, < 1 MPa, or unitless < 10).

    Parameters
    ----------
    value :
        Raw diameter value from an OSM property (string or None).
    usage :
        OSM ``usage`` tag of the same feature (string or None).
    pressure :
        OSM ``pressure`` tag of the same feature (string or None).
    length_km :
        Geodesic length of the same feature in km (float or None).
    reasons : list, optional
        If given, the reason of every filtered value is appended to it.

    Returns
    -------
    str or None
        Normalised value (e.g. ``"762;508"``), or ``None`` if unparseable or
        filtered out.
    """
    if value is None:
        return None

    def _drop(reason: str) -> None:
        if reasons is not None:
            reasons.append(reason)

    s = str(value).strip().lower().replace("~", "")
    if ";" in s:
        _drop("contains ;")
        return None
    s = s.replace(",", ".")
    is_distribution = str(usage or "").strip().lower() == "distribution"
    is_short_low_pressure = (
        length_km is not None and length_km < 0.1 and _is_osm_low_pressure(pressure)
    )
    mm_values = []

    for part in re.split(r"[/:]", s):
        part = part.strip()

        # DN notation (e.g. "DN1000", "dn 800")
        dn = re.match(r"dn\s*([0-9]+)", part)
        if dn:
            dn_value = int(dn.group(1))
            if dn_value == 160:
                _drop("DN 160")
            else:
                mm_values.append(str(dn_value))
            continue

        m = re.match(r"([0-9.]+)\s*([a-zA-Z\"\u201d\u2033\u2032\u2019\u02bcm\u0301\u0300`\u00b4]+|\u043c\u043c)?", part)
        if not m:
            continue
        num, unit = m.groups()
        unit = (unit or "").strip()

        try:
            val = float(num)
        except ValueError:
            continue

        if unit in ("mm", "\u043c\u043c", "millimeter", "millimetre"):
            if val < 100:
                _drop("< 100 mm")
                continue
            mm = round(val)
        elif unit in ("dcm", "dm", "decimeter", "decimetre"):
            mm = round(val * 100)
        elif unit in ("cm", "centimeter", "centimetre"):
            mm = round(val * 10)
        elif unit in ("m", "meter", "metre"):
            if val < 0.1:
                _drop("< 0.1 m")
                continue
            mm = round(val * 1000)
        elif unit in ('"', "\u201d", "\u2033", "in", "inch", "inches"):
            if val <= 3:
                _drop('<= 3"')
                continue
            mm = round(val * 25.4)
        elif unit == "":
            # Heuristic: < 2 likely metres, <= 50 likely inches, else mm
            if val < 0.1:
                _drop("< 0.1 m")
                continue
            if 50 < val < 100:
                _drop("unitless > 50 and < 100")
                continue
            if val < 2:
                mm = round(val * 1000)
            elif val <= 50:
                mm = round(val * 25.4)
            else:
                mm = round(val)
        else:
            continue

        if is_distribution and unit == "" and val < 100:
            _drop("distribution and unitless < 100")
            continue
        if is_short_low_pressure and unit == "" and 1.4 < val < 50:
            _drop("unitless > 1.4 and < 50, low pressure, < 0.1 km")
            continue
        mm_values.append(str(mm))

    return ";".join(mm_values) if mm_values else None


def _parse_gem_diameter(value, unit_value) -> "str | None":
    """
    Normalise a GEM diameter value (with an explicit unit column) to a
    semicolon-separated list of integer millimetre values.

    Commas are treated as value separators (not decimal separators); dots are
    the decimal character.

    Parameters
    ----------
    value :
        Raw diameter value from a GEM property.
    unit_value :
        Corresponding unit string (e.g. ``"inches"``, ``"mm"``).

    Returns
    -------
    str or None
        Normalised millimetre string, or ``None`` if unparseable.
    """
    if value is None:
        return None

    s    = str(value).strip().lower()
    unit = str(unit_value).strip().lower() if unit_value else ""
    mm_values = []

    for part in re.split(r"[,;/:]", s):
        part = part.strip()
        try:
            val = float(part)
        except ValueError:
            continue

        if unit in ("mm", "\u043c\u0438\u043b\u043b\u0438\u043c\u0435\u0442\u0440",
                    "\u043c\u0438\u043b\u043b\u0438\u043c\u0435\u0442\u0440\u044b",
                    "\u043c\u0438\u043b\u043b\u0438\u043c\u0435\u0442\u0440\u043e\u0432",
                    "\u043c\u043c"):
            mm = round(val)
        elif unit in ("cm", "centimeter", "centimetre"):
            mm = round(val * 10)
        elif unit in ("dm", "decimeter", "decimetre"):
            mm = round(val * 100)
        elif unit in ("m", "meter", "metre"):
            mm = round(val * 1000)
        elif unit in ('"', "\u201d", "\u2033", "in", "inch", "inches"):
            mm = round(val * 25.4)
        else:
            # Fallback heuristic
            if val < 2:
                mm = round(val * 1000)
            elif val <= 50:
                mm = round(val * 25.4)
            else:
                mm = round(val)

        mm_values.append(str(mm))

    return ";".join(mm_values) if mm_values else None




def parse_osm(input_osm: str, output_osm: str) -> None:
    """
    Normalise the ``diameter`` and ``pressure`` properties in an OSM GeoJSON
    file and write the result to *output_osm*.

    Parameters
    ----------
    input_osm : str
        Path to the raw OSM GeoJSON input file.
    output_osm : str
        Destination path for the normalised OSM GeoJSON.
    """
    with open(input_osm, encoding="utf-8") as fh:
        osm = json.load(fh)
    for feat in osm.get("features", []):
        props = feat.get("properties", {})
        if "diameter" in props:
            props["Diameter"] = _parse_osm_diameter(
                props.pop("diameter"),
                usage=props.get("usage"),
                pressure=props.get("pressure"),
                length_km=_osm_feature_length_km(feat.get("geometry")),
            )
        if "pressure" in props:
            props["pressure"] = _parse_osm_pressure(props["pressure"])
    os.makedirs(os.path.dirname(output_osm) or ".", exist_ok=True)
    with open(output_osm, "w", encoding="utf-8") as fh:
        json.dump(osm, fh, ensure_ascii=False, indent=2)
    print(f"Parsed OSM saved to: {output_osm}")


def parse_gem(input_gem: str, output_gem: str) -> None:
    """
    Normalise the ``Diameter`` property in a GEM GeoJSON file and write the
    result to *output_gem*.

    The input is the filtered ``GEM_pipelines.geojson`` written by
    ``input_preparation.prepare_gem_pipelines``.

    Parameters
    ----------
    input_gem : str
        Path to the GEM GeoJSON input file.
    output_gem : str
        Destination path for the normalised GEM GeoJSON.
    """
    with open(input_gem, encoding="utf-8") as fh:
        gem = json.load(fh)
    for feat in gem.get("features", []):
        props = feat.get("properties", {})
        if "Diameter" in props:
            props["Diameter"] = _parse_gem_diameter(
                props["Diameter"], props.pop("DiameterUnits", None)
            )
    os.makedirs(os.path.dirname(output_gem) or ".", exist_ok=True)
    with open(output_gem, "w", encoding="utf-8") as fh:
        json.dump(gem, fh, ensure_ascii=False, indent=2)
    print(f"Parsed GEM saved to: {output_gem}")


# =============================================================================
# 4. Pipeline node assignment
# =============================================================================
