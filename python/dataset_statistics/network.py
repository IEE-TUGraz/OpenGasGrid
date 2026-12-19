# =============================================================================
# OpenGasGrid RESEARCH SOFTWARE - MODULE INFORMATION
# File: network.py
# Module role: Statistics of the approximated network: pressure distributions per size
#   class and inventory parity with the ENTSOG reference lengths.
# Top-level functions: write_network_statistics, write_pressure_distributions,
#                      length_by_country, pipeline_length_by_country, write_inventory_parity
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
"""Pressure distributions and inventory parity of the approximated network.

``write_network_statistics`` writes ``pressure_dist_thisDataset_{L,M,S}.csv``
and, if ``manual_input/inventory_reference.xlsx`` exists,
``inventory_parity_thisDataset.csv``.
"""

import csv
import json
import math
import os

from .common import (
    PRESSURE_AVAILABLE_SOURCES,
    as_positive_number,
    published_provenance,
    reported_pipeline_length_km,
)


PRESSURE_DISTRIBUTION_START_BAR = 15.0
PRESSURE_DISTRIBUTION_END_BAR = 150.0
PRESSURE_DISTRIBUTION_STEP_BAR = 5.0


def write_pressure_distributions(approximation_dir, statistics_dir):
    """Write pressure_dist_thisDataset_{L,M,S}.csv from approximated pipelines.

    Each file holds the number and length of pipelines of one size class per
    5 bar bin of pressure_upper, split into available and approximated values.
    A row with bin_mid_bar = p counts values in [p, p + 5). The labels follow
    the plotting template: bin_left_bar = p - 5 and bin_right_bar = p + 5.
    Values below 15 bar are counted in the first row, and values at or
    above 150 bar in the last row.
    """
    pipeline_path = os.path.join(approximation_dir, "pipelines.geojson")
    with open(pipeline_path, encoding="utf-8") as handle:
        features = json.load(handle).get("features", [])

    step = PRESSURE_DISTRIBUTION_STEP_BAR
    bin_count = int(round(
        (PRESSURE_DISTRIBUTION_END_BAR - PRESSURE_DISTRIBUTION_START_BAR) / step
    )) + 1
    columns = [
        "bin_left_bar", "bin_right_bar", "bin_mid_bar",
        "avail_units", "approx_units", "total_units",
        "avail_length", "approx_length", "total_length",
    ]
    written = []
    for size in ("L", "M", "S"):
        units = {"avail": [0] * bin_count, "approx": [0] * bin_count}
        lengths = {"avail": [0.0] * bin_count, "approx": [0.0] * bin_count}
        for feature in features:
            properties = feature.get("properties") or {}
            if str(properties.get("size") or "").strip().upper() != size:
                continue
            try:
                pressure = float(properties.get("pressure_upper"))
            except (TypeError, ValueError):
                continue
            if not math.isfinite(pressure):
                continue
            index = math.floor(
                (pressure - PRESSURE_DISTRIBUTION_START_BAR) / step + 1e-9
            )
            index = min(max(index, 0), bin_count - 1)
            group = (
                "avail"
                if published_provenance(properties.get("pressure_upper_provenance"))
                in PRESSURE_AVAILABLE_SOURCES
                else "approx"
            )
            units[group][index] += 1
            lengths[group][index] += reported_pipeline_length_km(feature)

        output_path = os.path.join(
            statistics_dir, f"pressure_dist_thisDataset_{size}.csv"
        )
        with open(output_path, "w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(columns)
            for index in range(bin_count):
                left = PRESSURE_DISTRIBUTION_START_BAR + index * step
                avail_length = round(lengths["avail"][index], 3)
                approx_length = round(lengths["approx"][index], 3)
                writer.writerow([
                    int(left - step), int(left + step), int(left),
                    units["avail"][index], units["approx"][index],
                    units["avail"][index] + units["approx"][index],
                    avail_length, approx_length,
                    round(avail_length + approx_length, 3),
                ])
        written.append(output_path)
    return written


# Country codes in the pipeline layer that differ from the reference file.
INVENTORY_COUNTRY_ALIASES = {"EL": "GR"}


def length_by_country(lines, boundaries_path):
    """Return line length (km) per country, split at country borders.

    lines is a GeoDataFrame with a length_km column. Each line's length is
    distributed over the countries its geometry crosses, in proportion to
    the geometry length inside each country polygon (measured in EPSG:3035).
    Sections outside all polygons, e.g. offshore, are not assigned to any
    country.
    """
    import geopandas as gpd

    pipelines = lines[lines.geometry.notna() & ~lines.geometry.is_empty]
    pipelines = pipelines.to_crs(3035)
    pipelines["pipeline_index"] = range(len(pipelines))
    pipelines["geometry_m"] = pipelines.geometry.length

    countries = gpd.read_file(boundaries_path)[["CNTR_CODE", "geometry"]].to_crs(3035)
    countries["country"] = (
        countries["CNTR_CODE"].astype(str).str.strip().str.upper()
        .replace(INVENTORY_COUNTRY_ALIASES)
    )
    countries = countries.dissolve(by="country", as_index=False)[["country", "geometry"]]

    parts = gpd.overlay(
        pipelines[["pipeline_index", "geometry_m", "length_km", "geometry"]],
        countries, how="intersection", keep_geom_type=True,
    )
    parts = parts[parts["geometry_m"] > 0]
    share = parts.geometry.length / parts["geometry_m"]
    parts["km"] = parts["length_km"] * share
    return parts.groupby("country")["km"].sum().to_dict()


def pipeline_length_by_country(pipeline_path, boundaries_path):
    """Return OpenGasGrid pipeline length (km) per country, split at borders."""
    import geopandas as gpd

    pipelines = gpd.read_file(pipeline_path)
    pipelines["length_km"] = [
        as_positive_number(value) or 0.0
        for value in pipelines.get("length", [None] * len(pipelines))
    ]
    return length_by_country(pipelines, boundaries_path)


def write_inventory_parity(lengths_by_country, dataset, reference_path, output_path):
    """Write an inventory parity CSV comparing one dataset with ENTSOG.

    lengths_by_country maps country codes to pipeline length (km), e.g. from
    pipeline_length_by_country. reference_path holds the ENTSOG reference
    length per country (columns country, entsog_km). dataset names the
    compared dataset in the column names (e.g. thisDataset_km). The metrics
    use the ENTSOG length as reference and weight: coverage deviation,
    weighted MAE, WMAPE and weighted R².
    """
    from openpyxl import load_workbook

    workbook = load_workbook(reference_path, read_only=True, data_only=True)
    # The data sheet is "reference"; other sheets (e.g. "source") hold metadata.
    worksheet = (
        workbook["reference"] if "reference" in workbook.sheetnames
        else workbook.worksheets[0]
    )
    rows = worksheet.iter_rows(values_only=True)
    header = [str(value).strip() if value is not None else "" for value in next(rows)]
    countries, entsog = [], []
    for values in rows:
        record = dict(zip(header, values))
        country = str(record.get("country") or "").strip().upper()
        if not country:
            continue
        countries.append(country)
        entsog.append(float(record["entsog_km"]))
    lengths = [round(lengths_by_country.get(country, 0.0)) for country in countries]

    entsog_total = sum(entsog)
    weighted_mean = sum(value * value for value in entsog) / entsog_total
    total_variance = sum(value * (value - weighted_mean) ** 2 for value in entsog)
    errors = [abs(ref - value) for ref, value in zip(entsog, lengths)]
    total = sum(lengths)
    coverage = (1 - abs(total - entsog_total) / entsog_total) * 100
    wmae = sum(ref * err for ref, err in zip(entsog, errors)) / entsog_total
    wmape = sum(errors) / entsog_total * 100
    wr2 = 1 - sum(ref * err ** 2 for ref, err in zip(entsog, errors)) / total_variance

    def number(value, digits):
        rounded = round(value, digits)
        return int(rounded) if float(rounded).is_integer() else rounded

    columns = [
        "country", "entsog_km", f"{dataset}_km",
        f"{dataset}_coverage_deviation_percent", f"{dataset}_WMAE_km",
        f"{dataset}_WMAPE_percent", f"{dataset}_WR2",
        "entsog_total_km", f"{dataset}_total_km",
    ]
    with open(output_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for country, reference, length in zip(countries, entsog, lengths):
            writer.writerow([
                country, number(reference, 1), number(length, 1),
                number(coverage, 2), number(wmae, 2), number(wmape, 2), number(wr2, 2),
                number(entsog_total, 0), number(total, 0),
            ])
    return output_path


def write_network_statistics(approximation_dir, input_dir, statistics_dir, log=print):
    """Write all statistics derived from the approximated network.

    approximation_dir holds the approximated layers, input_dir is
    ``input/initial`` (with ``manual_input`` and ``regions``), and statistics_dir is ``statistics/<project>``.
    log receives one progress message per written file group.
    """
    pressure_files = write_pressure_distributions(approximation_dir, statistics_dir)
    log(
        f"Pressure distributions written: {len(pressure_files)} file(s) "
        f"in {statistics_dir}"
    )
    inventory_reference = os.path.join(
        input_dir, "manual_input", "inventory_reference.xlsx"
    )
    if os.path.isfile(inventory_reference):
        lengths_by_country = pipeline_length_by_country(
            os.path.join(approximation_dir, "pipelines.geojson"),
            os.path.join(input_dir, "regions", "pressure_regions.geojson"),
        )
        inventory_path = write_inventory_parity(
            lengths_by_country, "thisDataset", inventory_reference,
            os.path.join(statistics_dir, "inventory_parity_thisDataset.csv"),
        )
        log(f"Inventory parity written: {inventory_path}")
    else:
        log(
            "Inventory parity skipped: reference file not found "
            f"({inventory_reference})."
        )
