# =============================================================================
# OpenGasGrid RESEARCH SOFTWARE - MODULE INFORMATION
# File: feature_descriptions.py
# Module role: Human-readable descriptions of the encoded model features for the
#   feature-weight sheets.
# Top-level functions: describe_feature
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
"""Descriptions of the encoded model features (standard library only)."""


FEATURE_DESCRIPTIONS = {
    "length_km": "Stored pipeline segment length in km.",
    "coordinate_count": "Number of coordinate points in the pipeline geometry.",
    "calculated_length_km": "Length calculated from coordinates as the sum of great-circle (haversine) distances between consecutive vertices.",
    "longitude_range": "Difference between the maximum and minimum longitude along the pipeline.",
    "latitude_range": "Difference between the maximum and minimum latitude along the pipeline.",
    "center_longitude": "Mean longitude of all geometry points.",
    "center_latitude": "Mean latitude of all geometry points.",
    "direction_lon": "End longitude minus start longitude.",
    "direction_lat": "End latitude minus start latitude.",
    "route_complexity": "Approximate pipeline length divided by the direct distance between endpoints.",
    "haversine_km": "Great-circle distance between endpoints in km.",
    "avg_bearing_change": "Mean direction change between geometry sections in radians.",
    "max_bearing_change": "Maximum direction change between geometry sections in radians.",
    "avg_degree": "Mean number of connected segments at the two endpoint nodes.",
    "max_degree": "Larger number of connected segments at the two endpoint nodes.",
    "min_degree": "Smaller number of connected segments at the two endpoint nodes.",
    "degree_asymmetry": "Absolute difference between the connection counts of the endpoint nodes.",
    "degree_ratio": "Larger connection count divided by (smaller connection count + 1).",
    "avg_clustering": "Mean clustering coefficient of the endpoints: connectivity among their neighbors.",
    "avg_pagerank": "Mean PageRank centrality of the two endpoint nodes in the network.",
    "max_pagerank": "Larger PageRank centrality of the two endpoint nodes in the network.",
    "component_size": "Number of junction nodes in the connected network component.",
    "cross_border": "1 if the start and end countries differ; otherwise 0.",
    "same_nuts3": "1 if the NUTS-3 entries at both endpoints match; otherwise 0.",
    "length_country_zscore": "Length deviation from the start-country mean / standard deviation (at least 1 km).",
    "length_country_median_ratio": "Segment length divided by the median length in the start country.",
    "length_size_zscore": "Length deviation from the size-class mean / standard deviation (at least 1 km).",
    "nuts3_combined_diameter_mean": "Average of the start- and end-region mean diameters in mm; training data only.",
    "chain_n_segments_weighted": "Number of segments in the detected pipeline corridor multiplied by corridor weight.",
    "chain_total_len_km_weighted": "Total corridor length in km multiplied by corridor weight.",
    "chain_is_endpoint_weighted": "Indicator for an end segment of the corridor multiplied by corridor weight.",
    "chain_pos_frac_weighted": "Relative segment position in the corridor (0 to 1) multiplied by corridor weight.",
    "chain_straightness_weighted": "Corridor straight-line distance / corridor length (capped at 5), multiplied by corridor weight.",
    "chain_size_weight": "Corridor weight: L = 1, M = 0.5; no corridor assignment = 0.",
    "parallel_count_weighted": "Number of segments in the detected parallel group multiplied by parallel weight.",
    "parallel_size_weight": "Parallel weight: L = 1, M = 0.5; no group assignment = 0.",
}

for size in ("S", "M", "L"):
    FEATURE_DESCRIPTIONS[f"size_{size}"] = f"1 if the pipeline belongs to size class {size}; otherwise 0."

for endpoint in ("start", "end"):
    for coordinate, label in (("longitude", "Longitude"), ("latitude", "Latitude")):
        FEATURE_DESCRIPTIONS[f"{endpoint}_{coordinate}"] = f"{label} at the segment {endpoint} in degrees."
    FEATURE_DESCRIPTIONS[f"{endpoint}_degree"] = f"Number of connected segments at the {endpoint} node."
    FEATURE_DESCRIPTIONS[f"{endpoint}_clustering"] = f"Clustering coefficient of the {endpoint} node: connectivity among its neighbors."
    FEATURE_DESCRIPTIONS[f"{endpoint}_pagerank"] = f"PageRank centrality of the {endpoint} node in the network."
    FEATURE_DESCRIPTIONS[f"country_{endpoint}_encoded"] = f"Numeric category code for the country at the {endpoint}; no ordinal meaning."
    FEATURE_DESCRIPTIONS[f"nuts3_{endpoint}_encoded"] = f"Numeric category code for the NUTS-3 region at the {endpoint}; no ordinal meaning."
    FEATURE_DESCRIPTIONS[f"nuts3_{endpoint}_present"] = f"1 if a NUTS-3 region entry is present at the {endpoint}; otherwise 0."

for stat, label in (("mean", "Mean"), ("median", "Median"), ("std", "Standard deviation"),
                    ("min", "Minimum"), ("max", "Maximum")):
    for prefix, context in (("neighbor", "directly neighboring segments"),
                            ("hop2", "second-hop neighbors, excluding direct neighbors")):
        if prefix == "neighbor" or stat in ("mean", "median", "std"):
            FEATURE_DESCRIPTIONS[f"{prefix}_{stat}_diameter"] = f"{label} of known diameters in mm among {context}."
    if stat in ("mean", "median"):
        for prefix, context in (("country_start", "the start country"), ("country_end", "the end country"),
                                ("size", "the same size class"),
                                ("nuts3_start", "the start NUTS-3 region"), ("nuts3_end", "the end NUTS-3 region")):
            FEATURE_DESCRIPTIONS[f"{prefix}_diameter_{stat}"] = f"{label} of diameters in {context} in mm; training data only."
    if stat in ("mean", "median", "std"):
        for prefix, context, weight in (("chain", "the pipeline corridor", "corridor weight"),
                                        ("parallel", "the parallel group", "parallel weight")):
            FEATURE_DESCRIPTIONS[f"{prefix}_diameter_{stat}_weighted"] = f"{label} of known diameters in {context} (mm), multiplied by {weight}."

FEATURE_DESCRIPTIONS["neighbor_count_known"] = "Number of directly neighboring segments with a known training diameter."
FEATURE_DESCRIPTIONS["hop2_count_known"] = "Number of second-hop neighbors with a known training diameter; excluding direct neighbors."


def describe_feature(name):
    """Return the human-readable description of an encoded model feature."""
    return FEATURE_DESCRIPTIONS.get(name, "Unknown model feature; no description available.")
