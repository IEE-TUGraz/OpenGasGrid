# Configuration

[← README](../README.md) · [Data](data.md) · **Configuration** · [Development](development.md)

Record every non-default setting with a released dataset.

## GUI options

- **Matching stages:** GEM, OSM, SciGRID_gas INET, and ODRÉ can be enabled independently. Disabling a stage changes coverage and provenance.
- **Project name:** sets the output folders `output/<name>_raw` and `output/<name>_approximated`. Approximation uses the raw project with that name, or the newest one.
- **Export format:** GeoJSON, CSV, or both. CSV projects are written to separate `_csv` folders.

## Short pipes

Pipelines listed by ID (column `id`, referring to `input/initial/topology/pipelines.geojson`) in the optional file `manual_input/shortpipes_manual.xlsx` are moved to `shortpipes.geojson` after matching. They receive IDs `SP_1`, `SP_2`, …, have the same attributes as `controlvalves.geojson`, and are excluded from the matching statistics. Without the file, no short pipes are created.

## Matching parameters

Main parameters of the route matching (constants in `python/matching/route_based_matching.py`):

| Parameter | GEM, INET | OSM |
|---|---|---|
| Projected arcs per endpoint | 5 | 3 |
| Candidate routes per start/end pair ($k$-shortest paths) | 4 | 4 |
| Maximum route length | 3 × L, at least 10 km | 2 × L, at least L + 2 km |
| Shape distance limit | min(35, max(6, 0.18 × L)) km | min(35, max(2, 0.35 × L)) km |
| Snap distance limit | min(35, max(8, 0.12 × L)) km | min(35, max(2.5, 0.25 × L)) km |
| Minimum similarity score | 0.70 | 0.70 |
| Segment chaining gap | – | 100 m |

L is the length of the source pipeline geometry. Similarity weights are 0.50 (shape), 0.20 (bearing), 0.15 (length), and 0.15 (snap).

## Coordinate systems and distances

| Purpose | Coordinate system / method |
|---|---|
| All input and output GeoJSON files | WGS 84 longitude–latitude (EPSG:4326) |
| Pipeline lengths (`length`) | Geodesic length on the WGS 84 ellipsoid (EPSG:7030, `pyproj.Geod`) |
| Route matching, ODRÉ matching, nearest-node links of point infrastructure | Great-circle (haversine) distances on longitude–latitude |
| Topology operations (compressor placement, splitting, endpoint repair) | Web Mercator (EPSG:3857); distance thresholds (e.g. the 50 m compressor gap, the 1 km endpoint repair) are converted to true metres |


The constants are defined in `python/matching/crs_config.py`.

## Diameter approximation

Missing diameters are predicted by an ExtraTrees classifier with engineered features (`python/approximation`). It predicts nominal diameters from DN100 to DN1200 in steps of 50 and DN1400 (`manual_input/candidate_diameters.xlsx`), restricted to the range of the pipeline size category, and is evaluated by ten-fold cross-validation (90 % training, 10 % testing). Most engineered features with high importance describe known diameters nearby: of directly connected pipelines (1-hop), of pipelines two connections away (2-hop), and of the same corridor or parallel group. Almost every pipeline with a known diameter has such information, but many pipelines that are approximated do not. The following settings in `python/approximation/config.py` control this and the method comparison:

| Setting | Default | Effect |
|---|---|---|
| `CV_FULL_NETWORK_GRAPH` | `True` | Cross-validation builds the network graph, corridors, and parallel groups from the full network, as the full-network prediction does. `False` uses the pipelines with known diameter only. |
| `NEIGHBOR_MASK_AUGMENTATION` | `True` | Every model with engineered features is trained on the training pipelines plus a copy of them with all neighbour information hidden, so that it learns to predict without it. |
| `NEIGHBOR_MASK_EVALUATION` | `True` | Cross-validation additionally evaluates the production model with the neighbour information of the test pipelines hidden step by step (information levels below). |
| `ET_REGRESSORS_ENABLED` | `False` | Includes the ExtraTrees regressors (without and with feature engineering) in the method comparison. By default, the comparison covers the statistical estimators and the ExtraTrees classifiers only. |

Each pipeline is assigned the information level of the nearest available known diameter:

| Level | Description (nearest known diameter) | Hidden in the masked evaluation |
|---|---|---|
| (1) | Directly connected arc | nothing |
| (2) | One intermediate connecting arc | 1-hop neighbour diameters |
| (3) | Pipeline route or parallel group arc | 1-hop and 2-hop neighbour diameters |
| (4) | None of the above | 1-hop and 2-hop neighbour diameters, corridor and parallel-group statistics |

Country, size-class, and NUTS-3 statistics stay available at every level. The results are written to `statistics/<name>/cl_information_levels.csv` (method comparison: `Method_Comparison/extraTrees_classifier_fe_information_levels.csv`). Each row gives the cross-validation metrics (MAE, MAPE, R², accuracy) at that level and the number and share of approximated pipelines at that level; the ordinary cross-validation (level (1)) describes pipelines with known neighbours only.

## Pressure

Country pressure limits are edited in `manual_input/pressure_mapping.xlsx`: collect operator values in the `raw` sheet; the workflow reads the reviewed `selected` sheet (`country_code`, `lower_limit_bar`, `mid_set_bar`, `upper_limit_bar`), i.e. the lower, intermediate, and upper limit of each country.

Missing pipeline limits are assigned by rule, using the minimum over the countries of the pipeline:

| Size | Upper limit | Lower limit |
|---|---|---|
| M, L | upper | intermediate |
| S | intermediate (upper if none) | lower |

Countries without survey data use the mean of the nearest surveyed countries; bands above 30 bar without an intermediate limit use their midpoint; pipelines without a country use the mean of the nearest pipelines with known limits. An OSM upper pressure for which no country band gives a lower limit below it (e.g. 24 bar on a size M pipeline) is discarded and approximated instead.

Each pipeline receives one pressure interval, which both end nodes use. At each node, pipelines are grouped by interval; each group gets its own node, connected in sequence by control valves (at compressor nodes, by compressor lines).

## Updating a dataset

**Update Dataset** enriches an existing project while keeping its IDs. Place the project in `input/update/<project>/` (at least `pipelines`, `nodes`, and `compressorstations`, as GeoJSON or CSV), then choose:

- **Yes** – repeat GEM and OSM matching, then approximate; or
- **No** – keep the matching and only re-approximate.

A matched value only replaces an existing value of equal or lower priority:

```text
Pipeline Research > GEM > OSM > INET > Country-Specific > Approximated
```

Unlike the provenance ranking in [Data](data.md#provenance-labels), this list has no `Compressor Research` or `ODRÉ`.


