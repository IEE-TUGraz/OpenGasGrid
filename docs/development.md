# Development

[← README](../README.md) · [Data](data.md) · [Configuration](configuration.md) · **Development**

## Code structure

`OpenGasGrid.py` is the entry point. All data processing lives in three packages under `python/`: `matching` (topology, matching, France, updates), `approximation` (diameters, pressures), and `dataset_statistics` (the files in `statistics/<name>`). Keep algorithms in these packages; the GUI only orchestrates.

Dataset creation runs in-process in a worker thread. Approximation, method comparison, updates, and the France size transfer run as subprocesses. The approximation scripts use flat imports (`import config`) and are started with `python/approximation` as working directory.

### Application

| Module | Responsibility | Main entry points |
|---|---|---|
| `OpenGasGrid.py` | Tkinter widgets, progress, and cancellation (`DatasetGUI`); paths, the creation sequence, subprocess launches, and GeoJSON/CSV export (`WorkflowEngine`). | `main`, `DatasetGUI`, `WorkflowEngine` |
| `python/geojson_io.py` | GeoPandas compatibility layer so IDs and properties are read and written consistently. | `install_geopandas_geojson_io` |

### Matching (`python/matching`)

| Module | Responsibility | Main entry points |
|---|---|---|
| `input_preparation.py` | Prepares the GEM, OSM, INET, ODRÉ, and power plant inputs in `input/initial/prepared` from the unchanged downloads in `input/initial/raw_input` (selection rules in [Data](data.md#input-files)). | `prepare_inputs`, `has_input` |
| `preprocessing.py` | Converts the curated Excel inputs, adds researched pipelines, parses GEM and OSM records. | `convert_excel_to_geojson`, `convert_gem_productions_to_geojson`, `add_manual_input`, `parse_gem`, `parse_osm` |
| `postprocessing.py` | Integrates point infrastructure, splits lines at compressors and crossings, moves manually listed short pipes to their own layer, assigns countries and NUTS-3 regions, applies the final schema, validates the topology. | `add_points_to_topology`, `finalize_pipeline_crossings`, `add_country_and_nuts`, `assign_pipeline_regions`, `extract_shortpipes`, `structure_final_output`, `validate_final_topology`, `propagate_pressure_to_nodes` |
| `route_based_matching.py` | One route-matching implementation for all sources: graph construction, virtual-node routing, similarity scoring, diagnostics. Source-specific parameters, eligibility, and transfer rules (GEM, chained OSM, INET gap filling) are kept separate inside the module. | `gem_graph_match`, `osm_graph_match`, `inet_graph_match`, `reformat_geojson`, `plot_matching_results` |
| `france_distribution.py` | Orchestrates the France workflow and its temporary files. | `france_distribution_match` |
| `france_size_transfer.py` | Reconstructs diameters from departmental distributions, routes the French geometries through the topology, transfers the results, writes France diagnostics. Standalone script. | `reconstruct_diameters`, `transfer_diameters_to_size_topology`, `best_route`, `main` |
| `update_dataset.py` | Copies an existing project, prepares GEM/OSM from `raw_input`, re-matches eligible GEM/OSM attributes, restores protected values, starts re-approximation. | `run`, `main` |
| `final_layer_schema.py` | Final attribute names and order of every layer, provenance labels. | `COLUMNS`, `PROVENANCE_LABELS` |
| `crs_config.py` | CRS constants, validation, and reprojection; documents which coordinate system is used where (see [Configuration](configuration.md#coordinate-systems-and-distances)). | `ensure_crs`, `reproject_for_postprocessing` |

### Approximation (`python/approximation`)

| Module | Responsibility | Main entry points |
|---|---|---|
| `main.py` | Top-level workflow: evaluates the production method, predicts the full network, writes outputs, starts pressure approximation. `--comparison-only` evaluates all methods without changing the network. | `main`, `run_evaluation`, `run_full_network_prediction`, `save_outputs`, `run_method_comparison_cli` |
| `config.py` | Paths and environment overrides, seeds, folds, country undersampling, neighbour masking and information levels, size bounds, model settings (constants only). | – |
| `data_loading.py` | Loads and normalizes pipelines, separates known and unknown diameters, snaps known diameters to the permitted classes. | `load_geojson`, `load_geojson_full`, `load_allowed_diameters`, `snap_known_diameters_to_allowed` |
| `cross_validation.py` | Reproducible train/test splits shared by all methods, country undersampling of the training rows, country code normalization. | `make_kfold_splits`, `undersample_train_by_country`, `normalize_country_codes` |
| `country_metrics.py` | Per-country metrics of the cross-validation strategies in the method comparison (pooled and paired per fold). | `country_metric_tables` |
| `feature_engineering.py` | Leakage-aware geometry, topology, neighbor, chain, and parallel-pipeline features, built identically for training and prediction; neighbour-information masking and information levels (see [Configuration](configuration.md#diameter-approximation)). | `FeatureBuilder`, `FeatureBuilder.masked_engineered_features`, `FeatureBuilder.information_levels`, `compute_topology_features`, `compute_pipeline_chains`, `compute_parallel_pipelines` |
| `models.py` | All comparison methods, registered in `ALL_METHODS`, and the production prediction with size bounds. Models with engineered features are trained with a masked copy of the training rows. | `method_*`, `predict_full_network` |
| `evaluation.py` | Per-fold and aggregate metrics, row-level prediction table. | `compute_metrics`, `build_predictions_frame` |
| `pressure_workflow.py` | Pressure orchestration for a whole project: input normalization, pipeline and node propagation, control valves and compressor lines at nodes split by pressure, node renumbering, reports, provenance cleanup. | `run_pressure_approximation` |
| `pressure_assignment.py` | Core pressure logic: country ranges and fallbacks, country adjacency, size-based pressures, band rule, reports and maps. Also runnable standalone. | `load_pressure_ranges`, `approximate_country_ranges`, `pressure_for_size`, `enforce_pressure_band_rule`, `process` |

### Statistics (`python/dataset_statistics`)

Imported as `python.dataset_statistics` by `OpenGasGrid.py` and as `dataset_statistics` by the approximation scripts, so the modules import each other relatively. Only `approximation.py` imports NumPy and pandas at module level.

| Module | Responsibility | Main entry points |
|---|---|---|
| `dataset_workbook.py` | `Dataset_Statistics.xlsx`: overview and matching sheets after dataset creation, `Approximation Features` sheet during the diameter approximation, diameter and pressure availability after approximation. | `write_dataset_statistics`, `write_feature_statistics`, `update_dataset_availability_statistics` |
| `approximation.py` | `cl_mae_mape_accuracy_per_size.csv`, `cl_true_vs_predicted_density.csv`, `cl_information_levels.csv`, `diam_dist_comparison_thisDataset.csv`, and the files in `Method_Comparison/`. Built from the in-memory results of `main.py`; approximation settings are passed in. | `write_production_statistics`, `write_method_comparison` |
| `network.py` | `pressure_dist_thisDataset_{L,M,S}.csv` and `inventory_parity_thisDataset.csv`, from the approximated layers. | `write_network_statistics` |
| `summary.py` | Values shown in the GUI after a run. | `collect_dataset_statistics`, `read_approximation_metrics` |
| `feature_descriptions.py` | Descriptions of the encoded model features for the feature-weight sheets. | `describe_feature` |
| `common.py` | Lengths, shares, published provenance labels, and the sources that count as available. | `DIAMETER_AVAILABLE_SOURCES`, `PRESSURE_AVAILABLE_SOURCES` |

Names starting with `_` are internal; everything else is public and documented in its docstring.

## Adding a pipeline source
Add its raw file pattern and a preparation function to `input_preparation.py`, normalize its units and fields in an import adapter, define its eligibility, overwrite rules, and priority, reuse the routing helpers in `route_based_matching.py`, write provenance and diagnostics, and support it in `update_dataset.py`.

## Adding a diameter approximation method
Add it to `ALL_METHODS` in `models.py`. It must return a dict with `method`, `model_family`, `feature_set`, `predictions`, `best_params`, and `feature_importances` (classifiers also report accuracy), fit preprocessing on training data only, and use the shared splits.

