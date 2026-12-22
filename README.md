<img src="docs/assets/OpenGasGrid_light.png#gh-light-mode-only" alt="OpenGasGrid logo" width="800">
<img src="docs/assets/OpenGasGrid_dark.png#gh-dark-mode-only" alt="OpenGasGrid logo" width="800">

# OpenGasGrid

This repository contains the code to construct OpenGasGrid, an open dataset of the European gas infrastructure for energy system modeling.


OpenGasGrid builds on a detailed representation of the gas transmission network, created through heads-up digitization and georeferencing of the 2024 ENTSOG/GIE System Capacity Map.
This network is enriched with pipeline data from open sources, including Global Energy Monitor (GEM), OpenStreetMap (OSM), and SciGRID_gas INET (INET), assigned through graph-based route matching with plausibility checks, and with pipeline diameters for France reconstructed from Open Data Réseaux-Énergies (ODRÉ).
Missing pipeline diameters are approximated using an ExtraTrees classifier with feature engineering, while missing upper and lower operating pressure limits are approximated through rule-based assignment.
Compressor stations, gas production sites, gas storage sites (Gas Infrastructure Europe, GIE), gas-fired power plants, and LNG terminals are integrated into the network topology, with control valves connecting different pressure levels.
OpenGasGrid can be visualized, modified, and extended using [QGas](https://doi.org/10.1016/j.softx.2026.103013), an interactive open-source gas infrastructure toolkit available on [GitHub](https://github.com/IEE-TUGraz/QGas).

The OpenGasGrid dataset is available on [Zenodo](https://doi.org/10.5281/zenodo.24751862) under the [Open Database License (ODbL) v1.0](https://opendatacommons.org/licenses/odbl/1-0/), and the code is released under the MIT License.


## Documentation

| Document | Content |
|---|---|
| [Data](docs/data.md) | Data sources, input files, output layers, and provenance labels. |
| [Configuration](docs/configuration.md) | Parameters, matching thresholds, coordinate systems, and updating an existing dataset. |
| [Development](docs/development.md) | Code structure, Python modules, and adding data sources and approximation methods. |

## Installation

Usage requires a 64-bit Conda installation (Anaconda or Miniconda). Clone the repository with its [Conda Activation Scripts](https://github.com/IEE-TUGraz/Conda-Activation-Scripts) submodule and create the `OpenGasGrid` environment from `environment.yml`:

```bash
git clone --recurse-submodules https://github.com/IEE-TUGraz/OpenGasGrid.git
cd OpenGasGrid

# Windows
Conda-Activation-Scripts\activate_environment_windows.bat
# Linux / macOS
source Conda-Activation-Scripts/activate_environment_unix.sh
```

If you cloned without submodules, run `git submodule update --init --recursive`. Re-run the activation script after `environment.yml` changes.

## Quick start

To reconstruct a published version of the OpenGasGrid dataset, unzip the input data bundle (`OpenGasGrid_input.zip`) of the corresponding [Zenodo record](https://doi.org/10.5281/zenodo.24751862) into `input` (it contains the folder `initial`) and follow the steps below.

1. Starting the application from the repository root `OpenGasGrid.py` opens the GUI window.


   ![Main window](docs/assets/01-main-window.png)


2. Enter a project folder name (e.g. `OpenGasGrid`), enable the four matching stages (GEM, OSM, SciGRID_gas INET, ODRÉ), and select GeoJSON and/or CSV as the output format.


3. **Start Dataset Creation**
Prepares the source inputs from `input/initial/raw_input` and builds the network graph from the digitized topology (see [Data](docs/data.md#input-files)).
Matches pipelines from GEM, OSM, and INET through graph-based route matching, reconstructs diameters in France from ODRÉ, and transfers pipeline attributes by source priority (internet survey > GEM > OSM > INET > ODRÉ).
Integrates compressor stations, production sites, storage sites, power plants, and LNG terminals into the network.
Writes the resulting dataset to `output/<name>_raw`.


4. **Start Approximation**
Approximates missing pipeline diameters using an ExtraTrees classifier with feature engineering, and missing upper and lower operating pressure limits through rule-based assignment using country-specific pressure limits.
Transfers the pressure limits to the nodes, distinguishes nodes by their pressure levels, and connects pipelines with different operating pressure limits through control valves.
Writes the resulting dataset to `output/<name>_approximated` and the dataset statistics to `statistics/<name>`.


5. **Done**. You have reconstructed the OpenGasGrid dataset. The dataset can be visualized in [QGas](https://github.com/IEE-TUGraz/QGas).

### Further Operations

**Start Method Comparison**.
Evaluates all diameter approximation methods by cross-validation on pipelines with known diameters, without modifying the dataset. Writes the results to `statistics/<name>/Method_Comparison`.

**Update Dataset**.
Re-matches pipelines and/or re-approximates missing attributes in an existing dataset provided in `input/update`, while preserving existing IDs (see [Configuration](docs/configuration.md#updating-a-dataset)).

## Repository structure

```text
OpenGasGrid/
├── OpenGasGrid.py              desktop application and workflow orchestration
├── environment.yml             Conda environment (OpenGasGrid)
├── Conda-Activation-Scripts/   submodule with the environment activation scripts
├── python/
│   ├── matching/               topology, graph matching, France reconstruction, updates
│   ├── approximation/          diameter and pressure approximation, evaluation
│   └── dataset_statistics/     statistics workbooks and CSV files in statistics/<name>
├── input/
│   ├── initial/                inputs for a new dataset
│   │   ├── raw_input/          unchanged source downloads
│   │   ├── manual_input/       spreadsheets compiled by the authors
│   │   ├── topology/           digitized network topology
│   │   ├── regions/            NUTS-based regions
│   │   └── prepared/           generated from raw_input and manual_input
│   └── update/                 existing projects to update
├── output/                     generated datasets (<name>_raw, <name>_approximated)
├── statistics/                 dataset statistics and method comparison (<name>)
└── docs/                       documentation
```

## Citation
If you use OpenGasGrid, please cite the paper and the dataset version:

```bibtex
@article{Klatzer2026OpenGasGrid,
  author  = {Klatzer, Thomas and Quantschnig, Marco and Werner, Yannick and Wogrin, Sonja},
  title   = {European gas infrastructure data for energy system modeling},
  journal = {arXiv preprint},
  year    = {2026},
  doi     = {https://arxiv.org/abs/2612.32256}
}
```
```bibtex
@dataset{Klatzer2026OpenGasGridData,
  author    = {Klatzer, Thomas and Quantschnig, Marco and Werner, Yannick and Wogrin, Sonja},
  title     = {OpenGasGrid -- European gas infrastructure data for energy system modeling},
  version   = {v0.1},
  publisher = {Zenodo},
  year      = {2026},
  doi       = {10.5281/zenodo.24751862},
  note      = {Licensed under ODbL 1.0. Contains information from {\copyright} OpenStreetMap contributors and further sources listed in LICENSE.md of the Zenodo record}
}
```

## License and funding
The code is released under the [MIT License](LICENSE). Input data retrieved from an OpenGasGrid [Zenodo record](https://zenodo.org/communities/opengasgrid/records?q=&l=list&p=1&s=10&sort=newest) are licensed under their respective licenses, listed in `LICENSE.md` of the Zenodo record. The OpenGasGrid dataset is available under the [Open Database License (ODbL) v1.0](https://opendatacommons.org/licenses/odbl/1-0/).
Under the ODbL, a database derived from OpenGasGrid that is shared publicly must also be made available under the ODbL.

This work is part of the project iKlimEt (FO999910627), which has received funding in the framework of "Energieforschung", a research and technology program of the Klima- und Energiefonds.

## Use of AI tools
During the development of the OpenGasGrid workflow, GitHub Copilot, supported by Claude Sonnet 4.5, Claude Sonnet 4.6, and GPT-5.1 Codex, and Claude Code (Anthropic), supported by Claude Opus 5.5, were used to assist with writing and refactoring code and drafting the software documentation. All AI-assisted output was reviewed, tested, and validated by the authors. All methodological choices, data processing decisions, analyses, and conclusions were made by the authors, who remain accountable for them.
