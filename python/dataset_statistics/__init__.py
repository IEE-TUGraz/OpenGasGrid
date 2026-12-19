# =============================================================================
# OpenGasGrid RESEARCH SOFTWARE - MODULE INFORMATION
# File: __init__.py
# Module role: Package marker for the dataset statistics written to statistics/<project>.
# Top-level functions: None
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
"""Statistics files of an OpenGasGrid project.

The package is imported as ``python.dataset_statistics`` by ``OpenGasGrid.py``
and as ``dataset_statistics`` by the approximation scripts, which run with
``python/`` on ``sys.path``. Modules therefore import each other relatively.

* ``dataset_workbook``: ``Dataset_Statistics.xlsx``
* ``approximation``: ``cl_*.csv``, ``diam_dist_comparison_thisDataset.csv``
  and the files in ``Method_Comparison/``
* ``network``: ``pressure_dist_thisDataset_{L,M,S}.csv`` and
  ``inventory_parity_thisDataset.csv``
* ``summary``: values shown in the GUI after a run

Only ``approximation`` imports NumPy and pandas at module level; the other
modules import their third-party packages inside the functions, so the GUI
can import them before the conda DLL paths are set.
"""
