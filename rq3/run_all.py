"""
Reproduce the complete RQ3 deliverable from the raw CSVs.

Usage (from the project root, i.e. the folder that contains ``src/``):

    python run_all.py                 # tables + figures + results.json
    python run_all.py --no-figures    # tables only (fast)

Outputs
-------
outputs/tables/*.csv               22 numbered result tables
outputs/RQ3_result_tables.xlsx     the same tables as one formatted workbook
outputs/figures/*.png              15 publication-ready figures at 300 dpi
outputs/results.json               every headline number quoted in the report
data/processed/rq3_panel.csv       the analysis panel with derived columns
"""

from __future__ import annotations

import sys

from src.pipeline import run

if __name__ == "__main__":
    run(figures="--no-figures" not in sys.argv)
