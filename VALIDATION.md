# Technical validation
- The three scripts read `data/raw/` and are started together by `run_all.py`.
- `rq1/run_analysis.py` was run from those files and rewrote `01_enrolment_by_stage.png`, `02_cohort_alignment.png`, `integrated_cohort_alignment.png` and the diagnostic tables. The six correlations match the report: pre-primary levels r = +0.825 (n = 13), primary +0.466 (n = 10), secondary +0.833 (n = 4); annual changes +0.768 (n = 12), +0.638 (n = 9), +0.773 (n = 3).
- This note records no elapsed time. A Restart Kernel and Run All of `CISC7204-Team05-Integrated.ipynb` is still outstanding. This file is not a Jupyter kernel log.
- The original preliminary notebook and the earlier teammate reports are not in this package.
