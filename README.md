# CISC-7204-data-science-team-project-Class-L-Team-05
# Falling Births and Macao's Schools
### Enrolment shifts, resource indicators and cohort scenarios

Semester project final report — CISC7204 Class L, Team 05

## Problem / Research Question

Non-tertiary schooling in Macao (pre-primary, primary, secondary) is not three independent populations — it is the same children at different ages. Recorded live births fell 61% between 2014 and 2025 (7,360 → 2,870), yet total stage enrolment in 2025/26 was still within 0.2% of its 2024/25 peak. The total hides the composition change.

The project asks:

- **RQ1** — When did the birth decline reach each education stage?
- **RQ2** — How did public expenditure move with enrolment?
- **RQ3** — Did resource use inside the system shift (class size, pupils per teacher, school size)?

## Dataset Source and Usage Permissions

All data are **published secondary series** from Macao government sources; no new data were collected. Eight published tables were merged on a common academic-year key:

- Recorded live births and crude birth rate — **DSEC** (Statistics and Census Service)
- Enrolment by stage (pre-primary, primary, secondary) — **DSEC**
- Nominal non-tertiary public expenditure — **IAS** (Education and Youth Development Bureau)
- Pupil–teacher ratio, average class size, number of schools — **DSEC**

These are publicly released official statistics used for academic analysis. No passwords, API keys, personal data or restricted datasets are included in this repository.

**Scope note:** the birth file carries no residence flag, so the report uses published live-birth registrations for the whole population of Macao, not "local-resident births" as the October proposal had labelled them. This is stated as a scope correction in Section 1.6 of the report.

## Methods and Tools

- **Language / environment:** Python (see `requirements.txt`), Jupyter notebook
- **Data handling:** pandas — eight tables merged on year key, data-quality assessment and preparation log
- **Analysis:**
  - Pearson *r* on matched pairs, reported **in levels and in first differences**, with *n* printed (to separate shared trend from year-to-year co-movement)
  - Cohort model vs. two naive baselines, scored by mean absolute error on eight held-out pre-primary years
  - Lag sensitivity: lags 2–5 re-run on one common 2015–2025 window
  - Conditional pre-primary scenarios from birth cohorts
  - Provider-mix concentration (Herfindahl–Hirschman index) as supplementary analysis
- **Visualization:** matplotlib — Figures 1–10 plus four pilot figures

## Key Findings and One Limitation

**Key finding.** The important change is not in the total but in its composition, and composition changes have a cohort timetable. Pre-primary enrolment peaked in 2019/20 (19,265) and then fell to 13,756 by 2025/26 (−28.6%); secondary enrolment was still *rising* over the same window (26,022 in 2018/19 → 35,048 in 2025/26, +34.7%). The stage turning points are separated by roughly four and five years. The birth-to-pre-primary association is positive in levels (*r* = 0.825, *n* = 13) and cleaner than the birth-to-secondary link (*r* = 0.833 but *n* = 4), which the report treats as a remark rather than a finding. Nominal non-tertiary expenditure rose 205.8% while three-stage enrolment rose 20.0% over the matched years.

**One limitation.** A trend can manufacture a correlation. The level correlations are inflated by shared upward/downward trends; the report therefore reports level *r* against first-difference *r* on the same window and refuses to treat the level coefficient as evidence of a lag effect. The lag is also a choice made after seeing the data, and the choice is defended explicitly (lags 2–5 re-run on a common window). The data cannot establish causation, and the report says so in Sections 5.1–5.9.

## Instructions for Running the Analysis

```bash
1. Unzip the project archive (cisc7204-Class_L-Team_05-FinalProjectArchive), and open a terminal in the folder that contains `run_all.py`.
2. Create and activate a virtual environment: `python -m venv .venv`, then `.venv\Scripts\Activate.ps1` on Windows or `source .venv/bin/activate` elsewhere.
3. Install the dependencies: `python -m pip install -r requirements.txt`.
4. Start JupyterLab: `python -m jupyter lab`.
5. Open `CISC7204-Team05-Integrated.ipynb`, choose the environment, and run Restart Kernel and Run All Cells. The source files are in `data/raw/`.
6. Confirm that P1–P4 have been written to `pilot_figures/`, and that `rq1/`, `rq2/` and `rq3/outputs/` have been rewritten.
