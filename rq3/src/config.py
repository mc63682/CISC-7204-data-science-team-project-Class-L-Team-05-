"""
RQ3 -- Resource concentration in Macao's non-tertiary education system.

config.py
=========
Single place for paths, category orders, labels and plot styling so that the
pipeline, the notebook and the report all speak the same language.

Project     : CISC 7204 Team 5 -- RQ3 (Xu Zhaoheng)
Data cut    : school years 2021/22 - 2025/26 (5 years) for the school-type panel,
              calendar years 2010-2025 for live births,
              school years 2010/11 - 2025/26 for the system-level master table.
"""

from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------- #
# 1. Paths
# --------------------------------------------------------------------------- #
SRC_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SRC_DIR.parent
ARCHIVE_DIR = PROJECT_DIR.parent
RAW_DIR = ARCHIVE_DIR / "data" / "raw"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
OUT_DIR = PROJECT_DIR / "outputs"
FIG_DIR = OUT_DIR / "figures"
TABLE_DIR = OUT_DIR / "tables"

for _d in (PROCESSED_DIR, FIG_DIR, TABLE_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------- #
# 2. Raw files
# --------------------------------------------------------------------------- #
FP_PANEL = RAW_DIR / "09_school_type_panel_2021_2026.csv"
FP_MASTER = RAW_DIR / "10_master_table.csv"
FP_BIRTHS = RAW_DIR / "02_live_births_2010_2025.csv"
FP_BIRTH_RATE = RAW_DIR / "01_birth_rate_2000_2025.csv"
FP_PTR_DSEC = RAW_DIR / "08_pt_ratio_2010_2026.csv"
FP_ENROL = RAW_DIR / "06_students_enrolled_2010_2026.csv"
FP_TEACHERS = RAW_DIR / "07_teachers_2010_2026.csv"
FP_CLASS_SIZE = RAW_DIR / "03_avg_class_size_2019_2025.csv"

# --------------------------------------------------------------------------- #
# 3. Category definitions (order is used everywhere: tables, stacks, legends)
# --------------------------------------------------------------------------- #
STAGES = ["preprimary", "primary", "secondary"]
STAGE_ZH = {"preprimary": "幼兒", "primary": "小學", "secondary": "中學"}
STAGE_LABEL = {
    "preprimary": "Pre-primary",
    "primary": "Primary",
    "secondary": "Secondary",
}

TYPES = ["free_public", "free_private", "nonfree_private", "nonlocal_private"]
TYPE_ZH = {
    "free_public": "免費公立",
    "free_private": "免費私立",
    "nonfree_private": "非免費私立",
    "nonlocal_private": "非本地學制私立",
}
TYPE_LABEL = {
    "free_public": "Free public",
    "free_private": "Free private",
    "nonfree_private": "Non-free private",
    "nonlocal_private": "Non-local curriculum",
}
TYPE_LABEL_LONG = {
    "free_public": "Free public schools",
    "free_private": "Free private schools (subsidised)",
    "nonfree_private": "Non-free private schools",
    "nonlocal_private": "Non-local-curriculum private schools",
}

# The three resource dimensions carried by the panel.
DIMS = ["students", "classes", "teachers"]
DIM_LABEL = {
    "students": "Students",
    "classes": "Classes",
    "teachers": "Teachers",
}

YEARS = [2021, 2022, 2023, 2024, 2025]          # start year of the school year
YEAR_LABEL = {y: f"{y}/{str(y + 1)[-2:]}" for y in YEARS}
YEAR_LABEL_SHORT = {y: f"{str(y)[-2:]}/{str(y + 1)[-2:]}" for y in YEARS}

# Cohort structure used to align live births with enrolments.
# Pre-primary = 3 years, primary = 6 years, secondary = 6 years.
STAGE_LENGTH = {"preprimary": 3, "primary": 6, "secondary": 6}
# Birth-year lags feeding each stage in school year Y (inclusive): a pre-primary
# cohort in Y/(Y+1) was born in Y-3, Y-4 and Y-5; a primary cohort in Y-6..Y-11.
COHORT_LAGS = {"preprimary": (3, 5), "primary": (6, 11), "secondary": (12, 17)}

# --------------------------------------------------------------------------- #
# 4. Styling -- team conventions (English-only figures, Arial) are kept so that
#    RQ3 figures sit next to the RQ1 / RQ2 figures without visual friction.
# --------------------------------------------------------------------------- #
STAGE_COLOR = {
    "preprimary": "#C0392B",   # same red used in the team's Figure 1
    "primary": "#2874A6",      # same blue
    "secondary": "#1E8449",    # same green
}
TYPE_COLOR = {
    "free_public": "#0B3954",
    "free_private": "#2A9D8F",
    "nonfree_private": "#E76F51",
    "nonlocal_private": "#C9A227",
}
TYPE_MARKER = {
    "free_public": "o",
    "free_private": "s",
    "nonfree_private": "^",
    "nonlocal_private": "D",
}
DIM_COLOR = {
    "students": "#1F4E79",
    "classes": "#7F8C8D",
    "teachers": "#B7791F",
}
NEUTRAL = "#34495E"
GRID = "#D5D8DC"
ACCENT = "#B03A2E"

FIGSIZE_WIDE = (13.5, 6.4)
FIGSIZE_TALL = (12.0, 10.5)
DPI = 300

FONT_FAMILY = "Arial"

RC = {
    "figure.dpi": 120,
    "savefig.dpi": DPI,
    "savefig.bbox": "tight",
    "savefig.facecolor": "white",
    "font.family": "sans-serif",
    "font.sans-serif": [FONT_FAMILY, "DejaVu Sans"],
    "font.size": 10.5,
    "axes.titlesize": 12.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.edgecolor": "#4D5656",
    "axes.linewidth": 0.9,
    "axes.grid": True,
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.color": GRID,
    "grid.linewidth": 0.7,
    "grid.alpha": 0.9,
    "legend.frameon": False,
    "legend.fontsize": 9.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "xtick.color": "#2C3E50",
    "ytick.color": "#2C3E50",
    "text.color": "#1B2631",
    "axes.labelcolor": "#1B2631",
    "axes.unicode_minus": False,
}

SOURCE_PANEL = ("Source: DSEDJ Education Statistics Yearbook, school-type tables "
                "2021/22-2025/26; own calculations.")
SOURCE_BIRTHS = ("Source: DSEC live births (2010-2025) and DSEDJ enrolment statistics; "
                 "own calculations.")

# Number of provider categories in the HHI.  Fixed at 4 by the data design.
N_TYPES = len(TYPES)
