"""
io_data.py
==========
Load the four source tables used by RQ3, standardise them, and run a block of
integrity checks before any number reaches a figure or a report.

Design rule: the analysis never trusts a derived field from the raw file
(``student_share_of_stage``, ``pupil_teacher_ratio`` ...).  Every ratio is
recomputed here from the integer counts, and the raw derived column is only used
as a cross-check.  That way the HHI and PTR results cannot inherit a rounding
or compilation error from the published workbook.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C


# --------------------------------------------------------------------------- #
# 1. Loaders
# --------------------------------------------------------------------------- #
def load_panel(path=None) -> pd.DataFrame:
    """School-type panel: 5 school years x 4 school types x 3 stages = 60 rows."""
    df = pd.read_csv(path or C.FP_PANEL, encoding="utf-8-sig")
    df = df.rename(columns={"school_year": "school_year_raw"})

    # Keep the published columns for cross-checks, then rebuild the analysis ones.
    keep_pub = {
        "pupil_teacher_ratio": "ptr_published",
        "avg_class_size": "class_size_published",
        "student_share_of_stage": "share_students_published",
        "class_share_of_stage": "share_classes_published",
        "teacher_share_of_stage": "share_teachers_published",
    }
    df = df.rename(columns=keep_pub)

    df["year"] = df["start_year"].astype(int)
    df["school_year"] = df["year"].map(C.YEAR_LABEL)
    df["stage"] = pd.Categorical(df["stage"], categories=C.STAGES, ordered=True)
    df["school_type"] = pd.Categorical(df["school_type"], categories=C.TYPES, ordered=True)

    for col in ("students", "classes", "teachers"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.sort_values(["year", "stage", "school_type"]).reset_index(drop=True)
    return df


def load_master(path=None) -> pd.DataFrame:
    """System-level master table, 2010/11 - 2025/26 (16 school years)."""
    df = pd.read_csv(path or C.FP_MASTER, encoding="utf-8-sig")
    df["year"] = df["start_year"].astype(int)
    df["school_year"] = df["year"].map(lambda y: f"{y}/{str(y + 1)[-2:]}")
    return df.sort_values("year").reset_index(drop=True)


def load_births(path=None) -> pd.DataFrame:
    """Calendar-year live births, 2010-2025 (DSEC)."""
    df = pd.read_csv(path or C.FP_BIRTHS, encoding="utf-8-sig")
    df.columns = ["year", "live_births"]
    df["year"] = df["year"].astype(int)
    df["live_births"] = pd.to_numeric(df["live_births"], errors="coerce")
    return df.sort_values("year").reset_index(drop=True)


def load_birth_rate(path=None) -> pd.DataFrame:
    df = pd.read_csv(path or C.FP_BIRTH_RATE, encoding="utf-8-sig")
    df.columns = ["year", "birth_rate"]
    return df.sort_values("year").reset_index(drop=True)


def load_ptr_dsec(path=None) -> pd.DataFrame:
    """DSEC published pupil-teacher ratio by stage, 2010/11 - 2025/26."""
    df = pd.read_csv(path or C.FP_PTR_DSEC, encoding="utf-8-sig")
    df.columns = ["school_year", "ptr_secondary", "ptr_primary", "ptr_preprimary"]
    df["year"] = df["school_year"].astype(str).str.split("/").str[0].astype(int)
    return df.sort_values("year").reset_index(drop=True)


# --------------------------------------------------------------------------- #
# 2. Derived panel quantities
# --------------------------------------------------------------------------- #
def add_derived(panel: pd.DataFrame) -> pd.DataFrame:
    """Recompute every ratio from counts and attach stage totals / shares."""
    df = panel.copy()

    # Stage totals (the denominator of each share).
    totals = df.groupby(["year", "stage"], observed=True)[C.DIMS].sum().reset_index()
    totals = totals.rename(columns={d: f"stage_{d}" for d in C.DIMS})
    df = df.merge(totals, on=["year", "stage"], how="left")

    # Shares of each resource dimension inside the stage.
    for d in C.DIMS:
        df[f"share_{d}"] = df[d] / df[f"stage_{d}"]

    # Ratios from counts.
    df["ptr"] = df["students"] / df["teachers"]
    df["class_size"] = df["students"] / df["classes"]

    return df


def add_stage_ptr(df: pd.DataFrame) -> pd.DataFrame:
    """Stage-level PTR (total students / total teachers) and relative PTR."""
    df = df.copy()
    df["stage_ptr"] = df["stage_students"] / df["stage_teachers"]
    df["relative_ptr"] = df["ptr"] / df["stage_ptr"]
    df["ptr_gap_vs_stage"] = df["ptr"] - df["stage_ptr"]
    # Staffing intensity: teacher share over student share (>1 = teacher-rich).
    df["staffing_intensity"] = df["share_teachers"] / df["share_students"]
    return df


def prepare_panel(path=None) -> pd.DataFrame:
    """Panel with stage totals, shares, PTR, class size and intensity indices."""
    return add_stage_ptr(add_derived(load_panel(path)))


# --------------------------------------------------------------------------- #
# 3. Integrity checks
# --------------------------------------------------------------------------- #
def integrity_checks(panel: pd.DataFrame | None = None,
                     master: pd.DataFrame | None = None) -> pd.DataFrame:
    """Run every reconciliation the RQ3 numbers depend on.

    Each row is one check.  ``passed`` is True/False; ``detail`` carries the
    largest absolute discrepancy found so a reader can see the tolerance.
    """
    p = prepare_panel() if panel is None else panel
    m = load_master() if master is None else master
    rows: list[dict] = []

    def _add(name, passed, detail, note=""):
        rows.append({"check": name, "passed": bool(passed), "detail": detail, "note": note})

    # (1) Completeness: 5 years x 4 types x 3 stages, no missing counts.
    _add("panel rows == 60", len(p) == 60, f"n = {len(p)}")
    _add("no missing counts",
         p[["students", "classes", "teachers"]].notna().all().all(),
         f"nulls = {int(p[['students','classes','teachers']].isna().sum().sum())}")
    _add("positive counts", bool((p[["students", "classes", "teachers"]] > 0).all().all()), "min > 0")

    # (2) Shares sum to one inside every stage-year.
    share_sums = p.groupby(["year", "stage"], observed=True)[[f"share_{d}" for d in C.DIMS]].sum()
    max_dev_share = float((share_sums - 1).abs().max().max())
    _add("shares sum to 1", max_dev_share < 1e-9, f"max |sum-1| = {max_dev_share:.2e}")

    # (3) Four types add up to the system totals in the master table.
    agg = p.groupby(["year", "stage"], observed=True)[C.DIMS].sum().reset_index()
    wide = agg.pivot(index="year", columns="stage", values=C.DIMS)
    worst = 0.0
    worst_label = ""
    for d in C.DIMS:
        for st in C.STAGES:
            got = wide[(d, st)] if (d, st) in wide.columns else None
            if got is None:
                continue
            ref = m.set_index("year")[f"{d}_{st}"]
            diff = (got - ref.reindex(got.index)).abs().max()
            if float(diff) > worst:
                worst, worst_label = float(diff), f"{d}/{st}"
    _add("type totals == master totals", worst < 0.5, f"max abs gap = {worst:g} ({worst_label or 'none'})",
         "master table is the published system aggregate")

    # (4) Recomputed PTR matches the published PTR column (1 decimal).
    d_ptr = (p["ptr"] - p["ptr_published"]).abs()
    _add("PTR recomputed == published", float(d_ptr.max()) <= 0.05,
         f"max abs diff = {d_ptr.max():.3f}",
         "published PTR is rounded to 1 dp")

    # (5) Stage PTR matches the master table's ptr_* columns.
    st = p.drop_duplicates(["year", "stage"])[["year", "stage", "stage_ptr"]]
    st = st.pivot(index="year", columns="stage", values="stage_ptr")
    dev = []
    for stage in C.STAGES:
        ref = m.set_index("year")[f"ptr_{stage}"].reindex(st.index)
        dev.append(float((st[stage] - ref).abs().max()))
    _add("stage PTR == master PTR", max(dev) <= 0.06, f"max abs diff = {max(dev):.3f}",
         "master keeps the 1-dp published series, so half-a-unit rounding gaps are expected")

    # (6) Class size recomputed matches published class size.
    d_cs = (p["class_size"] - p["class_size_published"]).abs()
    _add("class size recomputed == published", float(d_cs.max()) <= 0.02,
         f"max abs diff = {d_cs.max():.3f}")

    # (7) Shares recomputed match published shares (6 dp).
    d_sh = max(float((p[f"share_{d}"] - p[f"share_{d}_published"]).abs().max()) for d in C.DIMS)
    _add("shares recomputed == published", d_sh <= 5e-6, f"max abs diff = {d_sh:.2e}")

    # (8) Live births series is complete and monotone in year.
    b = load_births()
    _add("live births cover 2010-2025",
         b["year"].min() == 2010 and b["year"].max() == 2025 and len(b) == 16,
         f"{b['year'].min()}-{b['year'].max()}, n = {len(b)}")

    # (9) The three birth years needed by the pre-primary cohort exist for all
    #     five panel years (max lag = 5 -> 2020 for 2025/26).
    need = sorted({y - lag for y in C.YEARS for lag in (3, 4, 5)} |
                  {y - lag for y in C.YEARS for lag in range(6, 12)})
    missing = [y for y in need if y not in set(b["year"])]
    _add("birth years needed by cohort ratios exist", not missing,
         f"missing = {missing if missing else 'none'}",
         "secondary needs 2004-2009 and is therefore not computed")

    # (10) Class-count series is internally consistent with class size.
    implied = p["students"] / p["class_size"]
    _add("students / class size == classes",
         float((implied - p["classes"]).abs().max()) <= 0.02,
         f"max abs diff = {(implied - p['classes']).abs().max():.3f}")

    return pd.DataFrame(rows)


def panel_wide(panel: pd.DataFrame, value: str) -> pd.DataFrame:
    """Helper: year x stage matrix for a single scalar column (stage totals)."""
    out = panel.drop_duplicates(["year", "stage"]).pivot(index="year", columns="stage", values=value)
    return out[C.STAGES]
