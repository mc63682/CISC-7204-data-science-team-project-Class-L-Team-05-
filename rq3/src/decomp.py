"""
decomp.py
=========
The accounting layer of RQ3: it answers *why* the aggregate numbers moved.

Four decompositions are implemented

1. ``shift_share_ptr``   -- splits the change of a stage's PTR into a
   "within-type staffing" effect and a "between-type composition" effect.
   This is the bridge between the HHI part and the trend part: it tells us how
   much of the PTR movement is genuine staffing change and how much is pure
   reallocation of teachers between school types (i.e. concentration).
2. ``excess_teachers``   -- how many teachers each type would have if it faced
   the stage-average PTR; the sum of absolute deviations / 2 is the number of
   posts that a reallocation towards equality would move.  A normative
   benchmark, clearly labelled as such.
3. ``cohort_coverage``   -- aligns live births with enrolments by cohort length:
   pre-primary in year Y draws on births Y-3..Y-5, primary on Y-6..Y-11.
4. ``capacity_dynamics`` -- the elasticity of classes and teachers to students,
   which is the mechanism behind concentration: providers that cannot shrink
   capacity lose share quickly when the cohort falls.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C


# --------------------------------------------------------------------------- #
# 1. Shift-share decomposition of the stage PTR
# --------------------------------------------------------------------------- #
def shift_share_ptr(panel: pd.DataFrame, y0: int = C.YEARS[0], y1: int = C.YEARS[-1]) -> pd.DataFrame:
    """Exact two-period decomposition of the change in a stage's PTR.

    A stage's PTR is a teacher-share-weighted average of its types' PTRs:

        PTR_s = sum_i w_i * PTR_i ,     w_i = teachers_i / teachers_s

    so, exactly,

        dPTR_s = sum_i w_bar_i * dPTR_i     (within-type staffing effect)
               + sum_i PTR_bar_i * dw_i     (between-type composition effect)

    with w_bar and PTR_bar the two-period averages.  The composition effect is
    the resource-reallocation term: it is non-zero only when teachers move
    between school types, which is exactly what the HHI section measures.
    """
    rows = []
    for stage in C.STAGES:
        sub = panel[panel["stage"] == stage]
        a = sub[sub["year"] == y0].set_index("school_type")
        b = sub[sub["year"] == y1].set_index("school_type")
        a = a.reindex(C.TYPES)
        b = b.reindex(C.TYPES)

        w0 = a["teachers"] / a["teachers"].sum()
        w1 = b["teachers"] / b["teachers"].sum()
        p0, p1 = a["ptr"], b["ptr"]
        w_bar, p_bar = (w0 + w1) / 2, (p0 + p1) / 2

        within_i = w_bar * (p1 - p0)
        between_i = p_bar * (w1 - w0)

        for t in C.TYPES:
            rows.append(
                {
                    "stage": stage,
                    "school_type": t,
                    "teacher_share_first": w0[t],
                    "teacher_share_last": w1[t],
                    "ptr_first": p0[t],
                    "ptr_last": p1[t],
                    "within_effect": within_i[t],
                    "between_effect": between_i[t],
                    "total_effect": within_i[t] + between_i[t],
                }
            )

        ptr0 = a["students"].sum() / a["teachers"].sum()
        ptr1 = b["students"].sum() / b["teachers"].sum()
        rows.append(
            {
                "stage": stage,
                "school_type": "TOTAL",
                "teacher_share_first": 1.0,
                "teacher_share_last": 1.0,
                "ptr_first": ptr0,
                "ptr_last": ptr1,
                "within_effect": float(within_i.sum()),
                "between_effect": float(between_i.sum()),
                "total_effect": float(ptr1 - ptr0),
            }
        )
    return pd.DataFrame(rows)


def shift_share_yoy(panel: pd.DataFrame) -> pd.DataFrame:
    """Year-on-year version of the shift-share decomposition."""
    rows = []
    for y0, y1 in zip(C.YEARS[:-1], C.YEARS[1:]):
        ss = shift_share_ptr(panel, y0, y1)
        ss = ss[ss["school_type"] == "TOTAL"].copy()
        ss["year"] = y1
        ss["school_year"] = C.YEAR_LABEL[y1]
        ss["y0"] = y0
        rows.append(ss)
    out = pd.concat(rows, ignore_index=True)
    # The share of the change explained by reallocation is only meaningful when
    # the aggregate PTR actually moved; below 0.05 pupils/teacher it is noise.
    out["share_of_change_pct"] = np.where(
        out["total_effect"].abs() >= 0.05,
        100 * out["between_effect"] / out["total_effect"],
        np.nan,
    )
    return out[["stage", "y0", "year", "school_year", "ptr_first", "ptr_last",
                "within_effect", "between_effect", "total_effect", "share_of_change_pct"]]


# --------------------------------------------------------------------------- #
# 2. Excess / deficit teachers relative to the stage average
# --------------------------------------------------------------------------- #
def excess_teachers(panel: pd.DataFrame, year: int = C.YEARS[-1]) -> pd.DataFrame:
    """Teachers each type would need at the stage-average PTR, and the gap.

        target_i = students_i / PTR_stage
        excess_i = teachers_i - target_i

    The four excess values sum to zero inside a stage by construction, so the
    positive entries (teacher-rich types) exactly fund the negative ones.
    """
    sub = panel[panel["year"] == year]
    rows = []
    for stage in C.STAGES:
        s = sub[sub["stage"] == stage]
        ptr_stage = s["students"].sum() / s["teachers"].sum()
        for _, r in s.iterrows():
            target = r["students"] / ptr_stage
            rows.append(
                {
                    "year": year,
                    "school_year": C.YEAR_LABEL[year],
                    "stage": stage,
                    "school_type": r["school_type"],
                    "students": r["students"],
                    "teachers": r["teachers"],
                    "ptr": r["ptr"],
                    "stage_ptr": ptr_stage,
                    "teachers_at_stage_ptr": target,
                    "excess_teachers": r["teachers"] - target,
                    "excess_pct_of_type": 100 * (r["teachers"] - target) / r["teachers"],
                    "excess_pct_of_stage": 100 * (r["teachers"] - target) / s["teachers"].sum(),
                }
            )
    return pd.DataFrame(rows)


def reallocation_potential(panel: pd.DataFrame) -> pd.DataFrame:
    """Number of teaching posts a move to the stage-average PTR would relocate."""
    rows = []
    for year in C.YEARS:
        ex = excess_teachers(panel, year)
        for stage in C.STAGES:
            s = ex[ex["stage"] == stage]
            total_teachers = float(s["teachers"].sum())
            moved = float(s["excess_teachers"].abs().sum() / 2)
            rows.append(
                {
                    "year": year,
                    "school_year": C.YEAR_LABEL[year],
                    "stage": stage,
                    "teachers": total_teachers,
                    "posts_moved": moved,
                    "posts_moved_pct": 100 * moved / total_teachers,
                    "max_abs_excess_pct": float(s["excess_pct_of_stage"].abs().max()),
                }
            )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# 3. Live births -> enrolments
# --------------------------------------------------------------------------- #
def cohort_birth_sum(births: pd.DataFrame, year: int, stage: str) -> float:
    """Births feeding the cohort of a stage in school year ``year``.

    Lags come from ``config.COHORT_LAGS``: a pre-primary cohort in 2021/22 was
    born in 2018 (age 3), 2017 (age 4) and 2016 (age 5), i.e. lags 3-5, while a
    secondary cohort in the same year was born in 2004-2009, i.e. lags 12-17.
    Returns NaN when any required birth year falls outside the series, so a
    partial window is never mistaken for a complete one.
    """
    series = births.set_index("year")["live_births"]
    lo, hi = C.COHORT_LAGS[stage]
    years = [year - lag for lag in range(lo, hi + 1)]
    if any(y not in series.index for y in years):
        return np.nan
    return float(series.loc[years].sum())


def cohort_coverage(panel: pd.DataFrame, births: pd.DataFrame) -> pd.DataFrame:
    """Enrolment per live birth of the same cohort, by stage and school year.

    Values above 1 are possible because the count includes pupils who were not
    born in Macao; the level is therefore an 'intake intensity' rather than a
    participation rate.  What matters for RQ3 is the *change* over the window.
    Secondary cannot be computed: its cohort needs births from 2004-2009 and the
    DSEC extract starts in 2010 (known gap G2 in the data documentation).
    """
    rows = []
    for stage in C.STAGES:
        for year in C.YEARS:
            students = float(panel[(panel["stage"] == stage) & (panel["year"] == year)]["students"].sum())
            births_sum = cohort_birth_sum(births, year, stage)
            rows.append(
                {
                    "stage": stage,
                    "year": year,
                    "school_year": C.YEAR_LABEL[year],
                    "cohort_len": C.STAGE_LENGTH[stage],
                    "students": students,
                    "cohort_births": births_sum,
                    "coverage_ratio": students / births_sum if births_sum == births_sum else np.nan,
                    "available": bool(births_sum == births_sum),
                }
            )
    out = pd.DataFrame(rows)
    out["stage"] = pd.Categorical(out["stage"], categories=C.STAGES, ordered=True)
    return out


def cohort_index(coverage: pd.DataFrame) -> pd.DataFrame:
    """Index each stage's cohort size and enrolment to 2021/22 = 100."""
    out = coverage.copy()
    for col in ("students", "cohort_births", "coverage_ratio"):
        out[f"{col}_idx"] = out.groupby("stage", observed=True)[col].transform(
            lambda s: 100 * s / s.iloc[0])
    return out


def pipeline_ratio(panel: pd.DataFrame, master: pd.DataFrame) -> pd.DataFrame:
    """Secondary enrolment in year Y over primary enrolment in Y-6.

    Used for the stage where live births cannot be aligned (secondary cohorts
    need births from 2004, which the DSEC extract does not cover).
    """
    prim = master.set_index("year")["students_primary"]
    sec = panel[panel["stage"] == "secondary"].groupby("year", observed=True)["students"].sum()
    rows = []
    for year in C.YEARS:
        base = prim.get(year - 6, np.nan)
        rows.append(
            {
                "year": year,
                "school_year": C.YEAR_LABEL[year],
                "secondary_students": float(sec.loc[year]) if year in sec.index else np.nan,
                "primary_six_years_earlier": base,
                "transition_ratio": float(sec.loc[year]) / base if base == base and base else np.nan,
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# 4. Capacity dynamics: elasticity of classes / teachers to students
# --------------------------------------------------------------------------- #
def capacity_dynamics(panel: pd.DataFrame, y0: int = C.YEARS[0], y1: int = C.YEARS[-1]) -> pd.DataFrame:
    """How classes, teachers and class size react to the change in students.

    ``class_elasticity`` = d ln(classes) / d ln(students).  A value below 1 means
    the provider kept capacity that it no longer needed; above 1 means it added
    capacity while demand fell.  This is the mechanism that moves shares -- and
    therefore HHI -- faster than the raw enrolment numbers suggest.

    The elasticity is only reported when the enrolment change is large enough to
    identify it (|d ln students| >= 0.05); otherwise it is NaN and flagged, so a
    near-zero denominator cannot produce a spurious +-15 elasticity.
    """
    rows = []
    for stage in C.STAGES:
        sub = panel[panel["stage"] == stage]
        a = sub[sub["year"] == y0].set_index("school_type").reindex(C.TYPES)
        b = sub[sub["year"] == y1].set_index("school_type").reindex(C.TYPES)
        for t in C.TYPES:
            dln_s = np.log(b.loc[t, "students"] / a.loc[t, "students"])
            dln_c = np.log(b.loc[t, "classes"] / a.loc[t, "classes"])
            dln_t = np.log(b.loc[t, "teachers"] / a.loc[t, "teachers"])
            reliable = bool(abs(dln_s) >= 0.05)
            rows.append(
                {
                    "stage": stage,
                    "school_type": t,
                    "students_pct_change": 100 * (b.loc[t, "students"] / a.loc[t, "students"] - 1),
                    "classes_pct_change": 100 * (b.loc[t, "classes"] / a.loc[t, "classes"] - 1),
                    "teachers_pct_change": 100 * (b.loc[t, "teachers"] / a.loc[t, "teachers"] - 1),
                    "class_size_first": a.loc[t, "class_size"],
                    "class_size_last": b.loc[t, "class_size"],
                    "class_size_pct_change": 100 * (b.loc[t, "class_size"] / a.loc[t, "class_size"] - 1),
                    "class_elasticity": dln_c / dln_s if reliable else np.nan,
                    "teacher_elasticity": dln_t / dln_s if reliable else np.nan,
                    "elasticity_reliable": reliable,
                }
            )
    return pd.DataFrame(rows)


def student_change_contributions(panel: pd.DataFrame, y0: int = C.YEARS[0],
                                 y1: int = C.YEARS[-1]) -> pd.DataFrame:
    """Contribution of each type to a stage's enrolment change, in percentage points.

    ``contribution_pp`` = 100 * d(students_i) / students_stage_first, so the four
    entries add up exactly to the stage growth rate in per cent.
    """
    rows = []
    for stage in C.STAGES:
        sub = panel[panel["stage"] == stage]
        a = sub[sub["year"] == y0].set_index("school_type").reindex(C.TYPES)["students"]
        b = sub[sub["year"] == y1].set_index("school_type").reindex(C.TYPES)["students"]
        base = float(a.sum())
        for t in C.TYPES:
            rows.append(
                {
                    "stage": stage,
                    "school_type": t,
                    "students_first": a[t],
                    "students_last": b[t],
                    "change": b[t] - a[t],
                    "contribution_pp": 100 * (b[t] - a[t]) / base if base else np.nan,
                    "pct_change_of_type": 100 * (b[t] / a[t] - 1),
                }
            )
        rows.append(
            {
                "stage": stage,
                "school_type": "TOTAL",
                "students_first": a.sum(),
                "students_last": b.sum(),
                "change": b.sum() - a.sum(),
                "contribution_pp": 100 * (b.sum() - a.sum()) / base if base else np.nan,
                "pct_change_of_type": 100 * (b.sum() / a.sum() - 1),
            }
        )
    return pd.DataFrame(rows)
