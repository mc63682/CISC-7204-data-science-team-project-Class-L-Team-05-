"""
concentration.py
================
The HHI model for RQ3.

Definition used throughout
--------------------------
For a stage ``s``, a resource dimension ``d`` (students, classes or teachers) and
a school year ``t``, let

    s_i,t  =  x_i,t / sum_j x_j,t          (share of school type i)

Then

    HHI_t      = sum_i s_i,t^2             in [1/N, 1] = [0.25, 1] for N = 4
    HHI*_t     = (HHI_t - 1/N) / (1 - 1/N) in [0, 1]   (normalised HHI)
    N_eff,t    = 1 / HHI_t                              (effective number of providers)
    H_t        = -sum_i s_i,t ln s_i,t                  (Shannon entropy)
    N_ent,t    = exp(H_t)                               (effective number of types)

``N_eff = 1.33`` is the single most useful number in the report: it says the
stage is served by what is *equivalent* to 1.33 equally sized providers, even
though four categories exist on paper.

Why both HHI and HHI* are reported: with only four provider categories the raw
HHI cannot fall below 0.25, so a move from 0.75 to 0.70 looks small in absolute
terms but is a 20% reduction of the *available* concentration range.  The
normalised index makes that explicit and keeps the discussion honest.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C


# --------------------------------------------------------------------------- #
# 1. Core indices
# --------------------------------------------------------------------------- #
def hhi(shares: np.ndarray | pd.Series) -> float:
    """Herfindahl-Hirschman index of a share vector (assumed to sum to 1)."""
    s = np.asarray(shares, dtype=float)
    s = s[np.isfinite(s)]
    return float(np.sum(s ** 2))


def hhi_normalised(value: float, n: int = C.N_TYPES) -> float:
    """Linear rescaling of HHI onto [0, 1] for a fixed number of categories."""
    lo = 1.0 / n
    return float((value - lo) / (1.0 - lo))


def effective_number(value: float) -> float:
    """1 / HHI -- the equivalent number of equally sized providers."""
    return float(1.0 / value)


def shannon_entropy(shares: np.ndarray | pd.Series) -> float:
    s = np.asarray(shares, dtype=float)
    s = s[s > 0]
    return float(-np.sum(s * np.log(s)))


def coefficient_of_variation(shares: np.ndarray | pd.Series, weights=None) -> float:
    """CV of the shares (or of any vector) -- an unweighted dispersion measure."""
    x = np.asarray(shares, dtype=float)
    if weights is None:
        return float(np.std(x, ddof=0) / np.mean(x))
    w = np.asarray(weights, dtype=float)
    mu = float(np.sum(w * x) / np.sum(w))
    var = float(np.sum(w * (x - mu) ** 2) / np.sum(w))
    return float(np.sqrt(var) / mu)


# --------------------------------------------------------------------------- #
# 2. Share matrices
# --------------------------------------------------------------------------- #
def share_matrix(panel: pd.DataFrame, stage: str, dim: str) -> pd.DataFrame:
    """year x school_type matrix of shares for one stage and one dimension."""
    sub = panel[panel["stage"] == stage]
    mat = sub.pivot(index="year", columns="school_type", values=f"share_{dim}")
    return mat.reindex(index=C.YEARS, columns=C.TYPES)


def count_matrix(panel: pd.DataFrame, stage: str, dim: str) -> pd.DataFrame:
    sub = panel[panel["stage"] == stage]
    mat = sub.pivot(index="year", columns="school_type", values=dim)
    return mat.reindex(index=C.YEARS, columns=C.TYPES)


# --------------------------------------------------------------------------- #
# 3. The HHI table
# --------------------------------------------------------------------------- #
def hhi_panel(panel: pd.DataFrame, dims: list[str] | None = None) -> pd.DataFrame:
    """Tidy HHI results: one row per (year, stage, dimension).

    Columns
    -------
    hhi                 raw Herfindahl index
    hhi_norm            normalised to the attainable [0, 1] range
    n_eff               1 / HHI, effective number of providers
    top1_share          share of the largest provider
    leader              name of the largest provider
    entropy             Shannon entropy of the shares
    n_ent_eff           exp(entropy), effective number of types
    cv_shares           coefficient of variation of the four shares
    hhi_delta           change vs. the first year of the window
    hhi_delta_yoy       change vs. the previous school year
    """
    dims = dims or C.DIMS
    rows: list[dict] = []
    for stage in C.STAGES:
        for dim in dims:
            mat = share_matrix(panel, stage, dim)
            for year in C.YEARS:
                s = mat.loc[year]
                h = hhi(s)
                leader = s.idxmax()
                rows.append(
                    {
                        "year": year,
                        "school_year": C.YEAR_LABEL[year],
                        "stage": stage,
                        "dimension": dim,
                        "hhi": h,
                        "hhi_norm": hhi_normalised(h),
                        "n_eff": effective_number(h),
                        "top1_share": float(s.max()),
                        "leader": leader,
                        "entropy": shannon_entropy(s),
                        "n_ent_eff": float(np.exp(shannon_entropy(s))),
                        "cv_shares": coefficient_of_variation(s),
                    }
                )
    out = pd.DataFrame(rows)
    out["stage"] = pd.Categorical(out["stage"], categories=C.STAGES, ordered=True)
    out["dimension"] = pd.Categorical(out["dimension"], categories=C.DIMS, ordered=True)

    grp = out.groupby(["stage", "dimension"], observed=True)["hhi"]
    out["hhi_delta"] = out["hhi"] - grp.transform("first")
    out["hhi_delta_yoy"] = out["hhi"] - grp.transform("shift")

    return out.sort_values(["stage", "dimension", "year"]).reset_index(drop=True)


def hhi_matrix(hhi_df: pd.DataFrame, dim: str, metric: str = "hhi") -> pd.DataFrame:
    """year x stage matrix of an HHI metric for one resource dimension."""
    sub = hhi_df[hhi_df["dimension"] == dim]
    mat = sub.pivot(index="year", columns="stage", values=metric)
    return mat.reindex(index=C.YEARS, columns=C.STAGES)


def stage_hhi_summary(hhi_df: pd.DataFrame, dim: str = "students") -> pd.DataFrame:
    """First/last year, change, and relative change of HHI per stage."""
    sub = hhi_df[hhi_df["dimension"] == dim]
    rows = []
    for stage in C.STAGES:
        s = sub[sub["stage"] == stage].set_index("year")["hhi"]
        rows.append(
            {
                "stage": stage,
                "hhi_first": s.loc[C.YEARS[0]],
                "hhi_last": s.loc[C.YEARS[-1]],
                "delta": s.loc[C.YEARS[-1]] - s.loc[C.YEARS[0]],
                "pct_change": 100 * (s.loc[C.YEARS[-1]] / s.loc[C.YEARS[0]] - 1),
                "n_eff_first": 1 / s.loc[C.YEARS[0]],
                "n_eff_last": 1 / s.loc[C.YEARS[-1]],
                "hhi_norm_first": hhi_normalised(s.loc[C.YEARS[0]]),
                "hhi_norm_last": hhi_normalised(s.loc[C.YEARS[-1]]),
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# 4. Decomposition of the HHI change
# --------------------------------------------------------------------------- #
def delta_hhi_contributions(
    panel: pd.DataFrame,
    dim: str = "students",
    y0: int = C.YEARS[0],
    y1: int = C.YEARS[-1],
) -> pd.DataFrame:
    """Exact split of Delta HHI into one contribution per school type.

    Because  HHI = sum_i s_i^2,

        Delta HHI = sum_i (s_i1^2 - s_i0^2) = sum_i (s_i1 - s_i0)(s_i1 + s_i0)

    so the type-level terms add up exactly to the aggregate change.  A negative
    contribution means the type became relatively smaller and pushed the index
    down (de-concentration); a positive one means it gained share and pushed the
    index up.
    """
    rows = []
    for stage in C.STAGES:
        mat = share_matrix(panel, stage, dim)
        s0, s1 = mat.loc[y0], mat.loc[y1]
        for t in C.TYPES:
            contrib = (s1[t] - s0[t]) * (s1[t] + s0[t])
            rows.append(
                {
                    "stage": stage,
                    "school_type": t,
                    "share_first": s0[t],
                    "share_last": s1[t],
                    "share_change_pp": 100 * (s1[t] - s0[t]),
                    "contribution": contrib,
                }
            )
        rows.append(
            {
                "stage": stage,
                "school_type": "TOTAL",
                "share_first": np.nan,
                "share_last": np.nan,
                "share_change_pp": np.nan,
                "contribution": hhi(mat.loc[y1]) - hhi(mat.loc[y0]),
            }
        )
    return pd.DataFrame(rows)


def hhi_yoy_contributions(panel: pd.DataFrame, dim: str = "students") -> pd.DataFrame:
    """Year-on-year Delta HHI decomposed by school type, all stages."""
    rows = []
    for stage in C.STAGES:
        mat = share_matrix(panel, stage, dim)
        for y0, y1 in zip(C.YEARS[:-1], C.YEARS[1:]):
            s0, s1 = mat.loc[y0], mat.loc[y1]
            total = hhi(s1) - hhi(s0)
            for t in C.TYPES:
                rows.append(
                    {
                        "stage": stage,
                        "year": y1,
                        "school_year": C.YEAR_LABEL[y1],
                        "school_type": t,
                        "contribution": (s1[t] - s0[t]) * (s1[t] + s0[t]),
                        "delta_hhi": total,
                    }
                )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# 5. Cross-dimension diagnostics
# --------------------------------------------------------------------------- #
def dimension_gap(hhi_df: pd.DataFrame) -> pd.DataFrame:
    """HHI(teachers) - HHI(students) and HHI(classes) - HHI(students) per stage-year.

    A positive gap means teaching staff are more concentrated between providers
    than pupils are, i.e. the dominant provider is comparatively teacher-rich.
    """
    wide = hhi_df.pivot_table(index=["year", "stage"], columns="dimension", values="hhi")
    wide = wide[C.DIMS]
    wide["teachers_minus_students"] = wide["teachers"] - wide["students"]
    wide["classes_minus_students"] = wide["classes"] - wide["students"]
    return wide.reset_index()


def share_gap_table(panel: pd.DataFrame, year: int) -> pd.DataFrame:
    """Student share vs teacher share vs class share for a single school year."""
    sub = panel[panel["year"] == year][
        ["stage", "school_type", "share_students", "share_teachers", "share_classes",
         "staffing_intensity"]
    ].copy()
    sub["teacher_minus_student_pp"] = 100 * (sub["share_teachers"] - sub["share_students"])
    return sub.sort_values(["stage", "school_type"]).reset_index(drop=True)
