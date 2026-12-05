"""
trends.py
=========
Trend estimation for RQ3 part 2: how the pupil-teacher ratio (PTR) of each
school type evolves inside each education stage, and whether the types converge.

Two different notions of "trend" are reported, on purpose:

* **level trend** -- is the PTR of this type going up or down over the five
  years?  Estimated with OLS on year (slope in pupils per teacher per year) and
  cross-checked with the non-parametric Theil-Sen slope and Kendall's tau.
* **dispersion trend (convergence)** -- are the four types moving closer
  together (sigma-convergence, measured by the cross-type coefficient of
  variation) and do initially high-PTR types catch up faster
  (beta-convergence, a small pooled cross-section regression).

With only five annual observations per series, no single test has meaningful
power.  The code therefore always reports effect size *and* p-value, and the
narrative is written around effect sizes; the p-values are there so that the
reader can see how weak the evidence is rather than to carry the argument.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from . import config as C


# --------------------------------------------------------------------------- #
# 1. Small OLS helper with HC1 standard errors
# --------------------------------------------------------------------------- #
def ols_hc1(y: np.ndarray, X: np.ndarray, names: list[str]) -> pd.DataFrame:
    """OLS with heteroskedasticity-robust (HC1) standard errors.

    Written by hand so the pipeline only needs numpy/scipy and the result is
    easy to audit.  ``X`` must already contain the constant column.
    """
    y = np.asarray(y, dtype=float).ravel()
    X = np.asarray(X, dtype=float)
    n, k = X.shape
    xtx_inv = np.linalg.pinv(X.T @ X)
    beta = xtx_inv @ X.T @ y
    resid = y - X @ beta

    # HC1: n/(n-k) * (X'X)^-1 X' diag(e^2) X (X'X)^-1
    scale = n / max(n - k, 1)
    meat = (X * resid[:, None] ** 2).T @ X
    cov = scale * xtx_inv @ meat @ xtx_inv
    se = np.sqrt(np.diag(cov))

    tstat = beta / se
    pval = 2 * stats.t.sf(np.abs(tstat), df=max(n - k, 1))

    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan

    return pd.DataFrame(
        {
            "term": names,
            "coef": beta,
            "std_err_hc1": se,
            "t": tstat,
            "p_value": pval,
        }
    ).assign(n=n, k=k, r2=r2)


# --------------------------------------------------------------------------- #
# 2. Level trend of one series
# --------------------------------------------------------------------------- #
def cagr(first: float, last: float, periods: int) -> float:
    """Compound annual growth rate in percent."""
    if first <= 0 or periods <= 0:
        return np.nan
    return float(100 * ((last / first) ** (1 / periods) - 1))


def trend_stats(values, years=None) -> dict:
    """Full trend description of one short series (n >= 3)."""
    y = np.asarray([v for v in values], dtype=float)
    mask = np.isfinite(y)
    y = y[mask]
    if years is None:
        x = np.arange(len(y), dtype=float)
    else:
        x = np.asarray(years, dtype=float)[mask]
    n = len(y)
    if n < 3:
        return {"n": n}

    slope, intercept, r, p_slope, se = stats.linregress(x, y)
    ts_slope, ts_intercept, ts_lo, ts_hi = stats.theilslopes(y, x)
    tau, p_tau = stats.kendalltau(x, y)
    rho, p_rho = stats.spearmanr(x, y)

    return {
        "n": n,
        "first": float(y[0]),
        "last": float(y[-1]),
        "change": float(y[-1] - y[0]),
        "pct_change": float(100 * (y[-1] / y[0] - 1)) if y[0] != 0 else np.nan,
        "cagr_pct": cagr(y[0], y[-1], n - 1),
        "slope_per_year": float(slope),
        "slope_se": float(se),
        "slope_p": float(p_slope),
        "slope_ci_low": float(slope - stats.t.ppf(0.975, n - 2) * se),
        "slope_ci_high": float(slope + stats.t.ppf(0.975, n - 2) * se),
        "r2": float(r ** 2),
        "theil_sen_slope": float(ts_slope),
        "kendall_tau": float(tau),
        "kendall_p": float(p_tau),
        "spearman_rho": float(rho),
        "spearman_p": float(p_rho),
        "monotone": bool(abs(tau) > 0.999),
        "mean": float(y.mean()),
        "sd": float(y.std(ddof=1)),
    }


def trend_table(panel: pd.DataFrame, value: str = "ptr",
                group_cols: list[str] | None = None) -> pd.DataFrame:
    """Trend statistics for every (stage, school_type) series of ``value``."""
    group_cols = group_cols or ["stage", "school_type"]
    rows = []
    for keys, sub in panel.groupby(group_cols, observed=True):
        sub = sub.sort_values("year")
        if not isinstance(keys, tuple):
            keys = (keys,)
        rec = dict(zip(group_cols, keys))
        rec.update(trend_stats(sub[value].to_numpy(), sub["year"].to_numpy()))
        rows.append(rec)
    out = pd.DataFrame(rows)
    for col in ("stage", "school_type"):
        if col in out.columns:
            out[col] = pd.Categorical(out[col],
                                      categories=C.STAGES if col == "stage" else C.TYPES,
                                      ordered=True)
    return out.sort_values(group_cols).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# 3. Sigma-convergence: dispersion of the PTR across school types
# --------------------------------------------------------------------------- #
def sigma_convergence(panel: pd.DataFrame, value: str = "ptr") -> pd.DataFrame:
    """Cross-type dispersion of ``value`` inside each stage and year.

    Columns
    -------
    cv          unweighted coefficient of variation of the four types
    cv_weighted enrollment-weighted CV (weights = student share)
    range       max - min
    ratio       max / min
    sd          cross-type standard deviation
    mean        cross-type (unweighted) mean
    """
    rows = []
    for stage in C.STAGES:
        for year in C.YEARS:
            sub = panel[(panel["stage"] == stage) & (panel["year"] == year)].sort_values("school_type")
            x = sub[value].to_numpy(dtype=float)
            w = sub["share_students"].to_numpy(dtype=float)
            rows.append(
                {
                    "stage": stage,
                    "year": year,
                    "school_year": C.YEAR_LABEL[year],
                    "mean": float(np.mean(x)),
                    "sd": float(np.std(x, ddof=1)),
                    "cv": float(np.std(x, ddof=1) / np.mean(x)),
                    "cv_weighted": _weighted_cv(x, w),
                    "range": float(np.max(x) - np.min(x)),
                    "ratio": float(np.max(x) / np.min(x)),
                    "min": float(np.min(x)),
                    "max": float(np.max(x)),
                }
            )
    out = pd.DataFrame(rows)
    out["stage"] = pd.Categorical(out["stage"], categories=C.STAGES, ordered=True)
    return out


def _weighted_cv(x: np.ndarray, w: np.ndarray) -> float:
    mu = float(np.sum(w * x) / np.sum(w))
    var = float(np.sum(w * (x - mu) ** 2) / np.sum(w))
    return float(np.sqrt(var) / mu)


def sigma_summary(sigma_df: pd.DataFrame) -> pd.DataFrame:
    """First-to-last change of every dispersion measure, plus its trend slope."""
    rows = []
    for stage in C.STAGES:
        s = sigma_df[sigma_df["stage"] == stage].sort_values("year")
        rec = {"stage": stage}
        for col in ("cv", "range", "ratio"):
            rec[f"{col}_first"] = float(s[col].iloc[0])
            rec[f"{col}_last"] = float(s[col].iloc[-1])
            rec[f"{col}_pct_change"] = float(100 * (s[col].iloc[-1] / s[col].iloc[0] - 1))
            rec[f"{col}_slope"] = float(np.polyfit(s["year"].astype(float), s[col], 1)[0])
        rows.append(rec)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# 4. Beta-convergence: do high-PTR types catch up?
# --------------------------------------------------------------------------- #
def beta_convergence(panel: pd.DataFrame, value: str = "ptr") -> dict:
    """Pooled cross-section convergence regression with stage fixed effects.

        ln(x_i,last / x_i,first) = a + b ln(x_i,first) + stage FE + e

    b < 0 means types that started with a high PTR fell faster (convergence).
    n = 12 (4 types x 3 stages); this is a *small* cross-section, so the result
    is reported as indicative and the HC1 standard errors are the honest ones.
    """
    first, last = C.YEARS[0], C.YEARS[-1]
    recs = []
    for (stage, t), sub in panel.groupby(["stage", "school_type"], observed=True):
        sub = sub.sort_values("year")
        x0 = float(sub[sub["year"] == first][value].iloc[0])
        x1 = float(sub[sub["year"] == last][value].iloc[0])
        recs.append({"stage": stage, "school_type": t, "x0": x0, "x1": x1,
                     "ln_x0": np.log(x0), "ln_growth": np.log(x1 / x0)})
    df = pd.DataFrame(recs)

    dummies = pd.get_dummies(df["stage"], prefix="stage", drop_first=True, dtype=float)
    X = np.column_stack([np.ones(len(df)), df["ln_x0"].to_numpy(dtype=float),
                         dummies.to_numpy(dtype=float)])
    names = ["const", "ln_ptr_initial"] + list(dummies.columns)
    table = ols_hc1(df["ln_growth"].to_numpy(dtype=float), X, names)

    # Absolute (unlogged) version as a robustness check: Delta PTR on PTR_0.
    Xa = np.column_stack([np.ones(len(df)), df["x0"].to_numpy(dtype=float),
                          dummies.to_numpy(dtype=float)])
    table_abs = ols_hc1((df["x1"] - df["x0"]).to_numpy(dtype=float), Xa,
                        ["const", "ptr_initial"] + list(dummies.columns))

    return {"data": df, "model": table, "model_absolute": table_abs}


# --------------------------------------------------------------------------- #
# 5. Convenience pivots used by the figures and tables
# --------------------------------------------------------------------------- #
def ptr_pivot(panel: pd.DataFrame, stage: str) -> pd.DataFrame:
    """year x school_type matrix of PTR for one stage."""
    sub = panel[panel["stage"] == stage]
    return sub.pivot(index="year", columns="school_type", values="ptr").reindex(
        index=C.YEARS, columns=C.TYPES)


def stage_ptr(panel: pd.DataFrame) -> pd.DataFrame:
    """year x stage matrix of the stage-level PTR."""
    sub = panel.drop_duplicates(["year", "stage"])
    return sub.pivot(index="year", columns="stage", values="stage_ptr").reindex(
        index=C.YEARS, columns=C.STAGES)


def long_run_ptr(master: pd.DataFrame) -> pd.DataFrame:
    """System-level PTR from the 16-year master table (2010/11 - 2025/26)."""
    cols = {"ptr_preprimary": "preprimary", "ptr_primary": "primary", "ptr_secondary": "secondary"}
    return master[["year", "school_year"] + list(cols)].rename(columns=cols).set_index("year")
