"""
tables.py
=========
Every RQ3 result table, built once and exported twice: as a numbered CSV (one
file per table, full precision) and as sheets of a single formatted workbook
(rounded, with frozen headers and sensible column widths).

The same function also produces ``results.json``: a flat dictionary of the
headline numbers quoted in the report text.  Building the report from that file
instead of retyping figures is what keeps text, tables and charts consistent.
"""

from __future__ import annotations

import json
from typing import Iterable

import numpy as np
import pandas as pd

from . import config as C
from . import concentration as cc
from . import trends as tr
from . import decomp as dc
from .io_data import integrity_checks


# --------------------------------------------------------------------------- #
# 1. Helper
# --------------------------------------------------------------------------- #
def _t(tid: str, name: str, title: str, df: pd.DataFrame) -> dict:
    return {"id": tid, "name": name, "title": title, "df": df}


def _round(df: pd.DataFrame, nd: int = 4) -> pd.DataFrame:
    out = df.copy()
    num = out.select_dtypes(include=[np.number]).columns
    out[num] = out[num].round(nd)
    return out


# --------------------------------------------------------------------------- #
# 2. All tables
# --------------------------------------------------------------------------- #
def build_tables(panel: pd.DataFrame, master: pd.DataFrame, births: pd.DataFrame) -> list[dict]:
    hhi = cc.hhi_panel(panel)
    sig = tr.sigma_convergence(panel)
    bc = tr.beta_convergence(panel)
    ss = dc.shift_share_ptr(panel)
    ex = dc.excess_teachers(panel, C.YEARS[-1])
    rp = dc.reallocation_potential(panel)
    cov = dc.cohort_coverage(panel, births)
    cap = dc.capacity_dynamics(panel)
    tbls: list[dict] = []

    # --- data documentation ------------------------------------------------
    chk = integrity_checks(panel, master)
    tbls.append(_t("T01", "integrity_checks",
                   "Data integrity checks run before any analysis", chk))

    stage = (panel.drop_duplicates(["year", "stage"])
             .loc[:, ["year", "school_year", "stage", "stage_students", "stage_classes",
                      "stage_teachers", "stage_ptr"]]
             .copy())
    stage["avg_class_size"] = stage["stage_students"] / stage["stage_classes"]
    tbls.append(_t("T02", "stage_totals",
                   "Stage totals and ratios, 2021/22-2025/26", stage))

    shares = (panel.loc[:, ["school_year", "stage", "school_type", "students", "classes",
                            "teachers", "share_students", "share_classes", "share_teachers"]]
              .copy())
    tbls.append(_t("T03", "shares_panel",
                   "Resource shares by school type, stage and year (full panel)", shares))

    # --- HHI ---------------------------------------------------------------
    tbls.append(_t("T04", "hhi_main",
                   "HHI model: concentration by stage, resource dimension and year", hhi))

    summ = (hhi.groupby(["stage", "dimension"], observed=True)
            .agg(hhi_first=("hhi", "first"), hhi_last=("hhi", "last"))
            .reset_index())
    summ["delta"] = summ["hhi_last"] - summ["hhi_first"]
    summ["pct_change"] = 100 * (summ["hhi_last"] / summ["hhi_first"] - 1)
    summ["hhi_norm_first"] = summ["hhi_first"].map(cc.hhi_normalised)
    summ["hhi_norm_last"] = summ["hhi_last"].map(cc.hhi_normalised)
    summ["n_eff_first"] = 1 / summ["hhi_first"]
    summ["n_eff_last"] = 1 / summ["hhi_last"]
    tbls.append(_t("T05", "hhi_summary",
                   "HHI: first year, last year, change and normalised values", summ))

    tbls.append(_t("T06", "hhi_delta_decomposition",
                   "Exact decomposition of the HHI change into school-type contributions",
                   cc.delta_hhi_contributions(panel, "students")))
    tbls.append(_t("T07", "hhi_yoy_decomposition",
                   "Year-on-year HHI contributions by school type",
                   cc.hhi_yoy_contributions(panel, "students")))
    tbls.append(_t("T08", "hhi_dimension_gap",
                   "HHI by resource dimension and the teacher/student concentration gap",
                   cc.dimension_gap(hhi)))

    # --- PTR ---------------------------------------------------------------
    ptr_wide = []
    for st in C.STAGES:
        m = tr.ptr_pivot(panel, st).copy()
        m.columns = [f"{st}_{t}" for t in m.columns]
        ptr_wide.append(m)
    ptr_wide = pd.concat(ptr_wide, axis=1)
    ptr_wide.insert(0, "school_year", [C.YEAR_LABEL[y] for y in ptr_wide.index])
    ptr_wide["stage_average_preprimary"] = tr.stage_ptr(panel)["preprimary"]
    ptr_wide["stage_average_primary"] = tr.stage_ptr(panel)["primary"]
    ptr_wide["stage_average_secondary"] = tr.stage_ptr(panel)["secondary"]
    tbls.append(_t("T09", "ptr_matrix",
                   "Pupil-teacher ratio by school type and stage (wide format)", ptr_wide))

    trend = tr.trend_table(panel)
    tbls.append(_t("T10", "ptr_trend_statistics",
                   "Trend statistics for every stage x school-type PTR series", trend))

    tbls.append(_t("T11", "sigma_convergence",
                   "Cross-type dispersion of the PTR inside each stage (sigma-convergence)",
                   sig))
    tbls.append(_t("T12", "sigma_summary",
                   "Change of every dispersion measure over the window", tr.sigma_summary(sig)))
    tbls.append(_t("T13", "beta_convergence",
                   "Beta-convergence regression (pooled, stage fixed effects, HC1 errors)",
                   bc["model"]))
    tbls.append(_t("T14", "shift_share",
                   "Shift-share decomposition of the stage PTR change", ss))
    tbls.append(_t("T15", "shift_share_yoy",
                   "Year-on-year shift-share decomposition", dc.shift_share_yoy(panel)))
    tbls.append(_t("T16", "excess_teachers",
                   "Teachers above/below the stage-average staffing norm, 2025/26", ex))
    tbls.append(_t("T17", "reallocation_potential",
                   "Teaching posts implied by equalising the PTR within each stage", rp))
    tbls.append(_t("T18", "cohort_coverage",
                   "Live births aligned to enrolments by cohort length", cov))
    tbls.append(_t("T19", "capacity_dynamics",
                   "Elasticity of classes and teachers to students", cap))
    tbls.append(_t("T20", "enrolment_change",
                   "Contribution of each school type to the enrolment change (pp)",
                   dc.student_change_contributions(panel)))
    tbls.append(_t("T21", "staffing_intensity",
                   "Staffing intensity (teacher share / student share) by type and year",
                   panel.loc[:, ["school_year", "stage", "school_type", "share_students",
                                 "share_teachers", "staffing_intensity",
                                 "relative_ptr"]].copy()))
    tbls.append(_t("T22", "longrun_ptr",
                   "System-level PTR and enrolment, 2010/11-2025/26 (context)",
                   tr.long_run_ptr(master).reset_index()))

    return tbls


# --------------------------------------------------------------------------- #
# 3. Headline numbers for the report text
# --------------------------------------------------------------------------- #
def key_results(panel: pd.DataFrame, master: pd.DataFrame, births: pd.DataFrame) -> dict:
    hhi = cc.hhi_panel(panel)
    ss = dc.shift_share_ptr(panel)
    sig = tr.sigma_convergence(panel)
    rp = dc.reallocation_potential(panel)
    cov = dc.cohort_coverage(panel, births)
    trend = tr.trend_table(panel)
    bc = tr.beta_convergence(panel)
    cap = dc.capacity_dynamics(panel)

    def _h(stage, dim="students", year=C.YEARS[-1]):
        return float(hhi[(hhi.stage == stage) & (hhi.dimension == dim) &
                         (hhi.year == year)]["hhi"].iloc[0])

    tot = ss[ss["school_type"] == "TOTAL"].set_index("stage")
    res: dict = {
        "window": f"{C.YEAR_LABEL[C.YEARS[0]]}-{C.YEAR_LABEL[C.YEARS[-1]]}",
        "n_years": len(C.YEARS),
        "n_types": len(C.TYPES),
        "n_stages": len(C.STAGES),
    }
    for stage in C.STAGES:
        y0, y1 = C.YEARS[0], C.YEARS[-1]
        s = hhi[(hhi.stage == stage) & (hhi.dimension == "students")].set_index("year")
        res[f"hhi_{stage}_first"] = float(s.loc[y0, "hhi"])
        res[f"hhi_{stage}_last"] = float(s.loc[y1, "hhi"])
        res[f"hhi_{stage}_delta"] = float(s.loc[y1, "hhi"] - s.loc[y0, "hhi"])
        res[f"hhi_{stage}_pct"] = float(100 * (s.loc[y1, "hhi"] / s.loc[y0, "hhi"] - 1))
        res[f"n_eff_{stage}_first"] = 1 / res[f"hhi_{stage}_first"]
        res[f"n_eff_{stage}_last"] = 1 / res[f"hhi_{stage}_last"]
        res[f"hhi_norm_{stage}_first"] = cc.hhi_normalised(res[f"hhi_{stage}_first"])
        res[f"hhi_norm_{stage}_last"] = cc.hhi_normalised(res[f"hhi_{stage}_last"])
        res[f"top1_{stage}"] = float(s.loc[y1, "top1_share"])
        res[f"ptr_stage_{stage}_first"] = float(tot.loc[stage, "ptr_first"])
        res[f"ptr_stage_{stage}_last"] = float(tot.loc[stage, "ptr_last"])
        res[f"shift_within_{stage}"] = float(tot.loc[stage, "within_effect"])
        res[f"shift_between_{stage}"] = float(tot.loc[stage, "between_effect"])
        res[f"cv_{stage}_first"] = float(sig[(sig.stage == stage)].sort_values("year")["cv"].iloc[0])
        res[f"cv_{stage}_last"] = float(sig[(sig.stage == stage)].sort_values("year")["cv"].iloc[-1])
        res[f"cv_{stage}_pct"] = 100 * (res[f"cv_{stage}_last"] / res[f"cv_{stage}_first"] - 1)
        res[f"posts_{stage}_last"] = float(rp[(rp.stage == stage) & (rp.year == y1)]["posts_moved"].iloc[0])
        res[f"posts_pct_{stage}_last"] = float(rp[(rp.stage == stage) & (rp.year == y1)]["posts_moved_pct"].iloc[0])
        res[f"posts_pct_{stage}_first"] = float(rp[(rp.stage == stage) & (rp.year == y0)]["posts_moved_pct"].iloc[0])
        covs = cov[(cov.stage == stage) & cov.available]
        if len(covs):
            res[f"coverage_{stage}_first"] = float(covs.sort_values("year")["coverage_ratio"].iloc[0])
            res[f"coverage_{stage}_last"] = float(covs.sort_values("year")["coverage_ratio"].iloc[-1])
            res[f"cohort_{stage}_first"] = float(covs.sort_values("year")["cohort_births"].iloc[0])
            res[f"cohort_{stage}_last"] = float(covs.sort_values("year")["cohort_births"].iloc[-1])
            res[f"students_{stage}_first"] = float(covs.sort_values("year")["students"].iloc[0])
            res[f"students_{stage}_last"] = float(covs.sort_values("year")["students"].iloc[-1])

    for stage in C.STAGES:
        for t in C.TYPES:
            row = trend[(trend.stage == stage) & (trend.school_type == t)]
            if len(row):
                r = row.iloc[0]
                res[f"ptr_{stage}_{t}_first"] = float(r["first"])
                res[f"ptr_{stage}_{t}_last"] = float(r["last"])
                res[f"ptr_{stage}_{t}_pct"] = float(r["pct_change"])
                res[f"ptr_{stage}_{t}_slope"] = float(r["slope_per_year"])
                res[f"ptr_{stage}_{t}_slope_p"] = float(r["slope_p"])
                res[f"ptr_{stage}_{t}_kendall"] = float(r["kendall_tau"])
        for t in C.TYPES:
            row = cap[(cap.stage == stage) & (cap.school_type == t)]
            if len(row):
                res[f"elast_{stage}_{t}"] = (float(row["class_elasticity"].iloc[0])
                                             if pd.notna(row["class_elasticity"].iloc[0]) else None)

    res["beta_slope"] = float(bc["model"].loc[bc["model"]["term"] == "ln_ptr_initial", "coef"].iloc[0])
    res["beta_p"] = float(bc["model"].loc[bc["model"]["term"] == "ln_ptr_initial", "p_value"].iloc[0])
    res["beta_r2"] = float(bc["model"]["r2"].iloc[0])

    m = master.set_index("year")
    for stage in C.STAGES:
        res[f"longrun_ptr_{stage}_2010"] = float(m.loc[2010, f"ptr_{stage}"])
        res[f"longrun_ptr_{stage}_2025"] = float(m.loc[2025, f"ptr_{stage}"])
    res["students_total_2021"] = float(m.loc[2021, "students_total"])
    res["students_total_2025"] = float(m.loc[2025, "students_total"])
    res["births_2012"] = float(births.set_index("year").loc[2012, "live_births"])
    res["births_2025"] = float(births.set_index("year").loc[2025, "live_births"])
    res["births_pct_2012_2025"] = 100 * (res["births_2025"] / res["births_2012"] - 1)
    res["num_schools_2025"] = float(m.loc[2025, "num_schools"])
    return res


# --------------------------------------------------------------------------- #
# 4. Writers
# --------------------------------------------------------------------------- #
def write_csvs(tbls: Iterable[dict]) -> list[str]:
    paths = []
    for t in tbls:
        p = C.TABLE_DIR / f"{t['id']}_{t['name']}.csv"
        t["df"].to_csv(p, index=False, encoding="utf-8-sig")
        paths.append(str(p))
    return paths


def write_workbook(tbls: Iterable[dict], path=None) -> str:
    """One formatted workbook with a sheet per table plus a contents sheet."""
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    path = path or (C.OUT_DIR / "RQ3_result_tables.xlsx")
    tbls = list(tbls)
    contents = pd.DataFrame(
        [{"sheet": f"{t['id']} {t['name']}"[:31], "table": t["title"],
          "rows": len(t["df"]), "columns": len(t["df"].columns)} for t in tbls]
    )

    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        contents.to_excel(xw, sheet_name="00 contents", index=False)
        for t in tbls:
            df = _round(t["df"], 6)
            sheet = f"{t['id']} {t['name']}"[:31]
            df.to_excel(xw, sheet_name=sheet, index=False, startrow=2)
            ws = xw.sheets[sheet]
            ws.cell(row=1, column=1, value=t["title"]).font = Font(bold=True, size=11)
            header_row = 3
            for cell in ws[header_row]:
                cell.font = Font(bold=True, color="FFFFFF")
                cell.fill = PatternFill("solid", fgColor="1F4E79")
                cell.alignment = Alignment(horizontal="center", wrap_text=True)
            ws.freeze_panes = ws.cell(row=header_row + 1, column=1)
            for j, col in enumerate(df.columns, start=1):
                width = max(len(str(col)) + 2, 10)
                if pd.api.types.is_numeric_dtype(df[col]):
                    width = max(width, 13)
                    mag = float(np.nanmax(np.abs(df[col].to_numpy(dtype=float)))) if len(df) else 0.0
                    fmt = "#,##0" if mag >= 100 else ("0.00" if mag >= 1 else "0.0000")
                    for row in ws.iter_rows(min_row=header_row + 1,
                                            min_col=j, max_col=j):
                        for cell in row:
                            cell.number_format = fmt
                ws.column_dimensions[get_column_letter(j)].width = min(width, 40)

        ws = xw.sheets["00 contents"]
        ws.freeze_panes = "A2"
        for j, col in enumerate(contents.columns, start=1):
            width = 34 if col == "table" else 12
            ws.column_dimensions[get_column_letter(j)].width = width

    return str(path)


def write_json(res: dict, path=None) -> str:
    path = path or (C.OUT_DIR / "results.json")
    clean = {k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in res.items()}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(clean, f, ensure_ascii=False, indent=2, default=float)
    return str(path)
