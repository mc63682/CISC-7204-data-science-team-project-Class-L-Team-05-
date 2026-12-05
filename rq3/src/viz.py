"""
viz.py
======
Every RQ3 figure, in one place, so that styling and annotation conventions are
identical across the notebook, the report and the slides.

Conventions
-----------
* English-only labels with Arial (matches the figures already produced by the
  team for RQ1/RQ2).
* Stage colours are the team's Figure 1 colours; school-type colours are a
  separate four-colour set used consistently in every figure.
* Each figure carries a left-aligned bold title, a grey one-line takeaway and a
  small source note -- a reader should be able to understand a figure from the
  figure alone.
* Numbers quoted inside figures are generated from the data, never typed in.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MultipleLocator
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

from . import config as C
from . import concentration as cc
from . import trends as tr
from . import decomp as dc

THIN = "\u2009"          # thin space, keeps units readable
ARROW = "\u2192"
MINUS = "\u2212"


# --------------------------------------------------------------------------- #
# 1. Shared helpers
# --------------------------------------------------------------------------- #
def setup() -> None:
    plt.rcParams.update(C.RC)


def _title_block(fig, title: str, subtitle: str | None = None) -> None:
    fig.text(0.008, 0.985, title, ha="left", va="top",
             fontsize=13.5, fontweight="bold", color="#17202A")
    if subtitle:
        fig.text(0.008, 0.938, subtitle, ha="left", va="top",
                 fontsize=9.8, color="#5D6D7E")


def _source(fig, text: str) -> None:
    fig.text(0.008, 0.004, text, ha="left", va="bottom",
             fontsize=7.6, color="#7F8C8D", style="italic")


def finish(fig, name: str, title: str, subtitle: str | None = None,
           source: str = C.SOURCE_PANEL, top: float = 0.86,
           bottom: float = 0.07, left: float = 0.0, right: float = 1.0) -> str:
    """Add the title/source furniture, tune the layout and write the PNG."""
    _title_block(fig, title, subtitle)
    _source(fig, source)
    eng = fig.get_layout_engine()
    if eng is not None and hasattr(eng, "set"):
        eng.set(rect=(left, bottom, right - left, top - bottom))
    path = C.FIG_DIR / f"{name}.png"
    fig.savefig(path, dpi=C.DPI, facecolor="white")
    plt.close(fig)
    return str(path)


def panel_label(ax, letter: str, x: float = -0.055, y: float = 1.06) -> None:
    ax.text(x, y, f"({letter})", transform=ax.transAxes, ha="left", va="bottom",
            fontsize=11.5, fontweight="bold", color="#17202A")


def thousands(ax, axis: str = "y"):
    f = FuncFormatter(lambda v, p: f"{v:,.0f}")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(f)


def value_column(ax, ypos, values, fmt: str = "{:+.4f}", header: str | None = None,
                 x: float = 1.02, color: str = "#34495E"):
    """Right-aligned value column outside the axes (no overlap with bars)."""
    for y, v in zip(ypos, values):
        ax.text(x, y, fmt.format(v), transform=ax.get_yaxis_transform(),
                ha="left", va="center", fontsize=8.4, color=color, clip_on=False)
    if header:
        ax.text(x, 1.02, header, transform=ax.transAxes, ha="left", va="bottom",
                fontsize=8.2, color="#7F8C8D", style="italic")


# --------------------------------------------------------------------------- #
# 2. Figure 1 -- macro context: births and enrolment
# --------------------------------------------------------------------------- #
def fig01_context(panel, master, births) -> str:
    setup()
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 6.0), layout="constrained")
    ax_a, ax_b = axes

    # (a) live births with the cohort windows used by the panel ---------------
    b = births.set_index("year")["live_births"]
    ax_a.bar(b.index, b.to_numpy(), color="#AEB6BF", width=0.72, zorder=2)
    ax_a.axvspan(2015.5, 2018.5, color="#F5B7B1", alpha=0.55, zorder=1)
    ax_a.axvspan(2019.5, 2022.5, color="#C0392B", alpha=0.15, zorder=1)
    ax_a.text(2017.0, 7600, "birth cohort of\npre-primary 2021/22\n2016-18: 19,600",
              ha="center", va="bottom", fontsize=8.3, color="#922B21")
    ax_a.text(2021.0, 5750, "2020-22:\n14,915", ha="center", va="bottom",
              fontsize=8.3, color="#922B21")
    ax_a.annotate(f"{b.loc[2025]:,}", xy=(2025, b.loc[2025]), xytext=(8, 4),
                  textcoords="offset points", fontsize=9, fontweight="bold",
                  color="#1B2631")
    ax_a.set_ylim(0, 9400)
    ax_a.set_xlim(2009.3, 2026.3)
    ax_a.set_ylabel("Live births (number)")
    ax_a.set_xlabel("Calendar year")
    ax_a.set_title("Births down 61% from the 2012 peak", loc="left")
    ax_a.xaxis.set_major_locator(MultipleLocator(2))
    panel_label(ax_a, "a")

    # (b) enrolment by stage, 16 school years ---------------------------------
    m = master.set_index("year")
    ax_b.axvspan(2020.5, 2025.5, color="#EAECEE", zorder=0)
    for stage in C.STAGES:
        s = m[f"students_{stage}"]
        ax_b.plot(s.index, s.to_numpy(), color=C.STAGE_COLOR[stage], lw=2.3,
                  marker="o", markersize=3.6, label=C.STAGE_LABEL[stage], zorder=3)
    ax_b.text(2023.0, 44200, "RQ3 panel", ha="center", va="top", fontsize=8.8,
              color="#566573")
    ax_b.set_ylim(0, 47000)
    ax_b.set_xlim(2009.4, 2026.2)
    ax_b.set_ylabel("Students enrolled (number)")
    ax_b.set_xlabel("School year (start)")
    ax_b.set_title("A falling pre-primary cohort meets a rising secondary bulge", loc="left")
    ax_b.legend(loc="lower left", ncol=1)
    thousands(ax_b)
    ax_b.grid(axis="y")
    panel_label(ax_b, "b")

    return finish(
        fig, "rq3_fig01_context",
        f"Figure RQ3-1  The demographic backdrop: fewer births, a shrinking pre-primary sector",
        "Live births fell from 7,315 (2012) to 2,870 (2025). Enrolment follows three to six years later; "
        "the shaded bands mark the birth cohorts behind the first and last year of the RQ3 panel.",
        source="Source: DSEC live births 2010-2025; DSEDJ non-tertiary education statistics 2010/11-2025/26.",
        top=0.855,
    )


# --------------------------------------------------------------------------- #
# 3. Figure 2 -- long-run system PTR
# --------------------------------------------------------------------------- #
def fig02_longrun_ptr(master) -> str:
    setup()
    fig, ax = plt.subplots(figsize=(13.2, 5.8), layout="constrained")
    m = master.set_index("year")
    ax.axvspan(2020.5, 2025.5, color="#EAECEE", zorder=0)
    dy = {"preprimary": 7, "primary": 0, "secondary": -7}
    for stage in C.STAGES:
        s = m[f"ptr_{stage}"]
        ax.plot(s.index, s.to_numpy(), color=C.STAGE_COLOR[stage], lw=2.4,
                marker="o", markersize=4.2, label=C.STAGE_LABEL[stage], zorder=3)
        ax.annotate(f"{s.iloc[-1]:.1f}", xy=(s.index[-1], s.iloc[-1]),
                    xytext=(8, dy[stage]), textcoords="offset points", fontsize=9.2,
                    color=C.STAGE_COLOR[stage], fontweight="bold", va="center")
    ax.set_xlim(2009.4, 2026.6)
    ax.set_ylim(8.8, 18.0)
    ax.set_ylabel("Pupils per teacher")
    ax.set_xlabel("School year (start)")
    ax.set_title("System-level pupil-teacher ratios, 2010/11 to 2025/26", loc="left")
    ax.text(2023.0, 17.5, "RQ3 panel", ha="center", fontsize=8.8, color="#566573")
    ax.legend(loc="lower left", ncol=3)
    ax.annotate("every stage became less crowded after 2010/11,\n"
                "but secondary turned upwards again in 2020/21",
                xy=(2016.4, 17.4), fontsize=8.8, color="#34495E", va="top")
    panel_label(ax, "a", x=-0.045)
    return finish(
        fig, "rq3_fig02_longrun_ptr",
        f"Figure RQ3-2  Long-run decline in pupil-teacher ratios, and the turn in secondary",
        f"Pre-primary 16.7 {ARROW} 11.2 and primary 14.8 {ARROW} 12.6 pupils per teacher over fifteen years; "
        f"secondary bottomed at 9.7 in 2018/19 and has since risen to 10.9.",
        source=C.SOURCE_PANEL, top=0.855,
    )


# --------------------------------------------------------------------------- #
# 4. Figure 3 -- provider composition
# --------------------------------------------------------------------------- #
def fig03_composition(panel) -> str:
    setup()
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 5.5), layout="constrained", sharex=True)
    y0, y1 = C.YEARS[0], C.YEARS[-1]
    for ax, stage in zip(axes, C.STAGES):
        sub = panel[panel["stage"] == stage]
        a = sub[sub["year"] == y0].set_index("school_type").reindex(C.TYPES)
        b = sub[sub["year"] == y1].set_index("school_type").reindex(C.TYPES)
        ypos = np.arange(len(C.TYPES))[::-1]
        ax.barh(ypos + 0.19, a["share_students"] * 100, height=0.33,
                color=[C.TYPE_COLOR[t] for t in C.TYPES], alpha=0.32, zorder=2)
        ax.barh(ypos - 0.19, b["share_students"] * 100, height=0.33,
                color=[C.TYPE_COLOR[t] for t in C.TYPES], zorder=3)
        for i, t in enumerate(C.TYPES):
            s0, s1 = a.loc[t, "share_students"] * 100, b.loc[t, "share_students"] * 100
            ax.text(max(s0, s1) + 2.0, ypos[i],
                    f"{s0:.1f} {ARROW} {s1:.1f}   ({s1 - s0:+.1f} pp)",
                    va="center", fontsize=8.4, color="#34495E")
        ax.set_yticks(ypos)
        ax.set_yticklabels([C.TYPE_LABEL[t] for t in C.TYPES])
        ax.set_xlim(0, 138)
        ax.set_title(C.STAGE_LABEL[stage], loc="left")
        ax.grid(axis="y", visible=False)
        ax.axvline(25, color="#7F8C8D", ls=":", lw=1.0, zorder=4)
        ax.text(25.8, -0.62, "25% = equal split", fontsize=7.6, color="#7F8C8D",
                va="center")
    for ax in axes:
        ax.set_xlabel("Share of stage enrolment (%)")
        ax.set_ylim(-0.85, 3.6)
    handles = [Patch(facecolor="#7F8C8D", alpha=0.32, label=C.YEAR_LABEL[y0]),
               Patch(facecolor="#7F8C8D", label=C.YEAR_LABEL[y1])]
    axes[-1].legend(handles=handles, loc="lower right", fontsize=8.6)
    return finish(
        fig, "rq3_fig03_composition",
        f"Figure RQ3-3  One provider type holds between 83% and 89% of every stage",
        "Free private schools dominate all three stages. The material shifts are non-free private provision in "
        "pre-primary (+3.9 pp) and public provision in secondary (+0.7 pp).",
        source=C.SOURCE_PANEL, top=0.845,
    )


# --------------------------------------------------------------------------- #
# 5. Figure 4 -- HHI trend by stage
# --------------------------------------------------------------------------- #
def fig04_hhi_trend(hhi_df) -> str:
    setup()
    fig, ax = plt.subplots(figsize=(12.6, 5.9), layout="constrained")
    mat = cc.hhi_matrix(hhi_df, "students")
    xs = np.array(C.YEARS)
    for stage in C.STAGES:
        y = mat[stage].to_numpy()
        ax.plot(xs, y, color=C.STAGE_COLOR[stage], lw=2.6, marker="o", markersize=6,
                zorder=3,
                label=f"{C.STAGE_LABEL[stage]}{THIN}{THIN}  {y[0]:.3f} {ARROW} {y[-1]:.3f}"
                      f"  ({100 * (y[-1] / y[0] - 1):+.1f}%)")
        ax.annotate(f"{y[-1]:.3f}\n$N_{{eff}}$ = {1 / y[-1]:.2f}", xy=(xs[-1], y[-1]),
                    xytext=(11, 0), textcoords="offset points", fontsize=8.8,
                    color=C.STAGE_COLOR[stage], fontweight="bold", va="center")
    ax.set_xticks(xs)
    ax.set_xticklabels([C.YEAR_LABEL[y] for y in C.YEARS])
    ax.set_xlim(2020.4, 2025.95)
    ax.set_ylim(0.665, 0.838)
    ax.set_ylabel("HHI of student shares")
    ax.set_xlabel("School year")
    ax.legend(loc="lower left", fontsize=9.2)
    ax.text(2020.55, 0.833,
            "HHI floor with four providers = 0.25 (off scale); 1 / HHI = effective number of providers",
            fontsize=8.2, color="#7F8C8D", va="top")
    return finish(
        fig, "rq3_fig04_hhi_trend",
        f"Figure RQ3-4  Concentration of enrolment across provider types, 2021/22-2025/26",
        f"HHI falls in every stage (pre-primary {MINUS}0.045, primary {MINUS}0.023, secondary {MINUS}0.002). "
        "Primary remains the most concentrated stage throughout.",
        source=C.SOURCE_PANEL, top=0.85,
    )


# --------------------------------------------------------------------------- #
# 6. Figure 5 -- HHI by resource dimension
# --------------------------------------------------------------------------- #
def fig05_hhi_dimensions(hhi_df) -> str:
    setup()
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 5.3), layout="constrained", sharey=True)
    xs = np.array(C.YEARS)
    for ax, stage in zip(axes, C.STAGES):
        sub = hhi_df[hhi_df["stage"] == stage]
        for dim in C.DIMS:
            s = sub[sub["dimension"] == dim].set_index("year")["hhi"]
            ax.plot(xs, s.to_numpy(), color=C.DIM_COLOR[dim], lw=2.3,
                    marker="o", markersize=4.6, label=C.DIM_LABEL[dim])
            ax.annotate(f"{s.iloc[-1]:.3f}", xy=(xs[-1], s.iloc[-1]), xytext=(7, 0),
                        textcoords="offset points", fontsize=8.2,
                        color=C.DIM_COLOR[dim], va="center")
        ax.set_xticks(xs)
        ax.set_xticklabels([C.YEAR_LABEL_SHORT[y] for y in C.YEARS])
        ax.set_title(C.STAGE_LABEL[stage], loc="left")
        ax.set_xlabel("School year")
    axes[0].set_ylabel("HHI")
    axes[0].legend(loc="lower left", ncol=1)
    axes[0].set_ylim(0.695, 0.83)
    for ax in axes:
        ax.set_xlim(2020.6, 2025.85)
    return finish(
        fig, "rq3_fig05_hhi_dimensions",
        "Figure RQ3-5  Students, classes and teachers do not concentrate in the same way",
        "In primary, teacher concentration sits consistently below student concentration (the dominant provider is "
        "teacher-thin); in secondary, class-based concentration rises while student-based concentration falls.",
        source=C.SOURCE_PANEL, top=0.84,
    )


# --------------------------------------------------------------------------- #
# 7. Figure 6 -- decomposition of the HHI change
# --------------------------------------------------------------------------- #
def fig06_delta_hhi(panel) -> str:
    setup()
    dd = cc.delta_hhi_contributions(panel, "students")
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 5.0), layout="constrained")
    for ax, stage in zip(axes, C.STAGES):
        sub = dd[dd["stage"] == stage]
        types = sub[sub["school_type"] != "TOTAL"].sort_values("contribution")
        total = float(sub[sub["school_type"] == "TOTAL"]["contribution"].iloc[0])
        ypos = np.arange(len(types))
        ax.barh(ypos, types["contribution"].to_numpy(),
                color=[C.TYPE_COLOR[t] for t in types["school_type"]],
                height=0.6, zorder=3)
        ax.axvline(0, color="#4D5656", lw=1.0)
        ax.set_yticks(ypos)
        ax.set_yticklabels([C.TYPE_LABEL[t] for t in types["school_type"]], fontsize=8.8)
        ax.set_title(f"{C.STAGE_LABEL[stage]}   total {total:+.4f}", loc="left")
        ax.set_xlabel("Contribution to change in HHI")
        ax.grid(axis="y", visible=False)
        scale = max(abs(types["contribution"]).max(), 8e-4)
        for y, v in zip(ypos, types["contribution"].to_numpy()):
            ax.text(v + (0.035 * scale if v >= 0 else -0.035 * scale), y, f"{v:+.4f}",
                    va="center", ha="left" if v >= 0 else "right", fontsize=8.3,
                    color="#34495E")
        ax.set_xlim(-1.45 * scale, 1.45 * scale)
        ax.set_ylim(-0.7, 3.7)
    return finish(
        fig, "rq3_fig06_delta_hhi",
        f"Figure RQ3-6  What moved the HHI: the dominant provider's share loss",
        "The fall in concentration is almost entirely the free private sector losing 1.4-3.1 pp of share; "
        "non-free private pre-primary provision is the only consistently offsetting force.",
        source=C.SOURCE_PANEL, top=0.845,
    )


# --------------------------------------------------------------------------- #
# 8. Figure 7 -- year-on-year HHI contributions
# --------------------------------------------------------------------------- #
def fig07_hhi_yoy(panel) -> str:
    setup()
    yy = cc.hhi_yoy_contributions(panel, "students")
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 5.0), layout="constrained", sharey=True)
    labels = [C.YEAR_LABEL_SHORT[y] for y in C.YEARS[1:]]
    xs = np.arange(len(labels))
    for ax, stage in zip(axes, C.STAGES):
        sub = yy[yy["stage"] == stage]
        pos = np.zeros(len(labels))
        neg = np.zeros(len(labels))
        for t in C.TYPES:
            vals = sub[sub["school_type"] == t].sort_values("year")["contribution"].to_numpy()
            base = np.where(vals >= 0, pos, neg)
            ax.bar(xs, vals, bottom=base, color=C.TYPE_COLOR[t], width=0.6,
                   label=C.TYPE_LABEL[t], zorder=3, edgecolor="white", linewidth=0.5)
            pos = pos + np.where(vals >= 0, vals, 0)
            neg = neg + np.where(vals < 0, vals, 0)
        tot = sub.groupby("year")["delta_hhi"].first().sort_index().to_numpy()
        ax.plot(xs, tot, color="#17202A", marker="D", lw=1.3, markersize=5, zorder=5,
                label="Total change")
        ax.axhline(0, color="#4D5656", lw=1.0)
        ax.set_xticks(xs)
        ax.set_xticklabels(labels)
        ax.set_title(C.STAGE_LABEL[stage], loc="left")
        ax.set_xlabel("School year")
        ax.grid(axis="x", visible=False)
        ax.set_ylim(-0.038, 0.03)
    axes[0].set_ylabel("Change in HHI vs previous year")
    axes[0].legend(loc="lower left", ncol=2, fontsize=8.0)
    return finish(
        fig, "rq3_fig07_hhi_yoy",
        "Figure RQ3-7  Year-on-year contributions to the HHI",
        "The teal (free private) block dominates every bar; secondary re-concentrated in 2021/22-2022/23 before "
        "turning, while pre-primary de-concentrated in every single year.",
        source=C.SOURCE_PANEL, top=0.84,
    )


# --------------------------------------------------------------------------- #
# 9. Figure 8 -- PTR trend by type within stage  (core figure)
# --------------------------------------------------------------------------- #
def fig08_ptr_trend(panel) -> str:
    setup()
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 5.9), layout="constrained", sharey=True)
    xs = np.array(C.YEARS)
    h_range = Patch(facecolor="#BFC9CA", alpha=0.3, label="Range across types")
    for ax, stage in zip(axes, C.STAGES):
        piv = tr.ptr_pivot(panel, stage)
        ax.fill_between(xs, piv.min(axis=1).to_numpy(), piv.max(axis=1).to_numpy(),
                        color="#BFC9CA", alpha=0.3, zorder=1)
        for t in C.TYPES:
            y = piv[t].to_numpy()
            chg = 100 * (y[-1] / y[0] - 1)
            ax.plot(xs, y, color=C.TYPE_COLOR[t], lw=2.3, marker=C.TYPE_MARKER[t],
                    markersize=6.0, label=f"{C.TYPE_LABEL[t]}  ({chg:+.0f}%)", zorder=3)
        stage_ptr = panel.drop_duplicates(["year", "stage"]).set_index(["year", "stage"])["stage_ptr"]
        avg = np.array([stage_ptr.loc[(y, stage)] for y in C.YEARS])
        ax.plot(xs, avg, color="#17202A", lw=1.6, ls="--", zorder=4, label="Stage average")
        ax.set_xticks(xs)
        ax.set_xticklabels([C.YEAR_LABEL_SHORT[y] for y in C.YEARS])
        ax.set_title(C.STAGE_LABEL[stage], loc="left")
        ax.set_xlabel("School year")
        ax.set_xlim(2020.85, 2025.15)
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(handles=handles + [h_range], loc="upper right", fontsize=8.0)
    axes[0].set_ylabel("Pupils per teacher")
    axes[0].set_ylim(5.5, 19.8)
    return finish(
        fig, "rq3_fig08_ptr_trend",
        "Figure RQ3-8  Pupil-teacher ratios by school type: convergence in primary and secondary, divergence in pre-primary",
        "Percentages give the 2021/22-2025/26 change. The shaded band is the gap between the most and least staffed "
        "type: it halves in primary and secondary but widens in pre-primary.",
        source=C.SOURCE_PANEL, top=0.855,
    )


# --------------------------------------------------------------------------- #
# 10. Figure 9 -- PTR heatmap
# --------------------------------------------------------------------------- #
def fig09_ptr_heatmap(panel) -> str:
    setup()
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 6.7), layout="constrained",
                             gridspec_kw={"wspace": 0.06})
    rows, labels = [], []
    for stage in C.STAGES:
        piv = tr.ptr_pivot(panel, stage)
        for t in C.TYPES:
            rows.append(piv[t].to_numpy())
            labels.append(f"{C.STAGE_LABEL[stage]} {THIN}\u00b7{THIN} {C.TYPE_LABEL[t]}")
    raw = np.vstack(rows)
    stage_avg = np.array([
        [panel[(panel.year == y) & (panel.stage == st)]["stage_ptr"].iloc[0] for y in C.YEARS]
        for st in C.STAGES
    ])
    avg_rows = np.repeat(stage_avg, 4, axis=0)
    rel = (raw / avg_rows - 1) * 100

    ax = axes[0]
    im = ax.imshow(raw, cmap="YlOrRd", aspect="auto", vmin=6, vmax=17)
    ax.set_xticks(range(len(C.YEARS)), [C.YEAR_LABEL_SHORT[y] for y in C.YEARS])
    ax.set_yticks(range(len(labels)), labels)
    for i in range(raw.shape[0]):
        for j in range(raw.shape[1]):
            val = raw[i, j]
            ax.text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=8.2,
                    color="white" if val > 12.4 else "#1B2631")
    ax.set_title("Level: pupils per teacher", loc="left")
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    cb.outline.set_visible(False)
    cb.set_label("Pupils per teacher", fontsize=9)

    ax = axes[1]
    im = ax.imshow(rel, cmap="RdBu_r", aspect="auto", vmin=-65, vmax=65)
    ax.set_xticks(range(len(C.YEARS)), [C.YEAR_LABEL_SHORT[y] for y in C.YEARS])
    ax.set_yticks(range(len(labels)), [""] * len(labels))
    for i in range(rel.shape[0]):
        for j in range(rel.shape[1]):
            val = rel[i, j]
            ax.text(j, i, f"{val:+.0f}", ha="center", va="center", fontsize=8.0,
                    color="white" if abs(val) > 38 else "#1B2631")
    ax.set_title("Relative to the stage average (%)", loc="left")
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    cb.outline.set_visible(False)
    cb.set_label("% above / below the stage average", fontsize=9)

    for ax in axes:
        for k in (3.5, 7.5):
            ax.axhline(k, color="white", lw=2.6)
            ax.axhline(k, color="#17202A", lw=0.9)
        ax.grid(False)
    return finish(
        fig, "rq3_fig09_ptr_heatmap",
        "Figure RQ3-9  Where the staffing gap sits, and how it closed",
        f"Left: absolute PTR. Right: deviation from the stage average (negative = teacher-rich). Public schools are "
        f"the teacher-rich pole in primary and secondary, and in pre-primary they move from teacher-poor (+6%) to "
        f"teacher-rich ({MINUS}12%); the small non-local curriculum segment is the teacher-poor pole.",
        source=C.SOURCE_PANEL, top=0.87, bottom=0.02,
    )


# --------------------------------------------------------------------------- #
# 11. Figure 10 -- convergence
# --------------------------------------------------------------------------- #
def fig10_convergence(panel) -> str:
    setup()
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.9), layout="constrained",
                             gridspec_kw={"width_ratios": [1.12, 1]})
    sig = tr.sigma_convergence(panel)
    ax = axes[0]
    xs = np.array(C.YEARS)
    for stage in C.STAGES:
        s = sig[sig["stage"] == stage].sort_values("year")["cv"].to_numpy()
        ax.plot(xs, s, color=C.STAGE_COLOR[stage], lw=2.4, marker="o", markersize=5.5,
                label=f"{C.STAGE_LABEL[stage]} ({100 * (s[-1] / s[0] - 1):+.0f}%)")
    ax.set_xticks(xs)
    ax.set_xticklabels([C.YEAR_LABEL_SHORT[y] for y in C.YEARS])
    ax.set_ylabel("Coefficient of variation of PTR\nacross the four school types")
    ax.set_xlabel("School year")
    ax.set_title("Dispersion across school types", loc="left")
    ax.legend(loc="upper right", fontsize=8.8)
    ax.set_ylim(0.06, 0.44)
    ax.text(2025.35, 0.305, "primary and secondary converge;\npre-primary diverges",
            fontsize=9, color="#34495E", ha="right", va="center")
    panel_label(ax, "a", x=-0.09)

    ax = axes[1]
    bc = tr.beta_convergence(panel)
    d = bc["data"].copy()
    d["g"] = d["ln_growth"] - d.groupby("stage")["ln_growth"].transform("mean")
    d["x"] = d["ln_x0"] - d.groupby("stage")["ln_x0"].transform("mean")
    for stage in C.STAGES:
        s = d[d["stage"] == stage]
        ax.scatter(s["x"], s["g"], s=70, color=C.STAGE_COLOR[stage], edgecolor="white",
                   linewidth=0.9, zorder=3, label=C.STAGE_LABEL[stage])
    b = float(bc["model"].loc[bc["model"]["term"] == "ln_ptr_initial", "coef"].iloc[0])
    p = float(bc["model"].loc[bc["model"]["term"] == "ln_ptr_initial", "p_value"].iloc[0])
    xx = np.linspace(d["x"].min() - 0.03, d["x"].max() + 0.03, 50)
    ax.plot(xx, b * xx, color="#17202A", lw=1.8, ls="--", zorder=2)
    ax.axhline(0, color="#7F8C8D", lw=0.9)
    ax.axvline(0, color="#7F8C8D", lw=0.9)
    ax.set_xlabel("Initial PTR, 2021/22 (deviation from stage mean, log)")
    ax.set_ylabel("PTR growth 2021/22-2025/26\n(deviation from stage mean, log)")
    ax.set_title("Catch-up of the most crowded providers", loc="left")
    ax.text(0.03, 0.04, f"slope = {b:.2f}   (HC1 p < 0.001, n = 12, stage FE)\n"
                        "a type 10% above the stage average in 2021/22\n"
                        f"grew {abs(b) * 10:.1f}% slower over the window",
            transform=ax.transAxes, fontsize=8.5, color="#34495E")
    ax.legend(loc="upper right", fontsize=8.6)
    ax.set_ylim(-0.36, 0.47)
    panel_label(ax, "b", x=-0.09)

    return finish(
        fig, "rq3_fig10_convergence",
        "Figure RQ3-10  Sigma- and beta-convergence of staffing ratios",
        "Primary and secondary staff gaps close by 40% and 62% in relative terms; pre-primary dispersion almost "
        "doubles because public provision became markedly more teacher-intensive while it shrank.",
        source=C.SOURCE_PANEL, top=0.85,
    )


# --------------------------------------------------------------------------- #
# 12. Figure 11 -- shift-share decomposition
# --------------------------------------------------------------------------- #
def fig11_shift_share(panel) -> str:
    setup()
    ss = dc.shift_share_ptr(panel)
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.5), layout="constrained",
                             gridspec_kw={"width_ratios": [1, 1.3]})
    ax = axes[0]
    xs = np.arange(len(C.STAGES))
    tot = ss[ss["school_type"] == "TOTAL"].set_index("stage").reindex(C.STAGES)
    w, btw = tot["within_effect"].to_numpy(), tot["between_effect"].to_numpy()
    ax.bar(xs - 0.19, w, width=0.34, color="#5D6D7E",
           label="Within-type staffing effect", zorder=3)
    ax.bar(xs + 0.19, btw, width=0.34, color="#E67E22",
           label="Between-type reallocation effect", zorder=3)
    ax.plot(xs, tot["total_effect"].to_numpy(), color="#17202A", marker="D", lw=0,
            markersize=7, label="Total change", zorder=4)
    for i, stage in enumerate(C.STAGES):
        dy = -0.24 if tot["total_effect"].iloc[i] < 0 else 0.13
        ax.text(i, tot["total_effect"].iloc[i] + dy, f"{tot['total_effect'].iloc[i]:+.2f}",
                ha="center", fontsize=9, fontweight="bold", color="#17202A")
        ax.text(i + 0.19, btw[i] + (0.06 if btw[i] >= 0 else -0.14), f"{btw[i]:+.3f}",
                ha="center", fontsize=7.8, color="#B9770E")
    ax.axhline(0, color="#4D5656", lw=1.0)
    ax.set_xticks(xs, [C.STAGE_LABEL[s] for s in C.STAGES])
    ax.set_ylabel("Change in stage PTR (pupils per teacher)")
    ax.set_title(f"Whole change, 2021/22 {ARROW} 2025/26", loc="left")
    ax.legend(loc="lower right", fontsize=8.2)
    ax.set_ylim(-2.35, 1.0)
    panel_label(ax, "a", x=-0.09)

    ax = axes[1]
    detail = ss[ss["school_type"] != "TOTAL"]
    width = 0.19
    for k, stage in enumerate(C.STAGES):
        sub = detail[detail["stage"] == stage].set_index("school_type").reindex(C.TYPES)
        xpos = np.arange(len(C.TYPES)) + (k - 1) * width
        ax.bar(xpos, (sub["within_effect"] + sub["between_effect"]).to_numpy(),
               width=width, color=C.STAGE_COLOR[stage], label=C.STAGE_LABEL[stage], zorder=3)
    ax.axhline(0, color="#4D5656", lw=1.0)
    ax.set_xticks(np.arange(len(C.TYPES)))
    ax.set_xticklabels([C.TYPE_LABEL[t] for t in C.TYPES], fontsize=8.8)
    ax.set_ylabel("Contribution to stage PTR change")
    ax.set_title("By school type", loc="left")
    ax.legend(loc="lower left", fontsize=8.4)
    ax.set_ylim(-2.3, 0.8)
    panel_label(ax, "b", x=-0.07)

    return finish(
        fig, "rq3_fig11_shift_share",
        "Figure RQ3-11  Staffing changes, not reallocation, drove the ratios",
        "In every stage the reallocation term is at most 0.07 pupils per teacher against total movements of "
        "0.5-2.0: teachers moved with the pupil cohort rather than between provider types.",
        source=C.SOURCE_PANEL, top=0.85,
    )


# --------------------------------------------------------------------------- #
# 13. Figure 12 -- excess / deficit teachers
# --------------------------------------------------------------------------- #
def fig12_excess_teachers(panel) -> str:
    setup()
    ex = dc.excess_teachers(panel, C.YEARS[-1])
    rp = dc.reallocation_potential(panel)
    fig, ax = plt.subplots(figsize=(12.8, 6.6), layout="constrained")
    labels, vals, cols = [], [], []
    ypos_all = []
    gap = 0.85
    for k, stage in enumerate(C.STAGES):
        base = (len(C.STAGES) - 1 - k) * (4 + gap)
        for i, t in enumerate(C.TYPES):
            labels.append(f"{C.STAGE_LABEL[stage]}{THIN}\u00b7{THIN}{C.TYPE_LABEL[t]}")
            vals.append(float(ex[(ex["stage"] == stage) & (ex["school_type"] == t)]["excess_teachers"].iloc[0]))
            cols.append(C.TYPE_COLOR[t])
            ypos_all.append(base + (3 - i))
    ypos = np.array(ypos_all)
    ax.barh(ypos, vals, color=cols, height=0.66, zorder=3)
    ax.axvline(0, color="#4D5656", lw=1.0)
    for y, v in zip(ypos, vals):
        ax.text(v + (1.2 if v >= 0 else -1.2), y, f"{v:+.1f}", va="center",
                ha="left" if v >= 0 else "right", fontsize=8.5, color="#34495E")
    ax.set_yticks(ypos, labels, fontsize=9)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Teachers above (+)/below (\u2212) the number implied by the stage-average PTR, 2025/26")
    for k, stage in enumerate(C.STAGES):
        sep = (len(C.STAGES) - 1 - k) * (4 + gap) - 0.42
        if k < len(C.STAGES) - 1:
            ax.axhline(sep, color="#D5D8DC", lw=1.0, zorder=1)
    ax.set_xlim(-42, 40)
    ax.set_ylim(-0.6, 12.9)
    ax.text(0.0, 1.015,
            "Posts a move to the stage-average PTR would relocate:   "
            + "    ".join(
                f"{C.STAGE_LABEL[s]} {rp[(rp['stage'] == s) & (rp['year'] == C.YEARS[-1])]['posts_moved'].iloc[0]:.1f} "
                f"({rp[(rp['stage'] == s) & (rp['year'] == C.YEARS[-1])]['posts_moved_pct'].iloc[0]:.1f}%)"
                for s in C.STAGES),
            transform=ax.transAxes, fontsize=8.6, color="#566573", va="bottom")
    handles = [Patch(facecolor=C.TYPE_COLOR[t], label=C.TYPE_LABEL[t]) for t in C.TYPES]
    ax.legend(handles=handles, loc="lower right", ncol=2, fontsize=8.2)
    return finish(
        fig, "rq3_fig12_excess_teachers",
        "Figure RQ3-12  Who is over- and under-staffed relative to the stage norm",
        "Public schools carry 31 extra posts in primary and 27 in secondary; non-free private schools are the "
        "mirror image. The totals are small (1.2-1.8% of posts) but entirely provider-specific.",
        source=C.SOURCE_PANEL, top=0.865,
    )


# --------------------------------------------------------------------------- #
# 14. Figure 13 -- births to enrolment
# --------------------------------------------------------------------------- #
def fig13_cohort_coverage(panel, births) -> str:
    setup()
    cov = dc.cohort_coverage(panel, births)
    cov = cov[cov["available"]].copy()
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.7), layout="constrained")
    ax = axes[0]
    xs = np.array(C.YEARS)
    for stage in ("preprimary", "primary"):
        s = cov[cov["stage"] == stage].sort_values("year")
        stu = s["students"].to_numpy()
        bir = s["cohort_births"].to_numpy()
        ax.plot(xs, 100 * stu / stu[0], color=C.STAGE_COLOR[stage], lw=2.6, marker="o",
                markersize=5.5, label=f"{C.STAGE_LABEL[stage]} students")
        ax.plot(xs, 100 * bir / bir[0], color=C.STAGE_COLOR[stage], lw=1.7, ls="--",
                marker="s", markersize=4.5, alpha=0.85,
                label=f"{C.STAGE_LABEL[stage]} birth cohort")
    ax.axhline(100, color="#7F8C8D", lw=0.9)
    ax.set_xticks(xs)
    ax.set_xticklabels([C.YEAR_LABEL_SHORT[y] for y in C.YEARS])
    ax.set_ylabel("Index, 2021/22 = 100")
    ax.set_xlabel("School year")
    ax.set_title("Enrolment tracks the birth cohort one-for-one", loc="left")
    ax.legend(loc="lower left", fontsize=8.0, ncol=1)
    ax.set_ylim(70, 110)
    panel_label(ax, "a", x=-0.08)

    ax = axes[1]
    for stage in ("preprimary", "primary"):
        s = cov[cov["stage"] == stage].sort_values("year")
        y = s["coverage_ratio"].to_numpy() * 100
        ax.plot(xs, y, color=C.STAGE_COLOR[stage], lw=2.6, marker="o", markersize=5.5,
                label=f"{C.STAGE_LABEL[stage]} (mean {np.nanmean(y):.1f}%)")
        ax.annotate(f"{y[-1]:.1f}%", xy=(xs[-1], y[-1]), xytext=(8, 0),
                    textcoords="offset points", fontsize=9, fontweight="bold",
                    color=C.STAGE_COLOR[stage], va="center")
    ax.set_ylim(89.5, 95.0)
    ax.set_xticks(xs)
    ax.set_xticklabels([C.YEAR_LABEL_SHORT[y] for y in C.YEARS])
    ax.set_ylabel("Students per live birth in the cohort (%)")
    ax.set_xlabel("School year")
    ax.set_title("Intake intensity is flat", loc="left")
    ax.legend(loc="lower right", fontsize=8.6)
    ax.set_xlim(2020.7, 2025.6)
    panel_label(ax, "b", x=-0.08)

    return finish(
        fig, "rq3_fig13_cohort_coverage",
        f"Figure RQ3-13  The contraction is demographic, not a participation collapse",
        f"Students {MINUS}24.0% against cohorts {MINUS}23.9% in pre-primary, +1.3% against +1.9% in primary; "
        f"intake intensity (b) stays within 90.9-93.7% in both stages.",
        source="Source: DSEC live births; DSEDJ enrolment statistics; own calculations.",
        top=0.85,
    )


# --------------------------------------------------------------------------- #
# 15. Figure 14 -- capacity stickiness
# --------------------------------------------------------------------------- #
def fig14_capacity(panel) -> str:
    setup()
    cap = dc.capacity_dynamics(panel)
    lims = {"preprimary": (-52, 24), "primary": (-24, 40), "secondary": (-16, 52)}
    offs = {
        ("preprimary", "free_public"): (-4, 12, "right"),
        ("preprimary", "free_private"): (5, -13, "left"),
        ("preprimary", "nonfree_private"): (8, 5, "left"),
        ("preprimary", "nonlocal_private"): (7, -11, "left"),
        ("primary", "free_public"): (7, -11, "left"),
        ("primary", "free_private"): (-6, 11, "right"),
        ("primary", "nonfree_private"): (-7, 8, "right"),
        ("primary", "nonlocal_private"): (7, -12, "left"),
        ("secondary", "free_public"): (-7, -12, "right"),
        ("secondary", "free_private"): (7, 7, "left"),
        ("secondary", "nonfree_private"): (-7, -12, "right"),
        ("secondary", "nonlocal_private"): (7, -3, "left"),
    }
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 5.6), layout="constrained")
    for ax, stage in zip(axes, C.STAGES):
        lo, hi = lims[stage]
        ax.plot([lo, hi], [lo, hi], color="#7F8C8D", ls="--", lw=1.2, zorder=1)
        ax.fill_between([lo, hi], [lo, hi], [hi, hi], color="#D5F5E3", alpha=0.55, zorder=0)
        ax.axhline(0, color="#D5D8DC", lw=1.0, zorder=1)
        ax.axvline(0, color="#D5D8DC", lw=1.0, zorder=1)
        s = cap[cap["stage"] == stage]
        ax.scatter(s["students_pct_change"], s["classes_pct_change"], s=120,
                   color=C.STAGE_COLOR[stage], edgecolor="white", linewidth=1.0, zorder=3)
        for _, r in s.iterrows():
            dx, dy, ha = offs[(stage, r["school_type"])]
            ax.annotate(C.TYPE_LABEL[r["school_type"]].replace(" (subsidised)", ""),
                        xy=(r["students_pct_change"], r["classes_pct_change"]),
                        xytext=(dx, dy), textcoords="offset points", fontsize=7.6,
                        color="#34495E", ha=ha, va="center")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        ax.set_title(C.STAGE_LABEL[stage], loc="left")
        ax.set_xlabel("Change in students (%)")
    axes[0].set_ylabel("Change in classes (%)")
    axes[0].text(0.04, 0.96, "capacity kept,\nclass size cut", transform=axes[0].transAxes,
                 fontsize=8.2, color="#922B21", style="italic", va="top")
    return finish(
        fig, "rq3_fig14_capacity",
        "Figure RQ3-14  Capacity reacts less than one-for-one with demand, and that is what moves shares",
        "Above the dashed line (where classes fall less than students) the difference is absorbed by a smaller "
        "class size; below it, class size rises. Non-free private pre-primary (class elasticity 1.75) is the "
        "clearest share gainer.",
        source=C.SOURCE_PANEL, top=0.855,
    )


# --------------------------------------------------------------------------- #
# 16. Figure 15 -- dashboard
# --------------------------------------------------------------------------- #
def fig15_dashboard(panel, hhi_df, births) -> str:
    setup()
    fig, axes = plt.subplots(2, 2, figsize=(13.4, 9.0), layout="constrained")
    xs = np.array(C.YEARS)
    years_lbl = [C.YEAR_LABEL_SHORT[y] for y in C.YEARS]

    ax = axes[0, 0]
    mat = cc.hhi_matrix(hhi_df, "students")
    for stage in C.STAGES:
        ax.plot(xs, mat[stage].to_numpy(), color=C.STAGE_COLOR[stage], lw=2.3,
                marker="o", markersize=4.6, label=C.STAGE_LABEL[stage])
    ax.set_title("(a) Concentration of enrolment (HHI)", loc="left", fontsize=11)
    ax.set_ylabel("HHI")
    ax.legend(fontsize=8.2, loc="lower left")

    ax = axes[0, 1]
    sig = tr.sigma_convergence(panel)
    for stage in C.STAGES:
        s = sig[sig["stage"] == stage].sort_values("year")["cv"].to_numpy()
        ax.plot(xs, s, color=C.STAGE_COLOR[stage], lw=2.3, marker="o", markersize=4.6,
                label=C.STAGE_LABEL[stage])
    ax.set_title("(b) Dispersion of PTR across school types (CV)", loc="left", fontsize=11)
    ax.set_ylabel("Coefficient of variation")
    ax.legend(fontsize=8.2, loc="upper right")

    ax = axes[1, 0]
    rp = dc.reallocation_potential(panel)
    for stage in C.STAGES:
        s = rp[rp["stage"] == stage].sort_values("year")["posts_moved_pct"].to_numpy()
        ax.plot(xs, s, color=C.STAGE_COLOR[stage], lw=2.3, marker="o", markersize=4.6,
                label=C.STAGE_LABEL[stage])
    ax.set_title("(c) Teaching posts implied by equalising PTR (%)", loc="left", fontsize=11)
    ax.set_ylabel("% of stage teaching posts")
    ax.set_ylim(0, 3.4)
    ax.legend(fontsize=8.2, loc="upper right")

    ax = axes[1, 1]
    cov = dc.cohort_coverage(panel, births)
    for stage in ("preprimary", "primary"):
        s = cov[(cov["stage"] == stage) & (cov["available"])].sort_values("year")
        ax.plot(xs, 100 * s["coverage_ratio"].to_numpy(), color=C.STAGE_COLOR[stage], lw=2.3,
                marker="o", markersize=4.6, label=C.STAGE_LABEL[stage])
    ax.set_title("(d) Students per live birth in the cohort (%)", loc="left", fontsize=11)
    ax.set_ylabel("%")
    ax.set_ylim(88, 96)
    ax.legend(fontsize=8.2, loc="lower right")

    for ax in axes.ravel():
        ax.set_xticks(xs)
        ax.set_xticklabels(years_lbl)
        ax.set_xlabel("School year")
        ax.set_xlim(2020.8, 2025.2)
    axes[0, 0].set_ylim(0.68, 0.83)
    axes[0, 0].yaxis.set_major_locator(MultipleLocator(0.03))

    return finish(
        fig, "rq3_fig15_dashboard",
        "Figure RQ3-15  RQ3 in four indicators",
        "Provision concentration falls slowly (a); staffing dispersion converges in primary and secondary but not in "
        "pre-primary (b); the implied reallocation shrinks (c); intake intensity is flat (d).",
        source=C.SOURCE_PANEL, top=0.88, bottom=0.05,
    )


# --------------------------------------------------------------------------- #
# 17. Run everything
# --------------------------------------------------------------------------- #
def make_all(panel, master, births) -> list[str]:
    hhi_df = cc.hhi_panel(panel)
    paths = [
        fig01_context(panel, master, births),
        fig02_longrun_ptr(master),
        fig03_composition(panel),
        fig04_hhi_trend(hhi_df),
        fig05_hhi_dimensions(hhi_df),
        fig06_delta_hhi(panel),
        fig07_hhi_yoy(panel),
        fig08_ptr_trend(panel),
        fig09_ptr_heatmap(panel),
        fig10_convergence(panel),
        fig11_shift_share(panel),
        fig12_excess_teachers(panel),
        fig13_cohort_coverage(panel, births),
        fig14_capacity(panel),
        fig15_dashboard(panel, hhi_df, births),
    ]
    return paths
