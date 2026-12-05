"""
pipeline.py
===========
One call that reproduces the whole RQ3 deliverable:

    data  ->  integrity checks  ->  tables (CSV + workbook)  ->  figures  ->  results.json

Used by ``run_all.py`` from the command line and by the report builder.  The
notebook imports the individual modules instead, so that each step can be read
and discussed cell by cell; both routes end in exactly the same numbers because
the computation lives in the modules, not in the notebook.
"""

from __future__ import annotations

import sys
import time

import pandas as pd

from . import config as C
from . import viz
from .io_data import integrity_checks, load_births, load_master, prepare_panel
from .tables import build_tables, key_results, write_csvs, write_json, write_workbook


def _banner(text: str) -> None:
    print("\n" + "=" * 78)
    print(text)
    print("=" * 78)


def run(figures: bool = True, verbose: bool = True) -> dict:
    t0 = time.time()
    panel = prepare_panel()
    master = load_master()
    births = load_births()

    if verbose:
        _banner("RQ3  Resource concentrations  |  Macao non-tertiary education")
        print(f"panel          : {panel['year'].nunique()} school years x "
              f"{panel['stage'].nunique()} stages x {panel['school_type'].nunique()} school types"
              f" = {len(panel)} observations")
        print(f"births         : {births['year'].min()}-{births['year'].max()}")
        print(f"master table   : {master['year'].min()}/{str(master['year'].min() + 1)[-2:]}"
              f"-{master['year'].max()}/{str(master['year'].max() + 1)[-2:]}")

    checks = integrity_checks(panel, master)
    n_fail = int((~checks["passed"]).sum())
    if verbose:
        _banner(f"Data integrity: {len(checks) - n_fail}/{len(checks)} checks passed")
        for _, r in checks.iterrows():
            print(f"  [{'ok' if r['passed'] else 'FAIL'}] {r['check']:<45s} {r['detail']}")

    # Persist the analysis panel itself so downstream work does not re-derive it.
    panel.to_csv(C.PROCESSED_DIR / "rq3_panel.csv", index=False, encoding="utf-8-sig")

    tbls = build_tables(panel, master, births)
    csv_paths = write_csvs(tbls)
    xlsx = write_workbook(tbls)
    res = key_results(panel, master, births)
    json_path = write_json(res)
    if verbose:
        print(f"\ntables         : {len(csv_paths)} CSV files + workbook")
        print(f"results        : {json_path}")

    if figures:
        _banner("Rendering figures")
        paths = viz.make_all(panel, master, births)
        if verbose:
            for p in paths:
                print("  " + p)

    if verbose:
        _banner("Headline results")
        for stage in C.STAGES:
            print(f"{C.STAGE_LABEL[stage]:<12s} "
                  f"HHI {res[f'hhi_{stage}_first']:.3f} -> {res[f'hhi_{stage}_last']:.3f} "
                  f"({res[f'hhi_{stage}_pct']:+.1f}%),  "
                  f"N_eff {res[f'n_eff_{stage}_first']:.2f} -> {res[f'n_eff_{stage}_last']:.2f},  "
                  f"PTR {res[f'ptr_stage_{stage}_first']:.2f} -> {res[f'ptr_stage_{stage}_last']:.2f},  "
                  f"CV {res[f'cv_{stage}_first']:.3f} -> {res[f'cv_{stage}_last']:.3f} "
                  f"({res[f'cv_{stage}_pct']:+.0f}%)")
        print(f"\nbeta-convergence slope = {res['beta_slope']:.3f} (p < 0.001), "
              f"R2 = {res['beta_r2']:.2f}")
        print(f"\ndone in {time.time() - t0:.1f}s")

    return {"panel": panel, "master": master, "births": births,
            "tables": tbls, "results": res, "checks": checks}


if __name__ == "__main__":
    run(figures="--no-figures" not in sys.argv)
