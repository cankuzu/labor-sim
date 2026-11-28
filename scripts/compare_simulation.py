"""Experiment 2: does the simulation reproduce the young x high-exposure pattern seen in the CPS?

    python scripts/compare_simulation.py                       # every run in results/simulations/
    python scripts/compare_simulation.py --runs results/simulations/*rule* --out did_runs.csv

For each run (metrics.csv) and for the IPUMS targets (data/processed/ipums_targets.csv) it computes
the difference-in-differences on the employment rate

    DiD(t) = [young Q5 - young Q1] - [older Q5 - older Q1]

and its change from the start (2022Q4) to the 2025 average. Negative = young workers in the most
exposed occupations lose ground relative to everyone else. Runs are grouped by policy/model and
summarised as mean and spread across seeds, so seed noise is visible next to the CPS value.
The measures live in labor_sim/sim/compare.py, which the API uses too.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402

from labor_sim.config import load_config, resolve  # noqa: E402
from labor_sim.sim.compare import START, cps_summary, cps_target_file, run_summary  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", type=Path)
    ap.add_argument("--out", type=Path, help="also save the per-run table here (csv)")
    a = ap.parse_args(argv)
    cfg = load_config()
    runs = a.runs or sorted(resolve(cfg["paths"]["results"]).glob("simulations/*"))
    rows = []
    for r in runs:
        s = run_summary(r)
        if s is None:
            continue
        if s["policy"] is None:
            print(f"skipped {Path(r).name}: unexpected folder name")
            continue
        rows.append(s)
    sim = pd.DataFrame(rows)
    pd.set_option("display.width", 160)
    if not sim.empty:
        print("Simulation runs, DiD on employment rate (points):")
        g = sim.groupby(["policy", "exposure"])
        out = g["change"].agg(["count", "mean", "std", "min", "max"])
        out["ci95"] = 1.96 * out["std"] / out["count"] ** 0.5   # normal approximation over seeds
        out[["mean", "std", "min", "max", "ci95"]] *= 100
        out["young_n"] = g["young_workers"].mean()
        out["emp_start"], out["emp_end"] = g["emp_start"].mean(), g["emp_end"].mean()
        print(out.round(3).to_string())
        if a.out:
            sim.to_csv(a.out, index=False)
            print(f"per-run table saved to {a.out}")
    proc = resolve(cfg["paths"]["processed"])
    exposures = sorted(sim["exposure"].unique()) if not sim.empty else [cfg["simulation"]["exposure_source"]]
    for exp in exposures:
        cps = cps_summary(cps_target_file(proc, exp), exp)
        if cps:
            print(f"\nCPS (IPUMS), {exp} quintiles: DiD {START} {100 * cps['did_start']:.2f}, "
                  f"2025 avg {100 * cps['did_2025']:.2f}, change {100 * cps['change']:.2f} points; "
                  f"employment {cps['emp_start']:.3f} -> {cps['emp_end']:.3f}")
        else:
            print(f"\nNo IPUMS target table for {exp} quintiles (run scripts/build_targets.py on the machine with the CPS file).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
