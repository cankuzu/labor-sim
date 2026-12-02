"""Why did the rule-based baseline drift? Runs it with and without AI at several workforce sizes.

    python scripts/rule_drift.py --seeds 200 100 40          # seeds for n = 500, 2000, 5000
Writes results/exp2/rule_drift_by_n.csv (one row per run) and rule_drift_summary.csv.

A "no AI" run sets ai_capability_growth to 0, so capability is zero in every cell and nothing in the
simulation depends on exposure. Any difference-in-differences (DiD) in such a run is simulation noise or an
engine artefact, not an AI effect.

The CPS side gets an approximate interval too: employment in each age x quintile x quarter cell is redrawn
as a binomial with the cell's unweighted n (survey weights and the CPS design effect are ignored, so the
interval is too narrow).
"""
from __future__ import annotations

import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from labor_sim.config import load_config, resolve  # noqa: E402
from labor_sim.sim.compare import POST, START, did_series, employment_level, summarise  # noqa: E402
from labor_sim.sim.engine import SimConfig, Simulation  # noqa: E402

CFG = load_config()
OCC = pd.read_csv(resolve(CFG["paths"]["processed"]) / "occupations.csv", dtype={"soc": str})
SIZES = (500, 2000, 5000)
MEASURES = ("eloundou", "anthropic", "microsoft", "aioe")


def one(job: tuple) -> dict:
    n, measure, ai, seed = job
    over = {"seed": seed, "n_workers": n, "exposure_source": measure}
    if not ai:
        over["ai_capability_growth"] = 0.0
    m = Simulation(OCC, SimConfig.from_dict(CFG["simulation"] | over)).run().metrics_frame()
    lvl = employment_level(m)
    young = m[(m["age_group"] == m["age_group"].min()) & (m["quarter"] == START)]["labor_force"].sum()
    return {"n_workers": n, "exposure": measure, "ai": ai, "seed": seed, "young_workers": int(young),
            "emp_start": lvl.iloc[0], "emp_end": lvl.iloc[-1], "emp_min": lvl.min()} | summarise(did_series(m))


def cps_interval(measure: str, draws: int = 2000, seed: int = 0) -> dict:
    t = pd.read_csv(resolve(CFG["paths"]["processed"]) / f"ipums_targets_{measure}.csv")
    t = t[t["quarter"] >= START].copy()
    rng = np.random.default_rng(seed)
    obs = summarise(did_series(t, q="quintile"))["change"]
    out = []
    for _ in range(draws):
        s = t.copy()
        s["employment_rate"] = rng.binomial(s["n"].astype(int), s["employment_rate"].clip(0, 1)) / s["n"]
        out.append(summarise(did_series(s, q="quintile"))["change"])
    lo, hi = np.percentile(out, [2.5, 97.5])
    return {"exposure": measure, "cps_change": obs, "ci_lo": lo, "ci_hi": hi}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs=3, default=[200, 100, 40], help="seeds for n = 500, 2000, 5000")
    ap.add_argument("--procs", type=int, default=2)
    a = ap.parse_args()
    jobs = [(n, m, ai, s) for n, k in zip(SIZES, a.seeds) for m in MEASURES for ai in (True, False)
            for s in range(1, k + 1)]
    with Pool(a.procs) as pool:
        rows = pool.map(one, jobs, chunksize=4)
    out = resolve(CFG["paths"]["results"]) / "exp2"
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "rule_drift_by_n.csv", index=False)
    g = df.groupby(["exposure", "n_workers", "ai"])
    s = g.agg(runs=("seed", "count"), young=("young_workers", "mean"), did_mean=("change", "mean"),
              did_sd=("change", "std"), emp_start=("emp_start", "mean"), emp_end=("emp_end", "mean")).reset_index()
    s["did_se"] = s["did_sd"] / np.sqrt(s["runs"])
    s.to_csv(out / "rule_drift_summary.csv", index=False)
    cps = pd.DataFrame([cps_interval(m) for m in MEASURES])
    cps.to_csv(out / "cps_did_interval.csv", index=False)
    pd.options.display.float_format = "{:.3f}".format
    print(s.to_string(index=False))
    print(cps.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
