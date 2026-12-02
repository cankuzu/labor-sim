"""Analyse saved Experiment 2 LLM runs: DiD and employment with intervals, base-vs-instruct tests,
fallback rates and the worker-decision mix.

    python scripts/analyze_exp2.py --runs /content/drive/MyDrive/labor-sim-results/simulations \
        --out results/exp2_rerun

Run folder names are <model>[_p<variant>]_<exposure>_n<workers>_s<seed>. Files used per run:
metrics.csv (age x quintile x quarter), cells.csv (employer decisions, `valid` flag) and
worker_decisions.csv (one row per worker decision, `source` = llm or rule, `valid` flag).

Tests
  * Per model: mean over seeds, t interval and percentile bootstrap interval over seeds.
  * Base vs instruct: within each seed the two models start from the same workforce, so the seed is the
    unit. For every family (llama, mistral) the instruct-minus-base difference is computed per seed; the two
    families are averaged within a seed (so the n = number of seeds differences are independent) and tested
    with a sign-flip permutation test and a bootstrap interval. A mixed model with a random intercept per
    seed is fitted as well when statsmodels is available.
"""
from __future__ import annotations

import argparse
import itertools
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from labor_sim.sim.compare import did_series, employment_level, summarise  # noqa: E402

NAME = re.compile(r"^(?P<model>.+?)(?:_p(?P<variant>[bc]))?_(?P<exposure>eloundou|anthropic|microsoft|aioe)_n(?P<n>\d+)_s(?P<seed>\d+)$")
FAMILY = {"llama": ("llama-base", "llama-instruct"), "mistral": ("mistral-base", "mistral-instruct")}
# other base/instruct sets (select with --pairs): 4-bit is the main design
PAIR_SETS = {
    "q4": dict(FAMILY),
    "fp16": {"llama": ("llama-base-fp16", "llama-instruct-fp16"), "mistral": ("mistral-base-fp16", "mistral-instruct-fp16")},
    "70b": {"llama70b": ("llama70b-base", "llama70b-instruct")},
}


def load_runs(root: Path) -> pd.DataFrame:
    rows = []
    for d in sorted(Path(root).iterdir()):
        k = NAME.match(d.name)
        if not k or not (d / "metrics.csv").exists():
            continue
        m = pd.read_csv(d / "metrics.csv")
        lvl = employment_level(m)
        young0 = m[(m["age_group"] == m["age_group"].min()) & (m["quarter"] == lvl.index[0])]["labor_force"].sum()
        row = {"run": d.name, "model": k["model"], "variant": k["variant"] or "a", "exposure": k["exposure"],
               "n_workers": int(k["n"]), "seed": int(k["seed"]), "young_workers": int(young0),
               "emp_start": lvl.iloc[0], "emp_end": lvl.iloc[-1], "emp_drop": lvl.iloc[-1] - lvl.iloc[0]}
        row |= summarise(did_series(m))
        c = d / "cells.csv"
        if c.exists():
            cells = pd.read_csv(c)
            if "valid" in cells and cells["valid"].notna().any():
                row["employer_fallback"] = 1 - cells["valid"].dropna().astype(bool).mean()
                row["hires_planned"] = cells["hire"].sum()
                row["hires_filled"] = cells["filled"].sum()
        w = d / "worker_decisions.csv"
        if w.exists():
            wd = pd.read_csv(w)
            llm = wd[wd["source"] == "llm"]
            if len(llm):
                row["worker_fallback"] = 1 - llm["valid"].astype(bool).mean()
                un = llm[~llm["employed"].astype(bool)]
                for a in ("search", "upskill", "switch_occupation"):
                    row[f"unemployed_{a}"] = (un["action"] == a).mean() if len(un) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def interval(x: np.ndarray, rng: np.random.Generator, draws: int = 10000) -> dict:
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n < 2:
        return {"n": n, "mean": x.mean() if n else np.nan, "t_lo": np.nan, "t_hi": np.nan, "boot_lo": np.nan, "boot_hi": np.nan}
    se = x.std(ddof=1) / np.sqrt(n)
    t = stats.t.ppf(0.975, n - 1)
    boots = rng.choice(x, size=(draws, n)).mean(axis=1)
    return {"n": n, "mean": x.mean(), "sd": x.std(ddof=1), "t_lo": x.mean() - t * se, "t_hi": x.mean() + t * se,
            "boot_lo": np.percentile(boots, 2.5), "boot_hi": np.percentile(boots, 97.5)}


def sign_flip_p(d: np.ndarray, rng: np.random.Generator, draws: int = 100000) -> float:
    """Two-sided permutation p for mean(d) = 0 by random sign flips (exact when n <= 16)."""
    d = np.asarray(d, float)
    d = d[~np.isnan(d)]
    n, obs = len(d), abs(d.mean())
    if n <= 16:
        signs = np.array(list(itertools.product([1, -1], repeat=n)))
        return float((np.abs((signs * d).mean(axis=1)) >= obs - 1e-12).mean())
    s = rng.choice([1, -1], size=(draws, n))
    return float(((np.abs((s * d).mean(axis=1)) >= obs - 1e-12).sum() + 1) / (draws + 1))


def paired_tests(runs: pd.DataFrame, metric: str, rng: np.random.Generator) -> pd.DataFrame:
    rows, per_seed = [], {}
    for fam, (base, inst) in FAMILY.items():
        p = runs.pivot_table(index="seed", columns="model", values=metric)
        if base not in p or inst not in p:
            continue
        d = (p[inst] - p[base]).dropna()
        per_seed[fam] = d
        rows.append({"family": fam, "metric": metric, "seeds": len(d), "diff_mean": d.mean(),
                     "positive_seeds": int((d > 0).sum()), **{k: v for k, v in interval(d.to_numpy(), rng).items()
                                                               if k in ("boot_lo", "boot_hi")},
                     "perm_p": sign_flip_p(d.to_numpy(), rng)})
    if len(per_seed) >= 2:
        both = pd.concat(per_seed, axis=1).dropna()
        d = both.mean(axis=1)                        # one number per seed: independent units
        rows.append({"family": "both (mean per seed)", "metric": metric, "seeds": len(d), "diff_mean": d.mean(),
                     "positive_seeds": int((d > 0).sum()), **{k: v for k, v in interval(d.to_numpy(), rng).items()
                                                               if k in ("boot_lo", "boot_hi")},
                     "perm_p": sign_flip_p(d.to_numpy(), rng)})
    return pd.DataFrame(rows)


def mixed_model(runs: pd.DataFrame, metric: str) -> dict | None:
    try:
        import statsmodels.formula.api as smf
    except ImportError:
        return None
    d = runs[runs["model"].isin([m for pair in FAMILY.values() for m in pair])].copy()
    d["tuned"] = d["model"].isin([pair[1] for pair in FAMILY.values()]).astype(int)
    d["family"] = d["model"].map({m: f for f, pair in FAMILY.items() for m in pair})
    if d["family"].nunique() < 2:
        d["family"] = "x"
    d = d.dropna(subset=[metric])
    if d["seed"].nunique() < 3:
        return None
    r = smf.mixedlm(f"{metric} ~ tuned + C(family)", d, groups=d["seed"]).fit()
    ci = r.conf_int().loc["tuned"]
    return {"metric": metric, "coef_tuned": r.params["tuned"], "lo": ci[0], "hi": ci[1], "p": r.pvalues["tuned"]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, required=True, help="folder with the run folders")
    ap.add_argument("--out", type=Path, default=Path("results/exp2_rerun"))
    ap.add_argument("--exposure", default="eloundou")
    ap.add_argument("--variant", default="a", help="prompt wording: a (main), b, c")
    ap.add_argument("--pairs", default="q4", choices=sorted(PAIR_SETS), help="base/instruct set: q4 (main), fp16, 70b")
    a = ap.parse_args(argv)
    FAMILY.clear()
    FAMILY.update(PAIR_SETS[a.pairs])
    a.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)

    runs = load_runs(a.runs)
    runs.to_csv(a.out / "runs.csv", index=False)
    sel = runs[(runs["exposure"] == a.exposure) & (runs["variant"] == a.variant)]
    print(f"{len(runs)} runs found, {len(sel)} with exposure {a.exposure}, wording {a.variant}")
    if sel.empty:
        return 1

    rows = []
    for model, g in sel.groupby("model"):
        for metric in ("change", "emp_start", "emp_end", "emp_drop"):
            rows.append({"model": model, "metric": metric} | interval(g[metric].to_numpy(), rng))
    summ = pd.DataFrame(rows)
    summ.to_csv(a.out / "model_summary.csv", index=False)

    tests = pd.concat([paired_tests(sel, m, rng) for m in ("emp_end", "emp_drop", "change", "hires_filled")], ignore_index=True)
    tests.to_csv(a.out / "base_vs_instruct.csv", index=False)
    mm = [r for r in (mixed_model(sel, m) for m in ("emp_end", "emp_drop", "change")) if r]  # needs >= 3 seeds
    if mm:
        pd.DataFrame(mm).to_csv(a.out / "mixed_model.csv", index=False)

    cols = [c for c in ("employer_fallback", "worker_fallback", "unemployed_search", "unemployed_upskill",
                        "unemployed_switch_occupation", "hires_planned", "hires_filled", "young_workers") if c in sel]
    mech = sel.groupby("model")[cols].mean()
    mech.to_csv(a.out / "mechanisms_and_fallbacks.csv")

    pd.options.display.float_format = "{:.3f}".format
    print("\nPer model, mean over seeds with 95% intervals:\n", summ.to_string(index=False))
    print("\nInstruct minus base (seed is the unit):\n", tests.to_string(index=False))
    if mm:
        print("\nMixed model, random intercept per seed:\n", pd.DataFrame(mm).to_string(index=False))
    print("\nFallback rates and decision mix:\n", mech.to_string())
    print(f"\nTables written to {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
