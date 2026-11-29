"""Collect the final results into api/static/project.json for the project page of the web interface.

    python scripts/build_project_page.py
    python scripts/build_project_page.py --rule-legacy results/exp2/rule_by_exposure_legacy_boundary.csv

Reads results/exp2/*.csv (written by the analysis notebooks), results/baselines/random_forest.json and the CPS
target tables in data/processed/. Experiment 1 figures come from the analysis of 52,500 answers
(scripts/analyze_survey.py on the Colab results, 28 Nov 2026) and are copied in below, because the Pew
microdata cannot be redistributed. The JSON file is committed, so the page works without the results folder.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from labor_sim.sim.compare import cps_summary, cps_target_file  # noqa: E402

MODELS = ["llama-base", "llama-instruct", "mistral-base", "mistral-instruct", "qwen-instruct"]
MEASURES = ["anthropic", "microsoft", "eloundou", "aioe"]

EXP1 = {
    "setup": {"wave": "Pew ATP Wave 157, 7-13 Oct 2024", "humans": 5273, "personas": 500, "seeds": 3,
              "questions": 7, "models": 5, "answers": 52500, "valid": 0.9999},
    "models": [   # Jensen-Shannon distance to Pew over all 7 items; optimism gap on the 4 feeling items, 95% CI
        {"model": "llama-base", "jsd": 0.287, "gap": 0.165, "lo": 0.154, "hi": 0.177},
        {"model": "llama-instruct", "jsd": 0.301, "gap": 0.283, "lo": 0.267, "hi": 0.298},
        {"model": "mistral-base", "jsd": 0.268, "gap": 0.106, "lo": 0.094, "hi": 0.119},
        {"model": "mistral-instruct", "jsd": 0.384, "gap": 0.377, "lo": 0.367, "hi": 0.387},
        {"model": "qwen-instruct", "jsd": 0.344, "gap": 0.072, "lo": 0.057, "hi": 0.089},
    ],
    "instruct_minus_base": [  # paired bootstrap over personas, every CI excludes 0
        {"metric": "Optimism gap, feeling items", "llama": 0.12, "mistral": 0.27, "note": "instruct more positive"},
        {"metric": "Less often overwhelmed", "llama": 0.32, "mistral": 0.52, "note": "share points"},
        {"metric": "Less often worried", "llama": 0.23, "mistral": 0.06, "note": "share points"},
        {"metric": "Job opportunities (valence)", "llama": -0.56, "mistral": -0.28, "note": "instruct more pessimistic"},
        {"metric": "Distance to Pew (JSD, all items)", "llama": 0.014, "mistral": 0.115, "note": "instruct further away"},
    ],
    "subgroup_spread": [  # spread of subgroup means relative to Pew (median ratio)
        {"group": "Education", "instruct_lo": 3.0, "instruct_hi": 5.7, "base_hi": 0.9},
        {"group": "Industry", "instruct_lo": 1.6, "instruct_hi": 3.8, "base_hi": 0.9},
    ],
    "example": {"question": "Feel hopeful about AI at work", "from": "No high school diploma", "to": "Postgraduate degree",
                "agent": "llama-instruct", "agent_from": 0.20, "agent_to": 0.98, "pew_from": 0.44, "pew_to": 0.50},
    "seed_stability": 0.03,
}


def ci95(s: pd.Series) -> float:
    s = s.dropna()
    return 1.96 * s.std(ddof=1) / math.sqrt(len(s)) if len(s) > 1 else 0.0


def r(v, d=4):
    return None if v is None or (isinstance(v, float) and math.isnan(v)) else round(float(v), d)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    ap.add_argument("--processed", type=Path, default=ROOT / "data" / "processed")
    ap.add_argument("--rule-legacy", type=Path, help="rule runs with the age boundary of the saved LLM runs")
    ap.add_argument("--out", type=Path, default=ROOT / "api" / "static" / "project.json")
    a = ap.parse_args(argv)
    ex = a.results / "exp2"

    cps = {}
    for m in MEASURES:
        s = cps_summary(cps_target_file(a.processed, m), m)
        u = cps_summary(a.processed / f"ipums_targets_{m}_unanimous.csv", m)
        if s:
            cps[m] = {"change": r(100 * s["change"], 2), "emp_start": r(s["emp_start"]), "emp_end": r(s["emp_end"]),
                      "change_unanimous": r(100 * u["change"], 2) if u else None}

    runs = pd.read_csv(ex / "exp2_did_runs.csv")
    conds = []
    for m in MODELS:
        g = runs[runs["policy"] == m]
        conds.append({"model": m, "did": r(100 * g["change"].mean(), 1), "ci": r(100 * ci95(g["change"]), 1),
                      "seeds": [r(100 * v, 1) for v in g.sort_values("seed")["change"]],
                      "emp_start": r(g["emp_start"].mean(), 3), "emp_end": r(g["emp_end"].mean(), 3),
                      "young": r(g["young_workers"].mean(), 1)})

    rule_new = pd.read_csv(ex / "rule_by_exposure.csv")
    rule_old = pd.read_csv(a.rule_legacy) if a.rule_legacy and a.rule_legacy.exists() else None
    measures = []
    for m in MEASURES:
        g = rule_new[rule_new["exposure"] == m]
        row = {"measure": m, "cps": cps.get(m, {}).get("change"), "cps_unanimous": cps.get(m, {}).get("change_unanimous"),
               "rule": r(100 * g["change"].mean(), 1), "rule_ci": r(100 * ci95(g["change"]), 1), "runs": int(len(g))}
        if rule_old is not None:
            o = rule_old[rule_old["exposure"] == m]
            row |= {"rule_llm_boundary": r(100 * o["change"].mean(), 1), "rule_llm_boundary_ci": r(100 * ci95(o["change"]), 1)}
        measures.append(row)
    ra = rule_new[rule_new["exposure"] == "anthropic"]
    ro = rule_old[rule_old["exposure"] == "anthropic"] if rule_old is not None else ra
    rule = {"did": r(100 * ro["change"].mean(), 1), "ci": r(100 * ci95(ro["change"]), 1),
            "did_fixed": r(100 * ra["change"].mean(), 1), "ci_fixed": r(100 * ci95(ra["change"]), 1),
            "young": r(ro["young_workers"].mean(), 1), "young_fixed": r(ra["young_workers"].mean(), 1),
            "emp_start": r(ra["emp_start"].mean(), 3), "emp_end": r(ra["emp_end"].mean(), 3), "runs": int(len(ra)),
            "funnel": {k[2:]: r(ra[k].mean(), 1) for k in ra.columns if k.startswith("f_")}}

    emp = pd.read_csv(ex / "employment_by_quarter.csv")
    quarters = sorted(emp["quarter"].unique())
    series = {}
    for c, g in emp.groupby("cond"):
        p = g.groupby("quarter")["rate"]
        series[c] = {"mean": [r(p.mean().get(q), 4) for q in quarters],
                     "lo": [r(p.min().get(q), 4) for q in quarters], "hi": [r(p.max().get(q), 4) for q in quarters]}

    dec = pd.read_csv(ex / "decisions_by_seed.csv").groupby("model").mean(numeric_only=True)
    decisions = [{"model": m, **{k: r(dec.loc[m, k], 3) for k in ["hire", "delay", "augment", "layoffs", "adopted_ai", "pexp", "pjun"]}}
                 for m in MODELS if m in dec.index]

    h = pd.read_csv(ex / "hires_by_quintile.csv")
    nseeds = h.groupby("cond")["seed"].nunique()
    hires = []
    for c in MODELS + ["rule"]:
        g = h[h["cond"] == c]
        if g.empty:
            continue
        q = g.groupby("quintile")[["planned", "filled"]].sum() / nseeds[c]
        hires.append({"model": c, "planned": r(q["planned"].sum(), 0), "filled": r(q["filled"].sum(), 0),
                      "by_quintile": [{"q": int(i), "planned": r(v.planned, 1), "filled": r(v.filled, 1)} for i, v in q.iterrows()]})

    cells = pd.read_csv(ex / "cell_level_vs_oews.csv")
    cell_level = [{"model": v.model, "cells": int(v.cells), "mae": r(v.mae, 3), "spearman": r(v.spearman, 2), "p": r(v.p, 3)}
                  for v in cells.itertuples()]

    rf = json.loads((a.results / "baselines" / "random_forest.json").read_text())
    forest = {k: {"n": v["n"], "mae": r(v["mae"], 3), "naive_mae": r(v["naive_mae"], 3), "spearman": r(v["spearman"], 2),
                  "importance": v["importance"]} for k, v in rf.items() if isinstance(v, dict) and "mae" in v}
    forest["exposure_spearman"] = {k: r(v, 3) for k, v in rf.get("exposure_vs_employment_change_spearman", {}).items()}

    out = {"built": pd.Timestamp.now().strftime("%Y-%m-%d"), "exp1": EXP1,
           "exp2": {"quarters": quarters, "conditions": conds, "rule": rule, "cps": cps, "measures": measures,
                    "employment": series, "decisions": decisions, "hires": hires, "cell_level": cell_level,
                    "pairs": {"employment_llama": -5.6, "employment_mistral": -17.0, "pexp_llama": 25, "pexp_mistral": 29,
                              "pairs": "6 of 6", "sign_test_p": 0.03}},
           "baselines": {"random_forest": forest}}
    a.out.write_text(json.dumps(out, indent=1))
    print(f"wrote {a.out} ({a.out.stat().st_size // 1024} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
