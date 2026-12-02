"""Experiment 1 reference points: how far are trivial answerers from Pew, and how sure are we about subgroups?

    python scripts/survey_nulls.py --pew "data/raw/pew/ATP W157.sav" --answers results/survey/main/answers.csv

Needs the Pew Wave 157 file (it cannot be redistributed) and, to print the models next to the benchmarks,
the answers.csv of the main run. Writes tables next to --out (default: folder of answers.csv, or results/survey_nulls).

Benchmarks (all against the weighted Pew distribution, Jensen-Shannon distance base 2, as in the main analysis)
  uniform    every option equally likely (random answers)
  marginal   every persona answers by drawing from Pew's overall distribution for that item, ignoring who it is
             (n personas x seeds draws, so it carries the same sampling noise as the models)
The marginal answerer sits at the noise floor for "all workers" and shows, for subgroups, how much of the
distance a model could remove just by knowing the subgroup differences.

Subgroup sizes: Pew respondents (unweighted, asked the item) and agent personas per subgroup.

Spread ratio (new definition, stated here because the earlier project page reported it without one):
for each item with valences, range of subgroup mean valence across subgroups in the agent answers divided by
the same range in Pew; subgroups with fewer than --min-n Pew respondents are left out. The interval comes from
resampling personas within seeds (--boot draws).
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.spatial.distance import jensenshannon  # noqa: E402

from labor_sim.config import load_config, resolve  # noqa: E402
from labor_sim.survey import metrics as M  # noqa: E402
from labor_sim.survey.runner import load_questions  # noqa: E402

_spec = importlib.util.spec_from_file_location("an", Path(__file__).with_name("analyze_survey.py"))
AN = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(AN)


def null_jsd(human: pd.DataFrame, n_draws: int, rng: np.random.Generator) -> pd.DataFrame:
    """JSD of a uniform and of a marginal (persona-blind) answerer to Pew, per question x subgroup."""
    overall = human[human["subgroup_var"] == "all"].set_index(["question_id", "option_label"])["share"]
    rows = []
    for (q, sv, sval), h in human.groupby(["question_id", "subgroup_var", "subgroup_value"]):
        labels = sorted(h["option_label"].unique())
        hp = h.set_index("option_label")["share"].reindex(labels, fill_value=0).to_numpy()
        mp = overall.loc[q].reindex(labels, fill_value=0).to_numpy()
        mp = mp / mp.sum()
        draw = rng.multinomial(n_draws, mp) / n_draws            # a sample of agents answering from the marginal
        rows.append({"question_id": q, "subgroup_var": sv, "subgroup_value": sval,
                     "uniform": jensenshannon(np.full(len(labels), 1 / len(labels)), hp, base=2),
                     "marginal_expected": jensenshannon(mp, hp, base=2),
                     "marginal_sampled": jensenshannon(draw, hp, base=2)})
    return pd.DataFrame(rows)


def subgroup_sizes(pew: pd.DataFrame, answers: pd.DataFrame | None) -> pd.DataFrame:
    rows = []
    for sg in AN.SUBGROUPS:
        if sg == "all":
            continue
        n = pew[sg].value_counts().rename("pew_respondents")
        t = n.to_frame()
        if answers is not None and sg in answers:
            t["agent_personas"] = answers.drop_duplicates(["seed", "persona_id"]).groupby(sg).size() / answers["seed"].nunique()
        rows.append(t.reset_index(names="subgroup_value").assign(subgroup_var=sg))
    return pd.concat(rows, ignore_index=True)


def spread(dist: pd.DataFrame, valence: dict, sizes: pd.DataFrame, subgroup_var: str, min_n: int) -> pd.Series:
    """Range of subgroup mean valence per item (Series indexed by question_id)."""
    keep = set(sizes[(sizes["subgroup_var"] == subgroup_var) & (sizes["pew_respondents"] >= min_n)]["subgroup_value"].astype(str))
    d = dist[(dist["subgroup_var"] == subgroup_var) & dist["subgroup_value"].astype(str).isin(keep)]
    mv = M.mean_valence(d.assign(model="x", condition="x"), valence).rename("v").reset_index()
    return mv.groupby("question_id")["v"].agg(lambda s: s.max() - s.min())


def spread_ratio_ci(ans: pd.DataFrame, human: pd.DataFrame, valence: dict, sizes: pd.DataFrame, subgroup_var: str,
                    min_n: int, boot: int, rng: np.random.Generator) -> pd.DataFrame:
    h = spread(human, valence, sizes, subgroup_var, min_n)
    sgcol = {"education": "education", "occupation_group": "occupation_group", "age_group": "age_group"}[subgroup_var]
    rows = []
    for (model, cond), a in ans.groupby(["model", "condition"]):
        def ratio(sample: pd.DataFrame) -> float:
            dist = M.agent_distribution(sample.assign(model="x", condition="x"), sgcol)
            s = spread(dist, valence, sizes, subgroup_var, min_n)
            r = (s / h.reindex(s.index)).replace([np.inf, -np.inf], np.nan).dropna()
            return float(r.median()) if len(r) else np.nan
        est = ratio(a)
        pids = a[["seed", "persona_id"]].drop_duplicates()
        vals = []
        for _ in range(boot):
            pick = pids.sample(len(pids), replace=True, random_state=int(rng.integers(1e9)))
            vals.append(ratio(a.merge(pick, on=["seed", "persona_id"])))
        lo, hi = np.nanpercentile(vals, [2.5, 97.5])
        rows.append({"model": model, "condition": cond, "subgroup_var": subgroup_var, "spread_ratio": est, "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pew", type=Path, required=True)
    ap.add_argument("--answers", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--n", type=int, default=500, help="personas per seed (agents answering from the marginal)")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--min-n", type=int, default=30, help="smallest Pew subgroup used for the spread ratio")
    ap.add_argument("--boot", type=int, default=200)
    a = ap.parse_args(argv)
    cfg = load_config()
    questions = load_questions(resolve(cfg["survey"]["questions_file"]))
    pew = AN.load_pew(a.pew)
    human = AN.human_table(pew, questions)
    out = a.out or (a.answers.parent if a.answers else resolve(cfg["paths"]["results"]) / "survey_nulls")
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    ans = None
    if a.answers:
        ans = pd.read_csv(a.answers, keep_default_na=False, na_values=[""]).assign(all="all")

    nulls = null_jsd(human, a.n * a.seeds, rng)
    nulls.to_csv(out / "null_jsd.csv", index=False)
    sizes = subgroup_sizes(pew.assign(**{sg: pew[sg] for sg in AN.SUBGROUPS if sg != "all"}), ans)
    sizes.to_csv(out / "subgroup_sizes.csv", index=False)

    pd.options.display.float_format = "{:.3f}".format
    allw = nulls[nulls["subgroup_var"] == "all"]
    print("Distance to Pew, all workers, mean over the items:")
    print(allw[["uniform", "marginal_expected", "marginal_sampled"]].mean().to_string())
    print("\nMean over item x subgroup (age, education, industry):")
    sub = nulls[nulls["subgroup_var"] != "all"]
    print(sub.groupby("subgroup_var")[["uniform", "marginal_expected", "marginal_sampled"]].mean().to_string())
    if ans is not None:
        agent = pd.concat([M.agent_distribution(ans, sg) for sg in AN.SUBGROUPS], ignore_index=True)
        j = M.jsd_table(agent, human)
        by_model = j.assign(group=np.where(j["subgroup_var"] == "all", "all", "subgroups")).groupby(["condition", "group"])["jsd"].mean().unstack()
        by_model.to_csv(out / "model_jsd_for_comparison.csv")
        print("\nModels, same measure:\n" + by_model.to_string())
        valence = M.valence_map(questions)
        hum = human.copy()
        res = pd.concat([spread_ratio_ci(ans, hum, valence, sizes, sg, a.min_n, a.boot, rng)
                         for sg in ("education", "occupation_group")], ignore_index=True)
        res.to_csv(out / "spread_ratio_ci.csv", index=False)
        print("\nSpread of subgroup means, agents / Pew (95% interval over personas):\n" + res.to_string(index=False))
    print(f"\nTables in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
