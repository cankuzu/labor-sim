"""Experiment 2 measures shared by scripts/compare_simulation.py and the API.

DiD(t) = [young Q5 - young Q1] - [older Q5 - older Q1] on the employment rate, and its change
from the start quarter (2022Q4) to the 2025 average. Negative = young workers in the most
exposed occupations lose ground relative to everyone else.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

START, POST = "2022Q4", ("2025Q1", "2025Q2", "2025Q3", "2025Q4")
# run folders: <model>_<exposure>_n<workers>_s<seed>, or <time>_<policy>_<exposure>_s<seed> (older runs)
RUN_NAME = re.compile(r"^(?:\d{8}-\d{6}_)?(?P<policy>[^_]+)_(?P<exposure>.+?)(?:_n\d+)?_s(?P<seed>\d+)$")


def did_series(m: pd.DataFrame, rate: str = "employment_rate", q: str = "exposure_quintile") -> pd.Series:
    young = sorted(m["age_group"].unique())[0]          # "22-25" sorts before "26+"
    p = m.pivot_table(index="quarter", columns=["age_group", q], values=rate)
    older = [a for a in m["age_group"].unique() if a != young][0]
    return (p[(young, 5)] - p[(young, 1)]) - (p[(older, 5)] - p[(older, 1)])


def summarise(d: pd.Series) -> dict:
    post = d[d.index.isin(POST)].mean()
    start = d.get(START)
    return {"did_start": start, "did_2025": post, "change": None if start is None else post - start}


def employment_level(m: pd.DataFrame) -> pd.Series:
    """Employment rate of the whole simulated workforce by quarter."""
    e = m.groupby("quarter")[["employed", "labor_force"]].sum()
    return e["employed"] / e["labor_force"]


def run_summary(folder: Path) -> dict | None:
    """One saved run folder -> its name parts, status, DiD and employment level (None if no metrics.csv)."""
    folder = Path(folder)
    f = folder / "metrics.csv"
    if not f.exists():
        return None
    m = pd.read_csv(f)
    k = RUN_NAME.match(folder.name)
    meta = k.groupdict() if k else {"policy": None, "exposure": None, "seed": None}
    status = None
    if (folder / "summary.json").exists():
        status = json.loads((folder / "summary.json").read_text()).get("status")
    lvl = employment_level(m)
    young = m[(m["age_group"] == m["age_group"].min()) & (m["quarter"] == START)]["labor_force"].sum()
    return {"run": folder.name, **meta, "status": status, "young_workers": int(young),
            "emp_start": float(lvl.iloc[0]), "emp_end": float(lvl.iloc[-1])} | summarise(did_series(m))


def cps_target_file(processed: Path, exposure: str | None = None) -> Path:
    """data/processed/ipums_targets_<exposure>.csv, falling back to ipums_targets.csv (the simulation's measure)."""
    processed = Path(processed)
    if exposure and (processed / f"ipums_targets_{exposure}.csv").exists():
        return processed / f"ipums_targets_{exposure}.csv"
    return processed / "ipums_targets.csv"


def cps_summary(targets: Path, exposure: str | None = None) -> dict | None:
    """The same DiD for the IPUMS CPS target table. A table with an 'exposure' column that differs from the
    requested measure, or that does not say which measure it used, is not used: quintiles from another
    measure are not comparable (a run on Anthropic quintiles against Eloundou quintiles gave +0.05 instead
    of -1.5 points)."""
    if not Path(targets).exists():
        return None
    t = pd.read_csv(targets)
    if exposure and ("exposure" not in t or t["exposure"].iloc[0] != exposure):
        return None   # a table without its measure (built before Nov 2026) may use other quintiles
    t = t[t["quarter"] >= START]
    if {"emp_w", "pop_w"} <= set(t.columns):      # pooled with survey weights: sum(employed weights) / sum(weights)
        lvl = t.groupby("quarter")[["emp_w", "pop_w"]].sum()
        lvl = lvl["emp_w"] / lvl["pop_w"]
    else:                                          # tables built before 29 Nov 2026 lack the weight sums
        return None
    src = t["exposure"].iloc[0] if "exposure" in t else None
    return {"source": "IPUMS CPS", "exposure": src, "emp_start": float(lvl.iloc[0]), "emp_end": float(lvl.iloc[-1])} | \
        summarise(did_series(t, q="quintile"))
