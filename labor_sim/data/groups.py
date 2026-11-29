"""One occupation-to-exposure-quintile table for both sides of the comparison.

The simulation and the CPS targets must put the same occupations in the same quintile. Both therefore
take their quintiles from `occupation_groups` (detailed SOC occupations, ranked by exposure percentile,
ties broken by SOC code), and `census_groups` maps Census occupation codes onto that table.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SOC_MAJOR = {
    "11": "Management", "13": "Business and financial operations", "15": "Computer and mathematical",
    "17": "Architecture and engineering", "19": "Life, physical and social science",
    "21": "Community and social service", "23": "Legal", "25": "Educational instruction and library",
    "27": "Arts, design, entertainment, sports and media", "29": "Healthcare practitioners and technical",
    "31": "Healthcare support", "33": "Protective service", "35": "Food preparation and serving",
    "37": "Building and grounds cleaning and maintenance", "39": "Personal care and service",
    "41": "Sales and related", "43": "Office and administrative support", "45": "Farming, fishing and forestry",
    "47": "Construction and extraction", "49": "Installation, maintenance and repair",
    "51": "Production", "53": "Transportation and material moving",
}


def employment_column(occ: pd.DataFrame) -> str:
    """The first employment-year column (weights for the base population)."""
    return sorted(c for c in occ.columns if c.startswith("emp_") and c[4:].isdigit())[0]


def occupation_groups(occ: pd.DataFrame, source: str) -> pd.DataFrame:
    """soc, exposure percentile, employment weight and quintile 1-5 (5 = most exposed) for every occupation
    the simulation uses. Equal percentiles are ranked by SOC code, so the result does not depend on row order."""
    pcol, ecol = f"pctl_{source}", employment_column(occ)
    if pcol not in occ:
        raise KeyError(f"exposure source '{source}' not in occupation table (missing {pcol})")
    o = occ[["soc", pcol, ecol]].dropna().rename(columns={pcol: "exposure", ecol: "employment"})
    o["soc"] = o["soc"].astype(str)
    o = o[o["soc"].str[:2].isin(SOC_MAJOR)].sort_values(["exposure", "soc"], kind="mergesort").reset_index(drop=True)
    o["quintile"] = pd.qcut(o["exposure"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    return o.sort_values("soc").reset_index(drop=True)


def census_groups(groups: pd.DataFrame, crosswalk: pd.DataFrame) -> pd.DataFrame:
    """Quintile for each Census occupation code from the quintiles of the SOC occupations it contains.

    The quintile with the largest employment among the code's SOC occupations wins (ties: the lower one).
    `share` is the part of that employment sitting in the winning quintile; 1.0 means all SOC occupations
    of the code share a quintile. Returns census_occ, exposure (employment-weighted), quintile, share.
    """
    m = crosswalk[["census_occ", "soc"]].merge(groups[["soc", "exposure", "employment", "quintile"]], on="soc", how="inner")
    rows = []
    for code, g in m.groupby("census_occ"):
        w = g.groupby("quintile")["employment"].sum()
        top = w[w == w.max()].index.min()
        tot = g["employment"].sum()
        rows.append({"census_occ": code, "quintile": int(top),
                     "exposure": float(np.average(g["exposure"], weights=g["employment"])) if tot > 0 else float(g["exposure"].mean()),
                     "share": float(w[top] / tot) if tot > 0 else 1.0})
    return pd.DataFrame(rows)
