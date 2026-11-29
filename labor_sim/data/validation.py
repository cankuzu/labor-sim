"""Validation targets for Experiment 2.

IPUMS CPS  -> employment and job-finding by age group x exposure quintile, per quarter
Indeed     -> job-posting trends for high- vs low-exposure sectors, before/after ChatGPT

IPUMS extract: request YEAR, MONTH, CPSIDP, AGE, EMPSTAT, OCC, WTFINL for the
basic monthly samples 2021-2025 and download as CSV (data/raw/ipums/cps.csv or .csv.gz).
CPS records Census occupation codes, not SOC; put the Census->SOC list in
data/raw/crosswalk/census_occ_to_soc.csv with columns `census_occ,soc`
(built from the Census Bureau's occupation code list). Each Census code may map
to several SOC codes; exposure is then averaged.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from labor_sim.data.groups import census_groups, occupation_groups

CHATGPT_RELEASE = pd.Timestamp("2022-11-30")
CPS_COLUMNS = {"YEAR", "MONTH", "CPSIDP", "AGE", "EMPSTAT", "OCC", "WTFINL"}
EMPLOYED = {10, 12}
UNEMPLOYED = {20, 21, 22}


def _quarter(year: pd.Series, month: pd.Series) -> pd.Series:
    return year.astype(str) + "Q" + ((month.astype(int) - 1) // 3 + 1).astype(str)


def occupation_exposure_for_census(occ: pd.DataFrame, crosswalk: pd.DataFrame, source: str) -> pd.DataFrame:
    """Exposure quintile per Census occupation code, from the same SOC-level table the simulation uses."""
    return census_groups(occupation_groups(occ, source), crosswalk)


def ipums_targets(cps: pd.DataFrame, census_exposure: pd.DataFrame, young_max: int = 25) -> pd.DataFrame:
    """Quarterly employment rate and job-finding rate by age group x exposure quintile.

    Job finding = share of people unemployed in month t who are employed in t+1
    (linked with CPSIDP), assigned to the quintile of the occupation they report.
    """
    cps = cps.rename(columns=str.upper)
    df = cps[(cps["AGE"] >= 22) & (cps["AGE"] <= 64)].copy()
    # CPS age is in completed years: the same group as is_young() in the simulation (22 <= age < young_max + 1)
    df["age_group"] = np.where(df["AGE"] < young_max + 1, f"22-{young_max}", f"{young_max + 1}+")
    df = df.merge(census_exposure.rename(columns={"census_occ": "OCC"}), on="OCC", how="inner")
    df["employed"] = df["EMPSTAT"].isin(EMPLOYED)
    df["unemployed"] = df["EMPSTAT"].isin(UNEMPLOYED)
    df["t"] = df["YEAR"] * 12 + df["MONTH"]
    df["quarter"] = _quarter(df["YEAR"], df["MONTH"])

    nxt = df[["CPSIDP", "t", "employed"]].rename(columns={"employed": "employed_next"})
    nxt["t"] -= 1
    flows = df[df["unemployed"]].merge(nxt, on=["CPSIDP", "t"], how="inner")

    w = "WTFINL" if "WTFINL" in df else None
    def wmean(g: pd.DataFrame, col: str) -> float:
        return float(np.average(g[col], weights=g[w])) if w else float(g[col].mean())

    def stock_row(g: pd.DataFrame) -> pd.Series:
        # emp_w and pop_w (sums of survey weights) let any set of groups be pooled without losing the weights:
        # the pooled employment rate is sum(emp_w) / sum(pop_w), not an average weighted by respondent counts
        wt = g[w] if w else pd.Series(1.0, index=g.index)
        return pd.Series({"employment_rate": wmean(g, "employed"), "n": len(g),
                          "emp_w": float((wt * g["employed"]).sum()), "pop_w": float(wt.sum())})

    stock = df.groupby(["quarter", "age_group", "quintile"]).apply(stock_row, include_groups=False)
    find = flows.groupby(["quarter", "age_group", "quintile"]).apply(
        lambda g: pd.Series({"job_finding_rate": wmean(g, "employed_next"), "n_flows": len(g)}), include_groups=False)
    return stock.join(find, how="left").reset_index()


def indeed_targets(postings: pd.DataFrame, sector_map: pd.DataFrame, occ: pd.DataFrame, source: str) -> pd.DataFrame:
    """Monthly postings index for each sector, with sector exposure and pre/post-ChatGPT change."""
    col = f"pctl_{source}"
    sm = sector_map.copy()
    rows = []
    for _, r in sm.iterrows():
        prefixes = [p.strip() for p in str(r["soc_prefixes"]).split(";") if p.strip()]
        hit = occ[occ["soc"].astype(str).str.startswith(tuple(prefixes))]
        hit = hit[hit[col].notna()]  # occupations without an exposure score cannot inform the sector
        emp_col = sorted(c for c in occ.columns if re.fullmatch(r"emp_\d{4}", c))[-1]  # latest year, not emp_change_*
        wts = hit[emp_col].fillna(0)
        exp = float(np.average(hit[col], weights=wts)) if wts.sum() > 0 and hit[col].notna().all() else (float(hit[col].mean()) if len(hit) else float("nan"))
        rows.append({"display_name": r["sector"], "sector_exposure": exp, "n_occ": len(hit)})
    sector_exp = pd.DataFrame(rows)

    p = postings[postings["variable"] == "total postings"].copy()
    p["date"] = pd.to_datetime(p["date"])
    p["month"] = p["date"].dt.to_period("M").dt.to_timestamp()
    monthly = p.groupby(["display_name", "month"], as_index=False)["indeed_job_postings_index"].mean()
    pre = monthly[(monthly["month"] >= "2022-05-01") & (monthly["month"] < "2022-12-01")].groupby("display_name")["indeed_job_postings_index"].mean()
    monthly = monthly.merge(pre.rename("pre_chatgpt_level").reset_index(), on="display_name")
    monthly["change_vs_pre"] = np.log(monthly["indeed_job_postings_index"] / monthly["pre_chatgpt_level"])
    monthly = monthly.merge(sector_exp, on="display_name", how="left")
    monthly["exposure_group"] = pd.qcut(monthly["sector_exposure"].rank(method="dense"), 3, labels=["low", "mid", "high"])
    return monthly


def load_cps(raw: Path) -> pd.DataFrame | None:
    for name in ["cps.csv", "cps.csv.gz", "cps.dta"]:
        p = raw / "ipums" / name
        if p.exists():
            if p.suffix == ".dta":
                return pd.read_stata(p)
            # the extract can be large: read only the columns the targets use
            return pd.read_csv(p, usecols=lambda c: c.upper() in CPS_COLUMNS)
    return None
