"""FastAPI service for the labor market simulator.

    uvicorn api.main:app --reload
    open http://localhost:8000          (web interface)
    open http://localhost:8000/docs     (API documentation)

Long runs execute in a background thread; results are written per round to
results/ and kept in memory for the lifetime of the server.
"""
from __future__ import annotations

import asyncio
import os
import random
import re
import threading
import time
import uuid
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import json

from api.schemas import Comparison, Metrics, Round, RunStatus, SavedRun, SimulationRequest, SurveyRequest
from labor_sim.config import load_config, resolve
from labor_sim.llm.client import make_client
from labor_sim.sim.compare import cps_summary, cps_target_file, did_series, employment_level, run_summary, summarise
from labor_sim.sim.engine import SimConfig, Simulation, quarters
from labor_sim.sim.policies import LLMPolicy, RulePolicy
from labor_sim.survey import personas as P
from labor_sim.survey.runner import load_questions, run_survey

app = FastAPI(title="Labor market simulation with local LLM agents",
              description="Experiments 1 and 2 of the graduation project, as an API.", version="1.0.0")

RUNS: dict[str, dict] = {}       # id -> {"status": RunStatus, "rounds": [...], "answers": DataFrame}
LOCK = threading.Lock()


@lru_cache
def cfg() -> dict:
    return load_config()


@lru_cache
def occupations() -> pd.DataFrame:
    path = resolve(cfg()["paths"]["processed"]) / "occupations.csv"
    if not path.exists():
        raise HTTPException(503, "occupations.csv missing: run scripts/download_data.py and scripts/build_occupations.py")
    return pd.read_csv(path, dtype={"soc": str})


def _new_run(kind: str, config: dict, total: int | None) -> str:
    rid = f"{kind[:3]}-{uuid.uuid4().hex[:8]}"
    with LOCK:
        RUNS[rid] = {"status": RunStatus(id=rid, kind=kind, status="queued", config=config,
                                         rounds_total=total, created=time.time()), "rounds": []}
    return rid


def _get(rid: str) -> dict:
    run = RUNS.get(rid)
    if not run:
        raise HTTPException(404, f"run {rid} not found")
    return run


def _start(target, *args) -> None:
    threading.Thread(target=target, args=args, daemon=True).start()


# ------------------------------------------------------------------ Experiment 1

def _survey_job(rid: str, req: SurveyRequest) -> None:
    run = RUNS[rid]
    run["status"].status = "running"
    try:
        c = cfg()
        qs = load_questions(resolve(c["survey"]["questions_file"]))
        if req.synthetic_personas:
            personas = P.synthetic(req.n_personas, req.seed)
        else:
            import pyreadstat
            path = next(iter(sorted(resolve(c["paths"]["raw"]).joinpath("pew").glob("*.sav"))), None)
            if not path:
                raise FileNotFoundError("The Pew file is not installed (data/raw/pew/*.sav). Tick 'Synthetic personas' for a demo run.")
            personas = P.from_pew(pyreadstat.read_sav(str(path), apply_value_formats=True)[0], req.n_personas, req.seed)
        out = survey_root() / rid
        out.mkdir(parents=True, exist_ok=True)
        (out / "run.json").write_text(json.dumps({"source": "web", "backend": c["llm"]["backend"], "request": req.model_dump()}))

        def progress(i: int) -> None:
            run["status"].rounds_done = i
        df = run_survey(make_client(req.model, c), personas, qs, req.seed, log_path=out / "answers.jsonl",
                        condition=req.model, on_progress=progress, max_retries=c["llm"]["max_retries"])
        df.to_csv(out / "answers.csv", index=False)
        run["answers"] = df
        run["status"].status = "finished"
    except Exception as exc:
        run["status"].status, run["status"].error = "failed", repr(exc)
    finally:
        run["status"].finished = time.time()


@app.post("/experiments/survey", response_model=RunStatus, status_code=202, tags=["Experiment 1"])
def start_survey(req: SurveyRequest) -> RunStatus:
    """Run Experiment 1 for one model condition and persona sample."""
    if not req.synthetic_personas and not health()["pew_available"]:
        raise HTTPException(400, "The Pew file is not installed on this computer (data/raw/pew/*.sav). "
                                 "Tick 'Synthetic personas' for a demo run.")
    rid = _new_run("survey", req.model_dump(), req.n_personas)
    _start(_survey_job, rid, req)
    return RUNS[rid]["status"]


@app.get("/experiments/survey/{rid}/answers", tags=["Experiment 1"])
def survey_answers(rid: str, limit: int = 200) -> list[dict]:
    run = _get(rid)
    if "answers" not in run:
        raise HTTPException(409, f"run is {run['status'].status}")
    return run["answers"].drop(columns=["raw"]).head(limit).replace({np.nan: None}).to_dict("records")


def _questions() -> list[dict]:
    return load_questions(resolve(cfg()["survey"]["questions_file"]))


def _dist(df: pd.DataFrame, qs: list[dict]) -> dict:
    """Option shares per question among valid answers: {question_id: {label: share}}."""
    out: dict = {}
    d = df[df["valid"].astype(bool)] if len(df) else df
    for q in qs:
        a = d[d["question_id"] == q["id"]]["option_label"].astype(str) if len(d) else pd.Series(dtype=str)
        n = len(a)
        out[q["id"]] = {o["label"]: (float((a == o["label"]).sum()) / n if n else 0.0) for o in q["options"]}
    return out


def _optimism(dist: dict | None, qs: list[dict]) -> float | None:
    """Mean over the four feeling items of the expected valence (hopeful/excited +, worried/overwhelmed -)."""
    if not dist:
        return None
    val = {(q["id"], o["label"]): float(o["valence"]) for q in qs if q["id"].startswith("feel_") for o in q["options"]}
    items = [q["id"] for q in qs if q["id"].startswith("feel_")]
    tot = [sum(share * val.get((i, lab), 0.0) for lab, share in dist.get(i, {}).items()) for i in items if i in dist]
    return round(sum(tot) / len(tot), 4) if tot else None


def survey_root() -> Path:
    env = os.environ.get("LABOR_SIM_SURVEY")
    return Path(env) if env else resolve(cfg()["paths"]["results"]) / "survey"


def _human() -> dict | None:
    """Weighted Pew shares (all workers) from the newest human_distribution.csv written by analyze_survey.py."""
    files = sorted(survey_root().glob("**/human_distribution.csv"), key=lambda f: f.stat().st_mtime) if survey_root().exists() else []
    if not files:
        return None
    h = pd.read_csv(files[-1], keep_default_na=False)
    h = h[h["subgroup_var"] == "all"]
    out: dict = {}
    for r in h.itertuples():
        out.setdefault(r.question_id, {})[str(r.option_label)] = float(r.share)
    return out


@app.get("/experiments/survey/questions", tags=["Experiment 1"])
def survey_questions() -> list[dict]:
    """The seven Pew questions with their answer options."""
    return [{"id": q["id"], "text": q["text"], "options": [o["label"] for o in q["options"]]} for q in _questions()]


@app.get("/experiments/survey/{rid}", response_model=RunStatus, tags=["Experiment 1"])
def survey_status(rid: str) -> RunStatus:
    return _get(rid)["status"]


@app.get("/experiments/survey/{rid}/distribution", tags=["Experiment 1"])
def survey_distribution(rid: str) -> dict:
    """Answer shares per question so far (read from the run's log while it is still running), next to Pew if known."""
    run = _get(rid)
    qs = _questions()
    if "answers" in run:
        df = run["answers"]
    else:
        log = survey_root() / rid / "answers.jsonl"
        df = pd.read_json(log, lines=True) if log.exists() and log.stat().st_size else pd.DataFrame(columns=["valid", "question_id", "option_label"])
    dist, human = _dist(df, qs), _human()
    return {"answers": int(len(df)), "valid": float(df["valid"].astype(bool).mean()) if len(df) else None,
            "distribution": dist, "human": human, "optimism": _optimism(dist, qs), "optimism_human": _optimism(human, qs)}


@app.get("/results/survey", tags=["Saved results"])
def saved_surveys() -> list[dict]:
    """Survey runs on disk (results/survey/*/answers.csv), per model condition, with JSD and optimism gap when analyze_survey.py has been run."""
    qs, root, out = _questions(), survey_root(), []
    for f in sorted(root.glob("**/answers.csv")) if root.exists() else []:
        df = pd.read_csv(f, keep_default_na=False, na_values=[""])
        if not {"condition", "question_id", "valid"} <= set(df.columns):
            continue
        jsd = pd.read_csv(f.parent / "jsd.csv") if (f.parent / "jsd.csv").exists() else None
        human = None
        if (f.parent / "human_distribution.csv").exists():
            h = pd.read_csv(f.parent / "human_distribution.csv", keep_default_na=False)
            h = h[h["subgroup_var"] == "all"]
            human = {}
            for r in h.itertuples():
                human.setdefault(r.question_id, {})[str(r.option_label)] = float(r.share)
        conds = []
        for cond, g in df.groupby("condition"):
            dist = _dist(g.assign(valid=g["valid"].astype(bool)), qs)
            j = None
            if jsd is not None:
                jj = jsd[(jsd["condition"] == cond) & (jsd["subgroup_var"] == "all")]
                j = round(float(jj["jsd"].mean()), 4) if len(jj) else None
            conds.append({"condition": cond, "personas": int(g["persona_id"].nunique()), "seeds": int(g["seed"].nunique()),
                          "answers": int(len(g)), "valid": round(float(g["valid"].astype(bool).mean()), 4), "jsd": j,
                          "optimism": _optimism(dist, qs), "optimism_gap": None if human is None else round(_optimism(dist, qs) - _optimism(human, qs), 4),
                          "distribution": dist})
        meta = json.loads((f.parent / "run.json").read_text()) if (f.parent / "run.json").exists() else {}
        source = str(df["source"].iloc[0]) if "source" in df else ""
        out.append({"name": str(f.parent.relative_to(root)), "source": source, "backend": meta.get("backend"),
                    "demo": source == "synthetic" or meta.get("backend") == "mock", "modified": f.stat().st_mtime,
                    "conditions": conds, "human": human, "optimism_human": _optimism(human, qs) if human else None})
    return sorted(out, key=lambda r: r["modified"], reverse=True)


# ------------------------------------------------------------------ Experiment 2

def _simulation_job(rid: str, req: SimulationRequest) -> None:
    run = RUNS[rid]
    run["status"].status = "running"
    try:
        c = cfg()
        sc = SimConfig.from_dict(c["simulation"] | req.model_dump(exclude={"policy", "model"}))
        rng = random.Random(sc.seed)
        policy = (LLMPolicy(asdict(sc), rng, make_client(req.model, c), c["llm"]["max_retries"], c["llm"].get("parallel_requests", 1))
                  if req.policy == "llm" else RulePolicy(asdict(sc), rng))
        out = resolve(c["paths"]["results"]) / "simulations" / rid
        sim = Simulation(occupations(), sc, policy=policy, run_id=rid, out_dir=out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "run.json").write_text(json.dumps({"source": "web", "backend": c["llm"]["backend"] if req.policy == "llm" else None,
                                                  "request": req.model_dump()}))

        def on_round(r: dict) -> None:
            run["rounds"].append(r)
            run["status"].rounds_done = len(run["rounds"])
        res = sim.run(on_round=on_round)
        res.metrics_frame().to_csv(out / "metrics.csv", index=False)
        res.cells_frame().to_csv(out / "cells.csv", index=False)
        run["status"].status = "finished"
    except Exception as exc:
        run["status"].status, run["status"].error = "failed", repr(exc)
    finally:
        run["status"].finished = time.time()


@app.post("/simulations", response_model=RunStatus, status_code=202, tags=["Experiment 2"])
def start_simulation(req: SimulationRequest) -> RunStatus:
    """Start an Experiment 2 run. Returns at once with an id; poll /simulations/{id} or open the websocket."""
    occ = occupations()
    if f"pctl_{req.exposure_source}" not in occ:
        raise HTTPException(422, f"exposure source '{req.exposure_source}' not in occupations.csv yet")
    rid = _new_run("simulation", req.model_dump(), len(quarters(req.start_quarter, req.end_quarter)))
    _start(_simulation_job, rid, req)
    return RUNS[rid]["status"]


@app.get("/simulations", response_model=list[RunStatus], tags=["Experiment 2"])
def list_simulations() -> list[RunStatus]:
    return [r["status"] for r in RUNS.values() if r["status"].kind == "simulation"]


@app.get("/simulations/{rid}", response_model=RunStatus, tags=["Experiment 2"])
def simulation_status(rid: str) -> RunStatus:
    """Run status and configuration."""
    return _get(rid)["status"]


@app.get("/simulations/{rid}/rounds/{n}", response_model=Round, tags=["Experiment 2"])
def simulation_round(rid: str, n: int) -> dict:
    """All employer-cell decisions and group outcomes for one quarter."""
    rounds = _get(rid)["rounds"]
    if not 0 <= n < len(rounds):
        raise HTTPException(404, f"round {n} not available ({len(rounds)} done)")
    return rounds[n]


@app.get("/simulations/{rid}/metrics", response_model=Metrics, tags=["Experiment 2"])
def simulation_metrics(rid: str) -> Metrics:
    """Employment, hires and separations by age group x exposure quintile, plus the headline young-worker gap."""
    run = _get(rid)
    rows = [g | {"quarter": r["quarter"]} for r in run["rounds"] for g in r["groups"]]
    if not rows:
        return Metrics(id=rid, quarters=[], by_group=[])
    df = pd.DataFrame(rows)
    return Metrics(id=rid, quarters=list(dict.fromkeys(df["quarter"])),
                   by_group=df.replace({np.nan: None}).to_dict("records"),
                   young_exposed_gap=young_exposed_gap(df))


def young_exposed_gap(df: pd.DataFrame) -> dict | None:
    """DiD on the employment rate, [young Q5 - Q1] - [older Q5 - Q1], per quarter and its change
    from the first quarter to the 2025 average (same measure as scripts/compare_simulation.py)."""
    if df["quarter"].nunique() < 2 or df["age_group"].nunique() < 2:
        return None
    try:
        d = did_series(df)
    except KeyError:          # a quintile missing in one age group
        return None
    s = summarise(d)
    return {"by_quarter": {q: _num(v) for q, v in d.items()}, **{k: _num(v) for k, v in s.items()}}


def _num(v) -> float | None:
    return None if v is None or pd.isna(v) else round(float(v), 4)


# ------------------------------------------------------------------ saved results (runs made with the scripts)

def results_dir() -> Path:
    """Folder with one sub-folder per run; LABOR_SIM_RESULTS overrides config paths.results/simulations."""
    env = os.environ.get("LABOR_SIM_RESULTS")
    return Path(env) if env else resolve(cfg()["paths"]["results"]) / "simulations"


SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:+-]*$")   # any run folder (script or web), never a path


def _saved(name: str) -> Path:
    if not SAFE_NAME.match(name):
        raise HTTPException(404, f"no saved run named {name!r}")
    folder = results_dir() / name
    if not (folder / "metrics.csv").exists():
        raise HTTPException(404, f"no saved run named {name!r} in {results_dir()}")
    return folder


@app.get("/results/simulations", response_model=list[SavedRun], tags=["Saved results"])
def saved_runs() -> list[dict]:
    """Every finished run on disk (e.g. the Experiment 2 runs made on Colab), with its DiD and employment level."""
    root = results_dir()
    rows = [run_summary(f) for f in root.glob("*") if f.is_dir()] if root.exists() else []
    rows = [_clean(r) for r in rows if r]
    return sorted(rows, key=lambda r: (r.get("started") or 0, r["run"]), reverse=True)    # newest first


@app.get("/results/simulations/{name}", tags=["Saved results"])
def saved_run(name: str) -> dict:
    """One saved run: its summary, employment level and DiD by quarter, and the employer decisions."""
    folder = _saved(name)
    m = pd.read_csv(folder / "metrics.csv")
    out = _clean(run_summary(folder))
    out["employment_by_quarter"] = {q: _num(v) for q, v in employment_level(m).items()}
    out["did_by_quarter"] = {q: _num(v) for q, v in did_series(m).items()}
    if (folder / "cells.csv").exists():
        c = pd.read_csv(folder / "cells.csv")
        cols = [k for k in ("hire", "delay", "augment", "layoffs") if k in c]
        out["decisions_per_cell_quarter"] = {k: _num(c[k].mean()) for k in cols}
        if "valid" in c:
            out["valid_share"] = _num(c["valid"].mean())
    return out


@app.get("/results/compare", response_model=Comparison, tags=["Saved results"])
def compare_saved() -> dict:
    """Saved runs grouped by policy/model and exposure source (mean and 95% interval over seeds), next to the CPS."""
    runs = pd.DataFrame(saved_runs())
    groups = []
    if not runs.empty:
        runs["n_workers"] = runs["n_workers"].fillna(0).astype(int) if "n_workers" in runs else 0
        runs["policy"] = runs["policy"].fillna("unknown")
        runs.loc[runs.get("backend", pd.Series(index=runs.index, dtype=object)).eq("mock"), "policy"] += " (mock)"
        for (pol, exp, nw), g in runs.dropna(subset=["exposure"]).groupby(["policy", "exposure", "n_workers"]):
            ch = g["change"].dropna()
            sd = float(ch.std()) if len(ch) > 1 else None
            groups.append({"policy": pol, "exposure": exp, "n_workers": int(nw) or None, "runs": len(g), "did_change_mean": _num(ch.mean()),
                           "did_change_ci95": _num(1.96 * sd / len(ch) ** 0.5) if sd is not None else None,
                           "emp_start": _num(g["emp_start"].mean()), "emp_end": _num(g["emp_end"].mean())})
    exps = sorted({g["exposure"] for g in groups}) or [cfg()["simulation"]["exposure_source"]]
    return {"groups": groups, "cps": {e: cps_target(e) for e in exps}}


@app.get("/targets/cps", tags=["Saved results"])
def cps_target(exposure: str | None = None) -> dict | None:
    """The CPS (IPUMS) values for one exposure measure (default: the simulation's); null if not built here."""
    exposure = exposure or cfg()["simulation"]["exposure_source"]
    s = cps_summary(cps_target_file(resolve(cfg()["paths"]["processed"]), exposure), exposure)
    if s:
        return _clean(s) | {"source": "target table (data/processed)"}
    # No IPUMS table on this machine (the microdata cannot be shared): use the published summary of the final
    # results, so the comparison still works on any computer.
    p = Path(__file__).parent / "static" / "project.json"
    c = json.loads(p.read_text())["exp2"]["cps"].get(exposure) if p.exists() else None
    if not c:
        return None
    return {"emp_start": c["emp_start"], "emp_end": c["emp_end"], "change": c["change"] / 100,
            "source": "summary of the final results (project.json); no CPS table on this machine"}


def _clean(d: dict) -> dict:
    return {k: (_num(v) if isinstance(v, float) else v) for k, v in d.items()}


@app.websocket("/simulations/{rid}/live")
async def simulation_live(ws: WebSocket, rid: str) -> None:
    """Streams each finished quarter as JSON while the run is going, then closes."""
    await ws.accept()
    sent = 0
    try:
        while True:
            run = RUNS.get(rid)
            if not run:
                await ws.send_json({"error": f"run {rid} not found"})
                break
            rounds = run["rounds"]
            while sent < len(rounds):
                r = rounds[sent]
                await ws.send_json({"round": r["round"], "quarter": r["quarter"],
                                    "employment_rate": r["employment_rate"], "groups": r["groups"]})
                sent += 1
            if run["status"].status in ("finished", "failed") and sent >= len(rounds):
                await ws.send_json({"status": run["status"].status, "error": run["status"].error})
                break
            await asyncio.sleep(0.5)
    except WebSocketDisconnect:
        return
    await ws.close()


app.mount("/files", StaticFiles(directory=Path(__file__).parent / "static" / "files"), name="files")


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    """The web interface: start a run and watch it quarter by quarter, and compare saved runs with the CPS."""
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/project", tags=["Saved results"])
def project_summary() -> FileResponse:
    """Final numbers of both experiments and the baselines for the project page (built by scripts/build_project_page.py)."""
    path = Path(__file__).parent / "static" / "project.json"
    if not path.exists():
        raise HTTPException(404, "project.json missing: run scripts/build_project_page.py")
    return FileResponse(path, media_type="application/json")


@app.get("/health", tags=["Service"])
def health() -> dict:
    c = cfg()
    pew = resolve(c["paths"]["raw"]) / "pew"
    return {"ok": True, "llm_backend": c["llm"]["backend"], "models": list(c["llm"]["models"]),
            "results_dir": str(results_dir()), "pew_available": pew.exists() and any(pew.glob("*.sav"))}
