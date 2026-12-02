import time

from fastapi.testclient import TestClient

import api.main as main
from labor_sim.config import resolve


def _client(occ, monkeypatch):
    monkeypatch.setattr(main, "occupations", lambda: occ)
    return TestClient(main.app)


def _wait(client, rid, path="/simulations/{}", timeout=30):
    t0 = time.time()
    while time.time() - t0 < timeout:
        s = client.get(path.format(rid)).json()
        if s["status"] in ("finished", "failed"):
            return s
        time.sleep(0.1)
    raise TimeoutError


def test_health(occ, monkeypatch):
    assert _client(occ, monkeypatch).get("/health").json()["ok"]


def test_simulation_flow(occ, monkeypatch):
    c = _client(occ, monkeypatch)
    r = c.post("/simulations", json={"policy": "rule", "n_workers": 200, "seed": 1})
    assert r.status_code == 202
    rid = r.json()["id"]
    s = _wait(c, rid)
    assert s["status"] == "finished" and s["rounds_done"] == 13
    rnd = c.get(f"/simulations/{rid}/rounds/0").json()
    assert rnd["quarter"] == "2022Q4" and rnd["groups"]
    m = c.get(f"/simulations/{rid}/metrics").json()
    gap = m["young_exposed_gap"]
    assert gap is None or set(gap) >= {"by_quarter", "did_start", "did_2025", "change"}
    assert c.get(f"/simulations/{rid}/rounds/99").status_code == 404
    assert any(x["id"] == rid for x in c.get("/simulations").json())


def test_llm_simulation_and_websocket(occ, monkeypatch):
    c = _client(occ, monkeypatch)
    rid = c.post("/simulations", json={"policy": "llm", "model": "llama-instruct", "n_workers": 100}).json()["id"]
    with c.websocket_connect(f"/simulations/{rid}/live") as ws:
        msgs = []
        while True:
            m = ws.receive_json()
            msgs.append(m)
            if "status" in m:
                break
    assert msgs[-1]["status"] == "finished"
    assert sum("quarter" in m for m in msgs) == 13


def test_unknown_exposure_rejected(occ, monkeypatch):
    c = _client(occ, monkeypatch)
    assert c.post("/simulations", json={"exposure_source": "aioe"}).status_code == 422


def test_survey_flow(occ, monkeypatch):
    c = _client(occ, monkeypatch)
    rid = c.post("/experiments/survey", json={"model": "mistral-base", "n_personas": 5,
                                              "synthetic_personas": True}).json()["id"]
    s = _wait(c, rid)
    assert s["status"] == "finished", s
    rows = c.get(f"/experiments/survey/{rid}/answers").json()
    assert rows and all(r["valid"] for r in rows)


def test_saved_results(tmp_path, monkeypatch):
    """Runs written by scripts/run_simulation.py are listed, summarised and compared through the API."""
    import pytest
    if not (resolve("data/processed") / "occupations.csv").exists():
        pytest.skip("occupations.csv not built")
    from scripts.run_simulation import main as run_sim
    run_sim(["--policy", "rule", "--seeds", "1", "2", "--out-root", str(tmp_path)])
    monkeypatch.setenv("LABOR_SIM_RESULTS", str(tmp_path))
    c = TestClient(main.app)
    runs = c.get("/results/simulations").json()
    assert {r["run"] for r in runs} == {"rule_eloundou_n2000_s1", "rule_eloundou_n2000_s2"}
    one = c.get("/results/simulations/rule_eloundou_n2000_s1").json()
    assert len(one["employment_by_quarter"]) == 13 and "hire" in one["decisions_per_cell_quarter"]
    assert c.get("/results/compare").json()["groups"][0]["runs"] == 2
    assert c.get("/results/simulations/not_a_run").status_code == 404
    assert c.get("/results/simulations/..%2F..%2Fetc").status_code == 404


def test_web_interface_is_served(occ, monkeypatch):
    r = _client(occ, monkeypatch).get("/")
    assert r.status_code == 200 and "text/html" in r.headers["content-type"]
    for path in ("/simulations", "/results/compare", "/targets/cps", "/health"):
        assert path in r.text          # the page talks to these endpoints


def test_survey_endpoints_for_the_interface(occ, monkeypatch, tmp_path):
    monkeypatch.setenv("LABOR_SIM_SURVEY", str(tmp_path))
    c = _client(occ, monkeypatch)
    qs = c.get("/experiments/survey/questions").json()
    assert len(qs) == 7 and qs[0]["options"] == ["Yes", "No"]
    rid = c.post("/experiments/survey", json={"model": "llama-instruct", "n_personas": 4, "synthetic_personas": True}).json()["id"]
    _wait(c, rid, "/experiments/survey/{}")
    d = c.get(f"/experiments/survey/{rid}/distribution").json()
    assert d["answers"] == 28 and abs(sum(d["distribution"]["feel_hopeful"].values()) - 1) < 1e-9
    assert c.get("/results/survey").status_code == 200
    html = c.get("/").text
    assert "/experiments/survey" in html and "/results/survey" in html


def test_project_page_data(occ, monkeypatch):
    c = _client(occ, monkeypatch)
    d = c.get("/project").json()
    assert {"exp1", "exp2", "baselines"} <= set(d)
    assert len(d["exp2"]["conditions"]) == 5 and d["exp2"]["cps"]["anthropic"]["change"] < 0
    html = c.get("/").text
    for tab in ("overview", "exp1", "exp2", "baselines", "method", "reports"):
        assert f'data-tab="{tab}"' in html


def test_web_run_can_be_reopened_from_saved_results(occ, monkeypatch, tmp_path):
    """A run started from the web interface (id 'sim-...') is listed with its settings and can be opened again."""
    monkeypatch.setitem(main.cfg()["paths"], "results", str(tmp_path))
    monkeypatch.delenv("LABOR_SIM_RESULTS", raising=False)
    c = _client(occ, monkeypatch)
    rid = c.post("/simulations", json={"policy": "rule", "exposure_source": "anthropic", "n_workers": 120, "seed": 7}).json()["id"]
    _wait(c, rid)
    runs = c.get("/results/simulations").json()
    mine = [r for r in runs if r["run"] == rid]
    assert mine and mine[0]["policy"] == "rule" and mine[0]["exposure"] == "anthropic"
    assert mine[0]["seed"] == "7" and mine[0]["n_workers"] == 120 and mine[0]["source"] == "web"
    one = c.get(f"/results/simulations/{rid}")
    assert one.status_code == 200 and len(one.json()["employment_by_quarter"]) == 13
    groups = c.get("/results/compare").json()["groups"]
    assert any(g["policy"] == "rule" and g["exposure"] == "anthropic" and g["n_workers"] == 120 for g in groups)
    assert c.get("/results/simulations/..%2Fetc").status_code == 404


def test_cps_falls_back_to_published_summary(occ, monkeypatch, tmp_path):
    monkeypatch.setitem(main.cfg()["paths"], "processed", str(tmp_path))     # no target tables here
    c = _client(occ, monkeypatch)
    t = c.get("/targets/cps?exposure=anthropic").json()
    assert t and "summary" in t["source"] and -0.05 < t["change"] < 0


def test_survey_without_pew_file_asks_for_synthetic(occ, monkeypatch, tmp_path):
    monkeypatch.setitem(main.cfg()["paths"], "raw", str(tmp_path))
    c = _client(occ, monkeypatch)
    assert c.get("/health").json()["pew_available"] is False
    r = c.post("/experiments/survey", json={"n_personas": 2})
    assert r.status_code == 400 and "Synthetic" in r.json()["detail"]
