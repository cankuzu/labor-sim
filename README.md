# labor-sim

**Simulating the Labor Market Impact of Generative AI with Local LLM Agents**
Graduation project: Tahir Can Kuzu, Efe Yılmaz, Muhammed Kerim Erdoğan.

Do locally run LLM agents reproduce how workers and the labor market respond to
generative AI, and how much of the gap comes from instruction tuning? The code
runs two experiments on open-weight models (base vs instruct pairs), compares them
with real data, and serves everything through a FastAPI service.

| Part | What it does | Code |
| --- | --- | --- |
| Data | Downloads the open datasets and merges them on 6-digit SOC codes | `scripts/download_data.py`, `labor_sim/data/` |
| Experiment 1 | LLM personas answer the Pew Wave 157 workplace-AI questions; compared with real workers | `labor_sim/survey/` |
| Experiment 2 | Quarterly agent-based labor market 2022Q4–2025Q4 with LLM employers and workers; compared with IPUMS CPS | `labor_sim/sim/` |
| Baselines | Rule-based simulation (Bass diffusion) and a Random Forest on occupation data | `labor_sim/sim/policies.py`, `labor_sim/baselines/` |
| API | Start runs, read rounds and metrics, live websocket, browse saved results | `api/` |

## Results in short

Five model conditions: Llama-3.1-8B base/instruct, Mistral-7B v0.2 base/instruct, Qwen2.5-7B instruct
(all q4_K_M in Ollama), three seeds each.

- **Experiment 1 (survey, 52,500 answers).** No model matches the Pew answers. Instruct models are further
  from Pew than their base models (Jensen-Shannon distance +0.014 Llama, +0.115 Mistral), feel more positive
  about AI at work, but are more pessimistic about job opportunities, and they exaggerate differences between
  education and industry groups 1.6–5.7 times.
- **Experiment 2 (simulation).** In the CPS, young workers in the most exposed occupations lost only a little
  ground between 2022Q4 and 2025 (difference-in-differences change −2.4 points, Anthropic exposure quintiles; −2.7 when only Census codes inside one
  quintile are used). The LLM runs range from −24 to
  +54 points (young = ages 22–25.0 in these runs, see Known issues) and employment falls in every LLM condition (to 0.30–0.84) while the CPS stays near 0.96. In both
  families the instruct model ends lower than its base model in all three seeds, delays more and prefers
  experienced workers more often.
- **Baselines.** The rule-based model keeps employment at 0.93 but moves the DiD by +16 points on its own with the
  Anthropic measure (+0.6 with AIOE; 200 seeds, same age boundary as the LLM runs; +14.9 and +0.2 with the corrected
  boundary), which is a property of the engine and the exposure ranking. The Random Forest predicts 2022–2025 occupation employment change only slightly
  better than the median (MAE 0.114 vs 0.121).

## Quick start (no GPU needed)

```bash
pip install -r requirements.txt
python scripts/download_data.py --only github   # about 2 minutes, no accounts
python scripts/build_occupations.py
python -m pytest -q                              # 32 tests

# dry runs with the mock LLM
python scripts/run_survey.py --backend mock --synthetic --n 30 --seeds 1
python scripts/run_simulation.py --policy rule --seeds 1 2 3
python scripts/run_simulation.py --policy llm --backend mock --model llama-instruct --workers 200
python scripts/compare_simulation.py            # DiD per run, and the CPS value if the target table exists
python scripts/run_baselines.py                 # Random Forest

# API
uvicorn api.main:app --reload                   # web interface: http://localhost:8000 · API docs: /docs
```

## Running with real models

1. Start an Ollama server on your PC, or open
   [notebooks/colab_setup.ipynb](https://colab.research.google.com/github/cankuzu/labor-sim/blob/main/notebooks/colab_setup.ipynb)
   in Colab. The last two cells run the full Experiment 1 and Experiment 2 and save to Google Drive.
2. Pull the models with `bash scripts/colab_bootstrap.sh` (tags are in `config/default.yaml`). Qwen2.5-7B has no
   base tag in Ollama, so it is included as an instruct model only.
3. Point the code at the server in `config/local.yaml`:
   ```yaml
   llm:
     backend: ollama
     ollama_url: http://localhost:11434
   ```
4. Experiment 2, all models and seeds (about 9 hours on a Colab L4, 24–45 minutes per run):
   ```bash
   python scripts/run_simulation.py --policy llm \
     --models llama-instruct llama-base mistral-instruct mistral-base qwen-instruct \
     --seeds 1 2 3 --out-root /content/drive/MyDrive/labor-sim-results/simulations
   ```
   Runs are deterministic for a seed and model tag, and finished runs are skipped, so the same command can be
   started again after a disconnect.

## Web interface

`uvicorn api.main:app --reload`, then open http://localhost:8000. The page

- starts a run (rule-based, or an LLM through Ollama) with any exposure measure, worker count and seed, and draws the
  employment rate and the young-worker DiD quarter by quarter, with the CPS value for the same measure;
- shows each quarter's employer decisions and the hiring funnel (unemployed, searched, candidates, filled);
- compares saved runs with the CPS: put run folders (for example the Colab `labor-sim-results/simulations/`) in
  `results/simulations/`, or start the service with `LABOR_SIM_RESULTS=/path/to/folder`.

The page is the project site: **Overview** (question, headline result, findings, base vs instruct), **Experiment 1**
and **Experiment 2** (setup, all result charts, corrections, and a live run at the bottom), **Baselines** (rule model
funnel, Random Forest, occupation-group comparison), **Method and data** and **Reports and code**, in light and dark
mode. The result charts read `api/static/project.json`; refresh it after new runs with
`python scripts/build_project_page.py --rule-legacy results/exp2/rule_by_exposure_legacy_boundary.csv`.

The live part of **Experiment 2** is described above. The live part of **Experiment 1** runs the seven Pew
questions for one model and persona sample, fills in the answer shares as the run goes, and lists saved survey runs
from `results/survey/` (or `LABOR_SIM_SURVEY=/path`) with the distance to Pew and the optimism gap. The Pew
comparison appears once `scripts/analyze_survey.py` has been run on a folder (it needs the Pew `.sav` file).

A rule-based run takes a few seconds, so it works for a live demo without a GPU. Quarters arrive over the websocket
(`uvicorn[standard]`); without a websocket library the page falls back to polling.

## API

| Method | Path | What it returns |
| --- | --- | --- |
| POST | `/experiments/survey` | starts an Experiment 1 run |
| GET | `/experiments/survey/{id}/answers` | the answers of a finished survey run |
| POST | `/simulations` | starts an Experiment 2 run (rule or LLM policy) |
| GET | `/simulations/{id}`, `/rounds/{n}`, `/metrics` | status, one quarter's decisions, metrics with the DiD |
| WS | `/simulations/{id}/live` | each quarter as it finishes |
| GET | `/results/simulations` | every saved run on disk with its DiD and employment level |
| GET | `/results/simulations/{run}` | one saved run: employment and DiD by quarter, employer decisions |
| GET | `/results/compare` | saved runs grouped by model, next to the CPS value |
| GET | `/targets/cps` | the CPS values used for comparison |
| GET | `/experiments/survey/questions`, `/experiments/survey/{id}/distribution` | the Pew questions; answer shares of a survey run |
| GET | `/results/survey` | saved survey runs with distance to Pew and optimism gap |
| GET | `/project` | final numbers of both experiments for the project page |

Saved runs are read from `results/simulations/`, or from the folder in the `LABOR_SIM_RESULTS` environment
variable (for example the Drive folder with the Colab runs).

## Data

| Source | Use | Licence / access |
| --- | --- | --- |
| Pew Research Center ATP Wave 157 (Oct 2024) | Experiment 1 personas and answers | free account, not redistributed |
| IPUMS CPS monthly, 2021–2025 | Experiment 2 target (employment by age and exposure) | free account, not redistributed |
| Census 2018 occupation code list | Census → SOC crosswalk | public |
| BLS OEWS May 2021–2025 | employment and wages per occupation | public |
| Anthropic Economic Index (observed exposure) | main exposure measure | open, Hugging Face |
| Eloundou et al. (2024), Microsoft (Tomlinson et al. 2025), AIOE (Felten et al. 2021) | alternative exposure measures | MIT / CC BY 4.0 / public |
| Indeed Hiring Lab job postings by sector | posting trends by sector exposure | CC BY 4.0 |
| O*NET | task lists | CC BY 4.0 |

`data/raw/` and `data/processed/` are not committed. Pew and IPUMS files must be downloaded by each user;
`scripts/build_targets.py` builds the CPS target tables (one per exposure measure) and the Indeed table from them.
A run is only compared with CPS targets built from the same exposure measure.

## Status of the inputs

- [x] Pew questions taken from the Wave 157 questionnaire and checked against the topline (`verified: true`)
- [x] Pew persona columns checked in the Wave 157 codebook
- [x] OEWS May 2022–2025 in place
- [x] Anthropic Economic Index and the other exposure measures merged
- [x] IPUMS CPS extract and Census → SOC crosswalk (99% of rows matched); targets built
- [x] `indeed_sector_map.csv` reviewed by hand: all 47 Indeed sectors mapped, 9 rows corrected (Nov 2026)
- [ ] Calibration values in `config/default.yaml` checked once more against the cited papers
- [ ] Worker decisions written to the run files (only employer decisions are logged now)
- [ ] Rule-baseline drift in the DiD (+16 points) traced and fixed

## Design notes

- **Employer cells.** Employers are grouped as SOC major group × exposure quintile (71 cells with 500
  workers), so each cell has enough workers for one decision per quarter.
- **AI capability** in a cell follows a logistic path over the 13 quarters, scaled by the cell's exposure
  percentile from the chosen source (`exposure_source`).
- **Main measure.** DiD(t) = [young Q5 − young Q1] − [older Q5 − older Q1] on the employment rate, reported as
  the change from 2022Q4 to the 2025 average (`labor_sim/sim/compare.py`). Young = 22–25, as in Brynjolfsson
  et al. (2025).
- **Invalid LLM answers** are retried (`max_retries`); if still invalid, the rule decision is used and the
  record is flagged `valid: false`, so the invalid-answer rate can be reported.
- Every run writes one JSON per quarter plus `metrics.csv` and `cells.csv`.

## Known issues

Found in a code review on 29 Nov 2026 and fixed in the code; the saved LLM runs predate two of the fixes.

- **Young-group boundary.** Simulated ages are fractional, and the old test `age <= 25` counted a 25.5-year-old
  as 26+. The group is now `22 <= age < 26` everywhere (`is_young`). The 15 saved LLM runs (Nov 2026) used the old
  test, so their young group is ages 22–25.0, about 40 of 500 workers instead of about 51. Workers aged 25.0 to 26 therefore sit
  in the older group. For the rule model this changes the gap by 1.3 points (see below), inside its interval; for
  the LLM runs the effect was not measured. The rule baseline run with
  the same old test reproduces the reported values exactly (+16.2 Anthropic, 200 seeds), so LLM and rule runs are
  compared on the same definition; with the corrected test the rule baseline gives +14.9. Employment levels are not
  affected. A re-run (about 9 h on an L4) would give the full young group and the hiring funnel below.
- **One occupation grouping.** The simulation and the CPS targets now take their exposure quintiles from the same
  SOC-level table (`labor_sim/data/groups.py`; ties ranked by SOC code, so file order does not matter). A Census
  code takes the quintile holding most of its employment; `ipums_targets_<measure>_unanimous.csv` keeps only codes
  whose occupations all sit in one quintile. The quintiles of the saved LLM runs are unchanged.
- **CPS level.** The pooled employment rate now divides summed survey weights (`emp_w / pop_w`) instead of
  weighting group rates by respondent counts. The level moved by less than 0.1 point (0.9642 to 0.9578).
- **Hiring funnel.** `cells.csv` now has, per cell and quarter: `unemployed`, `u_search`, `u_upskill`,
  `u_switch_occupation`, `switched_in`, `pool` (candidates when matching ran) and `filled`. The saved LLM runs do
  not have these columns, so why planned hires stay unfilled in them (for example Mistral-instruct, about 600
  planned and 21 filled) is inferred, not measured.

## Layout

```
config/              default.yaml (all parameters), local.yaml (your overrides, not committed)
scripts/             download, build, run_survey, run_simulation, compare_simulation, run_baselines, reports
labor_sim/data/      occupation merge, validation targets, Indeed sector map
labor_sim/llm/       Ollama client, mock client, answer parsing
labor_sim/survey/    personas, questions, prompts, runner, metrics
labor_sim/sim/       agents, policies (rule and LLM), engine, comparison measures
labor_sim/baselines/ Random Forest
api/                 FastAPI app and schemas
notebooks/           Colab setup and the full runs
tests/               pytest
```

## Licence

Code: MIT (see `LICENSE`). The datasets keep their own licences (table above).
