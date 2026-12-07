# OceanEmbed: Project Plan

| | |
|---|---|
| **Project** | OceanEmbed, Subsurface Ocean Temperature Reconstruction |
| **Context** | Smart India Hackathon 2026, Problem Statement 26066 |
| **Plan horizon** | 20 working days, one meaningful commit per day |
| **Date prepared** | 7 December 2026 |
| **Related documents** | [README.md](../README.md), [REQUIREMENTS.md](REQUIREMENTS.md) |

---

## 1. Purpose of this plan

This plan explains how the OceanEmbed project is organised, what has already been built, what still needs to be done, and how the remaining work is scheduled over 20 days.

The core pipeline (download, preprocessing, model, evaluation and dashboard) is already implemented. The plan therefore focuses on four things: **documenting** the work properly, **testing** it, **improving** the model where the results show weaknesses, and **packaging** it as a professional, reproducible repository.

---

## 2. Current status (baseline)

### 2.1 Completed

| Area | Status | Evidence in repository |
|---|---|---|
| Data access verification | Done | `docs/DATA_ACCESS_FINAL.md`, `docs/DATA_ACCESS_VERIFICATION.md` |
| Downloaders for 7 sources | Done | `scripts/download/` |
| Preprocessing pipeline | Done (618,633 samples) | `src/data/preprocessing.py`, `scripts/preprocess/` |
| CNN model and baseline | Done (about 120K parameters) | `src/models/` |
| Training with early stopping | Done | `scripts/train/`, `checkpoints/training_history.json` |
| Test-set evaluation | Done | `checkpoints/test_evaluation.json` |
| Independent Argo validation | Done (672 matched profiles) | `checkpoints/argo_validation.json` |
| Web dashboard and REST API | Done | `dashboard/`, `run_dashboard.py` |

### 2.2 Headline results
- Test RMSE **0.975 °C** against a baseline of 1.445 °C (32.5 % better).
- Argo RMSE **0.846 °C** against a baseline of 1.328 °C (36.3 % better).

### 2.3 Issues found during repository review

| # | Issue | Impact | Planned fix |
|---|---|---|---|
| 1 | Old README describes Streamlit as the main dashboard and lists folders that do not exist (`harmonized/`, `training/`); it also says the time window ends 2024-03-31 and links to a local `file:///e:/...` path | Misleading for new users | Replaced by the new README (Day 1) |
| 2 | `requirements.txt` lacks `fastapi`, `uvicorn` and `pydantic`, which the dashboard needs | `run_dashboard.py` fails on a clean install | Add the three packages (Day 1) |
| 3 | Processed `.nc` files are git-ignored, so live predictions fail on a fresh clone until the pipeline is run | Confusing first run | Documented in README; optional sample data (Days 4, 19) |
| 4 | `src/evaluation/` and several script folders contain only placeholder files | Looks unfinished | Fill with real code or remove (Days 2, 10) |
| 5 | No automated tests, licence file or CI | Weak reproducibility signal | Days 2, 7, 8, 9 |
| 6 | Validation error stops improving after epoch 5 while training loss keeps falling | Overfitting | Experiments on Days 12–14 |
| 7 | Model does not beat the baseline at 30 m and at 300–1000 m on the test set | Limits scientific claim | Analysis and experiments on Days 11, 13, 14 |
| 8 | Pooled R² (0.986) overstates skill because depths differ widely in temperature | Risk of over-claiming | Per-depth reporting (Days 10, 11) |
| 9 | `sample_metadata.csv` is about 29 MB | Close to GitHub's size warning | Monitor; consider Git LFS (Day 19) |

---

## 3. Objectives

1. Make the repository understandable and runnable by a stranger within 30 minutes.
2. Prove correctness with automated tests and continuous integration.
3. Present results clearly and honestly, including weaknesses.
4. Attempt at least two evidence-based model improvements.
5. Publish a tagged, documented release (v1.0.0).

---

## 4. Approach and methodology

### 4.1 Work phases

| Phase | Days | Goal |
|---|---|---|
| A. Foundation | 1–4 | Professional documentation and repository hygiene |
| B. Understanding | 5–6 | Explore processed data and Argo observations |
| C. Quality assurance | 7–9 | Unit tests and continuous integration |
| D. Results and analysis | 10–12 | Figures, results report, training diagnosis |
| E. Improvement | 13–15 | Regularisation, loss design, embedding analysis |
| F. Presentation | 16–17 | Dashboard documentation and small enhancements |
| G. Release | 18–20 | Code quality, reproducibility, final release |

### 4.2 Technical approach (pipeline)

```
Raw data (7 sources)
      │  scripts/download/
      ▼
Harmonisation to 0.25° grid, daily
      │  src/data/preprocessing.py
      ▼
5×5 patches + standardisation + chronological split
      │  scripts/preprocess/run_preprocessing.py
      ▼
CNN encoder → 64-D embedding → 15-depth decoder
      │  scripts/train/train.py
      ▼
Evaluation: test set + independent Argo validation
      │  scripts/evaluation/
      ▼
FastAPI backend + web dashboard
         dashboard/, run_dashboard.py
```

### 4.3 Evaluation strategy
- Compare every model against the depth-wise climatological baseline.
- Report RMSE, MAE, bias, Pearson r and R² per depth, never only pooled.
- Keep Argo data strictly for validation, never for training or tuning.
- Fix random seeds; for new experiments, repeat with at least three seeds where time allows.

---

## 5. 20-day schedule

Each day produces one reviewable change and one commit. Days that depend on regenerated data are marked **(needs data)**; run the download and preprocessing steps once locally before Day 13.

| Day | Task | Files to add or change | Suggested commit message |
|---|---|---|---|
| **1** | Requirements, planning and README. Add missing web dependencies. | `README.md`, `docs/REQUIREMENTS.md`, `docs/PROJECT_PLAN.md`, `requirements.txt` | `docs: add README, requirements specification and project plan` |
| 2 | Repository hygiene: add licence, review `.gitignore`, remove or fill empty placeholder folders, add data attribution file. | `LICENSE`, `DATA_ATTRIBUTION.md`, `.gitignore` | `chore: add licence, attribution and clean placeholders` |
| 3 | Architecture documentation with pipeline and model diagrams (Mermaid). | `docs/ARCHITECTURE.md` | `docs: add architecture overview and diagrams` |
| 4 | Data dictionary: every variable, unit, grid, depth level and output file explained. | `docs/DATA_DICTIONARY.md` | `docs: add data dictionary` |
| 5 | Exploration notebook for processed data: normalisation statistics, sample counts per day and split. | `notebooks/01_data_exploration.ipynb` | `feat: add processed-data exploration notebook` |
| 6 | Argo exploration notebook: float tracks, profile counts, temperature–depth curves. | `notebooks/02_argo_exploration.ipynb` | `feat: add Argo profile exploration notebook` |
| 7 | Unit tests for the model and baseline: output shapes, embedding size, parameter count, baseline metrics. | `tests/test_models.py` | `test: add model and baseline unit tests` |
| 8 | Unit tests for data code: target-grid construction, dataset constants, normalisation round trip. | `tests/test_data.py` | `test: add preprocessing and dataset tests` |
| 9 | Continuous integration with GitHub Actions: install, lint, run tests. Add a status badge to the README. | `.github/workflows/ci.yml`, `README.md` | `ci: add lint and test workflow` |
| 10 | Results plotting script: per-depth RMSE for model vs baseline, Argo comparison, saved to `docs/figures/`. | `scripts/evaluation/plot_results.py`, `docs/figures/*.png` | `feat: add results plotting script and figures` |
| 11 | Results report with tables, figures and honest discussion of strengths and weaknesses. | `docs/RESULTS.md` | `docs: add results and error analysis` |
| 12 | Training diagnosis: plot loss and RMSE curves, document the epoch-5 overfitting point. | `scripts/evaluation/plot_training.py`, `docs/figures/training_curves.png` | `feat: add training curve analysis` |
| 13 | **(needs data)** Experiment 1: stronger regularisation (higher weight decay and dropout, lower learning rate). Add options to the config. Record results. | `config/dataset_config.yaml`, `scripts/train/train.py`, `docs/EXPERIMENTS.md` | `feat: add regularisation experiment and results` |
| 14 | **(needs data)** Experiment 2: depth-weighted loss to improve 30 m and deep-ocean skill. Compare with the baseline per depth. | `scripts/train/train.py`, `docs/EXPERIMENTS.md` | `feat: add depth-weighted loss experiment` |
| 15 | **(needs data)** Embedding analysis: extract 64-D embeddings, reduce with PCA, colour by latitude and thermocline depth. | `notebooks/03_embedding_analysis.ipynb` | `feat: add embedding analysis notebook` |
| 16 | Dashboard user guide with screenshots and API usage examples. | `docs/DASHBOARD.md`, `docs/figures/dashboard_*.png` | `docs: add dashboard guide and screenshots` |
| 17 | Small dashboard or API enhancement, for example CSV export of a predicted profile, plus tests for the new endpoint. | `dashboard/server.py`, `dashboard/static/app.js`, `tests/test_api.py` | `feat: add profile CSV export endpoint` |
| 18 | Code quality pass: docstrings, type hints, remove duplicated code, add a Makefile for common commands. | `src/`, `scripts/`, `Makefile` | `refactor: improve docstrings, typing and add Makefile` |
| 19 | Reproducibility: tested clean-install instructions, optional Dockerfile, decision on Git LFS for large files. | `Dockerfile`, `docs/REPRODUCIBILITY.md` | `build: add Dockerfile and reproducibility guide` |
| **20** | Release: changelog, final README polish, repository description and topics, tag `v1.0.0` and publish a GitHub release. | `CHANGELOG.md`, `README.md` | `release: v1.0.0` |

### 5.1 If a day is missed
Combine the missed task with the next day, or move to the nearest lighter task. Days 5–6, 10–12 and 16 are the most flexible.

### 5.2 If time runs short
Priority order (highest first): Days 1, 7–9, 10–11, 20, then the rest. Experiments on Days 13–15 are optional extensions and can be dropped without affecting the release.

---

## 6. Git and collaboration workflow

- **Branching:** work on short-lived branches such as `docs/day-01` or `feat/depth-weighted-loss`, then merge into `main`.
- **Commits:** small, focused and written in the imperative mood using the prefixes `docs:`, `feat:`, `fix:`, `test:`, `ci:`, `refactor:`, `chore:`, `build:` and `release:`.
- **Never commit:** `.env`, raw data, `.nc` files, virtual environments or credentials.
- **Large files:** keep individual files well under GitHub's 100 MB hard limit; avoid adding anything above 50 MB.
- **Daily routine:** pull, work, run tests, commit, push.

Day 1 commands:

```bash
git clone https://github.com/KaviBharathi643/oceanembed.git
cd oceanembed
mkdir -p docs

# copy README.md to the repository root (replace the old one)
# copy REQUIREMENTS.md and PROJECT_PLAN.md into docs/

# add these three lines to requirements.txt under "Visualization & Dashboard":
#   fastapi>=0.100.0
#   uvicorn>=0.23.0
#   pydantic>=2.0.0

git add README.md docs/REQUIREMENTS.md docs/PROJECT_PLAN.md requirements.txt
git commit -m "docs: add README, requirements specification and project plan"
git push origin main
```

---

## 7. Quality gates

A change is merged only when:

1. The code runs without errors on a clean environment.
2. Existing tests pass (from Day 9, CI enforces this).
3. New behaviour has a test or a documented manual check.
4. Documentation is updated where behaviour changed.
5. No secrets, raw data or oversized files are included.

---

## 8. Roles and responsibilities

| Role | Responsibility |
|---|---|
| Repository maintainer | Merging, releases, repository settings |
| Developer(s) | Implementing daily tasks, writing tests |
| Reviewer | Checking quality gates before merge |

*Add team member names against each role.*

---

## 9. Risks and contingencies

| Risk | Impact | Contingency |
|---|---|---|
| Data cannot be regenerated (provider outage, lost credentials) | Days 13–15 blocked | Do the documentation, test and release days first; run experiments later or skip them |
| Experiments show no improvement | Wasted effort | Record results anyway in `EXPERIMENTS.md`; a documented negative result still has value |
| Missed days | Plan slips | Merge tasks as in section 5.1 |
| Repository size growth | Slow clones, push failures | Keep large files out of Git; consider Git LFS |
| Over-claiming results | Credibility loss | Always show per-depth metrics and limitations |

---

## 10. Deliverables

By Day 20 the repository will contain:

- Complete documentation: README, requirements, plan, architecture, data dictionary, results, experiments, dashboard guide, reproducibility guide.
- Automated tests and a passing CI workflow.
- Result figures and three analysis notebooks.
- At least two documented model experiments.
- A tagged `v1.0.0` release.

---

## 11. Success measures

| Measure | Target |
|---|---|
| New user can run the dashboard from the README | Under 30 minutes after data generation |
| Automated tests | Passing in CI on every push |
| Documentation coverage | Every folder explained in the docs |
| Experiments | Two or more recorded with per-depth comparison |
| Release | `v1.0.0` published |
