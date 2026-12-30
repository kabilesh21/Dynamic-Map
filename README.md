# OceanEmbed

**Subsurface ocean temperature reconstruction from satellite surface observations using deep learning.**

Smart India Hackathon 2026, Problem Statement 26066

---

## 1. Overview

The ocean below the surface cannot be observed from space. Satellites measure only the top few metres, while ship surveys and Argo floats give accurate but sparse subsurface readings. OceanEmbed bridges this gap.

Given seven satellite-derived surface variables on a small 5 × 5 grid patch, OceanEmbed predicts the **temperature profile at 15 depths from 0 m down to 1000 m**. It also produces a compact 64-dimensional **ocean embedding**, a learned numerical summary of the local upper-ocean state that can be reused for other tasks.

| Item | Detail |
|---|---|
| Study region | Bay of Bengal (5°N–25°N, 80°E–100°E) |
| Period | 1 January – 31 December 2024 (366 days) |
| Grid | 0.25° × 0.25°, daily |
| Model | CNN encoder → 64-D embedding → MLP profile decoder (120,655 parameters) |
| Training target | GLORYS12V1 reanalysis potential temperature (`thetao`) |
| Independent validation | In-situ Argo float profiles (852 QC'd profiles, 672 collocated) |

---

## 2. Key Features

- **Automated data acquisition** from five public providers, with retry logic, a download manifest and a safe test mode.
- **Reproducible preprocessing**: regridding to a common 0.25° grid, vertical interpolation to 15 depths, pure-ocean (Strategy A) 5 × 5 patch extraction and train-only channel standardisation.
- **Leakage-free splits by date**: train (Jan–Aug), validation (Sep–Oct) and test (Nov–Dec) 2024.
- **Compact CNN model** with a built-in climatological baseline for honest comparison.
- **Independent Argo validation**, using dynamic lookup across all 852 QC'd profiles (with raw GPS and 0.25° grid coordinates preserved separately for auditability), so results are checked against real observations and not only against the reanalysis used for training.
- **Interactive web dashboard** (FastAPI and a JavaScript front end) with a Leaflet map, 5 × 5 surface mini-heatmaps, depth-profile charts, a 15-depth numerical comparison table and Argo collocation.
- **Six-month future forecast prototype (2025 H1)**: a clearly separated demonstration mode that runs the frozen OceanEmbed model on simulated 2025 H1 surface fields (`2025-01-01` to `2025-06-30`) — explicitly labelled as prototype/mock data, not a scientifically validated forecast.

---

## 3. Data Sources

| Variable | Dataset | Provider | Login |
|---|---|---|---|
| `sst` | NOAA OISST v2.1 (AVHRR-only) | NOAA PSL / NCEI | None |
| `sss` | SMAP RSS L3 SSS, 8-day running mean (V6) | NASA PO.DAAC | Earthdata |
| `sla` | DUACS gridded sea level anomaly (`SEALEVEL_GLO_PHY_L4_MY_008_047`) | Copernicus Marine | Copernicus |
| `current_u`, `current_v` | OSCAR surface currents v2.0 | NASA PO.DAAC | Earthdata |
| `wind_u`, `wind_v` | CCMP 10 m winds L4 v3.1 | NASA PO.DAAC / RSS | Earthdata |
| `thetao` (target) | GLORYS12V1 (`GLOBAL_MULTIYEAR_PHY_001_030`) | Copernicus Marine | Copernicus |
| Validation | Argo float profiles | Coriolis / Ifremer (ERDDAP) | None |

Full access verification is in [`docs/DATA_ACCESS_FINAL.md`](docs/DATA_ACCESS_FINAL.md) and [`docs/DATA_ACCESS_VERIFICATION.md`](docs/DATA_ACCESS_VERIFICATION.md).

---

## 4. Model Architecture

```text
Input  [B, 7, 5, 5]   standardised surface variables on a 5 × 5 patch
   │
   ├─ Conv 3×3 (7 → 32)  + BatchNorm + ReLU     5×5
   ├─ Conv 3×3 (32 → 64) + BatchNorm + ReLU     3×3
   ├─ Conv 3×3 (64 → 128) + BatchNorm + ReLU    1×1
   │
   ├─ Linear 128 → 64 + ReLU + Dropout          ← Ocean embedding (64-D)
   │
   └─ MLP decoder 64 → 128 → 64 → 15
Output [B, 15]        temperature in °C at 0, 5, 10, 20, 30, 50, 75, 100,
                      125, 150, 200, 300, 500, 700 and 1000 m
```

Training uses AdamW (learning rate 1e-3, weight decay 1e-4), a reduce-on-plateau scheduler, early stopping and a fixed random seed of 42. The best checkpoint (`checkpoints/oceanembed_best.pt`, epoch 5, 120,655 trainable parameters) is included in the repository.

---

## 5. Results

### Validation set (Sep–Oct 2024, 92,240 samples)

| Metric | OceanEmbed | Climatological baseline |
|---|---|---|
| RMSE (°C) | **0.883** | 1.181 |
| MAE (°C) | 0.595 | — |
| Improvement over baseline | **25.3 %** | — |

### Held-out test set (Nov–Dec 2024, 65,643 samples)

| Metric | OceanEmbed | Climatological baseline |
|---|---|---|
| RMSE (°C) | **0.975** | 1.445 |
| MAE (°C) | 0.665 | — |
| Improvement over baseline | **32.5 %** | — |

### Independent Argo validation (672 matched profiles from 30 floats)

| Metric | OceanEmbed | Climatological baseline |
|---|---|---|
| RMSE (°C) | **0.846** | 1.328 |
| MAE (°C) | 0.545 | — |
| Improvement over baseline | **36.3 %** | — |
| Bias (°C) | −0.007 | — |

### Where the model works well and where it does not

- **Strongest in the thermocline (50–150 m)**: about 26–40 % lower error than the baseline on the test set (and 28–36 % against Argo), where surface signals such as sea level anomaly carry the most information.
- **Weaker at 30 m and below 300 m**: on the test set the model does not beat the baseline at 30 m or at 300–1000 m. Deep-ocean temperature varies little, so a constant climatological mean is hard to beat from surface data alone.
- **Pooled R² (0.986 test / 0.990 Argo) is inflated** by the large temperature difference between depths. Per-depth R² is much lower near the surface and at depth and should be used when judging skill.
- The saved model comes from epoch 5; validation error stopped improving after that while training loss kept falling, which indicates overfitting.

Detailed metrics are in `checkpoints/test_evaluation.json`, `checkpoints/argo_validation.json` and `checkpoints/validation_analysis.json`. Full project write-ups are in [`reports/OceanEmbed_Project_Submission_Report.md`](reports/OceanEmbed_Project_Submission_Report.md), [`reports/full_system_audit.md`](reports/full_system_audit.md) and [`reports/future_forecast_prototype.md`](reports/future_forecast_prototype.md).

---

## 6. Repository Structure

```text
Dynamic-Map/
├── config/
│   └── dataset_config.yaml        Single source of truth for data and training settings
├── data/
│   ├── raw/                       Downloaded source data (not tracked in Git)
│   ├── processed/                 Normalisation stats, reports, Argo profiles, sample index
│   └── mock_forecast/             Isolated 2023/2025 H1 prototype mock forecast files
├── scripts/
│   ├── download/                  One downloader per data source, plus download_all.py
│   ├── preprocess/                Preprocessing pipeline, Argo rounding and verification scripts
│   ├── train/                     train.py, resume_train.py, evaluate.py
│   ├── evaluation/                Test evaluation, Argo validation and prototype test suites
│   └── inspect/                   GLORYS inspection utility
├── src/
│   ├── data/                      Dataset, DataLoader and preprocessing modules
│   └── models/                    OceanEmbed CNN and climatological baseline
├── dashboard/
│   ├── server.py                  FastAPI backend and REST API
│   ├── engine.py                  Model inference engine and dynamic Argo collocation
│   ├── forecast_engine.py         Prototype 2025 H1 forecasting engine (mock surface inputs)
│   ├── app.py                     Optional Streamlit companion
│   └── static/                    Web front end (HTML, CSS, JavaScript, favicon, vendored libs)
├── checkpoints/                   Trained weights and evaluation reports (JSON/Markdown)
├── docs/                          Data access documentation, requirements and project plan
├── reports/                       Submission report, full system audit and forecast prototype docs
├── run_dashboard.py               One-command dashboard launcher
├── run.bat / run_project.{bat,ps1} Windows quick-launch scripts
├── requirements.txt
└── .env.example
```

---

## 7. Getting Started

### Prerequisites

- Python 3.10 or newer
- Free accounts at [Copernicus Marine](https://marine.copernicus.eu/) and [NASA Earthdata](https://urs.earthdata.nasa.gov/) (only needed to download raw data)
- Roughly 10 GB of free disk space for raw data

### Installation

```bash
git clone https://github.com/kabilesh21/Dynamic-Map.git
cd Dynamic-Map

python -m venv .venv
# Windows:      .venv\Scripts\activate
# Linux/macOS:  source .venv/bin/activate

pip install -r requirements.txt
```

### Credentials

```bash
cp .env.example .env
# then fill in your Copernicus Marine and NASA Earthdata credentials
```

The `.env` file is excluded from Git and must never be committed.

### Running the pipeline

```bash
# 1. Download a small 3-day sample first to verify access
python scripts/download/download_all.py --test

# 2. Download the full 2024 period
python scripts/download/download_all.py --full

# 3. Preprocess (regrid, patch extraction, normalisation, train/val/test files)
python scripts/preprocess/run_preprocessing.py
python scripts/preprocess/verify_preprocessing.py

# 4. Train (optional, a trained checkpoint is already included)
python scripts/train/train.py

# 5. Evaluate
python scripts/evaluation/evaluate_test.py
python scripts/evaluation/validate_argo.py
```

### Running the dashboard

```bash
python run_dashboard.py
```

The dashboard opens at `http://127.0.0.1:8000` (override host/port with `OCEANEMBED_HOST` and `OCEANEMBED_PORT`). On Windows, you can also run `run.bat` or `run_project.ps1`.

> **Note:** the large NetCDF files (`data/processed/oceanembed_{train,val,test}.nc` and `data/mock_forecast/*.nc`) are not stored in Git because of their size. Run the download and preprocessing steps above to generate them before using the live prediction feature.

An optional Streamlit companion is available with `streamlit run dashboard/app.py`.

### Verification tests

```bash
python scripts/evaluation/verify_argo_rounding.py
python -m pytest scripts/evaluation/test_forecast_prototype.py scripts/evaluation/test_prototype.py -v
```

### API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/health` | Service and model status |
| POST | `/api/predict` | Predict a 15-depth profile for a latitude, longitude and 2024 date |
| GET | `/api/predict-get` | Query-parameter variant of `/api/predict` |
| GET | `/api/demo-locations` | Preset example 2024 locations |
| POST | `/api/forecast` | Prototype 2025 H1 forecast (uses mock surface inputs) |
| GET | `/api/forecast-get` | Query-parameter variant of `/api/forecast` |
| GET | `/api/forecast-demo-locations` | Preset example 2025 H1 forecast locations |
| GET | `/api/data-catalog` | Description of input data sources |
| GET | `/api/model-specs` | Model architecture details |
| GET | `/api/validation-summary` | Sep–Oct 2024 validation metrics |
| GET | `/api/test-evaluation` | Held-out test-set metrics |
| GET | `/api/validation-argo` | Independent Argo validation metrics |

---

## 8. Limitations

- Covers only the Bay of Bengal and only the year 2024. Performance outside this region and period is untested.
- Uses a single trained model with one random seed, so no uncertainty estimates are provided.
- Only locations with sea depth of at least 1000 m are used (complete-case strategy), so coastal and shelf areas are excluded.
- Surface data cannot fully determine deep-ocean temperature; skill below 300 m is limited.
- The 2025 H1 future forecast mode uses synthetic/mock surface boundary fields and mock Argo profiles purely for prototype demonstration, not as a real scientific forecast.

---

## 9. Data Licence and Attribution

This repository contains code and derived products only. Source datasets remain the property of their providers and are used under their respective licences:

- Contains E.U. Copernicus Marine Service information (GLORYS12V1, DUACS).
- NOAA OISST v2.1 courtesy of NOAA PSL / NCEI.
- SMAP, OSCAR and CCMP products courtesy of NASA PO.DAAC and Remote Sensing Systems.
- Argo data are collected and made freely available by the International Argo Program and distributed by Coriolis / Ifremer.

---

## 10. Contributing and Contact

Issues and pull requests are welcome. Please open an issue to discuss significant changes first.

**Maintainer:** [kabilesh21](https://github.com/kabilesh21) (based on the OceanEmbed codebase by [KaviBharathi643](https://github.com/KaviBharathi643))

**Team:** [add team member names]
