# OceanEmbed: Satellite Embedding-Based Subsurface Temperature Reconstruction for the Bay of Bengal

**Comprehensive Technical Project Report for Submission**

| Field | Details |
| :--- | :--- |
| **Project Title** | **OceanEmbed** — Satellite Embedding-Based Subsurface Temperature Reconstruction |
| **Problem Statement** | Smart India Hackathon (SIH) 2026 — Problem Statement **26066** |
| **Domain (Proof-of-Concept)** | Bay of Bengal (`5.0°N – 25.0°N`, `80.0°E – 100.0°E`) |
| **Full Configured Domain** | North Indian Ocean (`5.0°N – 30.0°N`, `45.0°E – 105.0°E`) |
| **Observation Period** | Full Year 2024 (`2024-01-01` to `2024-12-31`, 366 daily slices) |
| **Spatial / Temporal Grid** | `0.25° × 0.25°` (`81 × 81` grid), Daily |
| **Vertical Output Resolution** | 15 standard depths (`0, 5, 10, 20, 30, 50, 75, 100, 125, 150, 200, 300, 500, 700, 1000 m`) |
| **Core Model** | Compact 2D CNN Encoder → 64-D Ocean Embedding → MLP Profile Decoder (**120,655 trainable parameters**) |
| **Best Model Checkpoint** | `checkpoints/oceanembed_best.pt` (Epoch 5, Seed 42, 1,485,072 bytes) |
| **Prototype Extension** | Six-Month Future Subsurface Temperature Forecasting — Prototype (`2025-01-01` to `2025-06-30`, mock/demo layer) |
| **Delivery Format** | Full-stack FastAPI + interactive Leaflet/Chart.js web dashboard (`http://127.0.0.1:8000`) |

---

## Table of Contents

1. [Abstract & Executive Summary](#1-abstract--executive-summary)
2. [Problem Statement, Motivation & Scientific Context](#2-problem-statement-motivation--scientific-context)
3. [Project Objectives & Scope](#3-project-objectives--scope)
4. [System Architecture & End-to-End Pipeline](#4-system-architecture--end-to-end-pipeline)
5. [Data Sources, Harmonization & Preprocessing](#5-data-sources-harmonization--preprocessing)
6. [Temporal Splitting & Data Leakage Prevention](#6-temporal-splitting--data-leakage-prevention)
7. [Model Architecture & Representation Learning](#7-model-architecture--representation-learning)
8. [Training Methodology & Convergence Analysis](#8-training-methodology--convergence-analysis)
9. [Quantitative Evaluation & Results](#9-quantitative-evaluation--results)
   - 9.1 [Validation Set Evaluation (Sep–Oct 2024)](#91-validation-set-evaluation-sepoct-2024)
   - 9.2 [Held-Out Test Set Evaluation (Nov–Dec 2024)](#92-held-out-test-set-evaluation-novdec-2024)
   - 9.3 [Independent In-Situ Argo Observational Validation](#93-independent-in-situ-argo-observational-validation)
   - 9.4 [Cross-Dataset Performance Summary & Physical Regime Analysis](#94-cross-dataset-performance-summary--physical-regime-analysis)
10. [Web Application, API Architecture & User Interface](#10-web-application-api-architecture--user-interface)
11. [Innovation Extension: Six-Month Future Forecasting Prototype](#11-innovation-extension-six-month-future-forecasting-prototype)
12. [Verification, Automated Testing & System Audit Remediation](#12-verification-automated-testing--system-audit-remediation)
13. [Technology Stack & Repository Structure](#13-technology-stack--repository-structure)
14. [Limitations, Scientific Caveats & Honesty Statement](#14-limitations-scientific-caveats--honesty-statement)
15. [Future Work & Operational Deployment Roadmap](#15-future-work--operational-deployment-roadmap)
16. [Conclusion](#16-conclusion)
17. [Appendix A: Verified Coordinates for Argo Validation Testing](#appendix-a-verified-coordinates-for-argo-validation-testing)
18. [Appendix B: Running the Project Locally](#appendix-b-running-the-project-locally)

---

## 1. Abstract & Executive Summary

Subsurface ocean temperature structure controls upper-ocean heat content, tropical cyclone intensification, monsoon dynamics, marine ecosystems, acoustic propagation, and fishery habitats. Yet direct in-situ measurements of the subsurface water column—such as autonomous **Argo profiling floats**—remain spatially and temporally sparse compared to daily, basin-wide **satellite sea-surface observations**.

**OceanEmbed** addresses SIH 2026 Problem Statement **26066** by developing a lightweight, scientifically audited deep learning framework that learns a compact **64-dimensional Ocean Embedding** from a `5×5` spatial neighborhood (`~125 km × 125 km`) of **seven co-located satellite surface variables** (`sst`, `sss`, `sla`, `current_u`, `current_v`, `wind_u`, `wind_v`) and jointly reconstructs the subsurface temperature profile across **15 standard depths from 0 m to 1,000 m**.

Trained exclusively on **January–August 2024** data (`460,750` pure-ocean samples) using **GLORYS12V1** ocean reanalysis (`thetao`) as the dense training reference and **never** exposing Argo float observations to training, normalization, or checkpoint selection, the final **120,655-parameter** CNN model (`checkpoints/oceanembed_best.pt`, Epoch 5, Seed 42) achieves:

| Evaluation Split / Source | Samples / Comparisons | OceanEmbed RMSE (°C) | Climatological Baseline RMSE (°C) | Error Reduction vs. Baseline | MAE (°C) | Bias (°C) | Pearson *R* | *R²* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Validation** (Sep–Oct 2024, GLORYS) | 92,240 profiles | **0.8827** | 1.1812 | **+25.27%** | 0.5948 | -0.2473 | — *(per-depth)* | — *(per-depth)* |
| **Held-Out Test** (Nov–Dec 2024, GLORYS) | 65,643 profiles (984,645 pts) | **0.9753** | 1.4451 | **+32.51%** | 0.6653 | -0.3809 | **0.9943** | **0.9865** |
| **Independent Argo Validation** (Full 2024, In-Situ) | 672 collocated profiles (9,983 pts) | **0.8464** | 1.3283 | **+36.28%** | 0.5453 | -0.0065 | **0.9950** | **0.9900** |

The model delivers the strongest skill where ocean variability is highest—the **upper thermocline (50–150 m)**—cutting RMSE by **+26.32% to +40.14%** on the held-out test set and **+28.28% to +36.43%** against independent Argo floats, with Pearson *R* up to **0.8403** (test, 75 m) and **0.7852** (Argo, 100 m).

All functionality is served through a low-latency **FastAPI backend** (`~2.70 ms` pure PyTorch inference, `~6.30 ms` mean end-to-end API latency) paired with an interactive browser dashboard featuring Leaflet mapping, dynamic 852-profile Argo collocation, depth-wise comparison tables, and a clearly demarcated **Six-Month Future Forecasting Prototype** (`2025-01-01` to `2025-06-30`) illustrating how the frozen OceanEmbed model couples to future surface-state forecasts.

---

## 2. Problem Statement, Motivation & Scientific Context

### 2.1 The Subsurface Observability Gap
- **Surface Abundance:** Satellite constellations (infrared radiometers, L-band microwave radiometers, radar altimeters, scatterometers) measure sea-surface properties daily across nearly the entire ocean.
- **Subsurface Scarcity:** Autonomous Argo floats profile the upper 2,000 m typically once every ~10 days at asynchronous point locations. Across the entire Bay of Bengal POC domain in 2024, only **30 active Argo floats** produced **852 quality-controlled profiles** across **309 calendar dates**—orders of magnitude sparser than daily gridded satellite imagery.
- **Reanalysis Latency:** Physics-based ocean reanalysis products (e.g., GLORYS12V1) assimilate observations into numerical ocean models (NEMO), producing rich 4D fields, but they are computationally expensive and unavailable for instant point-and-click inference on arbitrary surface snapshots.

### 2.2 Why the Bay of Bengal?
The Bay of Bengal (`5°N–25°N, 80°E–100°E`) presents a scientifically challenging testbed for surface-to-subsurface reconstruction:
- **Extreme Freshwater Stratification:** Large river discharge (Ganges–Brahmaputra–Meghna) lowers northern Bay Sea Surface Salinity (SSS), forming strong **barrier layers** that decouple surface temperature from subsurface mixing and frequently produce **subsurface temperature inversions**.
- **Energetic Mesoscale Eddies:** Cyclonic (cold-core) and anticyclonic (warm-core) eddies, reflected in Sea Level Anomaly (SLA), vertically heave the thermocline by tens of meters over short spatial scales.
- **Monsoon Reversal:** Seasonal reversal of 10 m winds and the East India Coastal Current (EICC) drives pronounced intra-annual evolution from winter (Jan–Feb) through pre-monsoon warming (Mar–May), southwest monsoon (Jun–Sep), and post-monsoon/northeast monsoon (Oct–Dec).

### 2.3 Core Scientific Hypothesis
A local `5×5` spatial patch of multi-variable surface fields encodes dynamical signatures (horizontal thermal gradients, freshwater plume fronts, altimetric eddy structure, surface current shear, and wind forcing) sufficient to embed the local upper-ocean state into a **64-D latent representation** from which the vertical temperature profile (0–1,000 m) can be jointly reconstructed with strong skill over climatology.

---

## 3. Project Objectives & Scope

1. **Multi-Source Data Acquisition & Harmonization:** Acquire and standardize seven physical satellite/analysis surface input products, GLORYS12V1 subsurface training targets, and independent Coriolis/Ifremer Argo float observations across full-year 2024 over the Bay of Bengal.
2. **Leak-Free Spatiotemporal Preprocessing:** Implement a strict **Strategy A (complete-case pure-ocean)** `5×5` patch extraction pipeline with chronological Train / Validation / Test splits and training-only z-score normalization.
3. **Compact Representation Learning:** Design and train a lightweight CNN encoder–embedding–decoder (`OceanEmbedModel`) that produces an explicit **64-dimensional Ocean Embedding** and jointly predicts 15 depth levels.
4. **Rigorous Multi-Tier Evaluation:** Quantify performance against a fair depth-wise **Climatological Baseline** on:
   - Validation split (Sep–Oct 2024, GLORYS),
   - Held-out future Test split (Nov–Dec 2024, GLORYS), and
   - Strictly independent in-situ **Argo float profiles** (full year 2024).
5. **Interactive Judge-Facing Prototype:** Build a fast, browser-based working application supporting interactive map clicking, coordinate/date entry, live PyTorch inference, surface `5×5` visualization, vertical temperature curve & 15-depth numerical comparison table, and dynamic Argo collocation.
6. **Forward-Looking Prototype Extension:** Demonstrate how the frozen OceanEmbed model can serve as Stage 2 of a two-stage **Six-Month Future Subsurface Temperature Forecasting** pipeline (`2025 H1`), strictly separated from real 2024 scientific validation data.

---

## 4. System Architecture & End-to-End Pipeline

```mermaid
flowchart LR
    subgraph Sources["1. Multi-Source Data (2024)"]
        SAT["7 Surface Inputs<br/>SST, SSS, SLA,<br/>Current U/V, Wind U/V"]
        GLORYS["GLORYS12V1 (thetao)<br/>Training Target Only"]
        ARGO["Argo Floats (852 Profiles)<br/>Independent Validation Only"]
    end

    subgraph Prep["2. Harmonization & Preprocessing"]
        GRID["0.25° × 0.25° Daily Grid<br/>81 × 81, 366 Days"]
        PATCH["Strategy A Pure-Ocean<br/>5 × 5 Patch Extraction"]
        SPLIT["Chronological Split<br/>Train: Jan–Aug | Val: Sep–Oct | Test: Nov–Dec"]
        NORM["Train-Only Z-Score<br/>normalization.json"]
    end

    subgraph Model["3. OceanEmbed CNN (120,655 Params)"]
        ENC["3-Block Conv2D Encoder<br/>7×5×5 → 32×5×5 → 64×3×3 → 128×1×1"]
        EMB["64-D Ocean Embedding<br/>Linear 128→64, ReLU, Dropout"]
        DEC["Profile Decoder MLP<br/>64 → 128 → 64 → 15"]
    end

    subgraph App["4. FastAPI + Web Dashboard"]
        API["FastAPI Backend<br/>dashboard/server.py"]
        UI["Interactive Web UI<br/>Leaflet Map + Chart.js + 15-Depth Table"]
        FCAST["Prototype 2025 H1 Forecast Layer<br/>(Mock Surface Boundary Inputs)"]
    end

    SAT --> GRID --> PATCH --> SPLIT --> NORM --> ENC --> EMB --> DEC
    GLORYS --> GRID
    DEC --> API --> UI
    ARGO --> API
    FCAST -.-> ENC
```

### Live Inference Request Flow
When a user selects `(latitude, longitude, date)` in the dashboard:
1. Frontend validates input bounds and sends `POST /api/predict` (Historical 2024 mode) or `POST /api/forecast` (Prototype 2025 H1 mode).
2. Backend preserves the user's exact requested coordinates (`query.input_lat`, `query.input_lon`), snaps to the nearest `0.25°` pure-ocean model grid cell (fallback nearest ocean cell within 250 km if coastal), and verifies exact calendar date validity (no silent substitution).
3. Engine retrieves the standardized `[7, 5, 5]` patch from cached NetCDF tensors (`oceanembed_{split}.nc` or `forecast_surface_2025_h1_mock.nc`).
4. Frozen PyTorch model (`checkpoints/oceanembed_best.pt`) executes a single CPU forward pass, returning the 15-depth profile (°C) and 64-D embedding vector.
5. Engine computes oceanographic diagnostics (mixed layer depth, thermocline core depth, maximum vertical gradient, surface-to-1,000 m drop).
6. Engine dynamically searches the complete indexed Argo profile dataset (`data/processed/argo_profiles.json` for 2024; `data/mock_forecast/argo_2025_h1_validation_mock.json` for 2025 H1) for the nearest same-day profile, returning actual QC'd depth values (with `null` / `—` where unobserved; never extrapolated).
7. Frontend renders the map marker, 7 mini `5×5` surface canvases, Argo collocation banner, vertical profile chart, and 15-row numerical comparison table from the single API response.

---

## 5. Data Sources, Harmonization & Preprocessing

All acquisition parameters and paths are governed by a single source of truth: [`config/dataset_config.yaml`](../config/dataset_config.yaml).

### 5.1 Complete Multi-Source Data Catalog

| Variable | Product / Dataset ID | Provider | Native Spatial / Temporal Res. | Role in OceanEmbed | Raw Size (`data/raw/`) |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **`sst`** (Sea Surface Temperature, °C) | NOAA OISST v2.1 AVHRR-only (`noaa.oisst.v2.highres`) | NOAA PSL / NCEI | `0.25°`, Daily | Model Input (Ch. 0) | 2.9 MB (14 files) |
| **`sss`** (Sea Surface Salinity, PSU) | SMAP RSS L3 SSS SMI 8-day running mean V6 | NASA PO.DAAC / RSS | `0.25°`, 8-day running mean (daily files) | Model Input (Ch. 1) | 3.7 MB (14 files) |
| **`sla`** (Sea Level Anomaly, m) | `SEALEVEL_GLO_PHY_L4_MY_008_047` (DUACS) | Copernicus Marine (CMEMS) | `0.125°`, Daily | Model Input (Ch. 2) | 36.4 MB (14 files) |
| **`current_u`, `current_v`** (Surface Currents, m/s) | OSCAR Surface Currents Final v2.0 | NASA PO.DAAC | `0.25°`, Daily | Model Input (Ch. 3–4) | 10.8 MB (14 files) |
| **`wind_u`, `wind_v`** (10 m Winds, m/s) | CCMP 10 m Winds L4 v3.1 | NASA PO.DAAC / RSS | `0.25°`, 6-hourly *(aggregated to daily mean)* | Model Input (Ch. 5–6) | 57.4 MB (14 files) |
| **`thetao`** (Subsurface Temperature, °C) | `GLOBAL_MULTIYEAR_PHY_001_030` (GLORYS12V1) | Copernicus Marine (CMEMS) | `0.083°` (`1/12°`), Daily, 0–1,100 m | **Training Target** (15 depths) | 1,472.0 MB (14 files) |
| **In-situ `temp`, `pres`** (CTD Profiles) | `ArgoFloats` (ERDDAP) | Coriolis / Ifremer / GDAC | Asynchronous point profiles (~10-day cycle) | **Independent Validation Only** | 7.3 MB (14 files) |

> **Total Raw Data Volume:** ~1,600 MB across 7 subdirectories (98 files total, including monthly slices across 2024).

### 5.2 Preprocessing & Strategy A Pure-Ocean Selection
Implemented in `src/data/preprocessing.py` and executed via `scripts/preprocess/run_preprocessing.py` (execution time: **76.61 s**):
- **Target Horizontal Grid:** Uniform `0.25° × 0.25°` grid over `5.0°N–25.0°N, 80.0°E–100.0°E` (`81 × 81` cells; `5,929` max interior patch centers after excluding a 2-cell border).
- **Target Vertical Levels (15 depths):** `0, 5, 10, 20, 30, 50, 75, 100, 125, 150, 200, 300, 500, 700, 1000 m`.
- **Strategy A (Complete-Case Pure-Ocean):** A sample is retained **only** if all 7 surface input channels across all 25 cells of its `5×5` neighborhood **and** all 15 target depth levels (`0–1,000 m`, bathymetry `≥ 1,000 m`) are finite and valid. No artificial spatial padding or imputation is applied, ensuring land contamination never enters the CNN encoder.
- **Resulting Processed Dataset:** **618,633 total samples** across all **366 days** of leap year 2024 (`min = 209`, `max = 2,235`, `mean = 1,690.25` samples/day).
- **Tensor Shapes:** `X = [7, 5, 5]`, `y = [15]`.
- **Processed Artifacts (`data/processed/`):**
  - `oceanembed_train.nc` (315.1 MB)
  - `oceanembed_val.nc` (53.9 MB)
  - `oceanembed_test.nc` (38.7 MB)
  - `sample_metadata.csv` (29.4 MB)
  - `normalization.json` (1.0 KB)
  - `preprocessing_report.json` (2.4 KB)
  - `argo_profiles.json` (413.0 KB) & `argo_profiles_all_852.csv` (62.3 KB)

### 5.3 Channel Normalization Statistics (Computed on Training Split Only)
From [`data/processed/normalization.json`](../data/processed/normalization.json) (fitted exclusively on **Jan–Aug 2024**):

| Channel | Unit | Mean (`μ`) | Std Dev (`σ`) | Min | Max |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `sst` | °C | 29.3250 | 1.2085 | 23.8950 | 33.0725 |
| `sss` | PSU | 30.4968 | 1.6829 | 11.6806 | 33.7852 |
| `sla` | m | 0.1145 | 0.0990 | -0.2874 | 0.4672 |
| `current_u` | m/s | 0.0011 | 0.2639 | -1.3399 | 1.7079 |
| `current_v` | m/s | 0.0228 | 0.1992 | -1.1066 | 1.3005 |
| `wind_u` | m/s | 0.5085 | 4.5756 | -10.7334 | 15.4460 |
| `wind_v` | m/s | 1.4316 | 4.4525 | -9.4729 | 15.2469 |

### 5.4 Argo Processing, QC & Grid-Coordinate Audit Trail
Raw Argo NetCDF files (`data/raw/argo/`) remain **strictly unmodified**. Processing pipeline (`scripts/evaluation/validate_argo.py` and `scripts/preprocess/round_argo_coordinates.py`):
- **Raw Records:** 167,058 point observations from 30 unique floats across 2024 (`2024-01-01 04:17:58` to `2024-12-31 14:08:25`).
- **Quality Control Filter:** `temp_qc == '1' AND pres_qc == '1' AND pres >= 0 AND -2 < temp < 40`.
  - **Passed QC:** **163,821 / 167,058 (98.06%)** observations → **852 unique profiles** across **309 calendar dates**.
  - Raw temperature QC distribution: flag `'1'` = 163,821; `' '` = 2,123; `'4'` = 1,042; `'3'` = 72.
  - Raw pressure QC distribution: flag `'1'` = 165,522; `' '` = 1,532; `'4'` = 4.
- **Pressure-to-Depth Conversion:** UNESCO 1983 / Saunders polynomial formula with latitude-dependent gravity.
- **Vertical Interpolation:** 1D piecewise linear interpolation between adjacent QC'd levels; near-surface extension `T(0) = T(z_min)` applied only if `z_min ≤ 5.0 m`; **strictly zero deep extrapolation** beyond `z_max`.
- **Coordinate Grid Mapping (Audit Preserved):** Processed Argo coordinates are mapped to the nearest `0.25°` model grid cell using:
  `rounded_value = round(value / 0.25) × 0.25`
  Both raw physical coordinates (`raw_lat`, `raw_lon`) and grid coordinates (`grid_lat`, `grid_lon`) are preserved inside `argo_profiles.json` and `argo_profiles_all_852.csv`:
  - Raw latitude range: `5.0060°N – 18.1629°N` → Grid range: `5.00°N – 18.25°N`
  - Raw longitude range: `80.6333°E – 91.4167°E` → Grid range: `80.75°E – 91.50°E`
  - Physical raw-to-grid offset (all 852 profiles): Mean = **10.49 km**, Max = **18.62 km**
  - Physical raw-to-grid offset (672 collocated profiles): Mean = **10.44 km**, Max = **18.59 km**
  - Processed-grid-to-model-grid offset: **0.00 km** (by construction — never presented as physical float distance).
- Verified with `scripts/evaluation/verify_argo_rounding.py` (**12/12 audit criteria passed**).

---

## 6. Temporal Splitting & Data Leakage Prevention

Unlike random pixel splits (which suffer severe spatiotemporal autocorrelation leakage), OceanEmbed enforces a **strict chronological block split**:

| Split | Date Range | Calendar Days | Pure-Ocean Samples | Share of Dataset | Purpose |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Train** | `2024-01-01` – `2024-08-31` | 244 | **460,750** | 74.48% | Model weight training, normalization statistics, climatological baseline means |
| **Validation** | `2024-09-01` – `2024-10-31` | 61 | **92,240** | 14.91% | Early stopping, LR scheduling, best checkpoint selection |
| **Test** | `2024-11-01` – `2024-12-31` | 61 | **65,643** | 10.61% | One-shot held-out evaluation after model freeze |
| **Total** | `2024-01-01` – `2024-12-31` | **366** | **618,633** | **100.00%** | Leap year 2024 full coverage |

**Leakage Controls Verified:**
1. Normalization (`μ`, `σ`) fitted **only** on `oceanembed_train.nc`.
2. `ClimatologicalBaseline` depth means fitted **only** on `oceanembed_train.nc`.
3. Target variable `thetao` never enters any input channel.
4. No future dates leak backward across split boundaries.
5. **Argo observations** (`data/raw/argo/`) are completely excluded from training, normalization, hyperparameter tuning, and checkpoint selection (`independence_audit` in `checkpoints/argo_validation.json`: all 5 leakage checks = `false`).

---

## 7. Model Architecture & Representation Learning

Implemented in [`src/models/oceanembed.py`](../src/models/oceanembed.py) (`OceanEmbedModel`), the network uses three unpadded/padded `3×3` convolutions that naturally collapse the `5×5` spatial patch into a `1×1` vector—eliminating pooling loss—followed by a **64-D bottleneck embedding** and a joint **15-depth MLP decoder**.

### Layer-by-Layer Specification (Exact Parameter Counts)

| Stage | Layer / Operation | Output Shape | Trainable Params | Role |
| :--- | :--- | :---: | :---: | :--- |
| **Input** | Standardized `5×5` surface patch (7 channels) | `[B, 7, 5, 5]` | 0 | Multi-variable mesoscale surface context (`~125×125 km`) |
| **Encoder — Block 1** | `Conv2d(7→32, k=3, s=1, p=1)` + `BatchNorm2d(32)` + `ReLU` | `[B, 32, 5, 5]` | 2,048 + 64 = **2,112** | Cross-variable local spatial gradient filters |
| **Encoder — Block 2** | `Conv2d(32→64, k=3, s=1, p=0)` + `BatchNorm2d(64)` + `ReLU` | `[B, 64, 3, 3]` | 18,496 + 128 = **18,624** | Aggregates mesoscale eddy & front patterns |
| **Encoder — Block 3** | `Conv2d(64→128, k=3, s=1, p=0)` + `BatchNorm2d(128)` + `ReLU` | `[B, 128, 1, 1]` | 73,856 + 256 = **74,112** | Full `5×5` receptive-field collapse (`squeeze` → `[B, 128]`) |
| **Ocean Embedding** | `Linear(128→64)` + `ReLU` + `Dropout(0.1)` | `[B, 64]` | **8,256** | **Compact 64-D latent upper-ocean state vector** |
| **Decoder — FC1** | `Linear(64→128)` + `ReLU` + `Dropout(0.1)` | `[B, 128]` | **8,320** | Nonlinear expansion for depth coupling |
| **Decoder — FC2** | `Linear(128→64)` + `ReLU` | `[B, 64]` | **8,256** | Shared vertical structure features |
| **Decoder — Output** | `Linear(64→15)` (unconstrained linear) | `[B, 15]` | **975** | Joint prediction at 15 depths in physical °C |
| **Total** | Encoder: `94,848` · Embedding: `8,256` · Decoder: `17,551` | — | **120,655** | Lightweight CPU-friendly inference (`1.48 MB` checkpoint) |

### Baseline Model
Implemented in [`src/models/baseline.py`](../src/models/baseline.py) (`ClimatologicalBaseline`): predicts the per-depth training-set mean temperature (`Jan–Aug 2024`) identically for every evaluation location and date. Any useful model must substantially outperform this baseline, especially within the dynamic thermocline.

---

## 8. Training Methodology & Convergence Analysis

**Hyperparameters (`config/dataset_config.yaml` & `scripts/train/train.py`):**
- **Optimizer:** AdamW (`lr = 0.001`, `weight_decay = 1e-4`)
- **Loss Function:** Unweighted Mean Squared Error (`MSELoss`) summed/averaged across all 15 target depths in physical °C
- **Batch Size:** 256 (`1,800` batches/epoch on train)
- **Scheduler:** `ReduceLROnPlateau` (`factor = 0.5`, `patience = 5`)
- **Early Stopping:** Patience = `10` epochs monitoring validation RMSE (maximum configured epochs = 50; training halted after epoch 15)
- **Random Seed:** `42` (Python, NumPy, PyTorch, DataLoader generator)

### Epoch-by-Epoch Training History (`checkpoints/training_history.json`)

| Epoch | Train Loss (MSE) | Validation RMSE (°C) | Learning Rate | Note |
| :---: | :---: | :---: | :---: | :--- |
| 1 | 10.1372 | 2.0903 | 0.0010 | Initial convergence |
| 2 | 1.6781 | 1.9791 | 0.0010 | Rapid warm-up |
| 3 | 1.1679 | 1.3019 | 0.0010 | Thermocline structure emerging |
| 4 | 0.9264 | 1.1612 | 0.0010 | Strong drop in val RMSE |
| **5** | **0.7300** | **0.8827** | **0.0010** | **Best Checkpoint Saved (`oceanembed_best.pt`)** |
| 6 | 0.5424 | 0.9735 | 0.0010 | Train loss falls, val RMSE rises (overfitting onset) |
| 7 | 0.5445 | 1.0300 | 0.0010 | Resumed monitoring |
| 8 | 0.3908 | 1.0906 | 0.0010 | Overfitting continues |
| 9 | 0.3110 | 0.9400 | 0.0010 | Fluctuating plateau |
| 10 | 0.2574 | 0.9392 | 0.0010 | — |
| 11 | 0.2175 | 0.9695 | 0.0010 | — |
| 12 | 0.1819 | 0.9849 | 0.0005 | LR halved by scheduler |
| 13 | 0.1698 | 0.9501 | 0.0005 | — |
| 14 | 0.1590 | 0.9562 | 0.0005 | — |
| 15 | 0.1499 | 0.9706 | 0.0005 | Early stopping triggered (10 epochs post-best) |

**Insight:** Validation RMSE peaked sharply at **Epoch 5 (`0.8827 °C`)** because the model rapidly learned basin-generalizable physical mappings before memorizing Jan–Aug 2024 seasonal patterns. Selecting Epoch 5 via strict validation monitoring prevented seasonal overfitting and yielded strong generalization to both Sep–Oct (Val) and Nov–Dec (Test).

---

## 9. Quantitative Evaluation & Results

### 9.1 Validation Set Evaluation (Sep–Oct 2024)
Source: [`checkpoints/validation_analysis.json`](../checkpoints/validation_analysis.json) (`N = 92,240` profiles vs. GLORYS12V1).

- **Overall OceanEmbed RMSE:** **0.8827 °C** | **MAE:** 0.5948 °C | **Bias:** -0.2473 °C
- **Climatological Baseline RMSE:** **1.1812 °C** → **Improvement: +25.27%**
- **Physical Range:** Pred `[6.31 °C, 30.60 °C]` (mean `20.51 °C`) vs. Target `[6.10 °C, 31.16 °C]` (mean `20.76 °C`)
- **Anomalies:** `0 NaN`, `0 Inf`
- **Monotonic Decreasing Profiles:** Pred `71.54%` (`65,987 / 92,240`) vs. Target `50.47%` (`46,554 / 92,240`)

| Depth (m) | OceanEmbed RMSE (°C) | Baseline RMSE (°C) | Improvement (%) | Bias (°C) | MAE (°C) | Pearson *R* | *R²* | Pred/Target Std Ratio |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | 0.4513 | 0.4053 | -11.34% | -0.2741 | 0.3589 | 0.5449 | -0.2397 | 0.8266 |
| 5 | 0.4419 | 0.3747 | -17.95% | -0.2899 | 0.3543 | 0.5521 | -0.3948 | 0.8671 |
| 10 | 0.4542 | 0.3883 | -16.98% | -0.3034 | 0.3652 | 0.5543 | -0.3768 | 0.8184 |
| 20 | 0.4752 | 0.4072 | -16.69% | -0.3159 | 0.3833 | 0.5305 | -0.3697 | 0.7442 |
| 30 | 0.5579 | 0.5315 | -4.96% | -0.3023 | 0.4489 | 0.4758 | -0.1079 | 0.5700 |
| 50 | 1.0637 | 1.4536 | **+26.83%** | -0.2721 | 0.8453 | 0.6957 | 0.4423 | 0.6236 |
| 75 | 1.6191 | 2.3762 | **+31.86%** | -0.3982 | 1.2807 | 0.7472 | 0.5288 | 0.7791 |
| 100 | 1.5118 | 2.3360 | **+35.28%** | -0.2636 | 1.1772 | **0.7732** | **0.5746** | 0.8743 |
| 125 | 1.2951 | 1.8286 | **+29.18%** | -0.1802 | 1.0222 | 0.7446 | 0.4912 | 0.9756 |
| 150 | 1.1702 | 1.3925 | **+15.96%** | -0.1943 | 0.9284 | 0.6553 | 0.2924 | 0.9980 |
| 200 | 0.9683 | 1.0198 | +5.05% | -0.2649 | 0.7409 | 0.4703 | 0.0834 | 0.7332 |
| 300 | 0.5174 | 0.5200 | +0.50% | -0.2401 | 0.3522 | 0.4260 | -0.0444 | 0.4587 |
| 500 | 0.2525 | 0.2520 | -0.21% | -0.1038 | 0.1972 | 0.4105 | -0.0062 | 0.4785 |
| 700 | 0.2730 | 0.2452 | -11.35% | -0.1324 | 0.2099 | 0.2653 | -0.2398 | 0.4016 |
| 1000 | 0.3409 | 0.3046 | -11.91% | -0.1746 | 0.2572 | 0.1164 | -0.3698 | 0.2713 |

### 9.2 Held-Out Test Set Evaluation (Nov–Dec 2024)
Source: [`checkpoints/test_evaluation.json`](../checkpoints/test_evaluation.json) (`N = 65,643` profiles, `984,645` temperature points vs. GLORYS12V1).

- **Overall OceanEmbed RMSE:** **0.9753 °C** | **MAE:** 0.6653 °C | **Bias:** -0.3809 °C
- **Overall Pearson *R*:** **0.9943** | **Overall *R²*:** **0.9865**
- **Climatological Baseline RMSE:** **1.4451 °C** → **Improvement: +32.51%**
- **Val → Test Stability:** `ΔRMSE = +0.0926 °C` while improvement over baseline **increased by +7.23 percentage points** (`+25.27% → +32.51%`).
- **Physical Range:** Pred `[6.35 °C, 30.62 °C]` (mean `20.44 °C`) vs. Target `[5.84 °C, 31.73 °C]` (mean `20.83 °C`)
- **Anomalies:** `0 NaN`, `0 Inf`
- **Monotonic Decreasing Profiles:** Pred `49.32%` (`32,374 / 65,643`) vs. Target `13.32%` (`8,744 / 65,643`) — reflecting strong winter freshwater barrier-layer inversions in the northern Bay during Nov–Dec.

| Depth (m) | OceanEmbed RMSE (°C) | Baseline RMSE (°C) | Improvement (%) | Bias (°C) | MAE (°C) | Pearson *R* | *R²* | Pred/Target Std Ratio |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | 0.4357 | 0.6129 | **+28.91%** | -0.1722 | 0.3486 | 0.7185 | 0.4209 | 0.7876 |
| 5 | 0.4410 | 0.5835 | **+24.42%** | -0.2144 | 0.3577 | 0.7212 | 0.3634 | 0.8002 |
| 10 | 0.4643 | 0.5834 | **+20.42%** | -0.2434 | 0.3774 | 0.7151 | 0.3219 | 0.7710 |
| 20 | 0.5422 | 0.5708 | +5.00% | -0.3422 | 0.4496 | 0.6732 | 0.0871 | 0.7229 |
| 30 | 0.6496 | 0.6225 | -4.36% | -0.3784 | 0.5296 | 0.5267 | -0.0961 | 0.5665 |
| 50 | 1.1803 | 1.6019 | **+26.32%** | -0.2070 | 0.9346 | 0.7458 | 0.4338 | 0.4218 |
| 75 | 1.5987 | 2.6709 | **+40.14%** | -0.4876 | 1.2769 | **0.8403** | **0.6408** | 0.6618 |
| 100 | 1.8237 | 2.9724 | **+38.64%** | -0.8072 | 1.4359 | **0.8395** | 0.6208 | 0.7409 |
| 125 | 1.6512 | 2.5319 | **+34.78%** | -0.8230 | 1.3027 | 0.8211 | 0.5661 | 0.8054 |
| 150 | 1.3010 | 1.8137 | **+28.27%** | -0.6894 | 1.0535 | 0.7942 | 0.4694 | 0.9055 |
| 200 | 0.8149 | 0.9335 | **+12.71%** | -0.4299 | 0.6616 | 0.6942 | 0.2112 | 0.9206 |
| 300 | 0.4444 | 0.4154 | -6.98% | -0.3111 | 0.3671 | 0.6153 | -0.2385 | 0.5147 |
| 500 | 0.3276 | 0.2833 | -15.65% | -0.1647 | 0.2734 | 0.1636 | -0.3378 | 0.3261 |
| 700 | 0.3712 | 0.2947 | -25.95% | -0.2055 | 0.3081 | -0.0486 | -0.6012 | 0.2876 |
| 1000 | 0.3894 | 0.3284 | -18.56% | -0.2372 | 0.3029 | 0.1194 | -0.5793 | 0.2066 |

### 9.3 Independent In-Situ Argo Observational Validation
Source: [`checkpoints/argo_validation.json`](../checkpoints/argo_validation.json) — strictly independent validation against real Coriolis/Ifremer Argo profiling floats across full-year 2024.

- **Collocated Profiles (Pure-Ocean `5×5` Match, exact calendar date):** **672 / 852 (78.87%)**
- **Total Matched Depth-Temperature Comparisons:** **9,983**
- **Overall OceanEmbed RMSE:** **0.8464 °C** | **MAE:** 0.5453 °C | **Global Bias:** **-0.0065 °C**
- **Climatological Baseline RMSE:** **1.3283 °C** → **Net Error Reduction: +36.28%**
- **Overall Pearson *R*:** **0.9950** | **Overall *R²*:** **0.9900**
- **Physical Offset (Raw Float GPS → Assigned `0.25°` Grid Cell Center):** Mean = **10.44 km**, Max = **18.59 km**
- **Physical Range:** Pred `[6.41 °C, 31.38 °C]` (mean `20.57 °C`) vs. Argo `[6.16 °C, 32.76 °C]` (mean `20.58 °C`)
- **Anomalies:** `0 NaN`, `0 Inf`
- **Monotonic Decreasing Profiles:** Pred `55.06%` vs. Argo `28.42%`

| Depth (m) | Valid Profiles (*N*) | OceanEmbed RMSE (°C) | Baseline RMSE (°C) | Improvement (%) | Bias (°C) | MAE (°C) | Pearson *R* | *R²* | Pred/Argo Std Ratio |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | 655 | 0.5165 | 1.0441 | **+50.53%** | -0.3317 | 0.3994 | 0.9302 | 0.7543 | 0.8317 |
| 5 | 655 | 0.5027 | 1.0123 | **+50.34%** | -0.3631 | 0.4142 | **0.9439** | 0.7512 | 0.8445 |
| 10 | 663 | 0.4845 | 0.9872 | **+50.92%** | -0.3476 | 0.4004 | **0.9437** | **0.7576** | 0.8531 |
| 20 | 667 | 0.4576 | 0.8968 | **+48.97%** | -0.2727 | 0.3655 | 0.9127 | 0.7396 | 0.8824 |
| 30 | 668 | 0.5602 | 0.8711 | **+35.69%** | -0.2074 | 0.4042 | 0.8013 | 0.5834 | 0.7622 |
| 50 | 668 | 1.0945 | 1.5261 | **+28.28%** | -0.0139 | 0.7396 | 0.7365 | 0.4714 | 0.4703 |
| 75 | 668 | 1.5315 | 2.4091 | **+36.43%** | +0.3196 | 1.1879 | 0.7764 | 0.5733 | 0.6723 |
| 100 | 668 | 1.5513 | 2.4284 | **+36.12%** | +0.6594 | 1.1905 | 0.7852 | 0.5286 | 0.8375 |
| 125 | 668 | 1.3362 | 2.0449 | **+34.66%** | +0.5230 | 1.0477 | 0.7738 | 0.5036 | 0.9123 |
| 150 | 668 | 1.0365 | 1.5834 | **+34.54%** | +0.2770 | 0.7942 | 0.7636 | 0.5231 | 0.9247 |
| 200 | 668 | 0.6313 | 0.9129 | **+30.85%** | +0.1195 | 0.4781 | 0.7093 | 0.4604 | 0.8623 |
| 300 | 668 | 0.2795 | 0.3349 | **+16.56%** | -0.0708 | 0.2014 | 0.5585 | 0.2586 | 0.6343 |
| 500 | 668 | 0.2124 | 0.1975 | -7.56% | -0.1025 | 0.1679 | 0.3536 | -0.1964 | 0.5602 |
| 700 | 667 | 0.2629 | 0.1841 | -42.84% | -0.1904 | 0.2160 | 0.2477 | -1.1290 | 0.5184 |
| 1000 | 664 | **0.2009** | 0.1637 | -22.71% | -0.1135 | 0.1638 | 0.1862 | -0.5063 | 0.4309 |

### 9.4 Cross-Dataset Performance Summary & Physical Regime Analysis
- **Near-Surface Layer (`0–20 m`):** Strong error reduction against independent Argo floats (**+48.97% to +50.92%**, RMSE `0.4576–0.5165 °C`, *R* = `0.9127–0.9439`), driven directly by surface thermal cues (`sst`, `wind`). On the narrower Sep–Oct validation window where surface variance is small (`~0.38–0.41 °C`), slight cold bias (`~-0.27 to -0.32 °C`) causes small negative improvement vs. training mean.
- **Thermocline Core (`50–200 m`):** The flagship strength of OceanEmbed. All three evaluations confirm major skill over climatology (**+26.32% to +40.14%** on Test; **+28.28% to +36.43%** on Argo; *R²* up to **0.6408** at 75 m on Test and **0.5733** at 75 m on Argo). This proves the 64-D satellite embedding captures physically meaningful thermocline heaving driven by eddies (SLA), currents, and wind stress curl—far beyond simple surface persistence.
- **Deep Ocean (`500–1,000 m`):** Absolute RMSE is very small (**0.2009–0.3894 °C** across Test and Argo; best overall Argo depth is 1,000 m at `0.2009 °C`). However, because deep temperature variance is tiny (`std ≈ 0.16–0.33 °C`) and surface fields carry weak direct physical coupling to abyssal layers, the climatological mean slightly outperforms the CNN in relative terms (`-7.56%` to `-42.84%` on Argo, `-15.65%` to `-25.95%` on Test). This is an expected physical characteristic of surface-only inference and is honestly reported.
- **Overall *R* / *R²* Interpretation Note:** Aggregate Pearson *R* (`0.9943` Test / `0.9950` Argo) and *R²* (`0.9865` / `0.9900`) measure coherence across the full 0–1,000 m vertical temperature gradient (`~6–32 °C`). For rigorous scientific assessment, **depth-specific *R* and *R²*** (e.g., `R = 0.7852`, `R² = 0.5286` at 100 m Argo) should always be cited alongside overall metrics.

---

## 10. Web Application, API Architecture & User Interface

### 10.1 FastAPI Backend (`dashboard/server.py`, `dashboard/engine.py`, `dashboard/forecast_engine.py`)
The backend maintains singleton inference engines (`OceanEmbedEngine`, `OceanEmbedForecastEngine`) loaded once at startup and serves both REST JSON endpoints and static SPA assets:

| Method | Endpoint | Purpose |
| :---: | :--- | :--- |
| `GET` | `/` | Serves single-page dashboard (`dashboard/static/index.html`) |
| `GET` | `/favicon.ico` | Serves OceanEmbed SVG/ICO favicon (HTTP 200) |
| `GET` | `/api/health` | Health status, model metadata, indexed sample count (`618,633`), date range |
| `GET` | `/api/demo-locations` | 5 curated 2024 Bay of Bengal / Andaman Sea quick-start locations |
| `POST` | `/api/predict` | Live 2024 inference (`{lat, lon, date}` → 15 depths, 64-D embedding, `5×5` surface inputs, dynamic Argo match) |
| `GET` | `/api/predict-get` | Query-param variant of `/api/predict` |
| `GET` | `/api/forecast-demo-locations` | 4 curated 2025 H1 prototype forecast presets |
| `POST` | `/api/forecast` | Prototype 2025 H1 forecast inference (`2025-01-01` to `2025-06-30`) |
| `GET` | `/api/forecast-get` | Query-param variant of `/api/forecast` |
| `GET` | `/api/data-catalog` | Scientific metadata catalog for all 7 data sources |
| `GET` | `/api/model-specs` | Architecture layer breakdown, parameter counts, and training config |
| `GET` | `/api/validation-argo` | Full `checkpoints/argo_validation.json` |
| `GET` | `/api/test-evaluation` | Full `checkpoints/test_evaluation.json` |
| `GET` | `/api/validation-summary` | Full `checkpoints/validation_analysis.json` |

**Validation & Reliability:**
- Strict Pydantic request schemas (`ge=5.0, le=25.0` lat; `ge=80.0, le=100.0` lon) with structured HTTP 422 logging (`validation_exception_handler`).
- Invalid or out-of-range dates return explicit errors (`success: false`) instead of silently substituting fallback dates.
- User-entered coordinates are preserved untouched in the UI; snapped model-grid coordinates are reported separately.

### 10.2 Frontend Dashboard (`dashboard/static/`)
Streamlined single-page **Explore** workspace built with vanilla HTML/CSS/JS, **Leaflet** (keyless OpenStreetMap tiles), and **Chart.js** (vendored locally for fast loading):
- **Mode Switcher:** Toggle between **Historical Reconstruction (2024)** and **Future Forecast — Prototype (2025 H1)**.
- **Interactive Bay of Bengal Map:** Click anywhere inside the `5°N–25°N, 80°E–100°E` bounding box or choose quick-location presets.
- **7 Surface Input Mini-Heatmaps:** Live `5×5` spatial neighborhood canvases for `SST`, `SSS`, `SLA`, `Current U/V`, and `Wind U/V` with center values and physical units.
- **Dynamic Argo Collocation Banner:** Displays `Float #ID • Cycle • Distance (km) • Date` computed dynamically against all 852 real profiles (or `"No nearby Argo observation available for this location/date"` when absent—never fabricated).
- **OceanEmbed vs. Argo Profile Chart:** Inverted-depth vertical curve plotting actual model prediction and available Argo observations (zero extrapolation).
- **Depth-wise Temperature Comparison Table:** Exact 15 standard depths (`0–1,000 m`) synchronized from the single API response; missing Argo observations display `—`.
- **Scientific Reference Note:** Clearly states *"GLORYS is used as the reconstruction training/reference dataset. Argo observations provide independent validation."*

### 10.3 Measured Runtime Performance
Benchmarked over 50 consecutive requests against the local server (`reports/full_system_audit.md`):

| Metric | Measured Value |
| :--- | :---: |
| Engine initialization time | **1,210 ms** |
| Pure PyTorch model inference | **2.70 ms** |
| End-to-end `/api/predict` latency (mean) | **6.30 ms** |
| End-to-end `/api/predict` latency (p95) | **7.00 ms** |
| Static HTML serving latency (p95) | **4.96 ms** |
| Python process memory footprint | **~385 MB** |

*(Legacy Streamlit script `dashboard/app.py` is also retained in the repository, while the primary judge-facing application is the FastAPI + SPA server.)*

---

## 11. Innovation Extension: Six-Month Future Forecasting Prototype

To demonstrate operational evolution beyond instantaneous reconstruction, OceanEmbed includes a clearly demarcated **Six-Month Future Subsurface Temperature Forecasting** prototype covering **`2025-01-01` to `2025-06-30` (181 daily slices, up to ~180 days ahead)**:

$$\text{Historical Surface State (2023–2024)} \xrightarrow{\text{Stage 1: Surface Forecast}} \text{Forecasted Surface State (2025 H1)} \xrightarrow{\text{Stage 2: Frozen OceanEmbed CNN}} \text{15-Depth Future Profile}$$

### Strict Real vs. Prototype Separation

| Component | Status | File / Source |
| :--- | :---: | :--- |
| OceanEmbed CNN weights (`120,655` params) | **REAL (Frozen)** | `checkpoints/oceanembed_best.pt` |
| 2024 satellite + GLORYS datasets (`618,633` samples) | **REAL** | `data/processed/oceanembed_{train,val,test}.nc` |
| 2024 Argo observational validation (`852` / `672` profiles) | **REAL** | `data/raw/argo/` & `data/processed/argo_profiles.json` |
| 2023 surface baseline demo NetCDF | **PROTOTYPE / MOCK** | `data/mock_forecast/surface_2023_mock.nc` (2.2 MB) |
| 2025 H1 forecasted surface boundary NetCDF (181 days) | **PROTOTYPE / MOCK** | `data/mock_forecast/forecast_surface_2025_h1_mock.nc` (33.3 MB) |
| 2025 H1 Argo trajectory comparison file (96 profiles) | **PROTOTYPE / MOCK** | `data/mock_forecast/argo_2025_h1_validation_mock.json` (64.7 KB) |

**Key Design Safeguards:**
- **No retraining or weight edits** to `checkpoints/oceanembed_best.pt`.
- **Live neural inference:** Predictions run through the frozen CNN on forecasted `5×5` surface inputs—not hardcoded profiles.
- **No artificial agreement:** Forecast curves naturally diverge from mock Argo profiles (verified mean `|ΔT| = 1.19 °C`, max `|ΔT| = 2.75 °C`).
- **Explicit UI & API disclaimers:** Persistent prototype banner and JSON disclaimer label (`"Prototype demonstration metric — NOT a scientific validation result."`).
- **Interactive horizon buttons:** `+15d`, `+1 Mo`, `+70d (Mar)`, `+3 Mo`, `+4 Mo`, `+5 Mo`, `+6 Mo (Max)`.

Full prototype specification: [`reports/future_forecast_prototype.md`](future_forecast_prototype.md).

---

## 12. Verification, Automated Testing & System Audit Remediation

### 12.1 Automated Test Suites (Current Status)
All automated verification suites pass cleanly:

| Test Suite | Script | Result | Coverage |
| :--- | :--- | :---: | :--- |
| **Core Prototype Regression** | `scripts/evaluation/test_prototype.py` | **10 / 10 PASSED** | Health, frontend HTTP 200, demo locations, 15-depth prediction, 64-D embedding, data catalog, model specs, Argo validation, test evaluation, frozen artifact integrity |
| **Argo Rounding Audit** | `scripts/evaluation/verify_argo_rounding.py` | **12 / 12 PASSED** | 852 profiles preserved, exact `0.25°` grid rounding within tolerance, unchanged temps/depths/dates/IDs, untouched raw NetCDFs, physical offset metrics |
| **Future Forecast Prototype** | `scripts/evaluation/test_forecast_prototype.py` | **16 / 16 PASSED** | 2023/2025 mock datasets, 96 mock Argo profiles, 4 demo presets, horizon math, `5×5` surface physics, non-identical curves, 64-D embedding, disclaimers, backward compatibility, frozen weights |
| **Combined Pytest Run** | `pytest test_forecast_prototype.py test_prototype.py -v` | **2 / 2 suites PASSED (17.52 s)** | End-to-end automated regression verification |

### 12.2 Full System Audit & Remediation (`reports/full_system_audit.md`)
A comprehensive 21-section audit (static code scan, data integrity, leakage, model, API, live Chrome DevTools E2E, 7 responsive viewports, performance, security, and scientific claims) identified 8 defects—**all 8 were remediated without modifying the ML model, datasets, or scientific methodology**:

| ID | Severity | Defect | Remediation Status |
| :---: | :---: | :--- | :---: |
| `DEF-01` | High | Carto basemap displayed `API KEY REQUIRED` watermark | **FIXED** (keyless OpenStreetMap tiles) |
| `DEF-02` | High | Side-by-side chart/table squeezed on `1024px–1366px` viewports | **FIXED** (responsive layout, zero horizontal overflow) |
| `DEF-03` | Medium | Silent fallback to `2024-11-15` on invalid dates | **FIXED** (explicit validation error returned) |
| `DEF-04` | Medium | Input fields overwritten after grid snapping | **FIXED** (user coordinates preserved; grid shown separately) |
| `DEF-05` | Medium | README listed Q1 2024 instead of full year 2024 | **FIXED** (`2024-01-01` to `2024-12-31`, 366 daily slices) |
| `DEF-06` | Low | Missing `/favicon.ico` (HTTP 404) | **FIXED** (SVG/ICO favicon route, HTTP 200) |
| `DEF-07` | Low | Missing `<label for="...">` associations on form inputs | **FIXED** (accessible label bindings) |
| `DEF-08` | Low | Absolute Windows path URI in `README.md` | **FIXED** (relative path `config/dataset_config.yaml`) |

> **Minor Post-Launch Notes (Transparent Reporting):**
> 1. At medium/narrow desktop widths (~862 px wide), the `Explore the Ocean` heading wraps beside the mode switcher and slightly clips the right edge of `Future Forecast — Prototype (2025 H1)` (fits normally on standard wide desktop viewports).
> 2. Section 4 prose in `checkpoints/argo_validation_report.md` contains a few older summary figures from before the latest coordinate-rounding regeneration; all exact metrics in this submission report are pulled directly from the authoritative JSON files (`checkpoints/argo_validation.json`, `checkpoints/test_evaluation.json`, `checkpoints/validation_analysis.json`).

---

## 13. Technology Stack & Repository Structure

### 13.1 Technology Stack
- **Data Engineering & Science:** Python 3.11, NumPy, SciPy, Pandas, Xarray, NetCDF4, h5netcdf, Dask, Zarr, PyYAML
- **Ocean Data Access:** `copernicusmarine`, `earthaccess`, `argopy`, ERDDAP / OPeNDAP, `requests`
- **Deep Learning:** PyTorch (`OceanEmbedModel`, AdamW, `MSELoss`, `ReduceLROnPlateau`), scikit-learn
- **Backend API:** FastAPI, Pydantic, Uvicorn
- **Frontend Dashboard:** HTML5, CSS3, Vanilla JavaScript, Leaflet (OpenStreetMap), Chart.js (vendored locally)
- **Visualization / Prototyping:** Matplotlib, Seaborn, Plotly, Streamlit (legacy `dashboard/app.py`), Jupyter
- **Testing & QA:** Pytest, custom regression/audit scripts, Chrome DevTools E2E verification

### 13.2 Repository Structure
```text
SIH26066/
├── config/
│   └── dataset_config.yaml              # Single source of truth for domain, sources, splits, hyperparams
├── data/
│   ├── raw/                             # Untouched source NetCDFs (glorys, sst, sss, sla, currents, winds, argo)
│   ├── processed/                       # Harmonized train/val/test NetCDFs, normalization.json, argo_profiles.*
│   └── mock_forecast/                   # Isolated 2023/2025 H1 prototype demonstration files
├── src/
│   ├── data/                            # dataset.py, dataloader.py, preprocessing.py
│   ├── models/                          # oceanembed.py (120,655 params), baseline.py
│   └── evaluation/
├── scripts/
│   ├── download/                        # Source-specific downloaders + download_all.py
│   ├── preprocess/                      # run_preprocessing.py, round_argo_coordinates.py, verification
│   ├── train/                           # train.py, resume_train.py, evaluate.py
│   ├── evaluation/                      # validate_argo.py, evaluate_test.py, analyze_validation.py, test suites
│   └── inspect/                         # inspect_glorys.py
├── checkpoints/
│   ├── oceanembed_best.pt               # Frozen best checkpoint (Epoch 5, Seed 42)
│   ├── training_history.json            # 15-epoch convergence log
│   ├── validation_analysis.json         # Sep–Oct 2024 metrics
│   ├── test_evaluation.{json,md}        # Nov–Dec 2024 held-out metrics
│   └── argo_validation.{json,report.md} # Independent 2024 Argo validation
├── dashboard/
│   ├── server.py                        # FastAPI REST server & static host
│   ├── engine.py                        # Historical 2024 inference + dynamic Argo lookup
│   ├── forecast_engine.py               # Prototype 2025 H1 forecasting engine
│   ├── app.py                           # Legacy Streamlit prototype
│   └── static/                          # index.html, style.css, app.js, favicon.{svg,ico}, vendor/
├── reports/
│   ├── full_system_audit.md             # 21-section audit + DEF-01..08 remediation
│   ├── future_forecast_prototype.md     # 6-month forecast prototype documentation
│   └── OceanEmbed_Project_Submission_Report.md  # This submission report
├── requirements.txt
└── run_project.{bat,ps1} / run_dashboard.py
```

---

## 14. Limitations, Scientific Caveats & Honesty Statement

1. **Single-Year Proof of Concept (2024):** Training covers Jan–Aug 2024 only (244 days). Multi-year variability (e.g., ENSO, Indian Ocean Dipole) cannot be learned from a single year of observations and requires multi-year training archives (e.g., 5–10+ years).
2. **Regional Scope:** Trained and evaluated strictly within the Bay of Bengal (`5°N–25°N, 80°E–100°E`, bathymetry `≥ 1,000 m`). Transfer to the Arabian Sea, equatorial waveguide, or shallow coastal shelves requires retraining/fine-tuning and coastal-aware masking.
3. **Pure-Ocean Restriction (Strategy A):** Coastal cells whose `5×5` neighborhood intersects land are excluded. In the dashboard, coastal requests snap to the nearest valid pure-ocean grid cell (up to 250 km).
4. **Weak Deep-Ocean Skill Relative to Climatology:** At `500–1,000 m`, absolute errors are low (`0.20–0.39 °C`), but climatology achieves lower RMSE because surface fields carry limited direct information about deep water masses.
5. **Smoother Variance & Monotonicity:** The MSE-trained CNN under-predicts extreme subsurface variance (`std ratio = 0.21–0.92` on Test) and over-smooths sharp temperature inversions (monotonic profiles: `49.32%` predicted vs. `13.32%` GLORYS on Test; `55.06%` vs. `28.42%` Argo).
6. **Subsurface Salinity & Temporal Memory:** Salinity profiles (`so`) are not yet predicted, and each day is inferred from a single snapshot without temporal sequence context (`t-k … t`).
7. **SMAP SSS 8-Day Smoothing:** Daily SMAP L3 SSS files represent an 8-day running mean, not independent daily observations.
8. **Reanalysis Target vs. True Ocean:** GLORYS12V1 is an assimilative numerical ocean model, not raw observations; hence independent Argo validation is essential and provides the true real-world benchmark.
9. **2025 Future Forecast Is Prototype/Mock Only:** The 2025 H1 forecasting extension uses **synthetic/mock surface boundary inputs and mock Argo trajectories** to demonstrate system integration. It must **not** be presented as a scientifically validated 6-month forecast.

---

## 15. Future Work & Operational Deployment Roadmap

1. **Multi-Year & Pan-Indian-Ocean Training:** Scale acquisition across 5–10 years and the full configured Indian Ocean domain (`5°N–30°N, 45°E–105°E`) to capture interannual climate modes (IOD, ENSO) and improve cross-season calibration.
2. **Temporal Sequence & Multi-Modal Architectures:** Extend from single-day `5×5` CNN patches to spatiotemporal encoders (ConvLSTM, Temporal Transformer, or 3D-CNN) and jointly reconstruct **salinity profiles (`so`)**, enabling full density (`σ_θ`), mixed-layer depth, and barrier-layer thickness estimation.
3. **Coastal & Shelf Handling:** Introduce validity-masked partial convolutions or distance-to-coast channels to extend coverage inside the continental shelf and nearshore cyclone-landfall corridors.
4. **Probabilistic Uncertainty Quantification:** Add ensemble inference, Monte Carlo dropout, or quantile/heteroscedastic heads to output calibrated confidence intervals alongside every depth prediction.
5. **Live Operational Coupling (e.g., INCOIS / MoES):** Replace the prototype `forecast_surface_2025_h1_mock.nc` stage with operational surface forecasts (e.g., NCMRWF / ECMWF SEAS5 / neural weather models) and real-time INCOIS ERDDAP Argo ingestion for continuous bias correction and innovation monitoring.
6. **Downstream Embedding Tasks:** Exploit the learned **64-D Ocean Embedding** directly for tropical cyclone heat potential (TCHP) estimation, eddy classification, marine heatwave detection, and acoustic sound-speed profile reconstruction.

---

## 16. Conclusion

**OceanEmbed** demonstrates that a compact, physically grounded **120,655-parameter CNN** encoding a `5×5` neighborhood of seven daily satellite surface variables into a **64-D Ocean Embedding** can reconstruct 15-depth subsurface temperature profiles (`0–1,000 m`) across the Bay of Bengal with substantial, leak-free skill over climatology:

- **+25.27%** RMSE reduction on Sep–Oct 2024 validation (`0.8827 °C`),
- **+32.51%** RMSE reduction on Nov–Dec 2024 held-out test (`0.9753 °C`, *R* = `0.9943`, *R²* = `0.9865`), and
- **+36.28%** RMSE reduction on **672 strictly independent in-situ Argo profiles** (`0.8464 °C`, bias `-0.0065 °C`, *R* = `0.9950`, *R²* = `0.9900`).

Delivered as a fast (`~6.3 ms` API latency), thoroughly audited, and interactively explorable web application—with transparent separation between real 2024 scientific validation and the 2025 H1 prototype forecasting extension—OceanEmbed provides a strong, reproducible foundation for scalable satellite-based subsurface ocean intelligence.

---

## Appendix A: Verified Coordinates for Argo Validation Testing

### Real 2024 Historical Reconstruction Mode (`data/processed/argo_profiles.json`)

| Region / Regime | Date | Lat (°N) | Lon (°E) | Argo Float ID | Cycle | Physical Distance |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Central Bay of Bengal | `2024-04-06` | `14.00` | `87.00` | `#1902669` | 21 | 9.1 km |
| Northern Bay of Bengal | `2024-05-24` | `17.50` | `88.50` | `#7902190` | 3 | 10.3 km |
| Andaman Sea Deep Basin | `2024-08-27` | `10.50` | `91.25` | `#7901127` | 35 | 9.3 km |
| Western Bay (Sri Lanka Offing) | `2024-01-20` | `11.25` | `84.25` | `#1902594` | 27 | 10.3 km |
| South-Central Bay Corridor | `2024-04-17` | `13.00` | `85.75` | `#1902594` | 36 | 9.8 km |
| Southern Equatorial Basin | `2024-11-25` | `5.75` | `83.50` | `#1902198` | 235 | 13.3 km |
| Unmatched (No Argo Control) | `2024-07-15` | `7.50` | `85.50` | — | — | None |

### 2025 H1 Future Forecast — Prototype Mode (`data/mock_forecast/argo_2025_h1_validation_mock.json`)

| Preset | Date | Horizon | Lat (°N) | Lon (°E) | Mock Float ID | Distance |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Central Bay 2025 | `2025-03-12` | +70 days | `14.00` | `87.00` | `#2902768` (Cycle 152) | 6.2 km |
| Northern Bay 2025 | `2025-01-20` | +19 days | `17.50` | `88.50` | `#7902190` (Cycle 18) | 4.2 km |
| Southern Bay 2025 (Unmatched) | `2025-05-10` | +129 days | `7.50` | `85.50` | — | None |
| Andaman Sea 2025 | `2025-06-15` | +165 days | `10.50` | `91.25` | `#1902669` (Cycle 54) | 3.2 km |

---

## Appendix B: Running the Project Locally

```bash
# 1. Activate environment and install dependencies
python -m venv .venv
.venv\Scripts\activate            # Windows (or: source .venv/bin/activate on Linux/macOS)
pip install -r requirements.txt

# 2. Launch the OceanEmbed FastAPI Dashboard
python -m uvicorn dashboard.server:app --host 127.0.0.1 --port 8000
# Open http://127.0.0.1:8000 in your browser

# 3. Run automated verification suites
python scripts/evaluation/verify_argo_rounding.py
python -m pytest scripts/evaluation/test_forecast_prototype.py scripts/evaluation/test_prototype.py -v
```
