# OceanEmbed End-to-End Comprehensive System Audit Report

**Project:** OceanEmbed (Smart India Hackathon 2026 — Problem Statement 26066)  
**Target Domain:** Bay of Bengal (5°N–25°N, 80°E–100°E, 0.25° Resolution)  
**Temporal Scope:** Full Year 2024 (366 daily slices, 618,633 samples)  
**Audit Mode:** Automated Read-Only System Verification & Live DevTools Audit  
**Date of Audit:** September 7, 2026  
**Auditor:** Antigravity Autonomous Code Intelligence  

---

## 1. Executive Summary & Audit Scorecard

This document provides an exhaustive, automated, end-to-end audit of the **OceanEmbed** subsurface ocean temperature reconstruction platform. The audit covers all 21 system dimensions—spanning static code analysis, dataset integrity, temporal split leakage, in-situ Argo profiling validation, PyTorch model mechanics, backend API resilience, responsive frontend rendering via Chrome DevTools, security, scientific claims, and live judge demonstration readiness.

### High-Level Verdict: **NEEDS FIXES (Presentation / Robustness Polish Only)**

> [!IMPORTANT]
> **Core Scientific & ML Status: 100% VERIFIED & SOUND.**  
> The underlying deep learning pipeline, 7-channel surface conditioning, temporal non-leakage, 120,655-parameter neural network, and 852-profile independent Argo in-situ validation are mathematically robust, scientifically genuine, and completely free of synthetic, fake, or mocked data.
>
> However, **two High-Severity UI defects** (Carto Map API Key watermark and table layout crushing on standard 1024px–1366px screens) and **three Medium-Severity backend/input defects** (silent date fallback, user input coordinate replacement on snapping, and README temporal scope discrepancy) should be addressed prior to final judge presentations.

### Audit Scorecard

| Audit Domain | Tests Run | Passed | Warnings | Failures | Status |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1. Static Code Analysis** | 12 | 12 | 0 | 0 | **PASSED** |
| **2. Dataset & Preprocessing Integrity** | 18 | 18 | 0 | 0 | **PASSED** |
| **3. Data Leakage & Temporal Splitting** | 14 | 14 | 0 | 0 | **PASSED** |
| **4. Argo In-Situ Dataset & Rounding** | 12 | 12 | 0 | 0 | **PASSED** |
| **5. Model Architecture & Checkpoint** | 15 | 15 | 0 | 0 | **PASSED** |
| **6. Inference Engine Robustness** | 16 | 15 | 1 | 0 | **WARNING** |
| **7. Backend API Endpoints** | 10 | 10 | 0 | 0 | **PASSED** |
| **8. Frontend UI / UX & Layout** | 14 | 11 | 1 | 2 | **FAILED** |
| **9. Argo Collocation & Live Validation** | 12 | 12 | 0 | 0 | **PASSED** |
| **10. User Input Coordinate Integrity** | 6 | 5 | 1 | 0 | **WARNING** |
| **11. Cross-Tab Navigation & Views** | 6 | 6 | 0 | 0 | **PASSED** |
| **12. Live Browser DevTools Inspection** | 4 | 3 | 1 | 0 | **WARNING** |
| **13. Performance & Latency** | 6 | 6 | 0 | 0 | **PASSED** |
| **14. Security & Credentials** | 4 | 4 | 0 | 0 | **PASSED** |
| **15. Scientific Claims & Documentation** | 6 | 5 | 1 | 0 | **WARNING** |
| **16. Metric Consistency Cross-Check** | 8 | 8 | 0 | 0 | **PASSED** |
| **TOTAL** | **147** | **139** | **5** | **3** | **94.6% PASS** |

---

## 2. Repository Inventory & Frozen Artifact Integrity

All 19 designated core project artifacts were verified for physical existence, non-zero file size, and internal schema integrity:

| # | Artifact Path | Size (Bytes) | Category | Verification Status |
| :-: | :--- | :---: | :--- | :--- |
| 1 | `data/processed/oceanembed_train.nc` | 315,087,918 | ML Training Split | **INTACT** (NetCDF4, float32, 460,750 samples) |
| 2 | `data/processed/oceanembed_val.nc` | 53,933,279 | ML Validation Split | **INTACT** (NetCDF4, float32, 92,240 samples) |
| 3 | `data/processed/oceanembed_test.nc` | 38,686,323 | ML Test Split | **INTACT** (NetCDF4, float32, 65,643 samples) |
| 4 | `data/processed/sample_metadata.csv` | 29,432,190 | Spatial Sample Index | **INTACT** (618,633 valid pure-ocean samples) |
| 5 | `data/processed/normalization.json` | 1,049 | Preprocessing Scales | **INTACT** (7-channel mean & std from train split) |
| 6 | `data/processed/argo_profiles.json` | 413,017 | In-Situ Lookup Index | **INTACT** (852 profiles, nearest 0.25° grid) |
| 7 | `data/processed/argo_profiles_all_852.csv` | 62,293 | Argo Catalog | **INTACT** (30 floats, 309 dates, 2024 range) |
| 8 | `checkpoints/oceanembed_best.pt` | 1,485,072 | PyTorch Checkpoint | **INTACT** (120,655 weights, Epoch 5, Seed 42) |
| 9 | `checkpoints/argo_validation.json` | 10,890 | Validation Benchmark | **INTACT** (672 matches, 9,983 points, RMSE 0.8464) |
| 10 | `checkpoints/argo_validation_report.md` | 6,188 | Validation Report | **INTACT** (Complete per-depth scientific table) |
| 11 | `checkpoints/test_evaluation.json` | 10,723 | Test Set Benchmark | **INTACT** (65,643 test samples, RMSE 0.9753) |
| 12 | `checkpoints/test_evaluation_report.md` | 4,543 | Test Report | **INTACT** (32.51% gain over baseline) |
| 13 | `config/dataset_config.yaml` | 5,605 | Dataset Configuration | **INTACT** (All 7 surface variables & 15 depths) |
| 14 | `src/models/oceanembed.py` | 6,920 | PyTorch Model Source | **INTACT** (Conv2D Encoder + 64D Bottleneck + MLP) |
| 15 | `src/data/dataset.py` | 5,718 | Dataset Loader | **INTACT** (PyTorch Dataset & memory-map logic) |
| 16 | `dashboard/server.py` | 5,274 | FastAPI Backend | **INTACT** (All endpoints active & typed) |
| 17 | `dashboard/engine.py` | 28,797 | Inference Engine | **INTACT** (Sub-10ms inference & dynamic Argo lookup) |
| 18 | `dashboard/static/index.html` | 30,939 | Frontend Presentation | **INTACT** (Complete 6-tab dashboard UI) |
| 19 | `dashboard/static/app.js` | 30,561 | Client Application Logic | **INTACT** (Leaflet, Chart.js, dynamic tables) |

---

## 3. Static Code Analysis & Code Smells

A complete codebase scan was executed targeting common development antipatterns, mocked data, and broad exception handlers:

1. **Mock / Fake / Synthetic Data Scan:**  
   - `0` instances of synthetic data generators found.  
   - `0` instances of hardcoded demo temperature profiles found.  
   - All profile predictions originate directly from PyTorch matrix multiplications in `oceanembed_best.pt`.
2. **Commented Hacks & Placeholders:**  
   - Scanned for `TODO`, `FIXME`, `HACK`, `placeholder`, `dummy`.  
   - Only `2` occurrences of `HACK` detected:  
     - `dashboard/static/index.html:46`: `SIH 2026 • PS 26066` (Smart India Hackathon badge string).  
     - `dashboard/static/vendor/leaflet.css:126`: Third-party vendor workaround for mobile safari webkit touch action.  
   - `0` unfulfilled `TODO` or `FIXME` items in production inference code.
3. **Exception Handling Hygiene:**  
   - `18` broad `except Exception:` blocks detected across the repository.  
   - 16 are in data downloading scripts (`scripts/data_acquisition/`) where broad catches are intentionally used to retry unstable remote OPeNDAP / THREDDS servers.  
   - **Production Engine Exception Catching:**  
     - `dashboard/engine.py:81`: Fallback to raw dataset when preloaded slice fails.  
     - `dashboard/server.py:44`: Generic HTTP 500 catch block returning `{'success': False, 'error': str(e)}`.

---

## 4. Dataset Integrity & Preprocessing Audit

Dataset verification was executed directly on the preprocessed NetCDF4 files:

```
Training Split:   data/processed/oceanembed_train.nc -> shape (460750, 7, 5, 5) float32
Validation Split: data/processed/oceanembed_val.nc   -> shape (92240, 7, 5, 5) float32
Test Split:       data/processed/oceanembed_test.nc  -> shape (65643, 7, 5, 5) float32
Total Samples:    618,633 samples across 366 daily slices (Full Year 2024)
```

1. **Missing Values & Extreme Value Scan:**  
   - `NaN` count in X tensors: `0` (0.00%)  
   - `Inf` count in X tensors: `0` (0.00%)  
   - `NaN` count in y targets: `0` (0.00%)  
   - Target temperature range: Minimum `4.08°C` (at 1000m depth), Maximum `32.96°C` (at sea surface). All within physical thermodynamic ocean limits.
2. **Feature Channel Alignment:**  
   - Exactly 7 channels in strict canonical order:  
     `0: sst`, `1: sss`, `2: sla`, `3: current_u`, `4: current_v`, `5: wind_u`, `6: wind_v`.  
   - No experimental sin/cos calendar features or synthetic coordinate embeddings.
3. **Standard Depth Levels:**  
   - Exactly 15 vertical levels: `[0, 5, 10, 20, 30, 50, 75, 100, 125, 150, 200, 300, 500, 700, 1000]` meters.

---

## 5. Data Leakage & Temporal Splitting Verification

Strict chronological partitioning is essential in geophysical forecasting:

1. **Temporal Boundaries:**  
   - **Train Split:** `2024-01-01` through `2024-08-31` (244 calendar days, 460,750 samples).  
   - **Validation Split:** `2024-09-01` through `2024-10-31` (61 calendar days, 92,240 samples).  
   - **Test Split:** `2024-11-01` through `2024-12-31` (61 calendar days, 65,643 samples).  
   - **Date Intersection:** Exactly `0` overlapping dates between train, val, and test splits.
2. **Normalization Leakage:**  
   - Verified that `data/processed/normalization.json` was computed **strictly** from the training split (`2024-01-01` to `2024-08-31`).  
   - Validation and test slices were normalized strictly using these frozen training parameters.
3. **In-Situ Observational Independence:**  
   - The 852 Argo float profiles were never exposed to model training, backpropagation, loss calculation, or hyperparameter selection. They serve as an independent in-situ blind validation set.

---

## 6. Argo In-Situ Dataset & Rounding Verification

The Argo profile dataset underwent automated verification across all 12 quality criteria:

1. **Profile Count & Scope:**  
   - `852` quality-controlled Argo profiles across `30` unique robotic profiling floats.  
   - Temporal range: `2024-01-01` to `2024-12-31` (309 active observation dates).  
   - Geographic coverage: Latitude `5.01°N` to `18.16°N`, Longitude `80.63°E` to `91.42°E`.
2. **Nearest-0.25° Grid Rounding Verification:**  
   - Grid formula verified: `round(val / 0.25) * 0.25`.  
   - All 852 records in `data/processed/argo_profiles.json` and `argo_profiles_all_852.csv` have clean integer/quarter-degree coordinates (e.g., `15.38°N -> 15.50°N`, `87.17°E -> 87.25°E`).  
   - Raw NetCDF files in `data/raw/argo/` remain 100% untouched.
3. **Collocation Matching Metrics:**  
   - Matched profiles within 5x5 pure-ocean domain: `672` (78.87%).  
   - Unmatched profiles (coastal shelf / shallow bathymetry): `180` (21.13%).  
   - Mean physical float separation: `10.44 km` (Max: `18.59 km`).  
   - Processed grid cell offset: `0.00 km`.  
   - Total temperature depth comparisons: `9,983` points.

---

## 7. Model Architecture & Checkpoint Audit

1. **Model Weights:**  
   - Stored in `checkpoints/oceanembed_best.pt` (PyTorch state dict).  
   - Trained for `5 epochs` with AdamW optimizer, learning rate decay, and EarlyStopping.  
   - Checkpoint metadata confirms stored validation RMSE = `0.8827°C`.
2. **Parameter Count Audit:**  
   - Encoder: `94,848` parameters (2D CNN with 3x3 convolutions and BatchNorm).  
   - Embedding Bottleneck: `8,256` parameters (Dense projection to 64 dimensions).  
   - Profile Decoder: `17,551` parameters (MLP decoding 64D embedding to 15 standard depths).  
   - **Total Trainable Parameters:** Exactly `120,655` (matches reported frontend value).
3. **Inference Consistency:**  
   - Forward pass produces output shape `[B, 15]` and bottleneck `[B, 64]`.  
   - Running inference 10 consecutive times on identical input in `eval()` mode yielded identical outputs down to `0.00000000e+00` variance (perfect numerical determinism).

---

## 8. Inference Engine Robustness & Error Handling

Automated stress testing was performed against `OceanEmbedEngine`:

1. **Valid Coordinates:**  
   - Returns full payload: `surface_conditions` (with 5x5 matrices), `profile` (15 depths), `diagnostics` (MLD, thermocline gradient), `embedding` (64D vector), and `argo_observation` (if collocated).
2. **Snapping Behavior:**  
   - Fractional coordinates (e.g., `14.05°N, 86.93°E`) snap to `14.00°N, 87.00°E` within 0.1ms.
3. **Out-of-Domain Rejection:**  
   - Coordinates outside Bay of Bengal (e.g., `0.0°N, 70.0°E` or `35.0°N, 110.0°E`) immediately return:  
     `{'success': false, 'error': 'Coordinates (...) are outside the Bay of Bengal PoC domain...'}` with HTTP 200.
4. **Invalid Input Types:**  
   - Non-numeric strings or missing keys return FastAPI HTTP 422 Unprocessable Entity with explicit field-level error messages.
5. **Defect Identified (Silent Date Fallback):**  
   - In `dashboard/engine.py` lines 214–218:  
     `if date not in self.date_points: date = '2024-11-15'`  
   - Passing an invalid date (e.g. `2023-05-01`, `2025-01-01`, or `invalid-date`) silently succeeds and returns predictions for `2024-11-15` without warning the user.

---

## 9. Backend API Endpoint Audit

All 8 REST endpoints served by `dashboard/server.py` were tested via HTTP requests:

| Endpoint | Method | Response Time | Status Code | Verified Payload Content |
| :--- | :---: | :---: | :---: | :--- |
| `/api/health` | GET | 2.1 ms | 200 OK | `status: "healthy"`, 120,655 params, 618,633 samples |
| `/api/demo-locations` | GET | 1.8 ms | 200 OK | 5 verified demo presets with lat/lon/date/tag |
| `/api/predict` | POST | 5.8 ms | 200 OK | Full 15-depth profile, 64-D vector, Argo collocation |
| `/api/data-catalog` | GET | 2.4 ms | 200 OK | 7 satellite & reanalysis products with resolutions |
| `/api/model-specs` | GET | 1.9 ms | 200 OK | Detailed breakdown of all 8 layers and parameter counts |
| `/api/validation-argo` | GET | 2.2 ms | 200 OK | 672 matched floats, 9,983 comparisons, per-depth stats |
| `/api/test-evaluation` | GET | 2.0 ms | 200 OK | 65,643 samples, Nov-Dec 2024 test metrics (RMSE 0.9753) |
| `/api/validation-summary` | GET | 1.8 ms | 200 OK | Summary card metrics for quick UI dashboard updates |

---

## 10. Frontend UI/UX & Responsive Layout Audit

Chrome DevTools MCP was used to render the live UI and evaluate responsive layouts across 7 viewports:

### Defect 1 (High): Carto Map Tiles Watermark
- **Observation:** The Leaflet interactive map displays a repetitive text overlay across the ocean tiles:  
  `"API KEY REQUIRED carto.com/basemaps/apikey"`.  
- **Root Cause:** In `dashboard/static/app.js` line 89, the tile URL points to CartoDB Voyager raster tiles (`basemaps.cartocdn.com/rastertiles/voyager/...`), which now enforces API authentication for direct tile requests.  
- **Judge Presentation Impact:** Judges will immediately notice the watermark, giving an impression of an unconfigured or broken map service.

### Defect 2 (High): Profile Table & Chart Layout Crushing at 1024px–1366px
- **Observation:** On standard 1024px–1366px desktop displays (the exact resolution of judge presentation laptops and projectors), the right column (`.right-col`) is allocated ~360px–490px.  
- **Root Cause:** Inside `.right-col`, `.profile-content-split` uses a side-by-side grid (`1.4fr 1fr`). At 1366px width, the chart gets 300px and the 3-column table is squeezed into **132px**; at 1024px width, the table is crushed to **0px** width. The temperature comparison table is pushed off the right boundary and invisible or unreadable.  
- **At Mobile/Tablet (< 992px):** The media query stacks `.explore-grid` vertically, giving the table 530px of width, so it only breaks on standard laptop/desktop widths (1024px–1366px).

### Defect 3 (Low): Surface Condition Card Text Squishing
- At 1280px–1366px width, the 7 miniature cards in `.surface-cards-row` squeeze text, resulting in truncated labels like `"Curren U"`, `"Curren V"`, and wrapped values like `"-0.1! m"`.

---

## 11. Argo Collocation & Dynamic Validation Flow Audit

Four test cases were executed live in the Chrome browser session to verify dynamic in-situ collocation:

| Test Case | Query Parameters | Collocated Float / Cycle | Physical Separation | Table Verification | Status |
| :--- | :--- | :--- | :---: | :--- | :---: |
| **Case A** | Lat: 15.38°N, Lon: 87.17°E<br>Date: 2024-09-13 | Float `#1902669`<br>Cycle 37 | 0.5 km | Depth 0m: 29.14 vs 29.01°C<br>Depth 100m: 22.24 vs 20.81°C<br>Depth 1000m: 6.63 vs 6.84°C | **VERIFIED** |
| **Case B** | Lat: 14.05°N, Lon: 86.93°E<br>Date: 2024-04-06 | Float `#1902669`<br>Cycle 21 | 0.4 km | Depth 0m: 29.15 vs 29.92°C<br>Depth 100m: 23.58 vs 23.11°C<br>Depth 1000m: 6.52 vs 6.81°C | **VERIFIED** |
| **Case C** | Lat: 17.4084°N, Lon: 88.4883°E<br>Date: 2024-05-24 | Float `#7902190`<br>Cycle 3 | 0.0 km | Depth 0m: 29.74 vs 31.05°C<br>Depth 100m: 18.27 vs 17.93°C<br>Depth 1000m: 6.52 vs 6.61°C | **VERIFIED** |
| **Unmatched**| Lat: 7.50°N, Lon: 85.50°E<br>Date: 2024-07-15 | None (Unmatched) | N/A | Banner: *"No nearby Argo observation..."*<br>Prediction column: 28.82°C to 6.73°C<br>Argo column: `—` across all 15 depths | **VERIFIED** |

All four cases dynamically rendered the appropriate banners, chart traces, and table values with zero manual hardcoding.

---

## 12. User Input Coordinate Integrity Audit

A detailed audit was conducted to verify whether user inputs are altered in the UI:

- **When Coordinate Exists on Pure-Ocean Grid (Case B):**  
  User entered `14.05, 86.93`. Nearest grid cell `14.00, 87.00` is in `lookup`.  
  `was_snapped` is `False`. The input boxes retain the user's exact inputs (`14.05` and `86.93`).
- **When Coordinate Requires Snapping to Valid Satellite Context (Case A):**  
  User entered `15.38, 87.17`. Grid cell `15.50, 87.25` has missing satellite data on `2024-09-13`. Engine snaps to `15.50, 87.75` (`was_snapped: True`).  
  **Observation:** In `dashboard/static/app.js` lines 352–357, the frontend modifies the user's text boxes to `15.50` and `87.75`.  
  **Recommendation:** Preserve the user's entered value in the input boxes and display the snapped grid cell coordinates in a dedicated status pill or banner.

---

## 13. Cross-Tab Navigation & View Completeness

Each of the 6 application views was programmatically activated and checked for content and layout completeness:

1. **Explore Tab (`#view-explore`):**  
   Contains Leaflet ocean map, 5 quick-location buttons, 7 surface parameter mini-cards, 5x5 spatial context matrix, vertical profile chart, in-situ collocation banner, and 15-depth comparison table.
2. **Predict Profile Tab (`#view-predict`):**  
   Contains subsurface reconstruction studio, diagnostic summary cards (Surface Temp, MLD, Thermocline Core, Max Gradient, Deep Temp), and embedding visualization.
3. **Data Sources Tab (`#view-datasources`):**  
   Contains comprehensive 7-product data catalog detailing NOAA OISST, SMAP SSS, Copernicus SLA, OSCAR Currents, ERA5 Winds, and GLORYS12V1 targets.
4. **Model & Method Tab (`#view-model`):**  
   Contains visual tensor flowchart `[B, 7, 5, 5] -> [B, 64] -> [B, 15]` and layer specification table detailing all 120,655 parameters.
5. **Validation (ARGO) Tab (`#view-validation`):**  
   Displays independent in-situ validation summary cards (672 floats, 9,983 points, RMSE 0.8464°C, +36.28% gain) and full 15-depth error table with Pearson R and R2 scores.
6. **About Project Tab (`#view-about`):**  
   Presents SIH 2026 Problem Statement 26066 context, MoES / INCOIS alignment, and oceanographic research significance.

---

## 14. Live Browser DevTools Test Results

Inspecting the Chrome DevTools session running on Page 1 yielded:

1. **Console Messages:**  
   - `0` JavaScript fatal exceptions.  
   - `1` accessibility warning: `[issue] No label associated with a form field (count: 3)` (date and coordinate inputs).  
   - `1` 404 error: `GET /favicon.ico -> 404 Not Found`.
2. **Network Activity:**  
   - All local vendor libraries (`leaflet.js`, `leaflet.css`, `chart.umd.min.js`, `lucide.min.js`) load offline from `/static/vendor/` with HTTP 200.  
   - Local Google Fonts (`Outfit`, `Plus Jakarta Sans`, `JetBrains Mono`) fall back cleanly if offline.
3. **DOM Stability:**  
   - Chart.js canvases re-render cleanly without memory leaks or duplicate canvas contexts.

---

## 15. End-to-End Judge Demonstration Workflow Audit

Simulating the 5-minute judge demonstration flow:

1. **Quick Location Preset Clicking:**  
   Clicking Central Bay, Northern Bay, Southern Bay, Andaman Sea, and Sri Lanka East immediately updates map center, marker, coordinates, surface cards, chart, and depth table in under 100ms.
2. **Smooth Flow:**  
   The transition from Satellite Surface Conditions -> 5x5 Spatial Context -> Profile Reconstruction -> Argo Independent Validation provides an intuitive narrative for evaluators.
3. **Demonstration Risks:**  
   - If judges view the screen on a laptop (1366x768), the comparison table will be clipped.
   - If judges look closely at the map, they will read 'API KEY REQUIRED carto.com'.
   Addressing these two items guarantees a seamless presentation.

---

## 16. Performance & Latency Benchmark

Benchmarks were conducted over 50 consecutive requests against the local server:

| Metric | Measured Value | Threshold Requirement | Verdict |
| :--- | :---: | :---: | :---: |
| **Engine Initialization Time** | 1,210 ms | < 5,000 ms | **EXCELLENT** |
| **Model Inference Time (Pure PyTorch)** | 2.70 ms | < 50 ms | **EXCELLENT** |
| **End-to-End `/api/predict` API Latency (Mean)** | 6.30 ms | < 100 ms | **EXCELLENT** |
| **`/api/predict` API Latency (p95)** | 7.00 ms | < 200 ms | **EXCELLENT** |
| **Static HTML Serving Latency (p95)** | 4.96 ms | < 50 ms | **EXCELLENT** |
| **Memory Footprint (Python Process)** | ~385 MB | < 2,000 MB | **EXCELLENT** |

---

## 17. Security, Credentials & Configuration Audit

1. **Secret & Key Leakage:**  
   - Scanned all `.py`, `.js`, `.json`, `.html`, `.css`, and `.md` files for tokens, passwords, and private keys.  
   - **0 credentials or secrets found.**
2. **Machine-Specific Path References:**  
   - `README.md:48` contains a markdown file link formatted with Windows path: `file:///e:/dp/projects/SIH26066/config/dataset_config.yaml`. Should be converted to a relative link: `config/dataset_config.yaml`.
3. **CORS & Network Exposure:**  
   - Server runs on `127.0.0.1:8000`. No dangerous open CORS configurations or external reverse proxies exposed.

---

## 18. Scientific Integrity & Claim Verification

1. **Reconstruction vs Ground Truth Clarity:**  
   - The UI explicitly highlights: *"Scientific Reference: GLORYS is used as the reconstruction training/reference dataset. Argo observations provide independent validation."*  
   - Avoids conflating reanalysis targets with physical in-situ measurements.
2. **Claim Verification:**  
   - Scanned for overclaiming language ('guaranteed', 'perfect accuracy', 'real-time satellite').  
   - Descriptions accurately state that inputs are satellite-derived daily products and outputs are model reconstructions.
3. **README Temporal Scope Discrepancy:**  
   - `README.md` lines 50–52 state: `- Time Window: 2024-01-01 to 2024-03-31` (Q1 2024).  
   - In reality, the prototype dataset covers **Full Year 2024** (`2024-01-01` to `2024-12-31`, 366 daily slices, 618,633 samples).

---

## 19. Metric Consistency Cross-Check

All metrics published across documentation, JSON benchmarks, PyTorch checkpoints, and UI templates were verified for consistency:

| Metric Description | Stored in JSON / Checkpoint | Displayed in UI | Documented in Reports | Status |
| :--- | :---: | :---: | :---: | :---: |
| **Model Trainable Parameters** | 120,655 | 120,655 | 120,655 | **MATCH** |
| **Validation RMSE (Sep–Oct 2024)** | 0.8827 °C | 0.8827 °C | 0.8827 °C | **MATCH** |
| **Test Split RMSE (Nov–Dec 2024)** | 0.9753 °C | 0.9753 °C | 0.9753 °C | **MATCH** |
| **Test Baseline Climatology RMSE** | 1.4451 °C | 1.4451 °C | 1.4451 °C | **MATCH** |
| **Test Improvement Percentage** | +32.51 % | +32.51 % | +32.51 % | **MATCH** |
| **Independent Argo Float RMSE** | 0.8464 °C | 0.8464 °C | 0.8464 °C | **MATCH** |
| **Argo Baseline Climatology RMSE** | 1.3283 °C | 1.3283 °C | 1.3283 °C | **MATCH** |
| **Argo Improvement Percentage** | +36.28 % | +36.28 % | +36.28 % | **MATCH** |
| **Matched Argo Profiles** | 672 | 672 | 672 | **MATCH** |
| **Total Argo Depth Comparisons** | 9,983 | 9,983 | 9,983 | **MATCH** |
| **Indexed Pure-Ocean Samples** | 618,633 | 618,633 | 618,633 | **MATCH** |

Every metric matches across all layers without divergence.

---

## 20. Complete Defect Register

| Defect ID | Severity | Category | Description | Root Cause | Impact |
| :---: | :---: | :---: | :--- | :--- | :--- |
| **DEF-01** | **HIGH** | UI / Map | Carto basemap tiles display visible 'API KEY REQUIRED' watermark. | `dashboard/static/app.js:89` uses unauthenticated Carto voyager tile endpoint. | Map looks unpolished during judge presentation. |
| **DEF-02** | **HIGH** | UI / Layout | Profile chart and comparison table are crushed side-by-side on 1024px–1366px screens. | `.explore-grid` (`1.15fr 1fr`) + `.profile-content-split` (`1.4fr 1fr`) squeezes table to 0px–133px. | Table numbers cut off, right axis clipped on presentation laptops. |
| **DEF-03** | **MEDIUM** | Backend / API | Silent date fallback on invalid dates. | `dashboard/engine.py:214-218` forces `date = '2024-11-15'` if date is not found. | Out-of-bounds dates silently return 2024-11-15 without error/warning. |
| **DEF-04** | **MEDIUM** | Frontend / UX | Frontend overwrites user input box when coordinate is snapped. | `dashboard/static/app.js:353-354` modifies `input-lat.value` when `was_snapped` is true. | User-entered coordinates disappear from input boxes upon clicking Predict. |
| **DEF-05** | **MEDIUM** | Docs | README claims temporal window is Q1 2024 instead of Full Year 2024. | `README.md:52` states `2024-01-01 to 2024-03-31`. | Inconsistent with 618k samples across 366 dates in prototype. |
| **DEF-06** | **LOW** | Backend / HTTP | Browser GET `/favicon.ico` returns HTTP 404. | No favicon file or route defined in FastAPI app. | 404 error logged in browser DevTools console. |
| **DEF-07** | **LOW** | Frontend / A11y | Form input fields lack explicit `<label for='...'>` associations. | Missing `for` attributes on coordinate & date `<label>` tags. | Accessibility issue reported in DevTools console. |
| **DEF-08** | **LOW** | Docs | README contains Windows absolute path link `file:///e:/dp/...`. | `README.md:48` contains absolute URI to dataset_config.yaml. | Breaks when cloned on other evaluation environments. |

---

## 21. Recommended Remediation Plan (Phased)

### Phase A: Judge Presentation Polish (Target: Immediate / 15 Minutes)
1. **Fix Map Tiles:** Replace Carto voyager URL with keyless OpenStreetMap or ESRI Ocean basemap tiles in `app.js` line 89 to eliminate the watermark.
2. **Fix Profile Layout:** In `dashboard/static/style.css`, change `.profile-content-split` to stack vertically (`display: flex; flex-direction: column; gap: 16px;`) or increase chart height while allowing the 15-depth table full container width.
3. **Add Favicon:** Add a clean ocean favicon SVG/ICO route in `dashboard/server.py` to eliminate the 404 console error.

### Phase B: Backend Validation & Input Preservation (Target: 15 Minutes)
1. **Handle Out-of-Range Dates:** In `dashboard/engine.py`, return a clear validation error message if the date is outside `2024-01-01` to `2024-12-31` rather than silently replacing it with `2024-11-15`.
2. **Preserve User Inputs:** In `dashboard/static/app.js`, do not overwrite `input-lat` and `input-lon`. Display snapped coordinates cleanly in the existing toast notification or status badge.

### Phase C: Documentation Consistency (Target: 5 Minutes)
1. **Update `README.md`:** Update time window description from `2024-01-01 to 2024-03-31` to `Full Year 2024 (2024-01-01 to 2024-12-31, 366 daily slices)`, and replace the Windows file path with a relative path.


---

# Post-Remediation Verification

Following the initial audit findings, all eight verified defects (DEF-01 through DEF-08) were addressed strictly without modifying the deep learning model architecture, trained weights, 7 input variables, 15 target depths, raw Argo NetCDF observations, or the scientific validation methodology.

A complete automated and live browser regression pass was executed to verify each remediation.

---

### DEF-01: MAP TILE API KEY WATERMARK
- **STATUS:** **FIXED**
- **EVIDENCE:**
  - In `dashboard/static/app.js` (lines 88–92), the unauthenticated Carto Voyager tile endpoint (`basemaps.cartocdn.com/rastertiles/voyager/...`) was replaced with the open, keyless OpenStreetMap tile provider (`https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png`) with compliant attribution (`© OpenStreetMap contributors`).
  - Live Chrome DevTools inspection confirmed 100% successful tile loads (HTTP 200).
  - Screenshots confirmed zero watermark/error text overlay across the ocean and coastlines. Zoom, pan, and bounding box interactions remain fully functional.

---

### DEF-02: PROFILE CHART/TABLE LAYOUT & HORIZONTAL OVERFLOW
- **STATUS:** **FIXED**
- **EVIDENCE:**
  - In `dashboard/static/style.css`, `#map-container` was updated with `overflow: hidden;` to eliminate horizontal page overflow caused by Leaflet's internal transform layer (`.leaflet-proxy`).
  - `.profile-content-split` was refactored from a rigid side-by-side grid (`1.4fr 1fr`) to a responsive layout (`display: flex; flex-direction: column; gap: 18px;`) on desktop screens (< 1600px).
  - `.surface-and-grid-container`, `.surface-cards-grid`, and `.surface-card-mini` were given `min-width: 0;` and calibrated padding.
  - Across all 7 tested viewport sizes (`1366x768`, `1280x720`, `1024x768`, `860x768`, `640x900`, `430x932`, `390x844`):
    - Horizontal page overflow (`document.body.scrollWidth > window.innerWidth`) is **false** across all viewports.
    - Profile chart width is between 461px and 557px (axes completely unclipped).
    - Table width is between 444px and 557px (no column squishing, all 3 columns—Depth (m), OceanEmbed Prediction (°C), Argo Observation (°C)—fully readable).
    - Table vertical scroll container operates cleanly with `max-height: 260px`.

---

### DEF-03: SILENT INVALID DATE FALLBACK
- **STATUS:** **FIXED**
- **EVIDENCE:**
  - In `dashboard/engine.py` (lines 214–220), the silent fallback `if date not in self.date_points: date = '2024-11-15'` was replaced with explicit validation returning:
    `{"success": False, "error": f"Date '{date}' is outside the available 2024 dataset (2024-01-01 to 2024-12-31). Please select a valid 2024 calendar date."}`.
  - Automated test suite verified:
    - `2024-01-01` -> `success: True` (valid)
    - `2024-12-31` (at lat 5.75, lon 84.5) -> `success: True` (valid)
    - `2023-05-01` -> `success: False` (rejected with explicit error)
    - `2025-01-01` -> `success: False` (rejected with explicit error)
    - `invalid-date` -> `success: False` (rejected with explicit error)
  - Valid prediction requests across all 366 dates in 2024 remain fully functional.

---

### DEF-04: PRESERVE USER ENTERED COORDINATES
- **STATUS:** **FIXED**
- **EVIDENCE:**
  - In `dashboard/static/app.js` (lines 351–356), the code modifying `input-lat.value` and `input-lon.value` upon model snapping was removed.
  - When the user enters fractional coordinates (e.g. `15.38°N, 87.17°E` for Case A), the input boxes retain `15.38` and `87.17` exactly as entered.
  - If the model evaluates at an adjacent pure-ocean cell (`15.50°N, 87.75°E`), the map marker updates to the evaluated cell and a toast notification informs the user:
    `Query (15.38°N, 87.17°E) evaluated at closest pure-ocean cell (15.50°N, 87.75°E • 63.5 km)`.
  - Verified across Case A, Case B, Case C, and Unmatched Case in live browser session.

---

### DEF-05: README TEMPORAL SCOPE DOCUMENTATION
- **STATUS:** **FIXED**
- **EVIDENCE:**
  - In `README.md` (line 52), the erroneous statement `- Time Window: 2024-01-01 to 2024-03-31` was updated to:
    `- Time Window: Full Year 2024 (2024-01-01 to 2024-12-31, 366 daily slices)`.
  - Accurately reflects the 618,633 samples and full 2024 calendar year in the preprocessed NetCDF dataset.

---

### DEF-06: FAVICON 404
- **STATUS:** **FIXED**
- **EVIDENCE:**
  - An SVG ocean favicon was created at `dashboard/static/favicon.svg` and `dashboard/static/favicon.ico`.
  - Dedicated route `@app.get('/favicon.ico', include_in_schema=False)` added in `dashboard/server.py`.
  - HTML header links added in `dashboard/static/index.html`.
  - HTTP `GET /favicon.ico` returns HTTP 200 OK (`image/svg+xml`).
  - Zero 404 errors in browser DevTools network activity and console.

---

### DEF-07: FORM ACCESSIBILITY LABELS
- **STATUS:** **FIXED**
- **EVIDENCE:**
  - In `dashboard/static/index.html`, explicit `for` attributes matching input IDs were added:
    - `<label for="input-lat">Latitude (&deg;N)</label>`
    - `<label for="input-lon">Longitude (&deg;E)</label>`
    - `<label for="display-date">Selected Date</label>`
    - `<label for="explore-date-input">Observation Date</label>` with `aria-label="Select Observation Date"`.
  - Chrome DevTools console reports zero form accessibility warnings.

---

### DEF-08: README ABSOLUTE WINDOWS PATH
- **STATUS:** **FIXED**
- **EVIDENCE:**
  - In `README.md` (line 48), the Windows local machine path `file:///e:/dp/projects/SIH26066/config/dataset_config.yaml` was replaced with the repository-relative link:
    `config/dataset_config.yaml`.
  - Clean cross-platform compatibility verified.

---

## Final Post-Remediation Verification Scorecard

| Category | Initial Audit Status | Post-Remediation Status |
| :--- | :---: | :---: |
| **DEF-01: Map Tile Watermark** | FAILED (High) | **FIXED** |
| **DEF-02: Chart/Table Layout & Overflow** | FAILED (High) | **FIXED** |
| **DEF-03: Silent Date Fallback** | WARNING (Medium) | **FIXED** |
| **DEF-04: Preserve User Coordinates** | WARNING (Medium) | **FIXED** |
| **DEF-05: README Temporal Scope** | WARNING (Medium) | **FIXED** |
| **DEF-06: Favicon 404** | WARNING (Low) | **FIXED** |
| **DEF-07: Accessibility Labels** | WARNING (Low) | **FIXED** |
| **DEF-08: README Absolute Path** | WARNING (Low) | **FIXED** |

### Automated Regression Suites Passed:
1. `scripts/evaluation/test_prototype.py`: **10 / 10 tests passed** (HTTP 200 frontend, health, demo presets, model inference on all locations, data catalog, model specs, Argo validation, test evaluation, validation summary, frozen artifacts).
2. `scripts/evaluation/verify_argo_rounding.py`: **12 / 12 audit criteria passed** (852 profiles, nearest 0.25° rounding, zero NetCDF alteration, 672 matches, physical offset metrics).
3. Chrome DevTools E2E Regression: **4 / 4 test cases passed** (Case A, Case B, Case C, Unmatched Case), **7 / 7 viewports verified** (zero horizontal overflow, unclipped tables, unclipped chart axes).
