# OceanEmbed: Software Requirements Specification

| | |
|---|---|
| **Project** | OceanEmbed, Subsurface Ocean Temperature Reconstruction |
| **Context** | Smart India Hackathon 2026, Problem Statement 26066 |
| **Document status** | Version 1.0 |
| **Date** | 7 December 2026 |
| **Repository** | https://github.com/KaviBharathi643/oceanembed |

---

## 1. Introduction

### 1.1 Purpose
This document defines what OceanEmbed must do, the data and technology it depends on, and the criteria used to judge whether it succeeds. It is the reference for design, development, testing and evaluation.

### 1.2 Background
Satellites observe only the surface of the ocean. Temperature below the surface drives cyclone intensification, monsoon behaviour, marine ecosystems and fisheries, yet it is measured only by sparse instruments such as Argo floats and research ships. Reanalysis products such as GLORYS provide complete subsurface fields, but they are produced with delay and heavy computation.

### 1.3 Problem Statement
Estimate the vertical temperature profile of the upper ocean (0 to 1000 m) at any point and day in the Bay of Bengal using only satellite-observable surface variables, and learn a reusable compact representation (an embedding) of the local ocean state.

### 1.4 Scope

**In scope**
- Acquisition and preprocessing of seven surface input variables, a reanalysis target and in-situ validation data.
- A deep learning model that predicts temperature at 15 depths and exposes a 64-dimensional embedding.
- Quantitative evaluation against a climatological baseline and against independent Argo observations.
- An interactive web dashboard for demonstration and exploration.

**Out of scope**
- Forecasting future ocean states (the system reconstructs the present state only).
- Variables other than temperature (salinity profiles, currents at depth).
- Regions outside the Bay of Bengal and years other than 2024.
- Coastal and shelf waters shallower than 1000 m.
- Operational, real-time data ingestion.

### 1.5 Definitions
| Term | Meaning |
|---|---|
| SST | Sea surface temperature |
| SSS | Sea surface salinity |
| SLA | Sea level anomaly, a proxy for thermocline depth and eddies |
| `thetao` | Potential temperature of seawater, the model target |
| GLORYS | Global ocean reanalysis from Copernicus Marine |
| Argo | Global array of autonomous profiling floats |
| Patch | A 5 × 5 grid-cell window of input data around a target location |
| Embedding | A learned 64-number vector summarising the local ocean state |
| Baseline | A model that predicts the training-set mean temperature at each depth |

---

## 2. Overall Description

### 2.1 System perspective
OceanEmbed is a self-contained pipeline with four stages:

1. **Acquisition**: download raw data from five providers.
2. **Preprocessing**: harmonise to a common grid, extract patches, standardise and split.
3. **Modelling**: train and evaluate the CNN against the baseline.
4. **Presentation**: serve predictions and evaluation results through a web dashboard.

### 2.2 User classes
| User | Needs |
|---|---|
| Hackathon evaluators | A working demo, clear metrics, credible validation |
| Oceanography students and researchers | Reproducible code, documented data sources, reusable embeddings |
| Developers extending the project | Clean modular code, central configuration, documentation |

### 2.3 Operating environment
- Python 3.10 or newer on Windows, Linux or macOS.
- CPU is sufficient for inference and dashboard use. A GPU is optional for training.
- Internet access for data download; modern web browser for the dashboard.

### 2.4 Assumptions and dependencies
- Provider accounts (Copernicus Marine, NASA Earthdata) remain free and available.
- Source dataset identifiers listed in the configuration remain valid.
- GLORYS reanalysis is an acceptable training proxy for true ocean temperature.

---

## 3. Data Requirements

### 3.1 Input variables (7 channels, in fixed order)

| # | Channel | Dataset | Native resolution | Role |
|---|---|---|---|---|
| 0 | `sst` | NOAA OISST v2.1 | 0.25°, daily | Surface thermal state |
| 1 | `sss` | SMAP RSS L3 (8-day running mean) | 0.25° | Freshwater influence, barrier layers |
| 2 | `sla` | DUACS L4 | 0.125°, daily | Thermocline depth proxy, eddies |
| 3 | `current_u` | OSCAR v2.0 | 0.25°, daily | Zonal surface current |
| 4 | `current_v` | OSCAR v2.0 | 0.25°, daily | Meridional surface current |
| 5 | `wind_u` | CCMP v3.1 | 0.25°, 6-hourly | Zonal wind forcing |
| 6 | `wind_v` | CCMP v3.1 | 0.25°, 6-hourly | Meridional wind forcing |

### 3.2 Training target
GLORYS12V1 potential temperature (`thetao`), native 0.083° resolution, interpolated to **15 depths**: 0, 5, 10, 20, 30, 50, 75, 100, 125, 150, 200, 300, 500, 700 and 1000 m.

### 3.3 Independent validation data
Argo float temperature and pressure profiles from the Coriolis / Ifremer ERDDAP service. Argo data must never be used for training or model selection.

### 3.4 Spatial and temporal domain
| Parameter | Value |
|---|---|
| Latitude | 5°N to 25°N |
| Longitude | 80°E to 100°E |
| Target grid | 81 × 81 points at 0.25° |
| Period | 2024-01-01 to 2024-12-31 (366 days) |

### 3.5 Data splits
| Split | Period | Samples |
|---|---|---|
| Train | 1 Jan – 31 Aug 2024 | 460,750 |
| Validation | 1 Sep – 31 Oct 2024 | 92,240 |
| Test | 1 Nov – 31 Dec 2024 | 65,643 |

Splits must be **chronological and non-overlapping** to prevent temporal leakage.

### 3.6 Data quality rules
- Only ocean points with bathymetry of at least 1000 m are used (complete-case strategy), with no padding of missing values.
- Argo profiles are kept only when temperature and pressure quality flags equal 1, pressure is non-negative and temperature lies between −2 °C and 40 °C.
- Normalisation statistics (mean and standard deviation per channel) are computed on the training split only and stored in `normalization.json`.

---

## 4. Functional Requirements

### 4.1 Data acquisition
| ID | Requirement | Priority |
|---|---|---|
| FR-01 | The system shall download each of the seven data sources through its own script. | Must |
| FR-02 | A single command shall run all downloaders in a controlled order. | Must |
| FR-03 | A test mode shall download only a short window (3 days) to verify access before a full run. | Must |
| FR-04 | Full downloads shall require an explicit flag to prevent accidental large transfers. | Should |
| FR-05 | Downloaders shall retry failed requests with back-off and write a manifest of completed files. | Must |
| FR-06 | Credentials shall be read from environment variables and never stored in source code. | Must |

### 4.2 Preprocessing
| ID | Requirement | Priority |
|---|---|---|
| FR-07 | The system shall regrid all sources to a common 0.25° grid. | Must |
| FR-08 | The system shall aggregate 6-hourly winds to daily vector means. | Must |
| FR-09 | The system shall interpolate GLORYS temperature to the 15 target depths. | Must |
| FR-10 | The system shall extract a 5 × 5 patch around each valid grid point (5,929 interior centres per day). | Must |
| FR-11 | The system shall standardise inputs using training-set statistics only. | Must |
| FR-12 | The system shall write train, validation and test files and a preprocessing report. | Must |
| FR-13 | Verification scripts shall confirm tensor shapes, value ranges and absence of missing values. | Should |

### 4.3 Modelling
| ID | Requirement | Priority |
|---|---|---|
| FR-14 | The model shall accept a tensor of shape [B, 7, 5, 5] and output [B, 15] in °C. | Must |
| FR-15 | The model shall expose a method returning the 64-dimensional embedding. | Must |
| FR-16 | A climatological baseline shall be implemented for comparison. | Must |
| FR-17 | Training shall support a learning-rate scheduler, early stopping, checkpointing and resuming. | Must |
| FR-18 | Training shall be reproducible through a fixed random seed. | Must |

### 4.4 Evaluation
| ID | Requirement | Priority |
|---|---|---|
| FR-19 | The system shall report RMSE, MAE, bias, Pearson r and R² overall and for each depth. | Must |
| FR-20 | The system shall report improvement over the baseline as a percentage. | Must |
| FR-21 | The system shall validate predictions against quality-controlled Argo profiles, matched by calendar date and nearest grid point. | Must |
| FR-22 | Evaluation results shall be saved as JSON so the dashboard can display them. | Must |

### 4.5 Dashboard and API
| ID | Requirement | Priority |
|---|---|---|
| FR-23 | The API shall return a predicted temperature profile for a given latitude, longitude and date. | Must |
| FR-24 | Requests outside 5–25°N, 80–100°E shall be rejected with a clear validation error. | Must |
| FR-25 | The dashboard shall show an interactive map for selecting locations. | Must |
| FR-26 | The dashboard shall plot the predicted profile and, where available, the GLORYS target and Argo observations. | Must |
| FR-27 | The dashboard shall display model specifications, input data catalogue and evaluation metrics. | Should |
| FR-28 | The dashboard shall provide preset demo locations. | Should |
| FR-29 | The application shall start with a single command. | Must |

---

## 5. Non-Functional Requirements

### 5.1 Performance
| ID | Requirement |
|---|---|
| NFR-01 | A single profile prediction shall return in under 2 seconds on a standard laptop CPU. |
| NFR-02 | The model shall remain small (about 120,000 parameters) so it runs without a GPU. |
| NFR-03 | The full preprocessing run should complete within a few minutes (measured at about 77 seconds). |

### 5.2 Accuracy targets
| ID | Requirement | Current result |
|---|---|---|
| NFR-04 | Overall test RMSE shall be lower than the climatological baseline. | 0.975 °C vs 1.445 °C (met) |
| NFR-05 | Overall Argo RMSE shall be lower than the baseline. | 0.846 °C vs 1.328 °C (met) |
| NFR-06 | Absolute overall bias shall stay below 0.5 °C. | −0.38 °C test, −0.007 °C Argo (met) |
| NFR-07 | Skill shall be reported honestly per depth, including depths where the model does not beat the baseline. | Met (30 m and below 300 m) |

### 5.3 Reproducibility
- All settings live in `config/dataset_config.yaml`.
- Random seeds are fixed and stored in the checkpoint.
- Package versions are pinned as minimums in `requirements.txt`.

### 5.4 Security
- Credentials are stored only in `.env`, which is excluded from version control.
- Checkpoints and datasets are read-only from the dashboard.
- API inputs are validated with typed schemas.

### 5.5 Usability
- A new user shall be able to run the dashboard by following the README.
- Error messages shall state which field is invalid and why.

### 5.6 Maintainability
- Code is organised into `src`, `scripts` and `dashboard` with clear responsibilities.
- Modules include docstrings describing inputs, outputs and shapes.

### 5.7 Portability
- Runs on Windows, Linux and macOS with Python 3.10 or newer.
- The dashboard bundles its JavaScript libraries (Leaflet, Chart.js, Lucide) so it works without a CDN.

### 5.8 Legal and licensing
- Source data licences and attribution requirements of Copernicus Marine, NOAA, NASA and Argo must be respected.
- Raw data files are not redistributed through the repository.

---

## 6. External Interfaces

### 6.1 Data providers
| Provider | Access method |
|---|---|
| Copernicus Marine | `copernicusmarine` Python client (login required) |
| NASA PO.DAAC | `earthaccess` library (Earthdata login required) |
| NOAA PSL | OPeNDAP / HTTPS (open) |
| Ifremer Coriolis | ERDDAP tabledap (open) |

### 6.2 REST API
| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/health` | Service and model status |
| POST | `/api/predict` | Body: `lat`, `lon`, `date`; returns predicted profile |
| GET | `/api/predict-get` | Same prediction through query parameters |
| GET | `/api/demo-locations` | Preset locations |
| GET | `/api/data-catalog` | Input dataset descriptions |
| GET | `/api/model-specs` | Architecture and parameter counts |
| GET | `/api/validation-argo` | Argo validation metrics |
| GET | `/api/test-evaluation` | Test-set metrics |
| GET | `/api/validation-summary` | Validation-split summary |

---

## 7. Technology Requirements

| Layer | Technology |
|---|---|
| Language | Python 3.10+ |
| Numerical computing | NumPy, SciPy, pandas |
| Geoscience data | xarray, netCDF4, h5netcdf, zarr, dask |
| Data access | copernicusmarine, earthaccess, argopy, requests, python-dotenv |
| Machine learning | PyTorch, scikit-learn |
| Backend | FastAPI, Uvicorn, Pydantic |
| Front end | HTML, CSS, JavaScript, Leaflet, Chart.js |
| Optional UI | Streamlit |
| Visualisation | matplotlib, seaborn, plotly |
| Version control | Git and GitHub |

> **Gap found in the current repository:** `requirements.txt` does not list `fastapi`, `uvicorn` or `pydantic`, although `run_dashboard.py` and `dashboard/server.py` import them. These must be added.

---

## 8. Constraints
- **Time:** the project follows a fixed hackathon timeline.
- **Compute:** training and inference must be feasible on a standard laptop.
- **Data volume:** raw data exceeds practical Git limits, so it is excluded from the repository.
- **Single year:** only 2024 is processed, so seasonal generalisation across years is untested.

---

## 9. Risks

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Provider outage or changed dataset ID | Medium | High | Test mode, manifest, configuration-driven IDs, documented fallbacks |
| Overfitting (validation stops improving after epoch 5) | Observed | Medium | Early stopping, dropout, best-checkpoint saving; future: stronger regularisation |
| Weak skill at 30 m and below 300 m | Observed | Medium | Report per-depth results transparently; consider depth-weighted loss |
| Pooled R² looks better than per-depth skill | Observed | Medium | Always present per-depth metrics beside pooled ones |
| Large files exceeding GitHub limits | Medium | Medium | `.gitignore` rules; store large data externally and link it |
| Credentials committed by accident | Low | High | `.env` ignored, `.env.example` provided |

---

## 10. Acceptance Criteria

The project is accepted when all of the following hold:

1. A user can reproduce the pipeline end to end by following the README.
2. The model outperforms the climatological baseline overall on both the test split and Argo observations.
3. Evaluation reports show per-depth metrics, including weaknesses.
4. The dashboard starts with `python run_dashboard.py` and returns a valid profile for any supported location and date.
5. No credentials or raw datasets are present in the repository.
6. Documentation (README, requirements, project plan) is complete and consistent with the code.

---

## 11. Future Enhancements
- Extend to additional years and regions to test generalisation.
- Add salinity profile prediction and uncertainty estimates.
- Try attention-based or larger-patch architectures and depth-weighted losses.
- Evaluate multiple seeds and report confidence intervals.
- Add automated unit tests and continuous integration.
