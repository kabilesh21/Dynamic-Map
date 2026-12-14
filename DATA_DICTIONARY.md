# OceanEmbed: Data Dictionary

| | |
|---|---|
| **Project** | OceanEmbed, Subsurface Ocean Temperature Reconstruction (SIH 2026, PS 26066) |
| **Purpose** | Defines every variable, unit, dimension, file and column used in the project |
| **Related** | [ARCHITECTURE.md](ARCHITECTURE.md), [REQUIREMENTS.md](REQUIREMENTS.md), [DATA_ATTRIBUTION.md](../DATA_ATTRIBUTION.md) |

The values in this document come from the project's own report files and can be re-checked at any time by running:

```bash
python scripts/inspect/inspect_processed_data.py
```

---

## 1. Conventions

| Item | Convention |
|---|---|
| Coordinates | Latitude in °N, longitude in °E (decimal degrees) |
| Dates | ISO format `YYYY-MM-DD`; one value per day |
| Depth | Metres below the surface, positive downwards |
| Temperature | Potential temperature in degrees Celsius (°C) |
| Missing values | `NaN` in arrays, `null` in JSON, empty in CSV |
| Vector components | `u` is eastward (positive towards east); `v` is northward (positive towards north) |
| Grid | Regular latitude–longitude grid, 0.25° spacing |

---

## 2. Study domain and grid

| Property | Value |
|---|---|
| Region | Bay of Bengal |
| Latitude range | 5.0°N to 25.0°N |
| Longitude range | 80.0°E to 100.0°E |
| Grid spacing | 0.25° (about 28 km) |
| Grid size | 81 latitude points × 81 longitude points |
| Period | 1 January 2024 to 31 December 2024 (366 days) |
| Patch size | 5 × 5 grid cells (about 1.25° × 1.25°) |
| Patch centres per day | At most 5,929 (the 77 × 77 interior of the grid) |
| Ocean-only rule | Only points where sea depth is at least 1000 m are kept, with no padding of missing values |

Grid indices: for a sample, `grid_i` is the latitude index and `grid_j` is the longitude index on the 81 × 81 grid, counted from 0 at the south-west corner. For example, `grid_i = 3` is latitude 5.0 + 3 × 0.25 = 5.75°N, and `grid_j = 11` is longitude 80.0 + 11 × 0.25 = 82.75°E.

Observed extent of kept samples: latitude 5.75–20.00°N, longitude 81.00–97.00°E (the part of the domain that satisfies the ocean-only rule on every day).

---

## 3. Input variables (7 channels)

The channel order below is fixed and must be the same in every file and in the model.

| Index | Channel | Meaning | Unit | Source dataset | Why it matters |
|---|---|---|---|---|---|
| 0 | `sst` | Sea surface temperature | °C | NOAA OISST v2.1 | Surface thermal state |
| 1 | `sss` | Sea surface salinity | PSU | SMAP RSS L3 (8-day running mean) | Freshwater influence, layering |
| 2 | `sla` | Sea level anomaly | m | DUACS L4 | Proxy for thermocline depth and eddies |
| 3 | `current_u` | Eastward surface current | m/s | OSCAR v2.0 | Surface circulation |
| 4 | `current_v` | Northward surface current | m/s | OSCAR v2.0 | Surface circulation |
| 5 | `wind_u` | Eastward 10 m wind | m/s | CCMP v3.1 (daily mean of 6-hourly) | Wind forcing, mixing |
| 6 | `wind_v` | Northward 10 m wind | m/s | CCMP v3.1 (daily mean of 6-hourly) | Wind forcing, mixing |

### 3.1 Training-set statistics (physical units)

Used to standardise each channel. Stored in `data/processed/normalization.json`.

| Channel | Mean | Std. dev. | Min | Max |
|---|---|---|---|---|
| `sst` | 29.325 | 1.208 | 23.895 | 33.072 |
| `sss` | 30.497 | 1.683 | 11.681 | 33.785 |
| `sla` | 0.114 | 0.099 | −0.287 | 0.467 |
| `current_u` | 0.001 | 0.264 | −1.340 | 1.708 |
| `current_v` | 0.023 | 0.199 | −1.107 | 1.301 |
| `wind_u` | 0.509 | 4.576 | −10.733 | 15.446 |
| `wind_v` | 1.432 | 4.452 | −9.473 | 15.247 |

### 3.2 Standardisation

Inputs stored in the processed NetCDF files are already standardised:

```
x_standardised = (x_physical − mean) / std
```

To return to physical units, use `x_physical = x_standardised × std + mean`. The target is **not** standardised; it stays in °C.

---

## 4. Target variable

| Property | Value |
|---|---|
| Name | `thetao` (sea water potential temperature) |
| Unit | °C |
| Source | GLORYS12V1 reanalysis (native 0.083°, interpolated to the project grid and depths) |
| Shape per sample | 15 values, one per depth |

### 4.1 Target depths

| Index | Depth (m) | Index | Depth (m) | Index | Depth (m) |
|---|---|---|---|---|---|
| 0 | 0 | 5 | 50 | 10 | 200 |
| 1 | 5 | 6 | 75 | 11 | 300 |
| 2 | 10 | 7 | 100 | 12 | 500 |
| 3 | 20 | 8 | 125 | 13 | 700 |
| 4 | 30 | 9 | 150 | 14 | 1000 |

---

## 5. What one sample is

One **sample** is one calendar day at one grid point:

| Part | Shape | Description |
|---|---|---|
| `X` | `[7, 5, 5]` | Standardised surface variables on the 5 × 5 patch centred on the grid point |
| `y` | `[15]` | GLORYS temperature in °C at the 15 depths at the patch centre |

In a batch of size `B` the model receives `[B, 7, 5, 5]` and returns `[B, 15]`.

---

## 6. Data splits

Splits are by date so that no day appears in more than one split.

| Split | Dates | Days | Samples |
|---|---|---|---|
| Train | 2024-01-01 to 2024-08-31 | 244 | 460,750 |
| Validation | 2024-09-01 to 2024-10-31 | 61 | 92,240 |
| Test | 2024-11-01 to 2024-12-31 | 61 | 65,643 |
| **Total** | | **366** | **618,633** |

Samples per day range from 209 to 2,235 (mean about 1,690), because the number of valid points differs from day to day.

---

## 7. File dictionary

### 7.1 Files tracked in Git (`data/processed/`)

#### `preprocessing_report.json`
Summary written at the end of preprocessing.

| Key | Meaning |
|---|---|
| `project`, `domain`, `period` | Project name, study region and date range |
| `total_days_processed` | Number of days processed (366) |
| `grid` | Grid size, latitude and longitude range, resolution, maximum patch centres per day |
| `target_depths_m` | The 15 depths in metres |
| `input_channels`, `target_channel` | Channel names in model order, and the target variable name |
| `missing_data_strategy` | The ocean-only complete-case rule |
| `sample_counts` | Samples per split and in total |
| `tensor_shapes` | Shapes of `X` and `y` for one sample |
| `normalization_stats` | Copy of the statistics in `normalization.json` |
| `daily_sample_counts_summary` | Minimum, maximum and mean samples per day |
| `execution_time_seconds` | How long preprocessing took |

#### `normalization.json`
One entry per input channel with `mean`, `std`, `min` and `max` in physical units, computed on the training split only.

#### `sample_metadata.csv`
Index of all 618,633 samples, in the same order as the NetCDF files.

| Column | Type | Meaning |
|---|---|---|
| `sample_id` | text | Unique name such as `train_0000000` (split name plus running number) |
| `split` | text | `train`, `val` or `test` |
| `date` | date | Day of the sample |
| `lat` | decimal | Latitude of the patch centre (°N) |
| `lon` | decimal | Longitude of the patch centre (°E) |
| `grid_i` | integer | Latitude index on the 81 × 81 grid |
| `grid_j` | integer | Longitude index on the 81 × 81 grid |

#### `argo_profiles.json`
852 Argo profiles from 30 floats during 2024, with temperatures already placed on the 15 target depths. Each entry has:

| Field | Meaning |
|---|---|
| `platform` | Float identifier (WMO number) |
| `cycle` | Profile cycle number of that float |
| `date` | Date of the profile |
| `lat`, `lon` | Location snapped to the 0.25° grid used for matching |
| `grid_lat`, `grid_lon` | Grid cell coordinates (same as `lat`, `lon`) |
| `raw_lat`, `raw_lon` | Original location reported by the float |
| `z_min`, `z_max` | Shallowest and deepest measured depth (m) |
| `temps` | 15 temperatures in °C at the target depths; `null` where no value is available |

How `temps` is built: measurements are interpolated linearly between observed depths. If the shallowest measurement is at or above 5 m, the 0 m value is set equal to it. Values deeper than the deepest measurement are never extrapolated, so they stay `null`.

#### `argo_profiles_all_852.csv`
A readable table of the same 852 profiles.

| Column | Meaning |
|---|---|
| `Date` | Profile date |
| `Latitude (°N)`, `Longitude (°E)` | Location used for matching |
| `Grid Latitude (°N)`, `Grid Longitude (°E)` | Nearest grid cell |
| `Raw Latitude (°N)`, `Raw Longitude (°E)` | Original float position |
| `Platform` | Float identifier |
| `Cycle` | Profile cycle number |
| `Min Depth (m)`, `Max Depth (m)` | Shallowest and deepest measured depth |
| `Observed Depths Count` | How many of the 15 target depths have a value (822 profiles have all 15) |

Number of profiles with a value at each depth: 829 at 0 and 5 m, 840 at 10 m, 846 at 20 m, 848 from 30 to 500 m, 847 at 700 m and 841 at 1000 m.

Argo coverage in this file spans latitude 5.00–18.25°N and longitude 80.75–91.50°E.

### 7.2 Files generated locally (not tracked in Git)

#### `data/processed/oceanembed_train.nc`, `oceanembed_val.nc`, `oceanembed_test.nc`
NetCDF files that hold the model-ready data for each split.

| Variable | Dimensions | Type | Meaning |
|---|---|---|---|
| `X` | `sample, channel, patch_y, patch_x` | float32 | Standardised input patches |
| `y` | `sample, depth` | float32 | Target temperature profiles in °C |
| `lat`, `lon` | `sample` | float32 | Patch-centre coordinates |
| `grid_i`, `grid_j` | `sample` | int32 | Grid indices |
| `date` | `sample` | text | Date of each sample |

| Coordinate | Values |
|---|---|
| `sample` | 0 to N−1 |
| `channel` | The 7 channel names in order |
| `patch_y`, `patch_x` | 0 to 4 |
| `depth` | The 15 depths in metres |

Global attributes include `project`, `problem_statement`, `split`, `region`, `grid_resolution_deg`, `patch_size`, `patch_radius` (2), `missing_data_strategy`, `num_samples`, `input_standardized` (true) and `target_unit` (degrees_Celsius).

#### `data/raw/`
One sub-folder per source: `sst`, `sss`, `sla`, `currents`, `winds`, `glorys` and `argo`. These hold the original downloaded files and a download log (`acquisition_manifest.jsonl`) written by the download scripts.

### 7.3 Model and result files (`checkpoints/`)

| File | Content |
|---|---|
| `oceanembed_best.pt` | Best trained model weights together with training metadata (epoch, seed, validation RMSE) |
| `training_history.json` | Per-epoch lists: `train_loss`, `val_loss`, `val_rmse`, `lr` |
| `test_evaluation.json` | Test-split results: `overall_test` (RMSE, MAE, bias, Pearson r, R², baseline RMSE, improvement %), `per_depth`, `physical_sanity`, `prediction_variance`, `profile_monotonicity`, `per_depth_means`, `generalization_comparison` |
| `validation_analysis.json` | The same kinds of metrics for the validation split |
| `argo_validation.json` | Argo results: `dataset_summary`, `quality_control`, `collocation`, `overall_metrics`, `per_depth_metrics`, `physical_sanity`, `key_depth_observations`, `independence_audit` |

---

## 8. Metric definitions

| Metric | Meaning |
|---|---|
| RMSE | Root mean squared error in °C; penalises large errors |
| MAE | Mean absolute error in °C |
| Bias | Mean of (prediction − truth) in °C; negative means the model is too cold on average |
| Pearson r | Linear correlation between predictions and truth |
| R² | Share of variance explained; pooled over all depths it looks high because depths differ greatly in temperature, so per-depth values should be used to judge skill |
| Baseline | Predicts the training-set mean temperature at each depth for every sample |
| Improvement % | `(baseline RMSE − model RMSE) / baseline RMSE × 100` |
| Monotonic profile | Temperature that never increases with depth |

---

## 9. Argo quality control

An Argo observation is used only if:

- the temperature quality flag and pressure quality flag both equal 1 (good data),
- pressure is not negative,
- temperature lies strictly between −2 °C and 40 °C.

Argo data are used only for validation. They are never used for training, normalisation, hyperparameter tuning or checkpoint selection (see `independence_audit` in `argo_validation.json`).

---

## 10. Glossary

| Term | Meaning |
|---|---|
| Potential temperature | Temperature a water parcel would have if brought to the surface without heat exchange; removes the pressure effect at depth |
| PSU | Practical salinity unit, the standard unit of ocean salinity |
| Thermocline | Layer where temperature falls rapidly with depth |
| Reanalysis | Model output constrained by observations, giving complete fields in space and time |
| Collocation | Matching a float profile to the nearest model sample in space and time |
| Embedding | The model's 64-number summary of the local ocean state |
