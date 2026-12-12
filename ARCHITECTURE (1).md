# OceanEmbed: System Architecture

| | |
|---|---|
| **Project** | OceanEmbed, Subsurface Ocean Temperature Reconstruction (SIH 2026, PS 26066) |
| **Document** | Architecture overview |
| **Related** | [REQUIREMENTS.md](REQUIREMENTS.md), [PROJECT_PLAN.md](PROJECT_PLAN.md) |

The diagrams below are written in Mermaid and render automatically on GitHub.

---

## 1. System overview

OceanEmbed turns satellite surface observations into a subsurface temperature profile. It has four layers: data acquisition, preprocessing, modelling and presentation.

```mermaid
flowchart LR
    subgraph SRC[Public data sources]
        A1[NOAA OISST<br/>SST]
        A2[SMAP<br/>SSS]
        A3[DUACS<br/>SLA]
        A4[OSCAR<br/>currents]
        A5[CCMP<br/>winds]
        A6[GLORYS12V1<br/>target]
        A7[Argo<br/>validation]
    end

    SRC --> B[Download scripts<br/>scripts/download]
    B --> C[Raw data<br/>data/raw]
    C --> D[Preprocessing<br/>src/data, scripts/preprocess]
    D --> E[Processed datasets<br/>train / val / test]
    E --> F[Training<br/>scripts/train]
    F --> G[Checkpoint<br/>checkpoints/oceanembed_best.pt]
    G --> H[Evaluation<br/>scripts/evaluation]
    A7 --> H
    H --> I[Metrics JSON<br/>checkpoints/*.json]
    G --> J[FastAPI backend<br/>dashboard/server.py]
    I --> J
    J --> K[Web dashboard<br/>dashboard/static]
```

---

## 2. Layers and responsibilities

| Layer | Folder | Responsibility |
|---|---|---|
| Configuration | `config/` | One YAML file holds the region, dates, depths, dataset IDs, splits and training settings. |
| Acquisition | `scripts/download/` | One downloader per source, a master script, retry logic and a download manifest. |
| Preprocessing | `src/data/`, `scripts/preprocess/` | Regridding, daily aggregation, depth interpolation, patch extraction, standardisation, splitting. |
| Modelling | `src/models/` | The CNN model and the climatological baseline. |
| Training | `scripts/train/` | Training loop, early stopping, checkpointing and resuming. |
| Evaluation | `scripts/evaluation/` | Test-set metrics, Argo validation and analysis. |
| Presentation | `dashboard/`, `run_dashboard.py` | REST API, inference engine and browser interface. |

**Design principle:** every stage reads from and writes to files with a fixed format, so each stage can be re-run on its own.

---

## 3. Data pipeline

```mermaid
flowchart TD
    R1[Raw sources<br/>0.125° to 0.25°, daily or 6-hourly] --> S1[Regrid to common<br/>81 x 81 grid at 0.25°]
    S1 --> S2[Aggregate 6-hourly<br/>winds to daily means]
    S2 --> S3[Interpolate GLORYS<br/>to 15 target depths]
    S3 --> S4[Keep ocean points<br/>with depth of 1000 m or more]
    S4 --> S5[Extract 5 x 5 patch<br/>around each valid point]
    S5 --> S6[Standardise channels<br/>using training statistics only]
    S6 --> S7{Split by date}
    S7 --> T1[Train<br/>1 Jan to 31 Aug<br/>460,750 samples]
    S7 --> T2[Validation<br/>1 Sep to 31 Oct<br/>92,240 samples]
    S7 --> T3[Test<br/>1 Nov to 31 Dec<br/>65,643 samples]
```

Key decisions:

- **Common grid:** all inputs are brought to 0.25° so that a 5 × 5 patch covers about 1.25° × 1.25°.
- **Chronological split:** splitting by date, not at random, prevents neighbouring days from leaking between sets.
- **Training-only statistics:** channel means and standard deviations come from the training split alone and are saved in `data/processed/normalization.json`.
- **Complete-case policy:** points shallower than 1000 m are excluded, so no missing values need to be filled.

### Input and output tensors

| Tensor | Shape | Description |
|---|---|---|
| Input `X` | `[B, 7, 5, 5]` | Channels: `sst`, `sss`, `sla`, `current_u`, `current_v`, `wind_u`, `wind_v` |
| Target `y` | `[B, 15]` | Temperature in °C at 0, 5, 10, 20, 30, 50, 75, 100, 125, 150, 200, 300, 500, 700, 1000 m |

---

## 4. Model architecture

```mermaid
flowchart TD
    X["Input [B, 7, 5, 5]"] --> C1["Conv 3x3, 7 to 32, pad 1<br/>BatchNorm, ReLU<br/>[B, 32, 5, 5]"]
    C1 --> C2["Conv 3x3, 32 to 64, pad 0<br/>BatchNorm, ReLU<br/>[B, 64, 3, 3]"]
    C2 --> C3["Conv 3x3, 64 to 128, pad 0<br/>BatchNorm, ReLU<br/>[B, 128, 1, 1]"]
    C3 --> F["Flatten [B, 128]"]
    F --> E["Linear 128 to 64, ReLU, Dropout 0.1<br/>OCEAN EMBEDDING [B, 64]"]
    E --> D1["Linear 64 to 128, ReLU, Dropout 0.1"]
    D1 --> D2["Linear 128 to 64, ReLU"]
    D2 --> D3["Linear 64 to 15<br/>no activation"]
    D3 --> Y["Output [B, 15] in °C"]
```

The model has three parts:

1. **Encoder** reads the 5 × 5 patch with three 3 × 3 convolutions. The spatial size shrinks from 5 × 5 to 3 × 3 to 1 × 1, so no pooling layer is needed and the final features see the whole patch.
2. **Embedding** compresses the 128 features into a 64-number summary of the local ocean state. It can be reused for other tasks.
3. **Decoder** is a small MLP that predicts all 15 depths at once, which keeps the vertical profile consistent. It outputs temperature in °C directly.

### Parameter count

| Component | Parameters |
|---|---|
| Conv block 1 (with BatchNorm) | 2,112 |
| Conv block 2 (with BatchNorm) | 18,624 |
| Conv block 3 (with BatchNorm) | 74,112 |
| Embedding layer | 8,256 |
| Decoder | 17,551 |
| **Total** | **120,655** |

To reproduce these numbers and see the tensor shape after every stage, run:

```bash
python scripts/inspect/model_summary.py
```

### Baseline
The comparison model predicts the mean training-set temperature at each depth (a climatological baseline). Any useful model must beat it.

---

## 5. Training setup

| Setting | Value |
|---|---|
| Loss | Mean squared error |
| Optimiser | AdamW, learning rate 1e-3, weight decay 1e-4 |
| Batch size | 256 |
| Scheduler | Reduce on plateau (factor 0.5, patience 5), monitored on validation RMSE |
| Early stopping | Patience 10 epochs |
| Maximum epochs | 50 |
| Dropout | 0.1 |
| Random seed | 42 |
| Output | Best checkpoint plus `training_history.json` |

---

## 6. Evaluation architecture

```mermaid
flowchart LR
    M[Trained model] --> P1[Predict on test split]
    GL[GLORYS target] --> P1
    BL[Climatological baseline] --> P1
    P1 --> R1[Test metrics<br/>test_evaluation.json]

    AR[Argo profiles<br/>quality-controlled] --> P2[Match by date and<br/>nearest grid point]
    M --> P2
    P2 --> R2[Argo metrics<br/>argo_validation.json]

    R1 --> RP[Validation analysis<br/>validation_analysis.json]
    R2 --> RP
```

Two independent checks are used:

- **Test split:** compares predictions with the GLORYS reanalysis on unseen dates.
- **Argo validation:** compares predictions with real float measurements that were never used for training.

Metrics reported: RMSE, MAE, bias, Pearson r and R², overall and per depth.

---

## 7. Inference and dashboard flow

```mermaid
sequenceDiagram
    participant U as Browser
    participant S as FastAPI server
    participant E as Inference engine
    participant M as Model
    participant D as Processed dataset

    U->>S: POST /api/predict (lat, lon, date)
    S->>E: predict(lat, lon, date)
    E->>E: Validate bounding box and date
    E->>D: Find nearest valid ocean point
    D-->>E: Standardised 5 x 5 patch
    E->>M: Forward pass
    M-->>E: Temperature at 15 depths
    E-->>S: Profile plus comparison data
    S-->>U: JSON response
    U->>U: Draw map marker and profile chart
```

- The engine rejects locations outside 5–25°N and 80–100°E.
- It snaps the requested location to the nearest valid ocean point on the 0.25° grid. If that point is more than 250 km away, it returns an error with suggested demo locations.
- If the requested date is not in the 2024 dataset, the engine silently falls back to 2024-11-15 instead of reporting an error. This should be made explicit to the user in a future change.
- The dashboard reads the stored satellite patch for the chosen date and place. It does not fetch new satellite data live.
- The processed `.nc` files are needed at this step. They are git-ignored and must be generated with the download and preprocessing scripts.

### REST endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/health` | Service and model status |
| POST | `/api/predict` | Predict a profile |
| GET | `/api/demo-locations` | Preset locations |
| GET | `/api/data-catalog` | Input data descriptions |
| GET | `/api/model-specs` | Architecture details |
| GET | `/api/validation-argo` | Argo metrics |
| GET | `/api/test-evaluation` | Test metrics |

---

## 8. Repository map

```
oceanembed/
├── config/dataset_config.yaml     Configuration
├── scripts/
│   ├── download/                  Layer: acquisition
│   ├── preprocess/                Layer: preprocessing
│   ├── train/                     Layer: training
│   ├── evaluation/                Layer: evaluation
│   └── inspect/                   Utilities
├── src/
│   ├── data/                      Dataset and preprocessing code
│   └── models/                    Model and baseline
├── dashboard/                     Layer: presentation
├── checkpoints/                   Weights and metric reports
├── data/                          Raw and processed data
└── docs/                          Documentation
```

---

## 9. Design decisions and trade-offs

| Decision | Reason | Trade-off |
|---|---|---|
| Small CNN with about 120K parameters | Runs on a laptop CPU and trains quickly | Limited capacity for complex deep-ocean signals |
| 5 × 5 patch input | Captures local eddies and gradients | Ignores larger-scale context |
| All depths predicted jointly | Keeps profiles vertically coherent | One shared loss weights all depths equally |
| GLORYS as training target | Gives complete daily subsurface fields | Inherits the reanalysis' own errors |
| Argo kept for validation only | Gives an honest, independent test | Argo coverage is sparse |
| Date-based split | Avoids temporal leakage | Only one year, so seasonal generalisation across years is untested |

---

## 10. Extension points

- **New input variables:** add a channel in the configuration and the dataset constants, then retrain.
- **Larger patches or new architectures:** replace the encoder in `src/models/oceanembed.py`.
- **Different loss:** change the criterion in `scripts/train/train.py` (for example, depth-weighted MSE).
- **Other regions or years:** change the region and date range in `config/dataset_config.yaml` and re-run the pipeline.
- **New API features:** add routes in `dashboard/server.py` and methods in `dashboard/engine.py`.
