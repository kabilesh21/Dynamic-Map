# OceanEmbed Checkpoints & Evaluation Artifacts

This directory stores the frozen trained model checkpoint and authoritative JSON evaluation outputs for **OceanEmbed** (SIH 2026 Problem Statement 26066).

| File | Description | Key Values |
| :--- | :--- | :--- |
| `oceanembed_best.pt` | Frozen PyTorch checkpoint (`OceanEmbedModel`, 120,655 trainable params, 1,485,072 bytes) | Epoch 5, Seed 42, Val RMSE `0.8827 °C` |
| `training_history.json` | 15-epoch convergence log (`train_loss`, `val_loss`, `val_rmse`, `lr`) | Early stopping after epoch 15 (best = epoch 5) |
| `validation_analysis.json` | Validation metrics on Sep–Oct 2024 (`N = 92,240`, GLORYS12V1) | RMSE `0.8827 °C`, baseline `1.1812 °C` (+25.27%) |
| `test_evaluation.json` | Held-out test metrics on Nov–Dec 2024 (`N = 65,643`, `984,645` pts, GLORYS12V1) | RMSE `0.9753 °C`, baseline `1.4451 °C` (+32.51%), pooled *R* `0.9943`, *R²* `0.9865` |
| `argo_validation.json` | Independent in-situ Argo float validation (`672` collocated profiles, `9,983` pts, 30 floats) | RMSE `0.8464 °C`, baseline `1.3283 °C` (+36.28%), bias `-0.0065 °C`, pooled *R* `0.9950`, *R²* `0.9900` |

> **Note:** Treat the JSON files above as the authoritative source of metrics. `oceanembed_best.pt` is kept frozen and is reused without modification by both the 2024 historical reconstruction engine and the 2025 H1 prototype forecasting demo. Argo observations were never used in training, normalization, hyperparameter tuning, or checkpoint selection.
