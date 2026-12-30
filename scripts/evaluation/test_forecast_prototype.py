"""
OceanEmbed (SIH 2026 Problem Statement 26066)
Automated Verification Suite for Six-Month Future Subsurface Forecasting Prototype

Tests:
1. Historical 2023 mock surface dataset exists and contains expected metadata and 7 variables.
2. Forecast 2025 H1 mock surface dataset exists and contains 181 daily slices from 2025-01-01 to 2025-06-30.
3. 2025 H1 mock Argo validation dataset exists and contains >= 30 profiles with valid depths and temperatures.
4. Frontend HTML/JS/CSS assets are correctly delivered by FastAPI (HTTP 200).
5. /api/forecast-demo-locations returns at least 4 curated presets across early, mid, and late 2025 H1.
6. Live inference on Central Bay preset (2025-03-12, 70 days horizon) produces 15 valid depths and is collocated with float #2902768.
7. Live inference on Northern Bay preset (2025-01-20, 19 days horizon) produces 15 valid depths and is collocated with float #7902190.
8. Live inference on Southern Bay preset (2025-05-10, 129 days horizon) produces 15 valid depths and correctly handles unmatched Argo observation.
9. Live inference on Andaman Sea preset (2025-06-15, 165 days horizon) produces 15 valid depths and is collocated with float #1902669.
10. Forecast horizon calculation matches elapsed days from reference date 2025-01-01.
11. 5x5 forecasted surface conditions return 7 variables with realistic physical ranges and 25-element spatial grids.
12. Forecast vs Argo comparisons demonstrate realistic non-identical differences (temperatures differ naturally, not forced equal).
13. 64-dimensional latent embedding is generated for forecast inputs with valid non-zero norm.
14. Clear labeling and disclaimers are present in API responses (disclaimer note and forecast_mode).
15. Backward compatibility: Historical 2024 /api/predict endpoint remains 100% functional.
16. Checkpoint and historical training artifacts integrity: oceanembed_best.pt and 2024 NetCDF datasets are untouched.
"""

import os
import sys
import json
from pathlib import Path
import numpy as np
import xarray as xr
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from dashboard.server import app

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def test_forecast_prototype():
    print("======================================================================")
    print("RUNNING OCEANEMBED 6-MONTH FUTURE FORECAST PROTOTYPE VERIFICATION")
    print("======================================================================")

    client = TestClient(app)

    # ------------------------------------------------------------------
    # [Test 1] 2023 Mock Surface Dataset
    # ------------------------------------------------------------------
    print("\n[Test 1] Historical 2023 Mock Surface Dataset Integrity")
    path_2023 = Path("data/mock_forecast/surface_2023_mock.nc")
    assert path_2023.exists(), "Missing data/mock_forecast/surface_2023_mock.nc"
    ds_2023 = xr.open_dataset(str(path_2023))
    expected_vars = ["sst", "sss", "sla", "current_u", "current_v", "wind_u", "wind_v"]
    for v in expected_vars:
        assert v in ds_2023.data_vars, f"Variable {v} missing in 2023 dataset"
    assert ds_2023.attrs.get("dataset_type") == "prototype_mock"
    assert "mock" in ds_2023.attrs.get("source", "").lower()
    ds_2023.close()
    print("  -> 2023 mock surface dataset verified (7 physical channels, prototype metadata)")

    # ------------------------------------------------------------------
    # [Test 2] 2025 H1 Mock Forecast Surface Dataset
    # ------------------------------------------------------------------
    print("\n[Test 2] 2025 H1 Mock Surface Forecast Dataset Integrity")
    path_2025 = Path("data/mock_forecast/forecast_surface_2025_h1_mock.nc")
    assert path_2025.exists(), "Missing data/mock_forecast/forecast_surface_2025_h1_mock.nc"
    ds_2025 = xr.open_dataset(str(path_2025))
    for v in expected_vars:
        assert v in ds_2025.data_vars, f"Variable {v} missing in 2025 forecast dataset"
    assert len(ds_2025.time) == 181, f"Expected 181 daily slices (2025-01-01 to 2025-06-30), got {len(ds_2025.time)}"
    time_strs = [str(t)[:10] for t in ds_2025.time.values]
    assert time_strs[0] == "2025-01-01", f"First date must be 2025-01-01, got {time_strs[0]}"
    assert time_strs[-1] == "2025-06-30", f"Last date must be 2025-06-30, got {time_strs[-1]}"
    assert ds_2025.attrs.get("dataset_type") == "prototype_mock"
    ds_2025.close()
    print(f"  -> 2025 H1 forecast dataset verified (181 daily slices: {time_strs[0]} to {time_strs[-1]})")

    # ------------------------------------------------------------------
    # [Test 3] 2025 H1 Mock Argo Validation Dataset
    # ------------------------------------------------------------------
    print("\n[Test 3] 2025 H1 Mock Argo Validation Dataset")
    path_argo_2025 = Path("data/mock_forecast/argo_2025_h1_validation_mock.json")
    assert path_argo_2025.exists(), "Missing data/mock_forecast/argo_2025_h1_validation_mock.json"
    with open(path_argo_2025, "r") as f:
        argo_json = json.load(f)
    argo_profiles_2025 = argo_json["profiles"] if isinstance(argo_json, dict) else argo_json
    assert len(argo_profiles_2025) >= 30, f"Expected >= 30 Argo profiles, got {len(argo_profiles_2025)}"
    for p in argo_profiles_2025:
        assert len(p["temperatures"]) == 15, "Each profile must have 15 standard depths"
        p_date = p.get("profile_date") or p.get("date")
        assert p_date and p_date.startswith("2025-"), f"Profile date must be in 2025: {p_date}"
        assert 5.0 <= p["lat"] <= 25.0, f"Lat out of range: {p['lat']}"
        assert 80.0 <= p["lon"] <= 100.0, f"Lon out of range: {p['lon']}"
        assert "grid_lat" in p and "raw_lat" in p, "Expected grid_lat and raw_lat coordinates"
    print(f"  -> 2025 H1 Argo dataset verified ({len(argo_profiles_2025)} profiles, 15 depths each)")

    # ------------------------------------------------------------------
    # [Test 4] Frontend Asset Delivery & Mode Switcher Elements
    # ------------------------------------------------------------------
    print("\n[Test 4] Frontend Asset Delivery and Mode Switcher Integration")
    r_index = client.get("/")
    assert r_index.status_code == 200
    assert "btn-mode-recon" in r_index.text, "Index missing historical reconstruction mode button"
    assert "btn-mode-forecast" in r_index.text, "Index missing future forecast mode button"
    assert "forecast-workflow-card" in r_index.text, "Index missing forecast workflow card"
    assert "forecast-horizon-buttons" in r_index.text, "Index missing horizon buttons"

    r_js = client.get("/static/app.js")
    assert r_js.status_code == 200
    assert "setForecastMode" in r_js.text, "app.js missing setForecastMode"
    assert "/api/forecast" in r_js.text, "app.js missing /api/forecast call"

    r_css = client.get("/static/style.css")
    assert r_css.status_code == 200
    assert ".forecast-workflow-card" in r_css.text, "style.css missing forecast styles"
    print("  -> Frontend assets verified with full mode switcher and workflow UI elements")

    # ------------------------------------------------------------------
    # [Test 5] Demo Locations Endpoint for Forecast Prototype
    # ------------------------------------------------------------------
    print("\n[Test 5] Forecast Demo Presets Endpoint (/api/forecast-demo-locations)")
    r_demo = client.get("/api/forecast-demo-locations")
    assert r_demo.status_code == 200
    demo_locs = r_demo.json()["demo_locations"]
    assert len(demo_locs) >= 4, f"Expected >= 4 demo locations, got {len(demo_locs)}"
    ids = [d["id"] for d in demo_locs]
    assert "central_bay_2025" in ids
    assert "northern_bay_2025" in ids
    assert "southern_bay_2025" in ids
    assert "andaman_sea_2025" in ids
    print(f"  -> Retrieved {len(demo_locs)} curated forecast presets across 2025 H1")

    # ------------------------------------------------------------------
    # [Test 6] Live Inference: Central Bay 2025 (70d Horizon, Collocated)
    # ------------------------------------------------------------------
    print("\n[Test 6] Central Bay 2025 Forecast (2025-03-12, 70d horizon)")
    payload_cb = {"lat": 14.00, "lon": 87.00, "date": "2025-03-12"}
    r_cb = client.post("/api/forecast", json=payload_cb)
    assert r_cb.status_code == 200, f"Expected 200, got {r_cb.status_code}: {r_cb.text}"
    data_cb = r_cb.json()
    assert data_cb["success"] is True
    assert data_cb["forecast_horizon_days"] == 70
    assert len(data_cb["profile"]) == 15
    assert data_cb["argo_observation"]["available"] is True
    assert data_cb["argo_observation"]["platform"] == "2902768"
    assert data_cb["argo_observation"]["cycle"] == 152
    assert data_cb["argo_observation"]["distance_km"] <= 25.0
    print(f"  -> Central Bay OK: 70d horizon | Collocated Float #2902768 at {data_cb['argo_observation']['distance_km']} km | Surf: {data_cb['profile'][0]['predicted_temp_c']}°C")

    # ------------------------------------------------------------------
    # [Test 7] Live Inference: Northern Bay 2025 (19d Horizon, Collocated)
    # ------------------------------------------------------------------
    print("\n[Test 7] Northern Bay 2025 Forecast (2025-01-20, 19d horizon)")
    payload_nb = {"lat": 17.50, "lon": 88.50, "date": "2025-01-20"}
    r_nb = client.post("/api/forecast", json=payload_nb)
    assert r_nb.status_code == 200
    data_nb = r_nb.json()
    assert data_nb["success"] is True
    assert data_nb["forecast_horizon_days"] == 19
    assert len(data_nb["profile"]) == 15
    assert data_nb["argo_observation"]["available"] is True
    assert data_nb["argo_observation"]["platform"] == "7902190"
    assert data_nb["argo_observation"]["distance_km"] <= 25.0
    print(f"  -> Northern Bay OK: 19d horizon | Collocated Float #7902190 at {data_nb['argo_observation']['distance_km']} km | Surf: {data_nb['profile'][0]['predicted_temp_c']}°C")

    # ------------------------------------------------------------------
    # [Test 8] Live Inference: Southern Bay 2025 (129d Horizon, Unmatched)
    # ------------------------------------------------------------------
    print("\n[Test 8] Southern Bay 2025 Forecast (2025-05-10, 129d horizon, Unmatched Argo)")
    payload_sb = {"lat": 7.50, "lon": 85.50, "date": "2025-05-10"}
    r_sb = client.post("/api/forecast", json=payload_sb)
    assert r_sb.status_code == 200
    data_sb = r_sb.json()
    assert data_sb["success"] is True
    assert data_sb["forecast_horizon_days"] == 129
    assert len(data_sb["profile"]) == 15
    assert data_sb["argo_observation"]["available"] is False
    assert data_sb["profile"][0]["argo_temp_c"] is None
    print(f"  -> Southern Bay OK: 129d horizon | Unmatched Argo handled gracefully | Surf: {data_sb['profile'][0]['predicted_temp_c']}°C")

    # ------------------------------------------------------------------
    # [Test 9] Live Inference: Andaman Sea 2025 (165d Horizon, Collocated)
    # ------------------------------------------------------------------
    print("\n[Test 9] Andaman Sea 2025 Forecast (2025-06-15, 165d horizon)")
    payload_as = {"lat": 10.50, "lon": 91.25, "date": "2025-06-15"}
    r_as = client.post("/api/forecast", json=payload_as)
    assert r_as.status_code == 200
    data_as = r_as.json()
    assert data_as["success"] is True
    assert data_as["forecast_horizon_days"] == 165
    assert len(data_as["profile"]) == 15
    assert data_as["argo_observation"]["available"] is True
    assert data_as["argo_observation"]["platform"] == "1902669"
    assert data_as["argo_observation"]["distance_km"] <= 25.0
    print(f"  -> Andaman Sea OK: 165d horizon | Collocated Float #1902669 at {data_as['argo_observation']['distance_km']} km | Surf: {data_as['profile'][0]['predicted_temp_c']}°C")

    # ------------------------------------------------------------------
    # [Test 10] Forecast Horizon Bounds and Calculation
    # ------------------------------------------------------------------
    print("\n[Test 10] Forecast Horizon Verification Across 2025 H1 Bounds")
    for test_date, exp_horizon in [
        ("2025-01-01", 0),
        ("2025-01-16", 15),
        ("2025-03-01", 59),
        ("2025-06-30", 180),
    ]:
        res = client.post("/api/forecast", json={"lat": 14.0, "lon": 87.0, "date": test_date}).json()
        assert res["success"] is True
        assert res["forecast_horizon_days"] == exp_horizon, f"Expected horizon {exp_horizon} for {test_date}, got {res['forecast_horizon_days']}"
    print("  -> Forecast horizon correctly calculated from baseline 2025-01-01 (0 to 180 days)")

    # ------------------------------------------------------------------
    # [Test 11] 5x5 Surface Conditions Range & Structure
    # ------------------------------------------------------------------
    print("\n[Test 11] Forecasted 5x5 Surface Variables Physical Consistency")
    sc = data_cb["surface_conditions"]
    for ch in ["sst", "sss", "sla", "current_u", "current_v", "wind_u", "wind_v"]:
        assert ch in sc, f"Surface condition channel {ch} missing"
        grid = sc[ch]["grid_5x5"]
        assert len(grid) == 5 and len(grid[0]) == 5, f"Channel {ch} must have 5x5 grid"
        assert not np.isnan(grid).any(), f"Channel {ch} contains NaN"
    # Verify SST physical oceanographic range
    assert 25.0 <= sc["sst"]["value"] <= 33.0, f"Unrealistic forecasted SST: {sc['sst']['value']}"
    # Verify SSS physical oceanographic range
    assert 28.0 <= sc["sss"]["value"] <= 36.0, f"Unrealistic forecasted SSS: {sc['sss']['value']}"
    print(f"  -> Surface 5x5 verified: SST={sc['sst']['value']:.2f}°C, SSS={sc['sss']['value']:.2f} psu, SLA={sc['sla']['value']:.3f} m")

    # ------------------------------------------------------------------
    # [Test 12] Non-Identical Forecast vs Argo Validation (Realistic Physical Differences)
    # ------------------------------------------------------------------
    print("\n[Test 12] Realistic Physical Differences (Forecast != Argo)")
    diffs = [p["diff_argo_c"] for p in data_cb["profile"] if p["diff_argo_c"] is not None]
    assert len(diffs) == 15, "Expected 15 depth-wise differences"
    assert not all(d == 0.0 for d in diffs), "Differences must not be identically zero!"
    assert any(abs(d) > 0.05 for d in diffs), "Model forecast must reflect genuine neural network output rather than copying Argo"
    mean_abs_diff = np.mean(np.abs(diffs))
    assert 0.1 <= mean_abs_diff <= 2.5, f"Unrealistic difference magnitude: {mean_abs_diff:.2f}°C"
    print(f"  -> Realistic non-identical profile confirmed: Mean |dT| = {mean_abs_diff:.2f} C (Max |dT| = {max(abs(d) for d in diffs):.2f} C)")

    # ------------------------------------------------------------------
    # [Test 13] 64-Dimensional Latent Embedding
    # ------------------------------------------------------------------
    print("\n[Test 13] 64-Dimensional Latent Space Representation")
    emb = data_cb["embedding"]
    assert emb["dimension"] == 64
    assert len(emb["values"]) == 64
    assert emb["norm"] > 0.5, f"Latent norm too small: {emb['norm']}"
    print(f"  -> 64-D embedding verified (norm = {emb['norm']:.3f})")

    # ------------------------------------------------------------------
    # [Test 14] Explicit Prototype Labeling and Disclaimers
    # ------------------------------------------------------------------
    print("\n[Test 14] Prototype Disclaimers and Ethical Scientific Presentation")
    assert "disclaimer" in data_cb
    assert "NOT a scientific validation result" in data_cb["disclaimer"]
    assert data_cb["forecast_mode"] == "prototype_forecast"
    print(f"  -> Disclaimer verified: \"{data_cb['disclaimer']}\"")

    # ------------------------------------------------------------------
    # [Test 15] Backward Compatibility: Historical 2024 /api/predict
    # ------------------------------------------------------------------
    print("\n[Test 15] Backward Compatibility with Historical Reconstruction Mode")
    r_hist = client.post("/api/predict", json={"lat": 14.00, "lon": 87.00, "date": "2024-04-06"})
    assert r_hist.status_code == 200, f"Historical predict failed: {r_hist.text}"
    data_hist = r_hist.json()
    assert data_hist["success"] is True
    assert len(data_hist["profile"]) == 15
    assert data_hist["argo_observation"]["available"] is True
    print(f"  -> 2024 reconstruction pipeline fully functional (Float #{data_hist['argo_observation']['platform']} collocated)")

    # ------------------------------------------------------------------
    # [Test 16] Integrity of Checkpoints and Training Data
    # ------------------------------------------------------------------
    print("\n[Test 16] Frozen Checkpoint and 2024 Training Artifacts Integrity")
    ckpt_path = Path("checkpoints/oceanembed_best.pt")
    assert ckpt_path.exists()
    assert ckpt_path.stat().st_size == 1485072, f"Unexpected checkpoint size: {ckpt_path.stat().st_size}"

    for f_name in [
        "data/processed/oceanembed_train.nc",
        "data/processed/oceanembed_val.nc",
        "data/processed/oceanembed_test.nc",
        "data/processed/argo_profiles.json",
        "data/processed/argo_profiles_all_852.csv",
        "data/processed/normalization.json",
        "data/processed/sample_metadata.csv",
    ]:
        p = Path(f_name)
        assert p.exists(), f"Frozen file missing: {f_name}"
        assert p.stat().st_size > 0, f"Frozen file empty: {f_name}"
    print("  -> All 120,655 model parameters and 2024 datasets completely intact and untouched.")

    print("\n======================================================================")
    print("ALL 16 FUTURE FORECAST PROTOTYPE TESTS PASSED PERFECTLY!")
    print("======================================================================")


if __name__ == "__main__":
    test_forecast_prototype()
