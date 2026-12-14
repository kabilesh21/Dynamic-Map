#!/usr/bin/env python3
"""
==============================================================================
OceanEmbed - Subsurface Ocean Temperature Reconstruction (SIH 26066)
Module: scripts/inspect/inspect_processed_data.py
Description: Summarises the small processed files that are tracked in Git
             (preprocessing report, normalisation statistics, sample index and
             Argo profiles) and checks that they agree with each other. Every
             number printed here is documented in docs/DATA_DICTIONARY.md.

             Uses only the Python standard library, so it runs without PyTorch
             or xarray. The large NetCDF files can optionally be inspected
             with --netcdf when xarray is installed.

Usage (from the repository root):
    python scripts/inspect/inspect_processed_data.py
    python scripts/inspect/inspect_processed_data.py --netcdf
==============================================================================
"""

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

CHANNEL_UNITS = {
    "sst": "degC",
    "sss": "PSU",
    "sla": "m",
    "current_u": "m/s",
    "current_v": "m/s",
    "wind_u": "m/s",
    "wind_v": "m/s",
}


def print_header(title: str) -> None:
    print()
    print("=" * 74)
    print(title)
    print("=" * 74)


def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def show_report(report: dict) -> None:
    print_header("1. Preprocessing report (preprocessing_report.json)")
    print(f"  Domain            : {report['domain']}")
    print(f"  Period            : {report['period']}")
    grid = report["grid"]
    print(f"  Grid              : {grid['num_lats']} x {grid['num_lons']} points at {grid['resolution_deg']} deg")
    print(f"  Interior centres  : {grid['max_interior_centers']} per day (maximum)")
    print(f"  Input channels    : {', '.join(report['input_channels'])}")
    print(f"  Target variable   : {report['target_channel']}")
    print(f"  Target depths (m) : {', '.join(str(int(d)) for d in report['target_depths_m'])}")
    print(f"  Tensor shapes     : X = {tuple(report['tensor_shapes']['X'])}, y = {tuple(report['tensor_shapes']['y'])}")
    print(f"  Missing-data rule : {report['missing_data_strategy']}")
    print(f"  Run time          : {report['execution_time_seconds']} s")
    counts = report["sample_counts"]
    print("  Samples           : " + ", ".join(f"{k} = {v:,}" for k, v in counts.items()))
    daily = report["daily_sample_counts_summary"]
    print(f"  Samples per day   : min {daily['min_per_day']}, max {daily['max_per_day']}, mean {daily['mean_per_day']:.1f}")


def show_normalisation(norm: dict) -> None:
    print_header("2. Normalisation statistics (normalization.json)")
    print(f"  {'Channel':<11}{'Unit':<7}{'Mean':>10}{'Std':>10}{'Min':>10}{'Max':>10}")
    print("  " + "-" * 58)
    for channel, stats in norm.items():
        unit = CHANNEL_UNITS.get(channel, "?")
        print(
            f"  {channel:<11}{unit:<7}{stats['mean']:>10.3f}{stats['std']:>10.3f}"
            f"{stats['min']:>10.3f}{stats['max']:>10.3f}"
        )
    print("  (Statistics were computed on the training split only.)")


def read_sample_metadata(path: Path) -> Dict[str, dict]:
    """Stream the sample index and collect per-split statistics."""
    info: Dict[str, dict] = {}
    with open(path, "r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            split = row["split"]
            entry = info.setdefault(
                split,
                {
                    "count": 0,
                    "date_min": row["date"],
                    "date_max": row["date"],
                    "lat_min": float("inf"),
                    "lat_max": float("-inf"),
                    "lon_min": float("inf"),
                    "lon_max": float("-inf"),
                    "per_day": Counter(),
                },
            )
            lat, lon = float(row["lat"]), float(row["lon"])
            entry["count"] += 1
            entry["date_min"] = min(entry["date_min"], row["date"])
            entry["date_max"] = max(entry["date_max"], row["date"])
            entry["lat_min"] = min(entry["lat_min"], lat)
            entry["lat_max"] = max(entry["lat_max"], lat)
            entry["lon_min"] = min(entry["lon_min"], lon)
            entry["lon_max"] = max(entry["lon_max"], lon)
            entry["per_day"][row["date"]] += 1
    return info


def show_sample_metadata(info: Dict[str, dict]) -> None:
    print_header("3. Sample index (sample_metadata.csv)")
    print(f"  {'Split':<7}{'Samples':>10}{'Days':>6}  {'First date':<12}{'Last date':<12}{'Lat range':<14}{'Lon range'}")
    print("  " + "-" * 76)
    for split in ("train", "val", "test"):
        if split not in info:
            continue
        e = info[split]
        print(
            f"  {split:<7}{e['count']:>10,}{len(e['per_day']):>6}  {e['date_min']:<12}{e['date_max']:<12}"
            f"{e['lat_min']:>5.2f}-{e['lat_max']:<8.2f}{e['lon_min']:>5.2f}-{e['lon_max']:.2f}"
        )


def read_argo(json_path: Path, csv_path: Path) -> Tuple[List[dict], int]:
    profiles = load_json(json_path)
    with open(csv_path, "r", encoding="utf-8", newline="") as handle:
        csv_rows = sum(1 for _ in csv.DictReader(handle))
    return profiles, csv_rows


def show_argo(profiles: List[dict], depths: List[float], csv_rows: int) -> None:
    print_header("4. Argo validation profiles (argo_profiles.json, argo_profiles_all_852.csv)")
    dates = sorted(p["date"] for p in profiles)
    platforms = {p["platform"] for p in profiles}
    lats = [p["lat"] for p in profiles]
    lons = [p["lon"] for p in profiles]
    print(f"  Profiles          : {len(profiles)} (CSV rows: {csv_rows})")
    print(f"  Floats            : {len(platforms)}")
    print(f"  Date range        : {dates[0]} to {dates[-1]}")
    print(f"  Latitude range    : {min(lats):.2f} to {max(lats):.2f}")
    print(f"  Longitude range   : {min(lons):.2f} to {max(lons):.2f}")
    print()
    print(f"  {'Depth (m)':<11}{'Profiles with a value':>24}")
    print("  " + "-" * 35)
    for index, depth in enumerate(depths):
        valid = sum(1 for p in profiles if p["temps"][index] is not None)
        print(f"  {int(depth):<11}{valid:>24}")


def show_netcdf(processed_dir: Path) -> None:
    print_header("5. NetCDF files (optional)")
    try:
        import xarray as xr
    except ImportError:
        print("  xarray is not installed; skipping. Install it with: pip install xarray netCDF4")
        return
    found = False
    for split in ("train", "val", "test"):
        path = processed_dir / f"oceanembed_{split}.nc"
        if not path.is_file():
            print(f"  {path.name}: not found (run the preprocessing step to create it)")
            continue
        found = True
        with xr.open_dataset(path) as ds:
            print(f"  {path.name}: {ds.sizes['sample']:,} samples")
            for name, var in ds.data_vars.items():
                print(f"      {name:<8}{str(tuple(var.dims)):<44}{var.dtype}")
    if not found:
        print("  No NetCDF files present.")


def run_checks(report, norm, info, profiles, csv_rows) -> bool:
    print_header("Consistency checks")
    counts = report["sample_counts"]
    checks = [
        (
            "split counts add up to the reported total",
            counts["train"] + counts["val"] + counts["test"] == counts["total"],
        ),
        (
            "sample index counts match the preprocessing report",
            all(info.get(s, {}).get("count") == counts[s] for s in ("train", "val", "test")),
        ),
        (
            "splits are chronological and do not overlap",
            info["train"]["date_max"] < info["val"]["date_min"]
            and info["val"]["date_max"] < info["test"]["date_min"],
        ),
        (
            "normalisation channels match the report's input channels",
            list(norm.keys()) == report["input_channels"],
        ),
        ("every channel has a positive standard deviation", all(s["std"] > 0 for s in norm.values())),
        (
            "all sample locations lie inside the study domain",
            all(
                5.0 <= e["lat_min"] and e["lat_max"] <= 25.0 and 80.0 <= e["lon_min"] and e["lon_max"] <= 100.0
                for e in info.values()
            ),
        ),
        ("Argo JSON and CSV contain the same number of profiles", len(profiles) == csv_rows),
        (
            "every Argo profile has one value per target depth",
            all(len(p["temps"]) == len(report["target_depths_m"]) for p in profiles),
        ),
    ]
    all_passed = True
    for description, passed in checks:
        print(f"  [{'PASS' if passed else 'FAIL'}] {description}")
        all_passed = all_passed and passed
    return all_passed


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarise OceanEmbed's processed data files.")
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=DEFAULT_PROCESSED_DIR,
        help="Folder holding the processed files (default: data/processed)",
    )
    parser.add_argument("--netcdf", action="store_true", help="Also describe the NetCDF files if present")
    args = parser.parse_args()

    directory: Path = args.processed_dir
    required = [
        "preprocessing_report.json",
        "normalization.json",
        "sample_metadata.csv",
        "argo_profiles.json",
        "argo_profiles_all_852.csv",
    ]
    missing = [name for name in required if not (directory / name).is_file()]
    if missing:
        print(f"Missing files in {directory}: {', '.join(missing)}")
        return 1

    report = load_json(directory / "preprocessing_report.json")
    norm = load_json(directory / "normalization.json")
    info = read_sample_metadata(directory / "sample_metadata.csv")
    profiles, csv_rows = read_argo(directory / "argo_profiles.json", directory / "argo_profiles_all_852.csv")

    show_report(report)
    show_normalisation(norm)
    show_sample_metadata(info)
    show_argo(profiles, report["target_depths_m"], csv_rows)
    if args.netcdf:
        show_netcdf(directory)

    return 0 if run_checks(report, norm, info, profiles, csv_rows) else 1


if __name__ == "__main__":
    sys.exit(main())
