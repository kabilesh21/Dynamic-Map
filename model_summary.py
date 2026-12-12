#!/usr/bin/env python3
"""
==============================================================================
OceanEmbed - Subsurface Ocean Temperature Reconstruction (SIH 26066)
Module: scripts/inspect/model_summary.py
Description: Prints a layer-by-layer summary of the OceanEmbed CNN:
             tensor shapes after every stage, parameter counts per layer and
             per component, and a short self-check of the input/output
             contract documented in docs/ARCHITECTURE.md.

Usage (from the repository root):
    python scripts/inspect/model_summary.py
    python scripts/inspect/model_summary.py --batch-size 8
==============================================================================
"""

import argparse
import os
import sys
from typing import Dict, List, Tuple

import torch
import torch.nn as nn

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.data.dataset import INPUT_CHANNELS, TARGET_DEPTHS  # noqa: E402
from src.models.oceanembed import OceanEmbedModel  # noqa: E402

PATCH_SIZE = 5
EXPECTED_EMBEDDING_DIM = 64


def collect_stage_shapes(model: OceanEmbedModel, x: torch.Tensor) -> List[Tuple[str, Tuple[int, ...]]]:
    """Run one forward pass and record the output shape after each stage."""
    stages = [
        ("encoder.conv1", model.encoder.conv1),
        ("encoder.conv2", model.encoder.conv2),
        ("encoder.conv3", model.encoder.conv3),
        ("encoder (flattened)", model.encoder),
        ("embedding", model.embedding),
        ("decoder", model.decoder),
    ]
    shapes: Dict[str, Tuple[int, ...]] = {}
    handles = []

    def make_hook(label: str):
        def hook(_module, _inputs, output):
            shapes[label] = tuple(output.shape)
        return hook

    for label, module in stages:
        handles.append(module.register_forward_hook(make_hook(label)))

    with torch.no_grad():
        model(x)

    for handle in handles:
        handle.remove()

    return [(label, shapes[label]) for label, _ in stages]


def collect_layer_parameters(model: nn.Module) -> List[Tuple[str, str, int]]:
    """Return (name, layer type, parameter count) for every layer that owns parameters."""
    rows = []
    for name, module in model.named_modules():
        own = sum(p.numel() for p in module.parameters(recurse=False) if p.requires_grad)
        if own > 0:
            rows.append((name, type(module).__name__, own))
    return rows


def print_header(title: str) -> None:
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarise the OceanEmbed CNN architecture.")
    parser.add_argument("--batch-size", type=int, default=1, help="Dummy batch size (default: 1)")
    args = parser.parse_args()

    model = OceanEmbedModel()
    model.eval()

    x = torch.zeros(args.batch_size, len(INPUT_CHANNELS), PATCH_SIZE, PATCH_SIZE)

    print_header("OceanEmbed model summary")
    print(f"Input channels ({len(INPUT_CHANNELS)}): {', '.join(INPUT_CHANNELS)}")
    print(f"Target depths  ({len(TARGET_DEPTHS)}): {', '.join(str(int(d)) for d in TARGET_DEPTHS)} m")
    print(f"Input shape    : {tuple(x.shape)}")

    print_header("Tensor shape after each stage")
    for label, shape in collect_stage_shapes(model, x):
        print(f"  {label:<24} {str(shape):<22}")

    print_header("Parameters per layer")
    print(f"  {'Layer':<32}{'Type':<14}{'Parameters':>12}")
    print("  " + "-" * 58)
    for name, layer_type, count in collect_layer_parameters(model):
        print(f"  {name:<32}{layer_type:<14}{count:>12,}")

    print_header("Parameters per component")
    summary = model.get_parameter_summary()
    for component in ("encoder", "embedding", "decoder"):
        print(f"  {component:<12}{summary[component]:>12,}")
    print("  " + "-" * 24)
    print(f"  {'total':<12}{summary['total']:>12,}")

    print_header("Self-check")
    with torch.no_grad():
        profile = model(x)
        embedding = model.get_embedding(x)

    checks = [
        ("profile shape is [B, 15]", tuple(profile.shape) == (args.batch_size, len(TARGET_DEPTHS))),
        (
            f"embedding shape is [B, {EXPECTED_EMBEDDING_DIM}]",
            tuple(embedding.shape) == (args.batch_size, EXPECTED_EMBEDDING_DIM),
        ),
        ("parameter breakdown adds up to total",
         summary["encoder"] + summary["embedding"] + summary["decoder"] == summary["total"]),
    ]
    all_passed = True
    for description, passed in checks:
        print(f"  [{'PASS' if passed else 'FAIL'}] {description}")
        all_passed = all_passed and passed

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
