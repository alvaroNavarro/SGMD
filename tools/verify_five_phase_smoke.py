#!/usr/bin/env python3
"""Validate five-phase smoke outputs and resumable checkpoint contracts."""

import argparse
import json
from pathlib import Path

import torch


PHASES = (
    (1, "phase_01_fusion", 0),
    (2, "phase_02_refinement", 1),
    (3, "phase_03_segmentation_joint", 2),
    (4, "phase_04_descriptor", 3),
    (5, "phase_05_full_joint", 4),
)


def load_checkpoint(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()

    results = []
    for phase, directory, expected_epoch in PHASES:
        phase_dir = args.run_dir / "phases" / directory
        checkpoint_path = (
            phase_dir / "checkpoint" / "checkpoint_latest.pth"
        )
        metrics_path = phase_dir / "validation_metrics.jsonl"
        if not checkpoint_path.is_file():
            raise FileNotFoundError(checkpoint_path)
        if not metrics_path.is_file():
            raise FileNotFoundError(metrics_path)

        checkpoint = load_checkpoint(checkpoint_path)
        if checkpoint["epoch"] != expected_epoch:
            raise ValueError("{} has the wrong epoch".format(directory))
        if checkpoint["phase"] != phase:
            raise ValueError("{} has the wrong phase".format(directory))

        records = [
            json.loads(line)
            for line in metrics_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if not records or records[-1]["phase"] != phase:
            raise ValueError("{} has no matching metrics".format(directory))

        memory = checkpoint.get("descriptor_memory_bank")
        results.append({
            "phase": phase,
            "epoch": expected_epoch,
            "checkpoint": str(checkpoint_path),
            "validation_records": len(records),
            "descriptor_memory_size": (
                int(memory.shape[0])
                if memory is not None
                else 0
            ),
            "status": "passed",
        })

    if results[3]["descriptor_memory_size"] <= 0:
        raise ValueError("Phase 4 did not persist descriptor memory")
    if results[4]["descriptor_memory_size"] <= 0:
        raise ValueError("Phase 5 did not persist descriptor memory")

    print(json.dumps({
        "run_dir": str(args.run_dir),
        "phases": results,
        "status": "passed",
    }, indent=2))


if __name__ == "__main__":
    main()
