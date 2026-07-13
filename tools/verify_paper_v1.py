#!/usr/bin/env python3
"""Verify SGMD paper-v1 files without starting training."""

import argparse
import hashlib
import json
from pathlib import Path

import yaml


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_schedule(config):
    schedule = config["phase_schedule"]
    expected_start = 0
    phases = []
    for item in schedule:
        if item["start_epoch"] != expected_start:
            raise ValueError("Phase schedule contains a gap or overlap")
        expected_start = item["end_epoch"]
        phases.append(item["phase"])
    if expected_start != config["n_epochs"]:
        raise ValueError("Phase schedule does not end at n_epochs")
    if phases != [1, 2, 3, 4, 5]:
        raise ValueError("paper-v1 must contain phases 1 through 5")


def main():
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        default=repo_root / "artifacts" / "paper_v1_manifest.json",
        type=Path,
    )
    parser.add_argument(
        "--config",
        default=repo_root / "configs" / "paper" / "paper_v1.yaml",
        type=Path,
    )
    parser.add_argument(
        "--skip-checkpoints",
        action="store_true",
        help="Validate contracts without hashing local checkpoint files.",
    )
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))

    validate_schedule(config)
    contract = manifest["training_contract"]
    if config["config_id"] != manifest["release_id"]:
        raise ValueError("Config and manifest release IDs differ")
    if config["train_sequences"] != contract["train_sequences"]:
        raise ValueError("Training sequences differ from the manifest")
    if config["validation_sequences"] != contract["validation_sequences"]:
        raise ValueError("Validation sequences differ from the manifest")
    if (
        config["descriptor"]["loss_variant"]
        != contract["loss_variant"]
    ):
        raise ValueError("Descriptor loss differs from the manifest")

    checkpoint_results = {}
    if not args.skip_checkpoints:
        for key in ("selected_checkpoint", "historical_continuation_start"):
            record = manifest[key]
            path = Path(record["local_path"])
            if not path.is_file():
                raise FileNotFoundError(path)
            actual_size = path.stat().st_size
            if actual_size != record["size_bytes"]:
                raise ValueError("{} size mismatch".format(key))
            actual_hash = sha256(path)
            if actual_hash != record["sha256"]:
                raise ValueError("{} SHA-256 mismatch".format(key))
            checkpoint_results[key] = {
                "path": str(path),
                "sha256": actual_hash,
                "size_bytes": actual_size,
            }

    print(json.dumps({
        "release_id": manifest["release_id"],
        "config": str(args.config),
        "schedule": config["phase_schedule"],
        "checkpoint_results": checkpoint_results,
        "training_code_ready": manifest["compatibility"][
            "sgmd_training_code_ready"
        ],
        "status": "verified",
    }, indent=2))


if __name__ == "__main__":
    main()
