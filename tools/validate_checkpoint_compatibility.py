#!/usr/bin/env python3
"""Strictly validate a released checkpoint against the SGMD architecture."""

import argparse
import json
import os
import sys

import torch
import yaml


REPO_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..")
)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from pc_processor.PointRefine.spvcnn import SPVCNN
from pc_processor.descriptor.semantic_learning_descriptor import (
    SemanticGuidedDescriptorHead,
)
from pc_processor.models import MultiModalPerceptionNet


def load_checkpoint(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument(
        "--config",
        default=os.path.join(
            REPO_ROOT,
            "configs",
            "paper",
            "paper_v1.yaml",
        ),
    )
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    checkpoint = load_checkpoint(args.checkpoint)

    model = MultiModalPerceptionNet(
        pcd_channels=5,
        img_channels=3,
        nclasses=int(config["nclasses"]),
        base_channels=int(config["base_channels"]),
        image_backbone=config["img_backbone"],
        imagenet_pretrained=False,
        fusion_module=config["fusion_module"],
    )
    refinement = SPVCNN(
        num_classes=int(config["nclasses"]),
        cr=1.0,
        pres=0.05,
        vres=0.05,
    )
    descriptor = SemanticGuidedDescriptorHead(
        in_channels=int(config["nclasses"]),
        hidden_dim=int(config["descriptor_hidden_dim"]),
        embed_dim=int(config["descriptor_dim"]),
        semantic_dim=int(config["nclasses"]),
    )

    model.load_state_dict(checkpoint["model"], strict=True)
    refinement.load_state_dict(
        checkpoint["refine_module"],
        strict=True,
    )
    descriptor.load_state_dict(
        checkpoint["descriptor_head"],
        strict=True,
    )

    print(json.dumps({
        "checkpoint": os.path.abspath(args.checkpoint),
        "epoch": int(checkpoint["epoch"]),
        "phase": int(checkpoint["phase"]),
        "model_tensors": len(checkpoint["model"]),
        "refinement_tensors": len(checkpoint["refine_module"]),
        "descriptor_tensors": len(checkpoint["descriptor_head"]),
        "strict_loading": "passed",
    }, indent=2))


if __name__ == "__main__":
    main()
