#!/usr/bin/env python3
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(metrics_path):
    with open(metrics_path, "r", encoding="utf-8") as handle:
        metrics = json.load(handle)
    out_dir = os.path.dirname(metrics_path)
    ks = [int(v) for v in metrics["top_k"]]
    semantic = [metrics["mean_submap_semantic_consistency_at_k"][str(k)] for k in ks]
    landmark = [metrics["mean_submap_landmark_consistency_at_k"][str(k)] for k in ks]
    sem_cos = [metrics["mean_submap_semantic_cosine_at_k"][str(k)] for k in ks]
    land_cos = [metrics["mean_submap_landmark_cosine_at_k"][str(k)] for k in ks]

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(ks, semantic, marker="o", linestyle="--", linewidth=1.8, label="Semantic consistency")
    ax.plot(ks, landmark, marker="D", linestyle="--", linewidth=1.8, label="Landmark consistency")
    ax.set_xlabel("Top-K retrieved candidates")
    ax.set_ylabel("Histogram-intersection consistency")
    ax.set_title("{} semantic consistency".format(metrics.get("representation", "retrieval")).title())
    ax.set_ylim(0.0, 1.02)
    ax.grid(True, linestyle=":", linewidth=0.6, alpha=0.6)
    ax.legend()
    fig.tight_layout()
    out_path = os.path.join(out_dir, "semantic_landmark_consistency_at_k.png")
    fig.savefig(out_path, dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(ks, sem_cos, marker="o", linestyle="--", linewidth=1.8, label="Semantic cosine")
    ax.plot(ks, land_cos, marker="D", linestyle="--", linewidth=1.8, label="Landmark cosine")
    ax.set_xlabel("Top-K retrieved candidates")
    ax.set_ylabel("Cosine similarity")
    ax.set_title("{} signature cosine similarity".format(metrics.get("representation", "retrieval")).title())
    ax.set_ylim(0.0, 1.02)
    ax.grid(True, linestyle=":", linewidth=0.6, alpha=0.6)
    ax.legend()
    fig.tight_layout()
    cosine_path = os.path.join(out_dir, "semantic_landmark_cosine_at_k.png")
    fig.savefig(cosine_path, dpi=220)
    plt.close(fig)
    print("Saved {}".format(out_path))
    print("Saved {}".format(cosine_path))


def main():
    parser = argparse.ArgumentParser(description="Plot semantic/landmark consistency metrics.")
    parser.add_argument("metrics_json")
    args = parser.parse_args()
    plot(os.path.abspath(args.metrics_json))


if __name__ == "__main__":
    main()
