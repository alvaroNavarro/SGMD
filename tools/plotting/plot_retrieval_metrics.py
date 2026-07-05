#!/usr/bin/env python3
import argparse
import json
import os

import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(
        description="Plot Recall@K curves from SGMD metrics.json."
    )
    parser.add_argument("metrics", help="Path to retrieval metrics.json.")
    parser.add_argument(
        "--output",
        default=None,
        help="Output image path. Defaults to recall_at_k.png beside metrics.",
    )
    args = parser.parse_args()

    with open(args.metrics, "r", encoding="utf-8") as handle:
        metrics = json.load(handle)

    output = args.output or os.path.join(
        os.path.dirname(os.path.abspath(args.metrics)),
        "recall_at_k.png",
    )

    plt.figure(figsize=(7.0, 4.2))
    for radius, values in metrics["recall_at_k"].items():
        ks = sorted((int(key) for key in values), key=int)
        recall = [values[str(k)] for k in ks]
        plt.plot(ks, recall, marker="o", linewidth=1.8, label=radius)

    plt.xlabel("Top-K retrieved candidates")
    plt.ylabel("Recall@K")
    plt.ylim(0.0, 1.02)
    plt.grid(alpha=0.25)
    plt.legend(title="Spatial threshold")
    plt.tight_layout()
    plt.savefig(output, dpi=200)
    plt.close()
    print("Saved {}".format(output))


if __name__ == "__main__":
    main()
