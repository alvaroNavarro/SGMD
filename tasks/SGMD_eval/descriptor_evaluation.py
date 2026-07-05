import argparse
import csv
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
import yaml


REQUIRED_KEYS = {"descriptors", "frame_ids", "poses"}


def resolve_path(config_path, value):
    value = os.path.expanduser(os.path.expandvars(value))
    if "$" in value:
        raise ValueError("Unresolved environment variable in path: {}".format(value))
    if not os.path.isabs(value):
        value = os.path.join(os.path.dirname(config_path), value)
    return os.path.abspath(value)


def load_descriptor_artifact(path):
    try:
        artifact = torch.load(
            path, map_location="cpu", weights_only=True
        )
    except TypeError:
        artifact = torch.load(path, map_location="cpu")
    missing = REQUIRED_KEYS.difference(artifact)
    if missing:
        raise ValueError(
            "Descriptor artifact is missing keys: {}".format(sorted(missing))
        )

    descriptors = torch.as_tensor(artifact["descriptors"]).float()
    frame_ids = torch.as_tensor(artifact["frame_ids"]).long()
    poses = torch.as_tensor(artifact["poses"]).float()

    if descriptors.ndim != 2:
        raise ValueError("descriptors must have shape [N, D]")
    if frame_ids.ndim != 1 or frame_ids.shape[0] != descriptors.shape[0]:
        raise ValueError("frame_ids must have shape [N]")
    if poses.shape[0] != descriptors.shape[0]:
        raise ValueError("poses and descriptors must contain the same N samples")
    if not torch.isfinite(descriptors).all():
        raise ValueError("descriptors contain NaN or infinite values")

    descriptors = F.normalize(descriptors, p=2, dim=1)
    return artifact, descriptors, frame_ids, poses


def positions_from_poses(poses):
    if poses.ndim == 3 and poses.shape[1:] == (4, 4):
        return poses[:, :3, 3]
    if poses.ndim == 2 and poses.shape[1] >= 3:
        return poses[:, :3]
    raise ValueError("poses must have shape [N, 4, 4] or [N, >=3]")


def build_temporal_submaps(
    descriptors,
    frame_ids,
    poses,
    window_size=20,
    stride=10,
):
    window_size = int(window_size)
    stride = int(stride)
    if window_size < 1 or stride < 1:
        raise ValueError("submap window_size and stride must be positive")
    if descriptors.shape[0] < window_size:
        raise ValueError(
            "Not enough frames ({}) for a {}-frame submap".format(
                descriptors.shape[0], window_size
            )
        )

    submap_descriptors = []
    submap_frame_ids = []
    submap_poses = []

    for start in range(
        0, descriptors.shape[0] - window_size + 1, stride
    ):
        end = start + window_size
        center = start + (window_size - 1) // 2
        submap_descriptors.append(descriptors[start:end].mean(dim=0))
        submap_frame_ids.append(
            torch.round(frame_ids[start:end].float().mean()).long()
        )

        pose = poses[center].clone()
        if pose.shape == (4, 4):
            pose[:3, 3] = poses[start:end, :3, 3].mean(dim=0)
        else:
            pose[:3] = poses[start:end, :3].mean(dim=0)
        submap_poses.append(pose)

    return (
        F.normalize(torch.stack(submap_descriptors), p=2, dim=1),
        torch.stack(submap_frame_ids),
        torch.stack(submap_poses),
    )


class DescriptorEvaluator:
    def __init__(
        self,
        descriptors,
        frame_ids,
        poses,
        k_values,
        distance_thresholds,
        temporal_exclusion,
        query_stride=1,
    ):
        self.descriptors = descriptors
        self.frame_ids = frame_ids
        self.positions = positions_from_poses(poses)
        self.k_values = sorted(set(int(k) for k in k_values))
        self.distance_thresholds = sorted(
            set(float(value) for value in distance_thresholds)
        )
        self.temporal_exclusion = int(temporal_exclusion)
        self.query_stride = max(1, int(query_stride))

    def evaluate(self):
        similarities = torch.matmul(self.descriptors, self.descriptors.T)
        spatial_distances = torch.cdist(self.positions, self.positions)
        max_k = max(self.k_values)

        hits = {
            radius: {k: 0 for k in self.k_values}
            for radius in self.distance_thresholds
        }
        reciprocal_rank = {radius: [] for radius in self.distance_thresholds}
        eligible_queries = {radius: 0 for radius in self.distance_thresholds}
        best_errors = {k: [] for k in self.k_values}
        candidate_rows = []
        query_rows = []

        n_samples = self.descriptors.shape[0]
        for query_idx in range(0, n_samples, self.query_stride):
            temporal_mask = (
                torch.abs(self.frame_ids - self.frame_ids[query_idx])
                > self.temporal_exclusion
            )
            temporal_mask[query_idx] = False
            valid_indices = torch.nonzero(
                temporal_mask, as_tuple=False
            ).flatten()
            if valid_indices.numel() == 0:
                continue

            valid_scores = similarities[query_idx, valid_indices]
            ranking = valid_indices[
                torch.argsort(valid_scores, descending=True)
            ]
            ranked_distances = spatial_distances[query_idx, ranking]
            top_candidates = ranking[:max_k]

            row = {
                "query_index": int(query_idx),
                "query_frame_id": int(self.frame_ids[query_idx]),
            }

            for radius in self.distance_thresholds:
                positives = ranked_distances <= radius
                has_positive = bool(positives.any())
                row["eligible_{}m".format(radius)] = int(has_positive)
                if not has_positive:
                    continue

                eligible_queries[radius] += 1
                first_positive = int(
                    torch.nonzero(positives, as_tuple=False)[0].item()
                )
                reciprocal_rank[radius].append(1.0 / (first_positive + 1))

                for k in self.k_values:
                    found = bool(positives[:k].any())
                    hits[radius][k] += int(found)
                    row["recall_{}m_at_{}".format(radius, k)] = int(found)

            for k in self.k_values:
                error = float(ranked_distances[:k].min().item())
                best_errors[k].append(error)
                row["best_error_at_{}".format(k)] = error

            query_rows.append(row)

            for rank, candidate_idx in enumerate(top_candidates, start=1):
                candidate_rows.append(
                    {
                        "query_index": int(query_idx),
                        "query_frame_id": int(self.frame_ids[query_idx]),
                        "rank": rank,
                        "candidate_index": int(candidate_idx),
                        "candidate_frame_id": int(
                            self.frame_ids[candidate_idx]
                        ),
                        "cosine_similarity": float(
                            similarities[query_idx, candidate_idx].item()
                        ),
                        "spatial_distance_m": float(
                            spatial_distances[query_idx, candidate_idx].item()
                        ),
                    }
                )

        metrics = {
            "num_descriptors": int(n_samples),
            "num_queries": len(query_rows),
            "temporal_exclusion": self.temporal_exclusion,
            "query_stride": self.query_stride,
            "k_values": self.k_values,
            "distance_thresholds_m": self.distance_thresholds,
            "recall_at_k": {},
            "mrr": {},
            "best_spatial_error_p90_at_k_m": {},
        }

        for radius in self.distance_thresholds:
            key = "{}m".format(radius)
            denominator = max(eligible_queries[radius], 1)
            metrics["recall_at_k"][key] = {
                str(k): hits[radius][k] / denominator
                for k in self.k_values
            }
            values = reciprocal_rank[radius]
            metrics["mrr"][key] = float(np.mean(values)) if values else 0.0
            metrics.setdefault("eligible_queries", {})[key] = int(
                eligible_queries[radius]
            )

        for k in self.k_values:
            metrics["best_spatial_error_p90_at_k_m"][str(k)] = (
                float(np.percentile(best_errors[k], 90))
                if best_errors[k] else None
            )

        return metrics, query_rows, candidate_rows


def write_csv(path, rows):
    if not rows:
        return
    fieldnames = sorted({key for row in rows for key in row})
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_from_config(config_path):
    with open(config_path, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    descriptor_file = resolve_path(config_path, config["descriptor_file"])
    output_dir = resolve_path(config_path, config["output_dir"])
    os.makedirs(output_dir, exist_ok=True)

    _, descriptors, frame_ids, poses = load_descriptor_artifact(
        descriptor_file
    )
    representation = config.get("representation", "frame").lower()
    submap_config = config.get("submap", {})
    if representation == "submap":
        descriptors, frame_ids, poses = build_temporal_submaps(
            descriptors,
            frame_ids,
            poses,
            window_size=submap_config.get("window_size", 20),
            stride=submap_config.get("stride", 10),
        )
    elif representation != "frame":
        raise ValueError("representation must be 'frame' or 'submap'")

    evaluator = DescriptorEvaluator(
        descriptors=descriptors,
        frame_ids=frame_ids,
        poses=poses,
        k_values=config.get("k_values", [1, 5, 10, 20]),
        distance_thresholds=config.get(
            "distance_thresholds", [5.0, 10.0, 20.0]
        ),
        temporal_exclusion=config.get("temporal_exclusion", 50),
        query_stride=config.get("query_stride", 1),
    )
    metrics, query_rows, candidate_rows = evaluator.evaluate()
    metrics["representation"] = representation
    if representation == "submap":
        metrics["submap"] = {
            "window_size": int(submap_config.get("window_size", 20)),
            "stride": int(submap_config.get("stride", 10)),
            "descriptor_pooling": "mean_then_l2_normalize",
            "position_pooling": "mean",
        }

    metrics_path = os.path.join(output_dir, "metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    write_csv(os.path.join(output_dir, "per_query.csv"), query_rows)
    write_csv(os.path.join(output_dir, "candidates.csv"), candidate_rows)

    print(json.dumps(metrics, indent=2))
    print("Saved retrieval evaluation to {}".format(output_dir))
    return metrics


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate SGMD retrieval from a descriptor artifact."
    )
    parser.add_argument("config", help="Path to the retrieval YAML config.")
    args = parser.parse_args()
    run_from_config(os.path.abspath(args.config))


if __name__ == "__main__":
    main()
