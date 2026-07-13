#!/usr/bin/env python3
import argparse
import csv
import json
import os
import sys
from collections import defaultdict

import numpy as np
import torch
import yaml


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


def resolve_path(config_path, value):
    value = os.path.expanduser(os.path.expandvars(value))
    if "$" in value:
        raise ValueError("Unresolved environment variable in path: {}".format(value))
    if not os.path.isabs(value):
        value = os.path.join(REPO_ROOT, value)
    return os.path.abspath(value)


def load_yaml(path):
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def read_csv_rows(path):
    with open(path, "r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    if not rows:
        return
    fieldnames = sorted({key for row in rows for key in row})
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_descriptor_metadata(path):
    try:
        artifact = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        artifact = torch.load(path, map_location="cpu")
    frame_ids = torch.as_tensor(artifact["frame_ids"]).long().numpy()
    return frame_ids


def load_learning_map(dataset_config_path, num_classes):
    cfg = load_yaml(dataset_config_path)
    learning_map = {int(k): int(v) for k, v in cfg["learning_map"].items()}
    class_names = {int(k): str(v) for k, v in cfg.get("mapped_class_name", {}).items()}
    lut_size = max(learning_map.keys()) + 1
    lut = np.zeros(lut_size, dtype=np.int64)
    for raw_label, mapped_label in learning_map.items():
        lut[raw_label] = mapped_label
    return lut, class_names


def mapped_labels_from_file(label_path, learning_lut):
    raw = np.fromfile(label_path, dtype=np.uint32)
    semantic = raw & 0xFFFF
    mapped = np.zeros_like(semantic, dtype=np.int64)
    in_lut = semantic < learning_lut.shape[0]
    mapped[in_lut] = learning_lut[semantic[in_lut]]
    return mapped


def histogram_for_labels(labels, num_classes, allowed_classes):
    hist = np.bincount(labels, minlength=num_classes).astype(np.float64)[:num_classes]
    mask = np.zeros(num_classes, dtype=bool)
    mask[allowed_classes] = True
    hist[~mask] = 0.0
    total = hist.sum()
    if total > 0:
        hist /= total
    return hist


def build_frame_signatures(dataset_root, sequence, frame_ids, dataset_config_path, signature_cfg):
    num_classes = int(signature_cfg.get("num_classes", 20))
    semantic_classes = [int(v) for v in signature_cfg["semantic_classes"]]
    landmark_classes = [int(v) for v in signature_cfg["landmark_classes"]]
    learning_lut, class_names = load_learning_map(dataset_config_path, num_classes)

    seq_dir = os.path.join(dataset_root, "{:02d}".format(int(sequence)))
    label_dir = os.path.join(seq_dir, "labels")
    semantic = []
    landmark = []
    frame_rows = []

    for frame_id in frame_ids:
        label_path = os.path.join(label_dir, "{:06d}.label".format(int(frame_id)))
        if not os.path.isfile(label_path):
            raise FileNotFoundError("Missing SemanticKITTI label file: {}".format(label_path))
        labels = mapped_labels_from_file(label_path, learning_lut)
        sem_hist = histogram_for_labels(labels, num_classes, semantic_classes)
        land_hist = histogram_for_labels(labels, num_classes, landmark_classes)
        semantic.append(sem_hist)
        landmark.append(land_hist)
        frame_rows.append(
            {
                "frame_id": int(frame_id),
                "num_points": int(labels.shape[0]),
                "semantic_mass": float(sem_hist.sum()),
                "landmark_mass": float(np.bincount(labels, minlength=num_classes)[landmark_classes].sum() / max(labels.shape[0], 1)),
            }
        )

    return np.stack(semantic), np.stack(landmark), class_names, frame_rows


def build_submap_signatures(frame_semantic, frame_landmark, frame_ids, window_size, stride):
    sub_semantic = []
    sub_landmark = []
    sub_frame_ids = []
    for start in range(0, frame_semantic.shape[0] - window_size + 1, stride):
        end = start + window_size
        sem = frame_semantic[start:end].mean(axis=0)
        land = frame_landmark[start:end].mean(axis=0)
        sem = sem / sem.sum() if sem.sum() > 0 else sem
        land = land / land.sum() if land.sum() > 0 else land
        sub_semantic.append(sem)
        sub_landmark.append(land)
        sub_frame_ids.append(int(np.rint(frame_ids[start:end].mean())))
    return np.stack(sub_semantic), np.stack(sub_landmark), np.asarray(sub_frame_ids, dtype=np.int64)


def histogram_intersection(a, b):
    if a.sum() <= 0:
        return None
    return float(np.minimum(a, b).sum())


def cosine_similarity(a, b):
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 0:
        return None
    return float(np.dot(a, b) / denom)


def evaluate_candidates(candidates, semantic_signatures, landmark_signatures, top_k):
    by_query = defaultdict(list)
    for row in candidates:
        by_query[int(row["query_index"])].append(row)
    for rows in by_query.values():
        rows.sort(key=lambda item: int(item["rank"]))

    pair_rows = []
    query_rows = []
    aggregate = {
        "mean_submap_semantic_consistency_at_k": {},
        "mean_submap_landmark_consistency_at_k": {},
        "mean_submap_semantic_cosine_at_k": {},
        "mean_submap_landmark_cosine_at_k": {},
        "valid_semantic_pairs_at_k": {},
        "valid_landmark_pairs_at_k": {},
    }

    for query_idx, rows in sorted(by_query.items()):
        q_sem = semantic_signatures[query_idx]
        q_land = landmark_signatures[query_idx]
        per_query = {"query_index": query_idx}
        for k in top_k:
            top_rows = rows[:k]
            sem_values = []
            land_values = []
            sem_cos_values = []
            land_cos_values = []
            for row in top_rows:
                candidate_idx = int(row["candidate_index"])
                sem = histogram_intersection(q_sem, semantic_signatures[candidate_idx])
                land = histogram_intersection(q_land, landmark_signatures[candidate_idx])
                sem_cos = cosine_similarity(q_sem, semantic_signatures[candidate_idx])
                land_cos = cosine_similarity(q_land, landmark_signatures[candidate_idx])
                if sem is not None:
                    sem_values.append(sem)
                if land is not None:
                    land_values.append(land)
                if sem_cos is not None:
                    sem_cos_values.append(sem_cos)
                if land_cos is not None:
                    land_cos_values.append(land_cos)
                if int(row["rank"]) <= max(top_k):
                    pair_rows.append(
                        {
                            "query_index": query_idx,
                            "candidate_index": candidate_idx,
                            "rank": int(row["rank"]),
                            "query_frame_id": int(row["query_frame_id"]),
                            "candidate_frame_id": int(row["candidate_frame_id"]),
                            "cosine_similarity_descriptor": float(row["cosine_similarity"]),
                            "spatial_distance_m": float(row["spatial_distance_m"]),
                            "semantic_consistency": sem if sem is not None else "",
                            "landmark_consistency": land if land is not None else "",
                            "semantic_cosine": sem_cos if sem_cos is not None else "",
                            "landmark_cosine": land_cos if land_cos is not None else "",
                        }
                    )
            per_query["semantic_consistency_at_{}".format(k)] = float(np.mean(sem_values)) if sem_values else ""
            per_query["landmark_consistency_at_{}".format(k)] = float(np.mean(land_values)) if land_values else ""
        query_rows.append(per_query)

    for k in top_k:
        sem_all = []
        land_all = []
        sem_cos_all = []
        land_cos_all = []
        for query_idx, rows in by_query.items():
            q_sem = semantic_signatures[query_idx]
            q_land = landmark_signatures[query_idx]
            for row in rows[:k]:
                candidate_idx = int(row["candidate_index"])
                sem = histogram_intersection(q_sem, semantic_signatures[candidate_idx])
                land = histogram_intersection(q_land, landmark_signatures[candidate_idx])
                sem_cos = cosine_similarity(q_sem, semantic_signatures[candidate_idx])
                land_cos = cosine_similarity(q_land, landmark_signatures[candidate_idx])
                if sem is not None:
                    sem_all.append(sem)
                if land is not None:
                    land_all.append(land)
                if sem_cos is not None:
                    sem_cos_all.append(sem_cos)
                if land_cos is not None:
                    land_cos_all.append(land_cos)
        aggregate["mean_submap_semantic_consistency_at_k"][str(k)] = float(np.mean(sem_all)) if sem_all else None
        aggregate["mean_submap_landmark_consistency_at_k"][str(k)] = float(np.mean(land_all)) if land_all else None
        aggregate["mean_submap_semantic_cosine_at_k"][str(k)] = float(np.mean(sem_cos_all)) if sem_cos_all else None
        aggregate["mean_submap_landmark_cosine_at_k"][str(k)] = float(np.mean(land_cos_all)) if land_cos_all else None
        aggregate["valid_semantic_pairs_at_k"][str(k)] = len(sem_all)
        aggregate["valid_landmark_pairs_at_k"][str(k)] = len(land_all)

    return aggregate, query_rows, pair_rows


def run_from_config(config_path):
    cfg = load_yaml(config_path)
    descriptor_file = resolve_path(config_path, cfg["descriptor_file"])
    candidates_file = resolve_path(config_path, cfg["candidates_file"])
    output_dir = resolve_path(config_path, cfg["output_dir"])
    dataset_root = resolve_path(config_path, cfg["dataset_root"])
    dataset_config_path = resolve_path(config_path, cfg["dataset_config_path"])
    os.makedirs(output_dir, exist_ok=True)

    descriptor_frame_ids = load_descriptor_metadata(descriptor_file)
    frame_semantic, frame_landmark, class_names, frame_rows = build_frame_signatures(
        dataset_root=dataset_root,
        sequence=int(cfg["sequence"]),
        frame_ids=descriptor_frame_ids,
        dataset_config_path=dataset_config_path,
        signature_cfg=cfg["signature"],
    )

    representation = cfg.get("representation", "frame").lower()
    signature_frame_ids = descriptor_frame_ids
    semantic_signatures = frame_semantic
    landmark_signatures = frame_landmark
    if representation == "submap":
        submap = cfg.get("submap", {})
        semantic_signatures, landmark_signatures, signature_frame_ids = build_submap_signatures(
            frame_semantic,
            frame_landmark,
            descriptor_frame_ids,
            int(submap.get("window_size", 20)),
            int(submap.get("stride", 10)),
        )
    elif representation != "frame":
        raise ValueError("representation must be 'frame' or 'submap'")

    candidates = read_csv_rows(candidates_file)
    top_k = sorted({int(v) for v in cfg.get("top_k", [1, 5, 10, 20])})
    metrics, query_rows, pair_rows = evaluate_candidates(candidates, semantic_signatures, landmark_signatures, top_k)
    metrics.update(
        {
            "representation": representation,
            "num_signatures": int(semantic_signatures.shape[0]),
            "num_candidate_rows": int(len(candidates)),
            "top_k": top_k,
            "similarity_definition": "histogram_intersection_on_l1_normalized_class_histograms",
            "semantic_classes": [int(v) for v in cfg["signature"]["semantic_classes"]],
            "landmark_classes": [int(v) for v in cfg["signature"]["landmark_classes"]],
            "landmark_class_names": cfg["signature"].get("landmark_class_names", {}),
        }
    )

    np.savez_compressed(
        os.path.join(output_dir, "semantic_signatures.npz"),
        frame_ids=signature_frame_ids,
        semantic=semantic_signatures,
        landmark=landmark_signatures,
    )
    with open(os.path.join(output_dir, "metrics.json"), "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    write_csv(os.path.join(output_dir, "per_query_consistency.csv"), query_rows)
    write_csv(os.path.join(output_dir, "candidate_consistency.csv"), pair_rows)
    write_csv(os.path.join(output_dir, "frame_signature_summary.csv"), frame_rows)

    print(json.dumps(metrics, indent=2))
    print("Saved semantic consistency evaluation to {}".format(output_dir))
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Evaluate semantic and landmark consistency over retrieved candidates.")
    parser.add_argument("config", help="Path to semantic consistency YAML.")
    args = parser.parse_args()
    run_from_config(os.path.abspath(args.config))


if __name__ == "__main__":
    main()
