#!/usr/bin/env python3

import torch
import torch.nn.functional as F


class DescriptorEval:
    """
    Evaluation metrics for global descriptor learning
    using contrastive / InfoNCE training.

    Metrics:
    --------
    - Top1 Accuracy
    - Recall@K
    - Positive Similarity
    - Negative Similarity
    - Embedding Diversity (std)
    """

    def __init__(self,
                 device=torch.device("cpu"),
                 recall_ks=[1, 5, 10],
                 is_distributed=False,
                 chunk_size=512,
                 compute_on_cpu=True,
                 reset_after_compute=False,
                 spatial_positive_distance=5.0,
                 spatial_temporal_window=50):

        self.device = device
        self.recall_ks = recall_ks
        self.is_distributed = is_distributed
        self.chunk_size = chunk_size
        self.compute_on_cpu = compute_on_cpu
        self.reset_after_compute = reset_after_compute
        self.spatial_positive_distance = float(spatial_positive_distance)
        self.spatial_temporal_window = int(spatial_temporal_window)

    # ---------------------------------------------------
    # Reset
    # ---------------------------------------------------
    def reset(self):

        # -----------------------------------------
        # Buffers para acumulación
        # -----------------------------------------
        self.z_i_buffer = []
        self.z_j_buffer = []
        self.spatial_descriptor_buffer = []
        self.spatial_frame_id_buffer = []
        self.spatial_pose_buffer = []

    # ---------------------------------------------------
    # Add batch
    # ---------------------------------------------------
    @torch.no_grad()
    def addBatch(self, z_i, z_j):
        self.z_i_buffer.append(z_i.detach().float().cpu())
        self.z_j_buffer.append(z_j.detach().float().cpu())

    # ---------------------------------------------------
    # Add spatial batch for loop-closure retrieval
    # ---------------------------------------------------
    @torch.no_grad()
    def addSpatialBatch(self, descriptors, frame_ids, poses):
        if descriptors is None:
            return

        descriptors = descriptors.detach().float().cpu()
        frame_ids = torch.as_tensor(frame_ids, dtype=torch.long).cpu()
        poses = torch.as_tensor(poses, dtype=torch.float32).cpu()

        if descriptors.ndim != 2:
            raise ValueError(
                "Spatial descriptors must have shape (B, D). "
                f"Got {tuple(descriptors.shape)}."
            )

        if frame_ids.ndim != 1 or poses.ndim != 2 or poses.shape[1] != 3:
            raise ValueError(
                "Spatial Recall@K expects frame_ids=(B,) and poses=(B, 3). "
                f"Got frame_ids={tuple(frame_ids.shape)} poses={tuple(poses.shape)}."
            )

        if descriptors.shape[0] != frame_ids.shape[0] or descriptors.shape[0] != poses.shape[0]:
            raise ValueError(
                "Spatial descriptors, frame_ids and poses must share batch size. "
                f"Got descriptors={descriptors.shape[0]}, frame_ids={frame_ids.shape[0]}, poses={poses.shape[0]}."
            )

        self.spatial_descriptor_buffer.append(descriptors)
        self.spatial_frame_id_buffer.append(frame_ids)
        self.spatial_pose_buffer.append(poses)

    def _empty_metrics(self):
        return {
            "top1": 0.0,
            "recall": {k: 0.0 for k in self.recall_ks},
            "spatial_recall": {k: 0.0 for k in self.recall_ks},
            "spatial_queries": 0,
            "positive_similarity": 0.0,
            "negative_similarity": 0.0,
            "embedding_std": 0.0,
            "num_descriptors": 0
        }

    @torch.no_grad()
    def computeSpatialRecall(self):
        if len(self.spatial_descriptor_buffer) == 0:
            return {k: 0.0 for k in self.recall_ks}, 0

        descriptors = torch.cat(self.spatial_descriptor_buffer, dim=0)
        frame_ids = torch.cat(self.spatial_frame_id_buffer, dim=0)
        poses = torch.cat(self.spatial_pose_buffer, dim=0)

        if descriptors.size(0) <= 1:
            return {k: 0.0 for k in self.recall_ks}, 0

        descriptors = F.normalize(descriptors, p=2, dim=1)
        eval_device = torch.device("cpu") if self.compute_on_cpu else self.device
        chunk_size = max(1, int(self.chunk_size))
        num_descriptors = descriptors.size(0)
        k_max = min(max(self.recall_ks), max(1, num_descriptors - 1))

        descriptors_ref = descriptors.to(eval_device)
        frame_ids_ref = frame_ids.to(eval_device)
        poses_ref = poses.to(eval_device)

        query_count = 0
        recall_hits = {k: 0 for k in self.recall_ks}

        for start in range(0, num_descriptors, chunk_size):
            end = min(start + chunk_size, num_descriptors)
            descriptors_query = descriptors[start:end].to(eval_device)
            frame_ids_query = frame_ids[start:end].to(eval_device)
            poses_query = poses[start:end].to(eval_device)

            similarity = torch.matmul(descriptors_query, descriptors_ref.T)
            spatial_dist = torch.cdist(poses_query, poses_ref, p=2)
            temporal_dist = torch.abs(
                frame_ids_query.unsqueeze(1) - frame_ids_ref.unsqueeze(0)
            )

            valid_candidates = temporal_dist > self.spatial_temporal_window
            positives = valid_candidates & (spatial_dist <= self.spatial_positive_distance)
            similarity = similarity.masked_fill(~valid_candidates, -float("inf"))

            for row in range(end - start):
                if not positives[row].any():
                    continue

                query_count += 1
                row_similarity = similarity[row]
                finite_candidates = torch.isfinite(row_similarity).sum().item()
                if finite_candidates == 0:
                    continue

                topk_count = min(k_max, int(finite_candidates))
                topk_idx = row_similarity.topk(k=topk_count, dim=0).indices

                for k in self.recall_ks:
                    k_eff = min(k, topk_count)
                    if positives[row, topk_idx[:k_eff]].any():
                        recall_hits[k] += 1

            del descriptors_query, frame_ids_query, poses_query
            del similarity, spatial_dist, temporal_dist, valid_candidates, positives

        if query_count == 0:
            return {k: 0.0 for k in self.recall_ks}, 0

        return {k: recall_hits[k] / query_count for k in self.recall_ks}, query_count
            
    @torch.no_grad()
    def computeMetrics(self):

        if len(self.z_i_buffer) == 0:
            return self._empty_metrics()

        z_i = torch.cat(self.z_i_buffer, dim=0)
        z_j = torch.cat(self.z_j_buffer, dim=0)

        if z_i.ndim != 2 or z_j.ndim != 2:
            raise ValueError(
                "DescriptorEval expects z_i and z_j with shape (B, D). "
                f"Got z_i={tuple(z_i.shape)} and z_j={tuple(z_j.shape)}."
            )

        if z_i.shape != z_j.shape:
            raise ValueError(
                "DescriptorEval expects z_i and z_j to have the same shape. "
                f"Got z_i={tuple(z_i.shape)} and z_j={tuple(z_j.shape)}."
            )

        z_i = F.normalize(z_i, p=2, dim=1)
        z_j = F.normalize(z_j, p=2, dim=1)

        B = z_i.size(0)
        if B == 0:
            return self._empty_metrics()

        k_max = min(max(self.recall_ks), B)
        eval_device = torch.device("cpu") if self.compute_on_cpu else self.device
        chunk_size = max(1, int(self.chunk_size))

        top1_correct = 0
        recall_correct = {k: 0 for k in self.recall_ks}
        pos_sum = 0.0
        all_sim_sum = 0.0

        z_j = z_j.to(eval_device)

        for start in range(0, B, chunk_size):
            end = min(start + chunk_size, B)

            z_i_chunk = z_i[start:end].to(eval_device)
            similarity = torch.matmul(z_i_chunk, z_j.T)

            labels = torch.arange(start, end, device=eval_device)
            rows = torch.arange(end - start, device=eval_device)
            pos_similarity = similarity[rows, labels]

            _, topk_idx = similarity.topk(k=k_max, dim=1)

            top1_correct += (topk_idx[:, 0] == labels).sum().item()
            pos_sum += pos_similarity.sum().item()
            all_sim_sum += similarity.sum().item()

            for k in self.recall_ks:
                k_eff = min(k, B)
                correct = (
                    topk_idx[:, :k_eff] == labels.unsqueeze(1)
                ).any(dim=1)
                recall_correct[k] += correct.sum().item()

            del z_i_chunk, similarity, topk_idx, labels, rows, pos_similarity

        top1 = top1_correct / B
        recalls = {k: recall_correct[k] / B for k in self.recall_ks}
        pos_similarity = pos_sum / B

        if B > 1:
            neg_similarity = (all_sim_sum - pos_sum) / (B * B - B)
        else:
            neg_similarity = 0.0

        # -------------------------
        # Embedding Diversity
        # -------------------------
        embedding_std = z_i.std(dim=0, unbiased=False).mean().item()

        metrics = {
            "top1": top1,
            "recall": recalls,
            "positive_similarity": pos_similarity,
            "negative_similarity": neg_similarity,
            "embedding_std": embedding_std,
            "num_descriptors": B
        }

        spatial_recall, spatial_queries = self.computeSpatialRecall()
        metrics["spatial_recall"] = spatial_recall
        metrics["spatial_queries"] = spatial_queries

        if self.reset_after_compute:
            self.reset()

        return metrics
