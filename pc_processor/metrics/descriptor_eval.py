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
    - Cross-modal similarity
    """

    def __init__(self,
                 device=torch.device("cpu"),
                 recall_ks=[1, 5, 10],
                 is_distributed=False,
                 chunk_size=512,
                 compute_on_cpu=True,
                 reset_after_compute=False):

        self.device = device
        self.recall_ks = recall_ks
        self.is_distributed = is_distributed
        self.chunk_size = chunk_size
        self.compute_on_cpu = compute_on_cpu
        self.reset_after_compute = reset_after_compute

    # ---------------------------------------------------
    # Reset
    # ---------------------------------------------------
    def reset(self):

        # -----------------------------------------
        # Buffers para acumulación
        # -----------------------------------------
        self.z_i_buffer = []
        self.z_j_buffer = []
        self.z_rgb_buffer = []

    # ---------------------------------------------------
    # Add batch
    # ---------------------------------------------------
    @torch.no_grad()
    def addBatch(self, z_i, z_j, z_rgb=None):
        self.z_i_buffer.append(z_i.detach().float().cpu())
        self.z_j_buffer.append(z_j.detach().float().cpu())

        if z_rgb is not None:
            self.z_rgb_buffer.append(z_rgb.detach().float().cpu())

    def _empty_metrics(self):
        return {
            "top1": 0.0,
            "recall": {k: 0.0 for k in self.recall_ks},
            "positive_similarity": 0.0,
            "negative_similarity": 0.0,
            "embedding_std": 0.0,
            "cross_modal_similarity": 0.0,
            "num_descriptors": 0
        }
            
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
            "cross_modal_similarity": 0.0,
            "num_descriptors": B
        }

        if self.reset_after_compute:
            self.reset()

        return metrics
