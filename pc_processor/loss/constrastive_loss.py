import torch
import torch.nn as nn
import torch.nn.functional as F


class FullContrastiveLoss(nn.Module):
    def __init__(
        self,
        temperature=0.07,
        alpha=0.1,
        spatial_positive_distance=5.0,
        spatial_negative_exclusion_distance=10.0,
        spatial_hard_negative_distance=20.0,
        spatial_hard_negative_topk=64,
        spatial_hard_negative_weight=2.0,
        spatial_temporal_window=50
    ):
        super().__init__()
        self.temperature = temperature
        self.alpha = alpha
        self.spatial_positive_distance = float(spatial_positive_distance)
        self.spatial_negative_exclusion_distance = float(spatial_negative_exclusion_distance)
        self.spatial_hard_negative_distance = float(spatial_hard_negative_distance)
        self.spatial_hard_negative_topk = int(spatial_hard_negative_topk)
        self.spatial_hard_negative_weight = float(spatial_hard_negative_weight)
        self.spatial_temporal_window = int(spatial_temporal_window)

    # ---------------------------------------
    # 1. InfoNCE
    # ---------------------------------------
    def info_nce(
        self,
        z_i,
        z_j,
        z_memory=None,
        query_metadata=None,
        candidate_metadata=None
    ):
        """
        z_i, z_j: (B, D)
        z_memory: (M, D) optional extra negatives
        """
        B = z_i.size(0)

        candidates = z_j
        if z_memory is not None and z_memory.numel() > 0:
            candidates = torch.cat([z_j, z_memory.detach()], dim=0)

        similarity = torch.matmul(z_i, candidates.T) / self.temperature
        positive_mask = torch.zeros_like(similarity, dtype=torch.bool)
        positive_mask[
            torch.arange(B, device=z_i.device),
            torch.arange(B, device=z_i.device)
        ] = True

        candidate_mask = torch.ones_like(similarity, dtype=torch.bool)

        if query_metadata is not None and candidate_metadata is not None:
            spatial_positive_mask, spatial_exclusion_mask, hard_negative_base_mask = self._build_spatial_masks(
                query_metadata=query_metadata,
                candidate_metadata=candidate_metadata,
                device=z_i.device
            )
            positive_mask = positive_mask | spatial_positive_mask
            candidate_mask = candidate_mask & ~spatial_exclusion_mask
        else:
            hard_negative_base_mask = None

        candidate_mask = candidate_mask | positive_mask
        similarity = similarity.masked_fill(~candidate_mask, -float("inf"))

        if hard_negative_base_mask is not None:
            hard_negative_mask = self._mine_hard_negatives(
                similarity=similarity,
                positive_mask=positive_mask,
                candidate_mask=candidate_mask,
                hard_negative_base_mask=hard_negative_base_mask
            )
            if hard_negative_mask.any():
                hard_negative_weight = torch.ones_like(similarity)
                hard_negative_weight = hard_negative_weight.masked_fill(
                    hard_negative_mask,
                    self.spatial_hard_negative_weight
                )
                similarity = similarity + torch.log(hard_negative_weight)

        positive_logits = similarity.masked_fill(~positive_mask, -float("inf"))
        numerator = torch.logsumexp(positive_logits, dim=1)
        denominator = torch.logsumexp(similarity, dim=1)
        valid_rows = torch.isfinite(numerator) & torch.isfinite(denominator)

        if not valid_rows.any():
            return similarity.sum() * 0.0

        return -(numerator[valid_rows] - denominator[valid_rows]).mean()

    def _build_spatial_masks(self, query_metadata, candidate_metadata, device):
        query_seq = query_metadata["seq"].to(device).long()
        query_frame = query_metadata["frame"].to(device).long()
        query_pose = query_metadata["pose"].to(device).float()

        candidate_seq = candidate_metadata["seq"].to(device).long()
        candidate_frame = candidate_metadata["frame"].to(device).long()
        candidate_pose = candidate_metadata["pose"].to(device).float()

        same_sequence = query_seq.unsqueeze(1) == candidate_seq.unsqueeze(0)
        temporal_distance = torch.abs(
            query_frame.unsqueeze(1) - candidate_frame.unsqueeze(0)
        )
        spatial_distance = torch.cdist(query_pose, candidate_pose, p=2)

        temporal_valid = temporal_distance > self.spatial_temporal_window
        spatial_positive = (
            same_sequence
            & temporal_valid
            & (spatial_distance <= self.spatial_positive_distance)
        )
        spatial_exclusion = (
            same_sequence
            & (spatial_distance <= self.spatial_negative_exclusion_distance)
        )

        hard_negative_base = (
            same_sequence
            & temporal_valid
            & (spatial_distance >= self.spatial_hard_negative_distance)
        )

        return spatial_positive, spatial_exclusion, hard_negative_base

    def _mine_hard_negatives(
        self,
        similarity,
        positive_mask,
        candidate_mask,
        hard_negative_base_mask
    ):
        valid_hard_negative = (
            candidate_mask
            & hard_negative_base_mask
            & ~positive_mask
            & torch.isfinite(similarity)
        )

        if self.spatial_hard_negative_topk <= 0 or not valid_hard_negative.any():
            return torch.zeros_like(valid_hard_negative, dtype=torch.bool)

        hard_scores = similarity.masked_fill(~valid_hard_negative, -float("inf"))
        valid_per_query = valid_hard_negative.sum(dim=1)
        max_k = int(valid_per_query.max().item())

        if max_k == 0:
            return torch.zeros_like(valid_hard_negative, dtype=torch.bool)

        topk = min(self.spatial_hard_negative_topk, max_k)
        top_idx = torch.topk(hard_scores, k=topk, dim=1).indices

        hard_negative_mask = torch.zeros_like(valid_hard_negative, dtype=torch.bool)
        row_ids = torch.arange(similarity.shape[0], device=similarity.device).unsqueeze(1)
        hard_negative_mask[row_ids, top_idx] = True
        hard_negative_mask = hard_negative_mask & valid_hard_negative

        return hard_negative_mask

    # ---------------------------------------
    # 2. Semantic alignment
    # ---------------------------------------
    def semantic_alignment(self, sem_i, sem_j):
        """
        sem_i, sem_j: (B, N, S)
        """
        h_i = torch.mean(F.softmax(sem_i, dim=-1), dim=1)
        h_j = torch.mean(F.softmax(sem_j, dim=-1), dim=1)

        return F.mse_loss(h_i, h_j)

    # ---------------------------------------
    # Forward
    # ---------------------------------------
    def forward(self,
                z_i, z_j,
                semantic_i=None,
                semantic_j=None,
                z_memory=None,
                query_metadata=None,
                candidate_metadata=None):

        # Global contrastive
        L_global = self.info_nce(
            z_i,
            z_j,
            z_memory=z_memory,
            query_metadata=query_metadata,
            candidate_metadata=candidate_metadata
        )

        L_sem = 0
        if semantic_i is not None and semantic_j is not None:
            L_sem = self.semantic_alignment(semantic_i, semantic_j)

        L_total = L_global + self.alpha * L_sem

        return {
            "L_total": L_total,
            "L_global": L_global,
            "L_semantic": L_sem
        }
