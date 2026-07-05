import torch
import torch.nn as nn
import torch.nn.functional as F


class FullContrastiveLoss(nn.Module):
    def __init__(self, temperature=0.07, alpha=0.1, beta=0.1):
        super().__init__()
        self.temperature = temperature
        self.alpha = alpha
        self.beta = beta

    # ---------------------------------------
    # 1. InfoNCE
    # ---------------------------------------
    def info_nce(self, z_i, z_j):
        """
        z_i, z_j: (B, D)
        """
        B = z_i.size(0)

        similarity = torch.matmul(z_i, z_j.T) / self.temperature
        labels = torch.arange(B).to(z_i.device)

        loss = F.cross_entropy(similarity, labels)
        return loss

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
    # 3. Cross-modal consistency
    # ---------------------------------------
    def cross_modal(self, z_fused, z_rgb):
        return 1 - torch.mean(torch.sum(z_fused * z_rgb, dim=1))

    # ---------------------------------------
    # Forward
    # ---------------------------------------
    def forward(self,
                z_i, z_j,
                semantic_i=None,
                semantic_j=None,
                z_rgb=None):

        # Global contrastive
        L_global = self.info_nce(z_i, z_j)

        L_sem = 0
        if semantic_i is not None and semantic_j is not None:
            L_sem = self.semantic_alignment(semantic_i, semantic_j)

        L_cross = 0
        if z_rgb is not None:
            L_cross = self.cross_modal(z_i, z_rgb)

        L_total = L_global \
                  + self.alpha * L_sem \
                  + self.beta * L_cross

        return {
            "L_total": L_total,
            "L_global": L_global,
            "L_semantic": L_sem,
            "L_cross": L_cross
        }