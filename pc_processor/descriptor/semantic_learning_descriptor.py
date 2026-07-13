import torch
import torch.nn as nn
import torch.nn.functional as F


class SemanticGuidedDescriptorHead(nn.Module):
    def __init__(self, 
                 in_channels, 
                 hidden_dim, 
                 embed_dim,
                 semantic_dim,
                 semantic_embed_dim=16):
        """
        Args:
            in_channels: C
            hidden_dim: C'
            embed_dim: D
            semantic_dim: number of semantic classes (S)
            semantic_embed_dim: reduced semantic dimension
        """
        super().__init__()

        self.semantic_dim = semantic_dim

        # ------------------------------
        # 1. Local feature refinement
        # ------------------------------
        self.conv_block = nn.Sequential(
            nn.Conv1d(in_channels, hidden_dim, 1),
            nn.GroupNorm(num_groups=8, num_channels=hidden_dim),
            nn.ReLU(inplace=True)
        )

        # ------------------------------
        # 2. Semantic embedding reduction
        # ------------------------------
        self.semantic_embed = nn.Linear(semantic_dim, semantic_embed_dim)

        # ------------------------------
        # 3. Attention MLP
        # Input: feature + depth + semantic_embed
        # ------------------------------
        self.attn_mlp = nn.Sequential(
            nn.Linear(hidden_dim + 1 + semantic_embed_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1)
        )

        # ------------------------------
        # 4. Final embedding
        # ------------------------------
        self.embedding = nn.Linear(hidden_dim, embed_dim)

    def compute_entropy_weight(self, semantic_probs):
        """
        semantisemantic_probs_logits: (B, N, S)
        Returns:
            confidence weight w_i in (B, N, 1)
        """

        # Compute entropy
        entropy = -torch.sum(semantic_probs * torch.log(semantic_probs + 1e-8), dim=-1, keepdim=True)

        # Normalize entropy
        max_entropy = torch.log(torch.tensor(self.semantic_dim, device=entropy.device))
        normalized_entropy = entropy / max_entropy

        # Convert to confidence
        confidence = 1.0 - normalized_entropy

        return confidence  # (B, N, 1)    

    def forward(self, x, depth, semantic_probs):
        """
        x: (B, N, C)
        depth: (B, N, 1)
        semantic: (B, N, S)
        """

       # ------------------------------
        # 1. Feature refinement
        # ------------------------------
        x = x.permute(0, 2, 1)
        x = self.conv_block(x)
        x = x.permute(0, 2, 1)  # (B, N, C')

        # ------------------------------
        # 2. Semantic embedding
        # ------------------------------
        semantic_embed = self.semantic_embed(torch.log(semantic_probs + 1e-8))

        # ------------------------------
        # 3. Base attention
        # ------------------------------
        attn_input = torch.cat([x, depth, semantic_embed], dim=-1)
        attn_logits = self.attn_mlp(attn_input)  # (B, N, 1)

        # ------------------------------
        # 4. Entropy-based confidence
        # ------------------------------
        confidence = self.compute_entropy_weight(semantic_probs)

        # ------------------------------
        # 5. Modulate attention
        # ------------------------------
        attn_logits = attn_logits * (0.5 + confidence)

        # Normalize
        attn = torch.softmax(attn_logits, dim=1)

        # ------------------------------
        # 6. Weighted aggregation
        # ------------------------------
        global_feat = torch.sum(x * attn, dim=1)

        # ------------------------------
        # 7. Embedding + L2
        # ------------------------------
        descriptor = self.embedding(global_feat)
        descriptor = F.normalize(descriptor, p=2, dim=1)

        return descriptor
