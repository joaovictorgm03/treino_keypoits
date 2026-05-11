"""
Losses para keypoint heatmaps.

JointsMSELoss: MSE entre heatmap predito e target, mascarada por
target_weight (zero para keypoints não anotados/visíveis).

É a loss padrão do HRNet/Simple Baselines e funciona muito bem.
"""
import torch
import torch.nn as nn


class JointsMSELoss(nn.Module):
    """MSE por keypoint, com peso por visibilidade."""

    def __init__(self, use_target_weight: bool = True):
        super().__init__()
        self.criterion = nn.MSELoss(reduction="mean")
        self.use_target_weight = use_target_weight

    def forward(
        self,
        output: torch.Tensor,         # (B, K, H, W)
        target: torch.Tensor,         # (B, K, H, W)
        target_weight: torch.Tensor,  # (B, K, 1)
    ) -> torch.Tensor:
        B, K, H, W = output.shape
        out = output.reshape(B, K, -1)         # (B, K, H*W)
        tgt = target.reshape(B, K, -1)         # (B, K, H*W)

        loss = 0.0
        for k in range(K):
            o_k = out[:, k]                    # (B, H*W)
            t_k = tgt[:, k]
            if self.use_target_weight:
                w_k = target_weight[:, k]      # (B, 1)
                loss += self.criterion(o_k * w_k, t_k * w_k)
            else:
                loss += self.criterion(o_k, t_k)
        return loss / K
