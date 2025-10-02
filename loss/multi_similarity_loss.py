# Copyright (c) Malong Technologies Co., Ltd.
# All rights reserved.
#
# Contact: github@malong.com
#
# This source code is licensed under the LICENSE file in the root directory of this source tree.

import torch
from torch import nn
import torch.nn.functional as F

# from ret_benchmark.losses.registry import LOSS


# @LOSS.register('ms_loss')
class MultiSimilarityLoss(nn.Module):
    def __init__(self, margin: float = 0.1, thresh: float = 0.5,
                 scale_pos: float = 2.0, scale_neg: float = 40.0, eps: float = 1e-5):
        super(MultiSimilarityLoss, self).__init__()
        self.margin = margin
        self.thresh = thresh
        self.scale_pos = scale_pos
        self.scale_neg = scale_neg
        self.eps = eps

    def forward(self, feats: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Vectorized CUDA-friendly version preserving original algorithm semantics.

        Args:
            feats: (B, D) tensor of embeddings (should be on the same device as labels).
            labels: (B,) long tensor of integer class labels.

        Returns:
            scalar loss tensor on the same device as feats.
        """
        device = feats.device
        B = feats.size(0)
        if B == 0:
            return torch.zeros([], device=device, requires_grad=True)

        # normalize features
        feats = F.normalize(feats, p=2, dim=1)

        # similarity matrix (B, B)
        sim_mat = torch.matmul(feats, feats.t())

        # boolean masks
        labels_row = labels.unsqueeze(1)
        labels_col = labels.unsqueeze(0)
        mask_pos = labels_row.eq(labels_col)               # includes diagonal
        eye = torch.eye(B, dtype=torch.bool, device=device)
        mask_pos = mask_pos & ~eye                         # exclude self-similarity
        mask_neg_all = ~labels_row.eq(labels_col)          # all negatives

        # apply initial pos filter: pos_pair_ < 1 - eps
        pos_mask_init = mask_pos & (sim_mat < (1.0 - self.eps))

        # For rows with no pos or no neg at all, we'll exclude them later.
        # compute per-row min over pos_mask_init (min pos similarity) and per-row max over all negs
        big_pos = float('inf')
        small_neg = float('-inf')

        # min pos per row (if no pos, will be +inf)
        sim_pos_masked = torch.where(pos_mask_init, sim_mat, torch.tensor(big_pos, device=device, dtype=sim_mat.dtype))
        min_pos_per_row = torch.min(sim_pos_masked, dim=1).values  # (B,)

        # max neg per row (over all negatives, as in original code)
        sim_neg_masked = torch.where(mask_neg_all, sim_mat, torch.tensor(small_neg, device=device, dtype=sim_mat.dtype))
        max_neg_per_row = torch.max(sim_neg_masked, dim=1).values  # (B,)

        # Now build the two filtered sets per original algorithm:
        # neg_pair = neg_pair_[neg_pair_ + margin > min(pos_pair_)]
        # pos_pair = pos_pair_[pos_pair_ - margin < max(neg_pair_)]
        # We compute boolean masks for these selections, broadcasting per-row scalars.

        # For rows where min_pos_per_row == +inf (no pos) or max_neg_per_row == -inf (no neg) we'll mark invalid later.
        # Expand scalars for broadcasting
        min_pos_b = min_pos_per_row.unsqueeze(1)  # (B,1)
        max_neg_b = max_neg_per_row.unsqueeze(1)  # (B,1)

        neg_keep_mask = mask_neg_all & ((sim_mat + self.margin) > min_pos_b)
        pos_keep_mask = pos_mask_init & ((sim_mat - self.margin) < max_neg_b)

        # Valid rows are those having at least one kept pos AND at least one kept neg (matches original `if len <1: continue`)
        pos_count = pos_keep_mask.sum(dim=1)      # (B,)
        neg_count = neg_keep_mask.sum(dim=1)      # (B,)
        valid_rows = (pos_count > 0) & (neg_count > 0)

        if valid_rows.sum() == 0:
            # no valid pairs at all -> match original behavior
            return torch.zeros([], device=device, requires_grad=True)

        # Compute weighted sums per-row (but we'll zero out invalid rows later)
        # pos: exp(-scale_pos * (pos_pair - thresh))
        pos_exp = torch.exp(-self.scale_pos * (sim_mat - self.thresh)) * pos_keep_mask.to(sim_mat.dtype)
        pos_sum = pos_exp.sum(dim=1)  # (B,)

        # neg: exp(scale_neg * (neg_pair - thresh))
        neg_exp = torch.exp(self.scale_neg * (sim_mat - self.thresh)) * neg_keep_mask.to(sim_mat.dtype)
        neg_sum = neg_exp.sum(dim=1)  # (B,)

        # Avoid numerical issues: clamp sums to >=0
        pos_sum = pos_sum.clamp_min(0.0)
        neg_sum = neg_sum.clamp_min(0.0)

        # per-row losses (for invalid rows these will be non-sensical, so zero them out later)
        pos_loss_row = (1.0 / self.scale_pos) * torch.log1p(pos_sum)
        neg_loss_row = (1.0 / self.scale_neg) * torch.log1p(neg_sum)

        row_loss = pos_loss_row + neg_loss_row  # (B,)

        # Zero out rows that were invalid (matching `continue` in original)
        row_loss = row_loss * valid_rows.to(row_loss.dtype)

        # Final loss: sum(valid_row_losses) / batch_size  (same as original code)
        total_loss = row_loss.sum() / float(B)

        return total_loss
