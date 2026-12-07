"""Fusion tardive : un score par modalité, combinés par une moyenne pondérée apprise (poids globaux,
renormalisés sur les modalités présentes). La tête calcule ŷ = Σ_m w_m ŷ⁽ᵐ⁾."""
from __future__ import annotations

import torch
from torch import Tensor, nn


class LateFusion(nn.Module):
    late = True

    def __init__(self, n_modalities: int, d: int) -> None:
        super().__init__()
        self.logits = nn.Parameter(torch.zeros(n_modalities))

    def forward(self, p: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
        s = self.logits.expand_as(mask)
        all_absent = mask.sum(dim=1, keepdim=True) == 0
        w = torch.softmax(s.masked_fill(~(mask.bool() | all_absent), float("-inf")), dim=1)
        return (w.unsqueeze(-1) * p).sum(dim=1), w
