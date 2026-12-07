"""Une seule modalité (baselines unimodales) : e = p₁."""
from __future__ import annotations

from torch import Tensor, nn


class SingleFusion(nn.Module):
    late = False

    def __init__(self, n_modalities: int, d: int) -> None:
        super().__init__()
        if n_modalities != 1:
            raise ValueError("SingleFusion attend exactement une modalité")

    def forward(self, p: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
        return p[:, 0], mask.new_ones(mask.shape)
