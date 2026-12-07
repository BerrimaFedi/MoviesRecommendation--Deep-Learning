"""Fusion simple : concaténation des M représentations puis MLP (fusion intermédiaire naïve)."""
from __future__ import annotations

import torch
from torch import Tensor, nn


class ConcatFusion(nn.Module):
    late = False

    def __init__(self, n_modalities: int, d: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_modalities * d, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, d),
                                 nn.LayerNorm(d))

    def forward(self, p: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
        n = mask.sum(dim=1, keepdim=True)                       # pas de poids appris : part uniforme des présentes
        w = torch.where(n > 0, mask / n.clamp_min(1), torch.full_like(mask, 1.0 / mask.shape[1]))
        return self.net(p.reshape(p.shape[0], -1)), w
