"""Tête de régression de la note : ŷ = μ + b_u + w_b·e + ⟨u, e⟩/√d ; bornée à [0,5 ; 5] à l'inférence.

Le facteur 1/√d (écart par rapport à la Tâche 3) garde le produit scalaire initial d'ordre 1 :
sans lui, des vecteurs normalisés de dimension 256 donnent des notes initiales aberrantes (perte ≈ 30)."""
from __future__ import annotations

import torch
from torch import Tensor, nn


class RatingHead(nn.Module):
    def __init__(self, d: int, global_mean: float, r_min: float = 0.5, r_max: float = 5.0) -> None:
        super().__init__()
        self.mu = nn.Parameter(torch.tensor(float(global_mean)))
        self.item_bias = nn.Linear(d, 1)
        self.r_min, self.r_max = r_min, r_max
        self.scale = d ** -0.5

    def dot(self, u: Tensor, e: Tensor) -> Tensor:
        return (u * e).sum(-1) * self.scale

    def forward(self, e: Tensor, u: Tensor, b_u: Tensor) -> Tensor:
        return self.mu + b_u + self.item_bias(e).squeeze(-1) + self.dot(u, e)

    def clip(self, score: Tensor) -> Tensor:
        return score.clamp(self.r_min, self.r_max)
