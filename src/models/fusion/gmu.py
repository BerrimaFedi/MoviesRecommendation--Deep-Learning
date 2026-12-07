"""Fusion retenue (Tâche 3) : GMU généralisée à M modalités, porte masquée.

  h_m = tanh(W_m p_m)
  s   = W_z [p_1 ; … ; p_M] ∈ ℝ^{M×d} ;  s_m ← −∞ si μ_m = 0
  z   = softmax_m(s)       (par dimension)        h = Σ_m z_m ⊙ h_m        e = LN(W_o h + b_o)
Si tout est absent, la porte retombe sur une moyenne des jetons absents.
"""
from __future__ import annotations

import torch
from torch import Tensor, nn


class GatedMultimodalFusion(nn.Module):
    late = False

    def __init__(self, n_modalities: int, d: int) -> None:
        super().__init__()
        self.M, self.d = n_modalities, d
        self.h = nn.ModuleList([nn.Linear(d, d) for _ in range(n_modalities)])
        self.gate = nn.Linear(n_modalities * d, n_modalities * d)
        self.out = nn.Sequential(nn.Linear(d, d), nn.LayerNorm(d))

    def forward(self, p: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
        B = p.shape[0]
        h = torch.stack([torch.tanh(lin(p[:, m])) for m, lin in enumerate(self.h)], dim=1)
        s = self.gate(p.reshape(B, -1)).view(B, self.M, self.d)
        all_absent = mask.sum(dim=1, keepdim=True) == 0
        keep = (mask.bool() | all_absent).unsqueeze(-1)
        z = torch.softmax(s.masked_fill(~keep, float("-inf")), dim=1)
        return self.out((z * h).sum(dim=1)), z.mean(dim=2)
