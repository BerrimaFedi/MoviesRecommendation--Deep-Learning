"""Variante d'ablation (Tâche 5) : chaque modalité est un jeton ; auto-attention masquée + pooling."""
from __future__ import annotations

import torch
from torch import Tensor, nn


class CrossModalAttentionFusion(nn.Module):
    late = False

    def __init__(self, n_modalities: int, d: int, n_heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        self.type_emb = nn.Parameter(torch.zeros(n_modalities, d))
        self.attn = nn.TransformerEncoderLayer(d, n_heads, dim_feedforward=2 * d, dropout=dropout, batch_first=True,
                                               norm_first=True)
        self.norm = nn.LayerNorm(d)

    def forward(self, p: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
        all_absent = mask.sum(dim=1, keepdim=True) == 0
        pad = ~(mask.bool() | all_absent)
        t = self.attn(p + self.type_emb, src_key_padding_mask=pad)
        w = (~pad).to(p.dtype)
        w = w / w.sum(dim=1, keepdim=True)
        return self.norm((t * w.unsqueeze(-1)).sum(dim=1)), w
