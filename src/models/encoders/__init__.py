"""Encodeurs par modalité -> représentation de dimension d.

Les encodeurs pré-entraînés (ResNet-50, Sentence-BERT) sont FIGÉS et exécutés une fois par l'étape
`extract_features` ; ici on entraîne seulement l'adaptateur (LayerNorm + projection) au-dessus de leur sortie
mise en cache, plus un MLP pour les métadonnées et un embedding pour l'identifiant du film.
"""
from __future__ import annotations

import torch
from torch import Tensor, nn


class FrozenFeatureAdapter(nn.Module):
    """Sortie d'un encodeur figé (cache) -> ℝ^d : LN -> [Linear -> GELU -> Dropout ->] Linear -> LN."""

    def __init__(self, d_in: int, d: int, dropout: float, hidden: int | None = None) -> None:
        super().__init__()
        layers: list[nn.Module] = [nn.LayerNorm(d_in)]
        if hidden:
            layers += [nn.Linear(d_in, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, d)]
        else:
            layers += [nn.Dropout(dropout), nn.Linear(d_in, d)]
        layers.append(nn.LayerNorm(d))
        self.net = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class ItemIdEncoder(nn.Module):
    """Embedding d'identifiant (composante collaborative). Indice 0 = film inconnu ou froid (masqué)."""

    def __init__(self, n_items: int, d: int) -> None:
        super().__init__()
        self.emb = nn.Embedding(n_items, d)
        nn.init.normal_(self.emb.weight, std=0.02)

    def forward(self, idx: Tensor) -> Tensor:
        return self.emb(idx)


def build_encoder(modality: str, dims: dict[str, int], n_items: int, d: int, dropout: float, meta_hidden: int) -> nn.Module:
    if modality == "text":
        return FrozenFeatureAdapter(dims["text"], d, dropout)
    if modality == "image":
        return FrozenFeatureAdapter(dims["image"], d, dropout)
    if modality == "meta":
        return FrozenFeatureAdapter(dims["meta"], d, dropout, hidden=meta_hidden)
    if modality == "id":
        return ItemIdEncoder(n_items, d)
    raise ValueError(f"modalité inconnue : {modality}")


ENCODER_GROUP = {"text": "encoders", "image": "encoders", "meta": "encoders", "id": "embeddings"}
__all__ = ["FrozenFeatureAdapter", "ItemIdEncoder", "build_encoder", "ENCODER_GROUP", "torch"]
