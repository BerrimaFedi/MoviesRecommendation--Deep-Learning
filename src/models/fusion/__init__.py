"""Modules de fusion. Interface commune :

    forward(p: (B, M, d), mask: (B, M)) -> (e: (B, d), w: (B, M))

p : représentations par modalité APRÈS remplacement des absentes par un jeton appris ;
mask : présence effective (1/0) ; e : représentation fusionnée de l'item ;
w : poids de chaque modalité (somme 1 sur les modalités) — contribution mesurée.
`late = True` signale une fusion au niveau décision : la tête combine alors des scores par modalité.
"""
from __future__ import annotations

from .attention import CrossModalAttentionFusion
from .concat import ConcatFusion
from .gmu import GatedMultimodalFusion
from .late import LateFusion
from .single import SingleFusion

FUSIONS = {"single": SingleFusion, "concat": ConcatFusion, "late": LateFusion, "gmu": GatedMultimodalFusion,
           "attention": CrossModalAttentionFusion}


def build_fusion(name: str, n_modalities: int, d: int, dropout: float, n_heads: int = 4):
    if name not in FUSIONS:
        raise ValueError(f"fusion inconnue : {name} (disponibles : {sorted(FUSIONS)})")
    cls = FUSIONS[name]
    if name == "attention":
        return cls(n_modalities, d, n_heads=n_heads, dropout=dropout)
    if name == "concat":
        return cls(n_modalities, d, dropout=dropout)
    return cls(n_modalities, d)


__all__ = ["FUSIONS", "build_fusion"]
