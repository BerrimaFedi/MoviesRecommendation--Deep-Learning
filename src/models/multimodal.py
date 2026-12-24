"""Assemble encodeurs + fusion + tête + tour utilisateur à partir de la configuration.

Changer d'encodeur, de modalités ou de module de fusion = changer `models.<nom>` dans params.yaml ; le
code d'entraînement ne change pas. Toutes les variantes partagent le même protocole :
même tour utilisateur (identifiant + historique), même tête, mêmes pertes.

Pertes (Tâche 3, §5.3) :
  L = MSE(ŷ, y) + λ_uni · Σ_m μ_m (ŷ⁽ᵐ⁾ − y)² / Σ_m μ_m + λ_con · InfoNCE(p_texte, p_image)
  ŷ⁽ᵐ⁾ = μ + b_u + ⟨u, p_m⟩/√d : tête unimodale (contre la domination d'une modalité) — si M > 1
Modalités manquantes : masque de présence + jeton « absent » appris + porte masquée ;
modality dropout (contenu) et id dropout (identifiant, simule le film froid) à l'entraînement seulement.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .encoders import ENCODER_GROUP, build_encoder
from .fusion import build_fusion
from .heads import RatingHead
from .user import UserEncoder

ALL_MODALITIES = ("text", "image", "meta", "id")
MASK_COL = {m: i for i, m in enumerate(ALL_MODALITIES)}


@dataclass
class ModelConfig:
    name: str
    modalities: list[str]
    fusion: str
    dims: dict[str, int]
    n_items: int
    n_users: int
    global_mean: float
    d_model: int = 256
    meta_hidden: int = 128
    dropout: float = 0.2
    modality_dropout: float = 0.3
    id_dropout: float = 0.5
    n_heads: int = 4
    lambda_unimodal: float = 0.3
    lambda_contrastive: float = 0.1
    temperature: float = 0.07
    user_history: bool = True          # ablation : profil d'historique de l'utilisateur
    tag: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_params(cls, params: dict[str, Any], name: str, dims: dict[str, int], n_items: int, n_users: int,
                    global_mean: float) -> "ModelConfig":
        spec, fp = params["models"][name], params["fusion"]
        return cls(name=name, modalities=list(spec["modalities"]), fusion=spec["fusion"], dims=dict(dims),
                   n_items=n_items, n_users=n_users, global_mean=global_mean, d_model=fp["d_model"],
                   meta_hidden=fp["meta_hidden"], dropout=fp["dropout"], modality_dropout=fp["modality_dropout"],
                   id_dropout=fp["id_dropout"], n_heads=fp["n_heads"], lambda_unimodal=fp["lambda_unimodal"],
                   lambda_contrastive=fp["lambda_contrastive"], temperature=fp["temperature"],
                   user_history=bool(fp.get("user_history", True)), tag=spec.get("tag", ""))


def info_nce(a: Tensor, b: Tensor, temperature: float) -> Tensor:
    """Perte contrastive symétrique (type CLIP) entre deux vues appariées ligne à ligne."""
    a, b = F.normalize(a, dim=-1), F.normalize(b, dim=-1)
    logits = a @ b.t() / temperature
    target = torch.arange(a.shape[0], device=a.device)
    return 0.5 * (F.cross_entropy(logits, target) + F.cross_entropy(logits.t(), target))


class MultimodalRecommender(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d, M = cfg.d_model, len(cfg.modalities)
        self.cols = [MASK_COL[m] for m in cfg.modalities]
        self.encoders = nn.ModuleDict({m: build_encoder(m, cfg.dims, cfg.n_items, d, cfg.dropout, cfg.meta_hidden)
                                       for m in cfg.modalities})
        if M:
            self.absent = nn.Parameter(torch.randn(M, d) * 0.02)
            self.fusion = build_fusion(cfg.fusion, M, d, cfg.dropout, cfg.n_heads)
        else:                                   # baseline des biais : ŷ = μ + b_u + b_i
            self.item_bias_emb = nn.Embedding(cfg.n_items, 1)
            nn.init.zeros_(self.item_bias_emb.weight)
        self.head = RatingHead(d, cfg.global_mean)
        self.user = UserEncoder(cfg.n_users, d, cfg.global_mean, use_history=M > 0 and cfg.user_history)

    # ------------------------------------------------------------------ représentations des films
    def project(self, feats: dict[str, Tensor]) -> Tensor:
        """(K, M, d) : une représentation par modalité du modèle (avant remplacement des absentes)."""
        out = []
        for m in self.cfg.modalities:
            out.append(self.encoders[m](feats["item_idx"] if m == "id" else feats[m]))
        return torch.stack(out, dim=1)

    def _fill_absent(self, p: Tensor, mask: Tensor) -> Tensor:
        m = mask.unsqueeze(-1)
        return m * p + (1 - m) * self.absent.unsqueeze(0)

    def _dropout_mask(self, mask: Tensor) -> Tensor:
        if not self.training or len(self.cfg.modalities) < 2:
            return mask
        keep = torch.ones_like(mask)
        for j, m in enumerate(self.cfg.modalities):
            p = self.cfg.id_dropout if m == "id" else self.cfg.modality_dropout
            keep[:, j] = (torch.rand(mask.shape[0], device=mask.device) >= p).float()
        return mask * keep

    def _history(self, batch: dict[str, Any]) -> Tensor | None:
        if not self.cfg.modalities:
            return None
        hi = batch["hist_items"]
        if hi["item_idx"].numel() == 0:
            B, L = batch["hist_idx"].shape
            return torch.zeros(B, L, self.cfg.d_model, device=batch["hist_idx"].device)
        hp = self.project(hi)
        hmask = hi["mask"][:, self.cols]
        hp = self._fill_absent(hp, hmask)
        w = hmask / hmask.sum(dim=1, keepdim=True).clamp_min(1)
        w = torch.where(hmask.sum(dim=1, keepdim=True) > 0, w, torch.full_like(w, 1.0 / hmask.shape[1]))
        h_item = (hp * w.unsqueeze(-1)).sum(dim=1)                          # (K, d)
        return h_item[batch["hist_idx"].clamp_min(0)]                       # (B, L, d)

    # ------------------------------------------------------------------ passe avant
    def forward(self, batch: dict[str, Any], drop: tuple[str, ...] = ()) -> dict[str, Tensor]:
        """`drop` : modalités masquées de force (évaluation « que se passe-t-il sans la modalité m ? »)."""
        hist_mask = (batch["hist_idx"] >= 0).float()
        hist_h = self._history(batch)
        u, b_u = self.user(batch["user_idx"], hist_h, batch["hist_r"], hist_mask)
        if not self.cfg.modalities:
            score = self.head.mu + b_u + self.item_bias_emb(batch["item_idx"]).squeeze(-1)
            return {"score": score}
        p = self.project(batch)
        mask = batch["mask"][:, self.cols].clone()
        for m in drop:
            if m in self.cfg.modalities:
                mask[:, self.cfg.modalities.index(m)] = 0
        mask = self._dropout_mask(mask)
        e, w = self.fusion(self._fill_absent(p, mask), mask)
        score = self.head(e, u, b_u)
        uni = self.head.mu + b_u.unsqueeze(1) + self.head.dot(u.unsqueeze(1), p)
        return {"score": score, "unimodal": uni, "e": e, "weights": w, "p": p, "mask": mask}

    def predict(self, batch: dict[str, Any], drop: tuple[str, ...] = ()) -> Tensor:
        return self.head.clip(self.forward(batch, drop)["score"])

    def loss(self, out: dict[str, Tensor], y: Tensor) -> dict[str, Tensor]:
        c = self.cfg
        main = F.mse_loss(out["score"], y)
        zero = main.new_zeros(())
        uni, con = zero, zero
        if len(c.modalities) > 1:
            m = out["mask"]
            uni = (((out["unimodal"] - y.unsqueeze(1)) ** 2) * m).sum() / m.sum().clamp_min(1)
            if {"text", "image"} <= set(c.modalities):
                it, ii = c.modalities.index("text"), c.modalities.index("image")
                both = (m[:, it] > 0) & (m[:, ii] > 0)
                if both.sum() > 1:
                    con = info_nce(out["p"][both, it], out["p"][both, ii], c.temperature)
        total = main + c.lambda_unimodal * uni + c.lambda_contrastive * con
        return {"loss": total, "mse": main.detach(), "unimodal": uni.detach(), "contrastive": con.detach()}

    def param_groups(self, lr: float, lr_encoders: float, weight_decay: float) -> list[dict[str, Any]]:
        """Taux différenciés : adaptateurs d'encodeurs figés (lr_encoders) ; fusion, tête, embeddings (lr)."""
        enc, rest = [], []
        for name, prm in self.named_parameters():
            group = ENCODER_GROUP.get(name.split(".")[1]) if name.startswith("encoders.") else None
            (enc if group == "encoders" else rest).append(prm)
        groups = [{"params": rest, "lr": lr, "weight_decay": weight_decay, "name": "fusion+tete+embeddings"}]
        if enc:
            groups.append({"params": enc, "lr": lr_encoders, "weight_decay": weight_decay, "name": "adaptateurs"})
        return groups

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
