"""Export du modèle au format TorchScript : une interface à TENSEURS seulement (pas de dictionnaires).

L'historique de l'utilisateur est fourni position par position (caractéristiques des films passés), au lieu
de la liste dédoublonnée utilisée à l'entraînement : le calcul est le même (moyenne des projections des
modalités présentes), ce que vérifie le test de non-régression (tests/test_serving.py).
"""
from __future__ import annotations

import torch
from torch import Tensor, nn

from ..models.multimodal import MultimodalRecommender


class InferenceModel(nn.Module):
    def __init__(self, model: MultimodalRecommender) -> None:
        super().__init__()
        self.m = model.eval()
        self.cols = list(model.cols)
        self.mods = list(model.cfg.modalities)

    def _project(self, text: Tensor, image: Tensor, meta: Tensor, item_idx: Tensor) -> Tensor:
        out = []
        for m in self.mods:
            enc = self.m.encoders[m]
            if m == "text":
                out.append(enc(text))
            elif m == "image":
                out.append(enc(image))
            elif m == "meta":
                out.append(enc(meta))
            else:
                out.append(enc(item_idx))
        return torch.stack(out, dim=1)

    def forward(self, text: Tensor, image: Tensor, meta: Tensor, mask: Tensor, item_idx: Tensor, user_idx: Tensor,
                h_text: Tensor, h_image: Tensor, h_meta: Tensor, h_mask: Tensor, h_item_idx: Tensor, h_r: Tensor,
                h_valid: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Formes : (B,384) (B,2048) (B,42) (B,4) (B) (B) ; historique (B,L,…), h_valid (B,L) ∈ {0,1}.
        Renvoie (note bornée (B), poids de fusion (B,M), scores unimodaux (B,M))."""
        B, L = h_valid.shape
        hp = self._project(h_text.reshape(B * L, -1), h_image.reshape(B * L, -1), h_meta.reshape(B * L, -1),
                           h_item_idx.reshape(B * L))
        hm = h_mask.reshape(B * L, -1)[:, self.cols]
        hp = self.m._fill_absent(hp, hm)
        n = hm.sum(dim=1, keepdim=True)
        w = torch.where(n > 0, hm / n.clamp_min(1), torch.full_like(hm, 1.0 / hm.shape[1]))
        hist_h = (hp * w.unsqueeze(-1)).sum(dim=1).reshape(B, L, -1)
        u, b_u = self.m.user(user_idx, hist_h, h_r, h_valid)
        p = self._project(text, image, meta, item_idx)
        mk = mask[:, self.cols]
        e, weights = self.m.fusion(self.m._fill_absent(p, mk), mk)
        score = self.m.head(e, u, b_u)
        uni = self.m.head.mu + b_u.unsqueeze(1) + self.m.head.dot(u.unsqueeze(1), p)
        return self.m.head.clip(score), weights, uni


def export_torchscript(model: MultimodalRecommender, example: tuple[Tensor, ...]) -> torch.jit.ScriptModule:
    wrapper = InferenceModel(model).eval()
    with torch.no_grad():
        return torch.jit.trace(wrapper, example, check_trace=True)
