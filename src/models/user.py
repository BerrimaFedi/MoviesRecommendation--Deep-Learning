"""Tour utilisateur : identifiant appris + profil construit à partir de l'historique de notes.

Mesure de la Tâche 3 : seules 9,4 % des notes de val/test viennent d'un utilisateur vu à l'entraînement.
Un embedding d'identifiant ne suffit donc pas : l'utilisateur est aussi décrit par les films qu'il a notés
AVANT la note à prédire (au plus `history_len`), représentés avec les mêmes modalités que le modèle :

  h_j  = moyenne des représentations p̃_m du film j (modalités présentes du modèle)
  ū    = MLP([ moyenne_j h_j ; moyenne_j (r_j − μ) h_j ; log(1 + n) ])
  u    = E_user[id] + ū            b_u = B_user[id] + w·[ moyenne_j r_j − μ ; log(1 + n) ]
L'identifiant 0 (utilisateur inconnu du train) a son propre embedding appris.
"""
from __future__ import annotations

import torch
from torch import Tensor, nn


class UserEncoder(nn.Module):
    def __init__(self, n_users: int, d: int, global_mean: float, use_history: bool = True) -> None:
        super().__init__()
        self.emb = nn.Embedding(n_users, d)
        self.bias = nn.Embedding(n_users, 1)
        nn.init.normal_(self.emb.weight, std=0.02)
        nn.init.zeros_(self.bias.weight)
        self.use_history = use_history
        self.mu = global_mean
        if use_history:
            self.hist = nn.Sequential(nn.Linear(2 * d + 1, d), nn.GELU(), nn.Linear(d, d))
        self.hist_bias = nn.Linear(2, 1)

    def forward(self, user_idx: Tensor, hist_h: Tensor | None, hist_r: Tensor, hist_mask: Tensor) -> tuple[Tensor, Tensor]:
        n = hist_mask.sum(dim=1, keepdim=True)
        n_safe = n.clamp_min(1)
        log_n = torch.log1p(n)
        r_c = (hist_r - self.mu) * hist_mask
        mean_r = (r_c.sum(dim=1, keepdim=True) / n_safe)
        u = self.emb(user_idx)
        if self.use_history and hist_h is not None:
            m = hist_mask.unsqueeze(-1)
            mean_h = (hist_h * m).sum(dim=1) / n_safe
            weighted = (hist_h * r_c.unsqueeze(-1)).sum(dim=1) / n_safe
            u = u + self.hist(torch.cat([mean_h, weighted, log_n], dim=1))
        b_u = self.bias(user_idx).squeeze(-1) + self.hist_bias(torch.cat([mean_r, log_n], dim=1)).squeeze(-1)
        return u, b_u
