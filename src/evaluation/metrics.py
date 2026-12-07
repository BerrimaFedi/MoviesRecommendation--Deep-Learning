"""Métriques : erreur sur la note (RMSE, MAE) et qualité du classement par utilisateur (NDCG@K, Recall@K).

Métrique principale : RMSE (tâche de régression de la note, fixée dès la Tâche 1 ; pénalise les grosses
erreurs). Métriques secondaires de classement : pour chaque utilisateur, ses films notés dans l'ensemble
évalué sont classés par score prédit ; pertinent = note ≥ seuil (4). NDCG@K (gain binaire) et Recall@K
sont moyennés sur les utilisateurs ayant au moins un film pertinent.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def rmse(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2))) if len(y) else float("nan")


def mae(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(p)))) if len(y) else float("nan")


def ranking(users: np.ndarray, y: np.ndarray, p: np.ndarray, k: int, threshold: float) -> tuple[float, float]:
    df = pd.DataFrame({"u": users, "y": y, "p": p})
    ndcgs, recalls = [], []
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    for _, g in df.groupby("u", sort=False):
        rel = (g["y"].to_numpy() >= threshold).astype(float)
        n_rel = rel.sum()
        if n_rel == 0:
            continue
        order = np.argsort(-g["p"].to_numpy(), kind="stable")[:k]
        gains = rel[order]
        dcg = float((gains * discounts[:len(gains)]).sum())
        idcg = float(discounts[:int(min(n_rel, k))].sum())
        ndcgs.append(dcg / idcg)
        recalls.append(gains.sum() / n_rel)
    return (float(np.mean(ndcgs)) if ndcgs else float("nan"), float(np.mean(recalls)) if recalls else float("nan"))


def evaluate(users: np.ndarray, y: np.ndarray, p: np.ndarray, threshold: float = 4.0) -> dict[str, float]:
    out = {"rmse": rmse(y, p), "mae": mae(y, p), "n": int(len(y))}
    for k in (5, 10):
        out[f"ndcg@{k}"], out[f"recall@{k}"] = ranking(users, y, p, k, threshold)
    return out
