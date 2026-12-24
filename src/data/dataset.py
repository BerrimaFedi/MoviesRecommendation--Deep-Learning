"""Dataset multimodal, fonction collate et augmentations.

Un échantillon = une note (utilisateur, film). Le Dataset lit UNIQUEMENT les sorties du pipeline :
  processed/ratings.parquet   l'index (user_id, movie_id, rating, timestamp, split) — découpage de la Tâche 3
  features/items.npz          représentations figées par film + masque de présence + vues augmentées
Aucun prétraitement n'est refait ici et aucun nouveau découpage n'est créé.

Chaque échantillon renvoie :
  inputs   {text, image, meta : tenseur ou None si absente ; id : indice appris (0 = film inconnu/froid)}
  mask     {text, image, meta, id : bool}
  y        note (0,5 à 5)
  user     indice de l'utilisateur (0 = inconnu du train)
  history  les `history_len` dernières notes du même utilisateur, STRICTEMENT antérieures (lignes de film
           + notes), prises dans train/val/test uniquement : jamais les films froids ni le segment `new`.

Augmentations (entraînement seulement) : avec probabilité `augment_prob`, la vue augmentée du film
(affiche retournée et recadrée, synopsis avec 15 % de mots retirés, voir extract_features) remplace la vue
originale ; bruit gaussien léger sur l'année et la durée standardisées. Les deux vues décrivent le même
film : la cohérence entre modalités est préservée (aucun changement de couleur, de genre ou de sens).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from ..common.io import read_json

CONTENT = ("text", "image", "meta")
HISTORY_SPLITS = ("train", "val", "test")


@dataclass
class ItemStore:
    """Représentations figées par film, en mémoire (≈ 10 000 films)."""

    movie_id: np.ndarray
    feats: dict[str, np.ndarray]
    aug: dict[str, np.ndarray]
    mask: np.ndarray
    dims: dict[str, int]
    meta_noise_cols: list[int]

    @classmethod
    def load(cls, features_dir: Path) -> "ItemStore":
        z = np.load(Path(features_dir) / "items.npz")
        info = read_json(Path(features_dir) / "features.json")
        names = info.get("meta_names", [])
        noise_cols = [i for i, n in enumerate(names) if n.endswith("_z")]
        aug = {m: z[f"{m}_aug"] for m in ("text", "image") if f"{m}_aug" in z.files}
        return cls(z["movie_id"], {m: z[m] for m in CONTENT}, aug, z["mask"].astype(bool), info["dims"], noise_cols)

    def row_of(self) -> dict[int, int]:
        return {int(m): i for i, m in enumerate(self.movie_id)}


class Vocab:
    """Indices appris : utilisateurs et films vus à l'entraînement (≥ 1) ; 0 = inconnu."""

    def __init__(self, ratings: pd.DataFrame) -> None:
        train = ratings[ratings["split"] == "train"]
        self.users = {int(u): i + 1 for i, u in enumerate(sorted(train["user_id"].unique()))}
        self.items = {int(m): i + 1 for i, m in enumerate(sorted(train["movie_id"].unique()))}
        self.global_mean = float(train["rating"].mean())

    @property
    def n_users(self) -> int:
        return len(self.users) + 1

    @property
    def n_items(self) -> int:
        return len(self.items) + 1


def build_histories(ratings: pd.DataFrame, rows: pd.DataFrame, length: int, row_of: dict[int, int]) -> list[tuple]:
    """Pour chaque note de `rows`, les `length` notes précédentes du même utilisateur (timestamp strictement
    inférieur), dans train/val/test. Vectorisé par utilisateur avec searchsorted."""
    pool = ratings[ratings["split"].isin(HISTORY_SPLITS)].sort_values(["user_id", "timestamp"], kind="stable")
    by_user = {u: (g["timestamp"].to_numpy(), g["movie_id"].map(row_of).to_numpy(), g["rating"].to_numpy(np.float32))
               for u, g in pool.groupby("user_id", sort=False)}
    empty = (np.empty(0, np.int64), np.empty(0, np.float32))
    out = []
    for u, t in zip(rows["user_id"].to_numpy(), rows["timestamp"].to_numpy()):
        g = by_user.get(u)
        if g is None:
            out.append(empty)
            continue
        end = int(np.searchsorted(g[0], t, side="left"))     # strictement antérieur
        start = max(0, end - length)
        out.append((g[1][start:end].astype(np.int64), g[2][start:end]))
    return out


class MultimodalRatingDataset(Dataset):
    def __init__(self, ratings: pd.DataFrame, split: str, store: ItemStore, vocab: Vocab, cfg: dict[str, Any],
                 train: bool = False, seed: int = 0) -> None:
        rows = ratings[ratings["split"] == split]
        if cfg.get("max_rows"):
            rows = rows.sort_values(["timestamp", "user_id", "movie_id"]).head(int(cfg["max_rows"]))
        self.rows = rows.reset_index(drop=True)
        self.store, self.vocab, self.cfg, self.train = store, vocab, cfg, train
        row_of = store.row_of()
        self.item_rows = self.rows["movie_id"].map(row_of).to_numpy()
        self.item_idx = np.array([vocab.items.get(int(m), 0) for m in self.rows["movie_id"]], dtype=np.int64)
        self.user_idx = np.array([vocab.users.get(int(u), 0) for u in self.rows["user_id"]], dtype=np.int64)
        self.y = self.rows["rating"].to_numpy(np.float32)
        self.history = build_histories(ratings, self.rows, int(cfg["history_len"]), row_of)
        self.rng = np.random.default_rng(seed)

    def set_epoch(self, epoch: int, seed: int) -> None:
        """Augmentations reproductibles : un générateur par (graine, époque)."""
        self.rng = np.random.default_rng([seed, epoch])

    def __len__(self) -> int:
        return len(self.rows)

    def _view(self, m: str, r: int) -> np.ndarray:
        s = self.store
        if self.train and m in s.aug and self.rng.random() < self.cfg["augment_prob"]:
            return s.aug[m][r]
        x = s.feats[m][r]
        if self.train and m == "meta" and s.meta_noise_cols and self.cfg["meta_noise"] > 0:
            x = x.copy()
            x[s.meta_noise_cols] += self.rng.normal(0, self.cfg["meta_noise"], len(s.meta_noise_cols)).astype(np.float32)
        return x

    def __getitem__(self, i: int) -> dict[str, Any]:
        r = int(self.item_rows[i])
        present = dict(zip(CONTENT, self.store.mask[r]))
        inputs: dict[str, Any] = {m: torch.from_numpy(self._view(m, r)) if present[m] else None for m in CONTENT}
        inputs["id"] = int(self.item_idx[i])
        mask = {**{m: bool(present[m]) for m in CONTENT}, "id": inputs["id"] > 0}
        h_rows, h_r = self.history[i]
        return {"inputs": inputs, "mask": mask, "y": float(self.y[i]), "user": int(self.user_idx[i]),
                "history": (h_rows, h_r), "row": r}


class Collator:
    """Empile par modalité (absente -> zéros + masque 0) et complète les historiques de longueur variable
    (padding à la plus longue du lot, masque de padding). Les films de l'historique sont dédoublonnés :
    le modèle ne projette chaque film qu'une fois par lot."""

    def __init__(self, store: ItemStore, vocab: Vocab) -> None:
        self.store = store
        self.idx_of_row = np.zeros(len(store.movie_id), dtype=np.int64)
        for m, i in vocab.items.items():
            r = store.row_of().get(m)
            if r is not None:
                self.idx_of_row[r] = i

    def __call__(self, samples: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        B = len(samples)
        batch: dict[str, Any] = {}
        for m in CONTENT:
            d = self.store.dims[m]
            batch[m] = torch.stack([s["inputs"][m] if s["inputs"][m] is not None else torch.zeros(d) for s in samples])
        batch["item_idx"] = torch.tensor([s["inputs"]["id"] for s in samples], dtype=torch.long)
        batch["mask"] = torch.tensor([[s["mask"][m] for m in (*CONTENT, "id")] for s in samples], dtype=torch.float32)
        batch["user_idx"] = torch.tensor([s["user"] for s in samples], dtype=torch.long)
        batch["rating"] = torch.tensor([s["y"] for s in samples], dtype=torch.float32)
        batch["item_row"] = torch.tensor([s.get("row", -1) for s in samples], dtype=torch.long)   # analyses

        L = max([len(s["history"][0]) for s in samples] + [1])
        rows = np.concatenate([s["history"][0] for s in samples] + [np.empty(0, np.int64)])
        uniq, inv = np.unique(rows, return_inverse=True)
        hist_idx = torch.full((B, L), -1, dtype=torch.long)
        hist_r = torch.zeros(B, L)
        pos = 0
        for b, s in enumerate(samples):
            n = len(s["history"][0])
            if n:
                hist_idx[b, :n] = torch.from_numpy(inv[pos:pos + n])
                hist_r[b, :n] = torch.as_tensor(np.array(s["history"][1]))
            pos += n
        st = self.store
        batch["hist_idx"], batch["hist_r"] = hist_idx, hist_r
        batch["hist_items"] = {m: torch.from_numpy(st.feats[m][uniq]) for m in CONTENT}
        batch["hist_items"]["mask"] = torch.from_numpy(np.concatenate(
            [st.mask[uniq], (self.idx_of_row[uniq] > 0)[:, None]], axis=1).astype(np.float32))
        batch["hist_items"]["item_idx"] = torch.from_numpy(self.idx_of_row[uniq])
        return batch


def load_ratings(processed: Path) -> pd.DataFrame:
    return pd.read_parquet(Path(processed) / "ratings.parquet")
