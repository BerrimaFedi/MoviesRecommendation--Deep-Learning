"""Construit le bundle de déploiement (artefact MLflow) du modèle retenu.

bundle/
├── model.ts          modèle exporté (TorchScript, interface à tenseurs)
├── items.npz         représentations du catalogue (texte, image, méta, masques, indice appris)
├── catalog.parquet   movie_id, titre, année, genres, langue (interface de démonstration)
├── history.parquet   notes passées connues (user_id, movie_id, rating, timestamp) pour les profils
├── reference.npz     échantillon de référence (trafic de validation) pour la surveillance de dérive
└── config.json       variante, modalités, vocabulaire utilisateurs, statistiques méta, métriques, versions
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from ..common.io import read_json, write_json
from ..data.dataset import Collator, ItemStore, Vocab
from ..features.meta import meta_stats
from ..models.multimodal import MultimodalRecommender
from .wrapper import export_torchscript

HISTORY_SPLITS = ("train", "val", "test")


def example_inputs(B: int = 2, L: int = 3, dims: dict[str, int] | None = None) -> tuple[torch.Tensor, ...]:
    d = dims or {"text": 384, "image": 2048, "meta": 42}
    g = torch.Generator().manual_seed(0)
    return (torch.randn(B, d["text"], generator=g), torch.randn(B, d["image"], generator=g), torch.randn(B, d["meta"], generator=g),
            torch.ones(B, 4), torch.ones(B, dtype=torch.long), torch.ones(B, dtype=torch.long),
            torch.randn(B, L, d["text"], generator=g), torch.randn(B, L, d["image"], generator=g),
            torch.randn(B, L, d["meta"], generator=g), torch.ones(B, L, 4), torch.ones(B, L, dtype=torch.long),
            torch.full((B, L), 4.0), torch.ones(B, L))


def build_bundle(params: dict[str, Any], model: MultimodalRecommender, out: Path, info: dict[str, Any]) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    paths = params["paths"]
    store = ItemStore.load(Path(paths["features"]))
    ratings = pd.read_parquet(Path(paths["processed"]) / "ratings.parquet")
    movies = pd.read_parquet(Path(paths["processed"]) / "movies.parquet")
    vocab = Vocab(ratings)
    coll = Collator(store, vocab)
    model = model.cpu().eval()
    ts = export_torchscript(model, example_inputs(dims=store.dims))
    ts.save(str(out / "model.ts"))
    np.savez_compressed(out / "items.npz", movie_id=store.movie_id, text=store.feats["text"], image=store.feats["image"],
                        meta=store.feats["meta"], mask=store.mask.astype(np.int8), item_idx=coll.idx_of_row)
    movies[["movie_id", "title", "release_year", "genres_unified", "original_language"]].to_parquet(out / "catalog.parquet", index=False)
    ratings.loc[ratings["split"].isin(HISTORY_SPLITS), ["user_id", "movie_id", "rating", "timestamp"]].to_parquet(
        out / "history.parquet", index=False)
    # référence pour la dérive : le trafic de validation (une ligne par note, donc pondéré par la popularité comme
    # le trafic réel), dernier état observé avant le déploiement. Un tirage uniforme sur les films du catalogue
    # sous-représenterait les films populaires et ferait lever de fausses alertes sur un trafic sain.
    row_of = {int(m): i for i, m in enumerate(store.movie_id)}
    val_rows = np.array([row_of[int(m)] for m in ratings.loc[ratings["split"] == "val", "movie_id"] if int(m) in row_of])
    rng = np.random.default_rng(0)
    pick = rng.choice(val_rows, size=min(3000, len(val_rows)), replace=False)
    ref = {"text": store.feats["text"][pick], "image": store.feats["image"][pick], "meta": store.feats["meta"][pick],
           "mask": store.mask[pick].astype(np.int8)}
    for m in ("text", "image"):                       # ACP de référence (16 axes) pour la surveillance de dérive
        x = ref[m][ref["mask"][:, 0 if m == "text" else 1] > 0]
        mu = x.mean(axis=0)
        _, _, vt = np.linalg.svd(x - mu, full_matrices=False)
        ref[f"pca_{m}_mean"], ref[f"pca_{m}_comp"] = mu.astype(np.float32), vt[:16].astype(np.float32)
    from ..training.common import Context, predict  # prédictions de validation (dérive des prédictions)

    ctx = Context(params)
    val = ctx.dataset("val")
    ref["val_preds"] = predict(model, ctx.loader(val, False, 0), torch.device("cpu"))["pred"].astype(np.float32)
    ref_missing_id = float((val.item_idx == 0).mean())
    np.savez_compressed(out / "reference.npz", **ref)
    train_ids = set(ratings.loc[ratings["split"] == "train", "movie_id"])
    feats = read_json(Path(paths["features"]) / "features.json")
    cfg = {"model": info["model"], "modalities": list(model.cfg.modalities), "fusion": model.cfg.fusion,
           "history_len": int(params["train"]["history_len"]), "users": {str(k): v for k, v in vocab.users.items()},
           "global_mean": vocab.global_mean, "meta_stats": meta_stats(movies, train_ids), "meta_names": feats["meta_names"],
           "dims": store.dims, "features_backend": feats["backend"],
           "text": {"text_model": params["features"]["pretrained"]["text_model"], **params["preprocessing"]["text"]},
           "rating_range": [params["preprocessing"]["ratings"]["min"], params["preprocessing"]["ratings"]["max"]],
           "reference_missing_id": ref_missing_id, **info}
    write_json(out / "config.json", cfg)
    return out


def load_config(bundle: Path) -> dict[str, Any]:
    return json.loads((Path(bundle) / "config.json").read_text(encoding="utf-8"))
