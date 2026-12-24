"""Vecteur de métadonnées (42 valeurs), partagé entre l'entraînement et l'inférence.

Reproduit exactement `extract.meta_matrix` (test tests/test_serving.py) mais en deux temps :
  meta_stats(movies, train_ids)  statistiques apprises sur les films d'entraînement (sauvegardées dans le bundle)
  meta_vectors(movies, stats)    vecteurs pour n'importe quels films (catalogue ou nouveau film de l'API)
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ..preprocessing.normalize import CANON_GENRES, genre_columns, slug


def meta_stats(movies: pd.DataFrame, train_ids: set[int]) -> dict[str, Any]:
    fit = movies["movie_id"].isin(train_ids)
    year = movies["release_year"].astype("float")
    rt = np.log1p(movies["runtime_min"].astype("float"))
    return {"langs": sorted(movies["lang_cat"].unique().tolist()),
            "year_mu": float(year[fit].mean()), "year_sd": float(year[fit].std() or 1.0),
            "runtime_mu": float(rt[fit].mean()), "runtime_sd": float(rt[fit].std() or 1.0)}


def meta_names(stats: dict[str, Any]) -> list[str]:
    return (genre_columns() + [f"lang_{lang}" for lang in stats["langs"]]
            + ["release_year_z", "release_year_missing", "runtime_min_z", "runtime_min_missing", "is_imax"])


def meta_vectors(movies: pd.DataFrame, stats: dict[str, Any]) -> np.ndarray:
    """`movies` : colonnes g_* (ou genres_unified), lang_cat, release_year, runtime_min, is_imax."""
    if not set(genre_columns()) <= set(movies.columns):
        movies = movies.copy()
        for g in CANON_GENRES:
            movies[f"g_{slug(g)}"] = movies["genres_unified"].map(lambda L, g=g: int(g in list(L)))
    cols = [movies[genre_columns()].to_numpy(np.float32),
            np.stack([(movies["lang_cat"] == lang).to_numpy(np.float32) for lang in stats["langs"]], axis=1)]
    for col, mu, sd, tf in (("release_year", stats["year_mu"], stats["year_sd"], lambda s: s.astype("float")),
                            ("runtime_min", stats["runtime_mu"], stats["runtime_sd"], lambda s: np.log1p(s.astype("float")))):
        v = tf(movies[col])
        cols.append(((v - mu) / sd).fillna(0).to_numpy(np.float32)[:, None])
        cols.append(v.isna().to_numpy(np.float32)[:, None])
    cols.append(movies[["is_imax"]].to_numpy(np.float32))
    return np.concatenate(cols, axis=1)
