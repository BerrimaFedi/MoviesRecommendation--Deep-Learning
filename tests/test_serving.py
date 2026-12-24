"""Tests Tâche 6 (partie A) : cohérence entraînement / inférence, non-régression de l'export, prédicteur."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from src.features.meta import meta_stats, meta_vectors  # noqa: E402
from src.models.multimodal import MultimodalRecommender  # noqa: E402
from src.serving.bundle import build_bundle  # noqa: E402
from src.serving.predictor import Predictor  # noqa: E402
from src.serving.wrapper import InferenceModel, export_torchscript  # noqa: E402
from src.training.common import Context, seed_everything  # noqa: E402


@pytest.fixture(scope="module")
def ctx(sample_pipeline):
    return Context(sample_pipeline)


def test_meta_vectors_reproduce_the_training_features(sample_pipeline, ctx):
    p = Path(sample_pipeline["paths"]["processed"])
    movies = pd.read_parquet(p / "movies.parquet")
    ratings = pd.read_parquet(p / "ratings.parquet")
    st = meta_stats(movies, set(ratings.loc[ratings["split"] == "train", "movie_id"]))
    np.testing.assert_allclose(meta_vectors(movies, st), ctx.store.feats["meta"], atol=1e-6)


def _flat_history(batch):
    """Historique dédoublonné (entraînement) -> historique position par position (inférence)."""
    hi, idx = batch["hist_items"], batch["hist_idx"].clamp_min(0)
    return (hi["text"][idx], hi["image"][idx], hi["meta"][idx], hi["mask"][idx], hi["item_idx"][idx], batch["hist_r"],
            (batch["hist_idx"] >= 0).float())


@pytest.mark.parametrize("name", ["gmu", "concat", "late", "meta"])
def test_torchscript_export_is_non_regressive(ctx, name):
    seed_everything(0)
    model = MultimodalRecommender(ctx.model_config(name)).eval()
    ds = ctx.dataset("test")
    batch = ctx.collate([ds[i] for i in range(min(48, len(ds)))])
    with torch.no_grad():
        ref = model.predict(batch)
    ht, him, hm, hmask, hidx, hr, hv = _flat_history(batch)
    args = (batch["text"], batch["image"], batch["meta"], batch["mask"], batch["item_idx"], batch["user_idx"],
            ht, him, hm, hmask, hidx, hr, hv)
    eager = InferenceModel(model)(*args)[0]
    ts = export_torchscript(model, args)(*args)[0]
    torch.testing.assert_close(eager, ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(ts, ref, atol=1e-5, rtol=1e-5)


@pytest.fixture(scope="module")
def predictor(sample_pipeline, ctx, tmp_path_factory):
    seed_everything(0)
    model = MultimodalRecommender(ctx.model_config("gmu")).eval()
    out = build_bundle(sample_pipeline, model, tmp_path_factory.mktemp("bundle") / "bundle", {"model": "gmu", "seed": 0})
    return Predictor(out, version="test:1")


def test_predictor_nominal_and_missing_modality(predictor, ctx):
    r = ctx.ratings[ctx.ratings["split"] == "test"].iloc[0]
    out = predictor.predict(user_id=int(r["user_id"]), movie_id=int(r["movie_id"]))
    assert 0.5 <= out["prediction"] <= 5.0 and 0 <= out["confidence"] <= 1
    assert out["model_version"] == "test:1" and set(out["modalities_used"]) | set(out["missing_modalities"]) == {
        "text", "image", "meta", "id"}
    unknown = predictor.predict(user_id=None, movie_id=999_999_999, genres=["Comedy"], year=1999)
    assert unknown["modalities_used"] == ["meta"] and unknown["known_user"] is False
    assert sum(unknown["contributions"].values()) == pytest.approx(1.0, abs=1e-3)


def test_predictor_explain_shapley_sums_to_prediction_gap(predictor, ctx):
    r = ctx.ratings[ctx.ratings["split"] == "test"].iloc[0]
    e = predictor.explain(user_id=int(r["user_id"]), movie_id=int(r["movie_id"]))
    assert sum(e["shapley"].values()) == pytest.approx(e["prediction"] - e["baseline_no_modality"], abs=1e-3)
