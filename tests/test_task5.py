"""Tests de la Tâche 5 : Shapley exact, corruptions, masquage de robustesse, ablations, espace Optuna."""
from __future__ import annotations

import itertools

import numpy as np
import pytest

torch = pytest.importorskip("torch")
optuna = pytest.importorskip("optuna")

from PIL import Image  # noqa: E402

from src.common.config import load_params  # noqa: E402
from src.evaluation.ablation import configurations  # noqa: E402
from src.evaluation.robustness import mask_hook  # noqa: E402
from src.explain.explain import deletion_curve, shapley  # noqa: E402
from src.features.corrupt import corrupt_image, corrupt_text  # noqa: E402
from src.tuning.optimize import suggest  # noqa: E402
from tests.conftest import ROOT  # noqa: E402

MODS = ["text", "image", "meta", "id"]


def _subsets(f):
    subsets = [s for r in range(len(MODS) + 1) for s in itertools.combinations(MODS, r)]
    return subsets, np.array([[f(set(s)) for s in subsets]])


def test_shapley_is_exact_for_an_additive_model():
    w = {"text": 0.3, "image": -0.1, "meta": 0.5, "id": 0.2}
    subsets, preds = _subsets(lambda s: 3.0 + sum(w[m] for m in s))
    phi = shapley(subsets, preds, MODS)[0]
    assert np.allclose(phi, [w[m] for m in MODS])


def test_shapley_efficiency_with_interactions():
    f = lambda s: 3.0 + 0.4 * ("text" in s and "image" in s) + 0.2 * ("meta" in s)  # noqa: E731
    subsets, preds = _subsets(f)
    phi = shapley(subsets, preds, MODS)[0]
    assert np.isclose(phi.sum(), f(set(MODS)) - f(set()))           # efficacité
    assert np.isclose(phi[0], phi[1]) and np.isclose(phi[3], 0.0)    # symétrie, joueur nul


def test_deletion_curve_starts_and_ends_at_full_and_empty():
    w = {"text": 0.3, "image": -0.1, "meta": 0.5, "id": 0.2}
    subsets, preds = _subsets(lambda s: 3.0 + sum(w[m] for m in s))
    phi = shapley(subsets, preds, MODS)
    y = np.array([3.9])
    d = deletion_curve(subsets, preds, y, phi, MODS)
    assert d["important_first"][0] == d["random"][0] and d["important_first"][-1] == d["random"][-1]


def test_image_corruptions_are_deterministic_and_degrade():
    im = Image.fromarray((np.random.default_rng(0).random((120, 80, 3)) * 255).astype("uint8"))
    dark = np.asarray(corrupt_image(im, "dark", 0.25), dtype=float)
    assert dark.mean() < np.asarray(im, dtype=float).mean() * 0.5
    occ = np.asarray(corrupt_image(im, "occlusion", 0.5))
    assert (occ == 128).all(axis=2).mean() > 0.3
    assert np.array_equal(np.asarray(corrupt_image(im, "blur", 2.5)), np.asarray(corrupt_image(im, "blur", 2.5)))


def test_text_corruptions():
    t = "a hero travels far to save the world from an ancient evil"
    assert len(corrupt_text(t, "truncate", 0.25, np.random.default_rng(0)).split()) == 3
    typo = corrupt_text(t, "typos", 0.3, np.random.default_rng(0))
    assert len(typo) == len(t) and typo != t


def test_mask_hook_masks_the_requested_share():
    B = 4000
    batch = {"rating": torch.zeros(B), "mask": torch.ones(B, 4), "text": torch.ones(B, 8), "image": torch.ones(B, 8),
             "meta": torch.ones(B, 3), "item_idx": torch.ones(B, dtype=torch.long)}
    out = mask_hook("image", 0.5, seed=1)(batch, 0)
    share = 1 - out["mask"][:, 1].mean().item()
    assert 0.45 < share < 0.55 and torch.all(out["image"][out["mask"][:, 1] == 0] == 0)
    out = mask_hook("id", 1.0, seed=1)(batch, 1)
    assert torch.all(out["item_idx"] == 0)


def test_ablation_covers_required_configurations():
    p = load_params(ROOT / "configs/params.yaml")
    names = set(configurations(p, "gmu"))
    assert {"complet", "sans text", "sans image", "sans meta", "sans id", "fusion → concat", "fusion → late",
            "sans modality dropout", "sans pertes auxiliaires"} <= names


@pytest.mark.parametrize("model,expected,absent", [
    ("gmu", {"fusion.id_dropout", "fusion.lambda_contrastive", "fusion.modality_dropout", "train.lr_encoders"}, set()),
    ("meta", {"train.lr", "train.lr_encoders"}, {"fusion.modality_dropout", "fusion.id_dropout"}),
    ("id", {"train.lr"}, {"train.lr_encoders", "fusion.lambda_unimodal"}),
])
def test_search_space_is_specific_to_each_variant(model, expected, absent):
    p = load_params(ROOT / "configs/params.yaml")
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    o = suggest(study.ask(), p, model)
    assert expected <= set(o) and not (absent & set(o))
