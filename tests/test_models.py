"""Tests de la Tâche 4 : Dataset / collate / augmentations, modèles, apprentissage, reproductibilité."""
from __future__ import annotations

import copy

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.common.config import set_path  # noqa: E402
from src.models.fusion import GatedMultimodalFusion, LateFusion  # noqa: E402
from src.models.multimodal import MultimodalRecommender, info_nce  # noqa: E402
from src.training.common import Context, seed_everything  # noqa: E402
from src.training.train import train_one  # noqa: E402

VARIANTS = ["bias", "text", "image", "meta", "id", "concat", "late", "gmu"]


@pytest.fixture(scope="module")
def ctx(sample_pipeline):
    return Context(sample_pipeline)


def _batch(ctx, split="train", n=64, train=False):
    ds = ctx.dataset(split, train=train)
    return ctx.collate([ds[i] for i in range(min(n, len(ds)))]), ds


# --- Partie A : données ----------------------------------------------------------------------------------
def test_sample_has_modalities_mask_target_and_history(ctx):
    ds = ctx.dataset("test")
    s = ds[0]
    assert set(s["inputs"]) == {"text", "image", "meta", "id"} and set(s["mask"]) == {"text", "image", "meta", "id"}
    assert 0.5 <= s["y"] <= 5.0
    for m in ("text", "image", "meta"):
        assert (s["inputs"][m] is None) == (not s["mask"][m])


def test_absent_modality_is_none_and_masked(ctx):
    ds = ctx.dataset("train")
    rows = np.flatnonzero(~ctx.store.mask[ds.item_rows, 1])            # films sans affiche
    if not len(rows):
        pytest.skip("aucun film sans affiche dans l'échantillon")
    s = ds[int(rows[0])]
    assert s["inputs"]["image"] is None and s["mask"]["image"] is False


def test_history_is_strictly_past_and_never_cold(ctx):
    ds = ctx.dataset("test")
    r = ctx.ratings
    cold_rows = {ctx.store.row_of()[m] for m in r.loc[r["split"] == "cold_item_test", "movie_id"]}
    row_of = ctx.store.row_of()
    for i in range(0, len(ds), max(1, len(ds) // 50)):
        h_rows, _ = ds.history[i]
        u, t = ds.rows.loc[i, "user_id"], ds.rows.loc[i, "timestamp"]
        past = r[(r["user_id"] == u) & (r["timestamp"] < t) & r["split"].isin(["train", "val", "test"])]
        assert set(h_rows.tolist()) <= {row_of[m] for m in past["movie_id"]}
        assert not set(h_rows.tolist()) & cold_rows


def test_collate_stacks_and_pads(ctx):
    b, ds = _batch(ctx, "test", 32)
    assert b["text"].shape == (32, ctx.store.dims["text"]) and b["mask"].shape == (32, 4)
    L = max(len(ds.history[i][0]) for i in range(32))
    assert b["hist_idx"].shape == (32, max(L, 1))
    assert ((b["hist_idx"] >= 0).sum(dim=1).tolist() == [len(ds.history[i][0]) for i in range(32)])
    absent = b["mask"][:, 1] == 0
    assert torch.all(b["image"][absent] == 0)


def test_augmentations_only_at_training(ctx, sample_pipeline):
    p = copy.deepcopy(sample_pipeline)
    set_path(p, "train.augment_prob", 1.0)
    c = Context(p)
    tr, va = c.dataset("train", train=True), c.dataset("train", train=False)
    i = next(k for k in range(len(tr)) if tr[k]["mask"]["text"])
    assert not torch.equal(tr[i]["inputs"]["text"], va[i]["inputs"]["text"])     # vue augmentée
    assert torch.equal(va[i]["inputs"]["text"], c.dataset("train")[i]["inputs"]["text"])  # déterministe hors train


# --- Partie C : modèles ------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", VARIANTS)
def test_forward_dimensions_on_real_dataloader_batch(ctx, name):
    model = MultimodalRecommender(ctx.model_config(name))
    batch = next(iter(ctx.loader(ctx.dataset("train"), shuffle=False, seed=0)))
    out = model(batch)
    B = len(batch["rating"])
    assert out["score"].shape == (B,)
    if name != "bias":
        M = len(ctx.model_config(name).modalities)
        assert out["e"].shape == (B, model.cfg.d_model) and out["weights"].shape == (B, M)
        assert torch.allclose(out["weights"].sum(dim=1), torch.ones(B), atol=1e-4)
    loss = model.loss(out, batch["rating"])["loss"]
    loss.backward()
    assert torch.isfinite(loss)


@pytest.mark.parametrize("missing", ["text", "image", "meta", "id", "all"])
def test_forward_with_missing_modality(ctx, missing):
    model = MultimodalRecommender(ctx.model_config("gmu")).eval()
    b, _ = _batch(ctx, "test", 32)
    drop = ("text", "image", "meta", "id") if missing == "all" else (missing,)
    out = model(b, drop=drop)
    assert torch.isfinite(out["score"]).all()
    if missing != "all":
        assert torch.all(out["weights"][:, model.cfg.modalities.index(missing)] == 0)


def test_cold_items_never_use_their_identifier(ctx):
    model = MultimodalRecommender(ctx.model_config("gmu")).eval()
    b, _ = _batch(ctx, "cold_item_test", 64)
    assert torch.all(b["item_idx"] == 0)
    assert torch.all(model(b)["weights"][:, 3] == 0)


def test_gmu_gate_ignores_absent_and_sums_to_one():
    fus = GatedMultimodalFusion(4, 16)
    mask = torch.tensor([[1, 0, 1, 0]] * 8, dtype=torch.float)
    _, w = fus(torch.randn(8, 4, 16), mask)
    assert torch.allclose(w.sum(dim=1), torch.ones(8)) and torch.all(w[:, [1, 3]] == 0)


def test_late_fusion_is_a_weighted_average_of_modality_scores():
    fus = LateFusion(3, 8)
    p, mask = torch.randn(5, 3, 8), torch.ones(5, 3)
    e, w = fus(p, mask)
    u = torch.randn(5, 8)
    assert torch.allclose((u * e).sum(-1), (w * (u.unsqueeze(1) * p).sum(-1)).sum(-1), atol=1e-5)


def test_modality_dropout_only_in_training(ctx):
    model = MultimodalRecommender(ctx.model_config("gmu"))
    b, _ = _batch(ctx, "train", 64)
    model.train()
    assert model(b)["mask"].sum() < b["mask"].sum()
    model.eval()
    assert torch.equal(model(b)["mask"], b["mask"])


def test_info_nce_prefers_aligned_pairs():
    a = torch.randn(16, 32)
    assert info_nce(a, a, 0.07) < info_nce(a, torch.randn(16, 32), 0.07)


def test_overfits_one_batch(ctx):
    """La perte tend vers ~0 sur un petit lot : le modèle peut apprendre (pas de bogue de câblage)."""
    seed_everything(0)
    cfg = ctx.model_config("gmu")
    cfg.dropout, cfg.modality_dropout, cfg.id_dropout = 0.0, 0.0, 0.0
    cfg.lambda_unimodal, cfg.lambda_contrastive = 0.0, 0.0
    model = MultimodalRecommender(cfg)
    b, _ = _batch(ctx, "train", 32)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    first = None
    for _ in range(80):
        opt.zero_grad()
        losses = model.loss(model(b), b["rating"])
        losses["loss"].backward()
        loss = losses["mse"]
        opt.step()
        first = first if first is not None else float(loss)
    assert float(loss) < 0.05 and float(loss) < 0.1 * first


# --- Partie D : reproductibilité ----------------------------------------------------------------------------
def test_training_is_reproducible_on_cpu(sample_pipeline, tmp_path):
    def run(sub):
        p = copy.deepcopy(sample_pipeline)
        set_path(p, "paths.models", str(tmp_path / sub))
        set_path(p, "train.epochs", 1)
        set_path(p, "train.max_rows", 300)
        return train_one(p, "gmu", 7, log=lambda *_: None), tmp_path / sub / "gmu" / "s7" / "model.pt"

    (a, pa), (b, pb) = run("a"), run("b")
    assert a["val"]["rmse"] == b["val"]["rmse"]
    sa, sb = torch.load(pa, weights_only=False)["state_dict"], torch.load(pb, weights_only=False)["state_dict"]
    assert all(torch.equal(sa[k], sb[k]) for k in sa)
