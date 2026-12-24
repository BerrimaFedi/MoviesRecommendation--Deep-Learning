"""Tests de la surveillance (Tâche 6, partie D) : PSI, test MMD, moniteur sur un journal simulé."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")
torch = pytest.importorskip("torch")

from src.models.multimodal import MultimodalRecommender  # noqa: E402
from src.monitoring.drift_monitor import Monitor, mmd_test, psi  # noqa: E402
from src.serving.bundle import build_bundle  # noqa: E402
from src.serving.predictor import Predictor  # noqa: E402
from src.training.common import Context, seed_everything  # noqa: E402


def test_psi_detects_shift_only():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 3000)
    assert psi(ref, rng.normal(0, 1, 500)) < 0.1
    assert psi(ref, rng.normal(1.5, 1, 500)) > 0.25


def test_mmd_test_detects_embedding_shift_only():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, (600, 16))
    same = mmd_test(ref, rng.normal(0, 1, (150, 16)), n_perm=100)
    shifted = mmd_test(ref, rng.normal(0.6, 1, (150, 16)), n_perm=100)
    assert same["p_value"] > 0.05 and shifted["p_value"] < 0.01


@pytest.fixture(scope="module")
def bundle(sample_pipeline, tmp_path_factory):
    ctx = Context(sample_pipeline)
    seed_everything(0)
    model = MultimodalRecommender(ctx.model_config("gmu")).eval()
    return build_bundle(sample_pipeline, model, tmp_path_factory.mktemp("b") / "bundle", {"model": "gmu", "seed": 0}), ctx


def test_monitor_raises_image_alert_and_requests_retraining(bundle, tmp_path):
    path, ctx = bundle
    pred = Predictor(path)
    log = tmp_path / "requests.jsonl"
    rows = np.flatnonzero(pred.items["mask"][:, 1] > 0)
    rng = np.random.default_rng(1)
    with log.open("w", encoding="utf-8") as f:
        for k in range(160):
            r = int(rng.choice(rows))
            item, _ = pred.item_inputs(int(pred.items["movie_id"][r]), {})
            item["image"] = item["image"] * 0.2 + 3.0              # affiches « transformées » : dérive marquée
            rec = {"request_id": f"r{k:06d}xx", "prediction": 3.5, "confidence": 0.5, "mask": item["mask"].tolist(),
                   **pred.drift_projection(item)}
            f.write(json.dumps(rec) + "\n")
    mon = Monitor(Path(path), log, tmp_path / "out", window=150, persist=2)
    rep1 = mon.check()
    assert "image_embedding" in rep1["alerts"] and not rep1.get("retrain_requested")
    rep2 = mon.check()
    assert rep2.get("retrain_requested") and (tmp_path / "out" / "retrain_requested.json").exists()
    assert (tmp_path / "out" / "drift_report.html").exists()
