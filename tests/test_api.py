"""Tests de l'API (Tâche 6, partie B) : cas nominal, modalité manquante, entrées invalides, métriques."""
from __future__ import annotations

import io
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

from src.models.multimodal import MultimodalRecommender  # noqa: E402
from src.serving.bundle import build_bundle  # noqa: E402
from src.training.common import Context, seed_everything  # noqa: E402


@pytest.fixture(scope="module")
def client(sample_pipeline, tmp_path_factory, monkeypatch_module):
    ctx = Context(sample_pipeline)
    seed_everything(0)
    model = MultimodalRecommender(ctx.model_config("gmu")).eval()
    tmp = tmp_path_factory.mktemp("api")
    bundle = build_bundle(sample_pipeline, model, tmp / "bundle", {"model": "gmu", "seed": 0})
    monkeypatch_module.setenv("BUNDLE_DIR", str(bundle))
    monkeypatch_module.setenv("MODEL_VERSION", "movies-recommender:test")
    monkeypatch_module.setenv("MONITOR_LOG", str(tmp / "requests.jsonl"))
    from src.api import app as api

    with TestClient(api.app) as c:
        dims = api.STATE["predictor"].cfg["dims"]
        api.STATE["predictor"].encoder.image = lambda img: np.zeros(dims["image"], np.float32)   # pas de ResNet en test
        c.ratings = ctx.ratings
        c.log = tmp / "requests.jsonl"
        yield c


@pytest.fixture(scope="module")
def monkeypatch_module():
    mp = pytest.MonkeyPatch()
    yield mp
    mp.undo()


def _jpeg(w=120, h=180) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (90, 30, 30)).save(buf, "JPEG")
    return buf.getvalue()


def test_health_and_model_info(client):
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["model_version"] == "movies-recommender:test"
    info = client.get("/model-info").json()
    assert info["variant"] == "gmu" and "model_card" in info and info["source"]["source"] == "bundle"


def test_predict_nominal_catalog_movie(client):
    r = client.ratings[client.ratings["split"] == "test"].iloc[0]
    res = client.post("/predict", data={"data": json.dumps({"user_id": int(r["user_id"]), "movie_id": int(r["movie_id"])})})
    assert res.status_code == 200
    out = res.json()
    assert 0.5 <= out["prediction"] <= 5 and 0 <= out["confidence"] <= 1
    assert {"modalities_used", "missing_modalities", "model_version", "latency_ms", "request_id"} <= set(out)


def test_predict_new_movie_with_missing_modalities(client):
    res = client.post("/predict", data={"data": json.dumps({"genres": ["Comedy", "Sci-Fi"], "year": 2024})},
                      files={"poster": ("p.jpg", _jpeg(), "image/jpeg")})
    out = res.json()
    assert res.status_code == 200
    assert set(out["modalities_used"]) == {"image", "meta"} and set(out["missing_modalities"]) == {"text", "id"}
    assert out["contributions"]["text"] == 0 and out["contributions"]["id"] == 0


def test_invalid_inputs_are_rejected_with_explicit_messages(client):
    assert client.post("/predict", data={"data": json.dumps({"genres": ["Telenovela"]})}).status_code == 422
    assert client.post("/predict", data={"data": json.dumps({"year": 1500})}).status_code == 422
    assert client.post("/predict", data={"data": "{not json"}).status_code == 422
    r = client.post("/predict", files={"poster": ("p.txt", b"hello", "text/plain")})
    assert r.status_code == 415 and "format" in r.json()["error"]
    r = client.post("/predict", files={"poster": ("p.jpg", b"not really a jpeg", "image/jpeg")})
    assert r.status_code == 422


def test_oversized_poster_is_rejected(client, monkeypatch):
    from src.api import app as api

    monkeypatch.setattr(api, "MAX_IMAGE_BYTES", 100)
    r = client.post("/predict", files={"poster": ("p.jpg", _jpeg(), "image/jpeg")})
    assert r.status_code == 413


def test_explain_and_feedback_and_metrics(client):
    r = client.ratings[client.ratings["split"] == "test"].iloc[1]
    payload = {"data": json.dumps({"user_id": int(r["user_id"]), "movie_id": int(r["movie_id"])})}
    e = client.post("/explain", data=payload).json()
    assert set(e["shapley"]) == {"text", "image", "meta", "id"}
    rid = client.post("/predict", data=payload).json()["request_id"]
    fb = client.post("/feedback", json={"request_id": rid, "rating": 4.0})
    assert fb.status_code == 200 and fb.json()["abs_error"] >= 0
    assert client.post("/feedback", json={"request_id": "unknown-id-123", "rating": 4.0}).status_code == 404
    m = client.get("/metrics").text
    assert "api_requests_total" in m and "api_request_latency_seconds" in m and "api_missing_modality_total" in m


def test_request_log_has_no_raw_personal_data(client):
    lines = [json.loads(x) for x in client.log.read_text(encoding="utf-8").splitlines() if "prediction" in x]
    assert lines and all(isinstance(x["user"], (str, type(None))) for x in lines)
    assert all("overview" not in x and "poster" not in x for x in lines)
    users = {int(u) for u in client.ratings["user_id"].unique()}
    assert not any(str(x["user"]).isdigit() and int(x["user"]) in users for x in lines)
