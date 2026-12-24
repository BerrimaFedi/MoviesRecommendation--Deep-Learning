"""API REST d'inférence multimodale (FastAPI).

  uvicorn src.api.app:app --host 0.0.0.0 --port 8000
Le modèle est chargé depuis le REGISTRE MLflow (MODEL_URI, défaut models:/movies-recommender@champion), jamais
depuis un fichier copié à la main ; BUNDLE_DIR (local) ne sert qu'aux tests.

Points d'accès : POST /predict, POST /explain, POST /feedback, GET /health, GET /model-info, GET /movies, GET /metrics.
Données personnelles : le journal de production (MONITOR_LOG) ne contient ni affiche ni texte brut, et l'identifiant
utilisateur y est pseudonymisé (SHA-256 salé, tronqué) ; seules des statistiques de représentations sont gardées.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse
from PIL import Image, UnidentifiedImageError
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field, ValidationError, field_validator

from ..preprocessing.normalize import CANON_GENRES, ML_GENRE_MAP

MAX_IMAGE_BYTES = int(os.environ.get("MAX_IMAGE_BYTES", 5 * 2**20))
ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp"}
SALT = os.environ.get("PSEUDO_SALT", "projet10")
VALID_GENRES = set(CANON_GENRES) | {k for k, v in ML_GENRE_MAP.items() if v}

REQUESTS = Counter("api_requests_total", "Requêtes reçues", ["endpoint", "status"])
LATENCY = Histogram("api_request_latency_seconds", "Latence des requêtes", ["endpoint"],
                    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5))
MISSING = Counter("api_missing_modality_total", "Modalités absentes dans les requêtes /predict", ["modality"])
PREDICTION = Histogram("api_prediction_rating", "Notes prédites", buckets=(1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5))
CONFIDENCE = Histogram("api_prediction_confidence", "Confiance des prédictions", buckets=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1))
FEEDBACK_ERR = Histogram("api_feedback_abs_error", "Erreur absolue quand la vraie note est connue", buckets=(0.25, 0.5, 1, 1.5, 2, 3, 4))
MODEL_INFO = Gauge("api_model_version_info", "Version du modèle servi", ["version", "variant"])


class PredictFields(BaseModel):
    """Champs de /predict (tous facultatifs : chaque modalité peut manquer)."""

    user_id: int | None = Field(None, ge=1, description="utilisateur MovieLens ; absent = nouvel utilisateur")
    movie_id: int | None = Field(None, ge=1, description="film du catalogue (ses modalités servent de base)")
    overview: str | None = Field(None, max_length=5000, description="synopsis (≥ 20 caractères pour compter)")
    genres: list[str] | None = Field(None, max_length=20)
    year: int | None = Field(None, ge=1874, le=2030)
    runtime_min: float | None = Field(None, gt=0, le=600)
    language: str | None = Field(None, pattern=r"^[A-Za-z]{2,3}(-[A-Za-z]{2})?$")
    is_imax: bool = False
    history: list[tuple[int, float]] | None = Field(None, max_length=200, description="[(movie_id, note)] d'un nouvel utilisateur")

    @field_validator("genres")
    @classmethod
    def _genres(cls, v):
        bad = [g for g in v or [] if g not in VALID_GENRES]
        if bad:
            raise ValueError(f"genres inconnus : {bad} (attendus : {sorted(CANON_GENRES)})")
        return v

    @field_validator("history")
    @classmethod
    def _history(cls, v):
        for _, r in v or []:
            if not 0.5 <= r <= 5.0:
                raise ValueError("les notes de l'historique doivent être entre 0,5 et 5")
        return v


class Feedback(BaseModel):
    request_id: str = Field(..., min_length=8, max_length=64)
    rating: float = Field(..., ge=0.5, le=5.0)


def pseudonym(user_id: int | None) -> str | None:
    return None if user_id is None else hashlib.sha256(f"{SALT}:{user_id}".encode()).hexdigest()[:16]


def load_predictor():
    """Registre MLflow (production) ; BUNDLE_DIR pour les tests ou le développement local."""
    from ..serving.predictor import Predictor

    bundle = os.environ.get("BUNDLE_DIR")
    if bundle:
        return Predictor(bundle, version=os.environ.get("MODEL_VERSION", "local-bundle")), {"source": "bundle", "path": bundle}
    import mlflow
    from mlflow.tracking import MlflowClient

    uri = os.environ.get("MODEL_URI", "models:/movies-recommender@champion")
    name, alias = uri.removeprefix("models:/").split("@")
    mv = MlflowClient().get_model_version_by_alias(name, alias)
    model = mlflow.pyfunc.load_model(uri)
    pred = model.unwrap_python_model().predictor
    pred.version = f"{name}:{mv.version}"
    return pred, {"source": "mlflow-registry", "uri": uri, "version": mv.version, "run_id": mv.run_id, "tags": mv.tags,
                  "created": datetime.fromtimestamp(mv.creation_timestamp / 1000, UTC).isoformat()}


app = FastAPI(title="Projet 10 — Recommandation multimodale de films", version="1.0",
              description="Prédit la note qu'un utilisateur donnerait à un film à partir de son affiche, de son synopsis, "
                          "de ses métadonnées et de son identifiant ; chaque modalité peut être absente.")
STATE: dict[str, Any] = {"predictor": None, "meta": {}, "started": time.time(), "log": None}


@app.on_event("startup")
def _startup() -> None:
    STATE["predictor"], STATE["meta"] = load_predictor()
    p = STATE["predictor"]
    MODEL_INFO.labels(p.version, p.cfg["model"]).set(1)
    log = os.environ.get("MONITOR_LOG")
    STATE["log"] = Path(log) if log else None


def _log(record: dict[str, Any]) -> None:
    if STATE["log"] is not None:
        STATE["log"].parent.mkdir(parents=True, exist_ok=True)
        with STATE["log"].open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


async def _read_image(poster: UploadFile | None):
    if poster is None or not poster.filename:
        return None
    if poster.content_type not in ALLOWED_IMAGE_TYPES:
        raise HTTPException(415, f"format d'affiche non accepté : {poster.content_type} (attendu : JPEG, PNG ou WebP)")
    data = await poster.read()
    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(413, f"affiche trop lourde : {len(data)} octets (maximum {MAX_IMAGE_BYTES})")
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except (UnidentifiedImageError, OSError) as e:
        raise HTTPException(422, f"affiche illisible : {e}") from e
    if min(img.size) < 16:
        raise HTTPException(422, f"affiche trop petite : {img.size}")
    return img.convert("RGB")


def _parse_fields(data: str | None) -> PredictFields:
    try:
        return PredictFields(**(json.loads(data) if data else {}))
    except json.JSONDecodeError as e:
        raise HTTPException(422, f"champ 'data' : JSON invalide ({e})") from e
    except ValidationError as e:
        raise HTTPException(422, json.loads(e.json(include_url=False))) from e


def _embedding_stats(pred, content: dict[str, Any], out: dict[str, Any]) -> dict[str, Any]:
    """Statistiques pour la surveillance de dérive (pas de donnée brute) : projection des représentations."""
    item, _ = pred.item_inputs(content.get("movie_id"), content)
    proj = pred.drift_projection(item) if hasattr(pred, "drift_projection") else {}
    return {"mask": item["mask"].tolist(), **proj}


@app.post("/predict")
async def predict(data: Annotated[str | None, Form(description="JSON des champs (voir PredictFields)")] = None,
                  poster: Annotated[UploadFile | None, File(description="affiche JPEG/PNG/WebP")] = None) -> JSONResponse:
    t0 = time.perf_counter()
    try:
        f = _parse_fields(data)
        img = await _read_image(poster)
        content = {**f.model_dump(exclude={"user_id", "movie_id", "history"}), "poster": img}
        pred = STATE["predictor"]
        out = pred.predict(user_id=f.user_id, movie_id=f.movie_id, history=f.history, **content)
        rid = hashlib.sha1(f"{time.time_ns()}:{f.user_id}:{f.movie_id}".encode()).hexdigest()[:16]
        out["request_id"] = rid
        out["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        for m in out["missing_modalities"]:
            MISSING.labels(m).inc()
        PREDICTION.observe(out["prediction"])
        CONFIDENCE.observe(out["confidence"])
        _log({"ts": datetime.now(UTC).isoformat(timespec="seconds"), "request_id": rid, "user": pseudonym(f.user_id),
              "movie_id": f.movie_id, "prediction": out["prediction"], "confidence": out["confidence"],
              "missing": out["missing_modalities"], "latency_ms": out["latency_ms"], "model_version": out["model_version"],
              **_embedding_stats(pred, {**content, "movie_id": f.movie_id}, out)})
        REQUESTS.labels("/predict", "200").inc()
        return JSONResponse(out)
    except HTTPException as e:
        REQUESTS.labels("/predict", str(e.status_code)).inc()
        raise
    except Exception:
        REQUESTS.labels("/predict", "500").inc()
        raise
    finally:
        LATENCY.labels("/predict").observe(time.perf_counter() - t0)


@app.post("/explain")
async def explain(data: Annotated[str | None, Form()] = None, poster: Annotated[UploadFile | None, File()] = None) -> JSONResponse:
    t0 = time.perf_counter()
    f = _parse_fields(data)
    img = await _read_image(poster)
    content = {**f.model_dump(exclude={"user_id", "movie_id", "history"}), "poster": img}
    out = STATE["predictor"].explain(user_id=f.user_id, movie_id=f.movie_id, history=f.history, **content)
    REQUESTS.labels("/explain", "200").inc()
    LATENCY.labels("/explain").observe(time.perf_counter() - t0)
    return JSONResponse(out)


@app.post("/feedback")
def feedback(fb: Feedback) -> dict[str, Any]:
    """Vraie note connue a posteriori : sert à mesurer la performance réelle en production."""
    rec = None
    if STATE["log"] is not None and STATE["log"].exists():
        for line in STATE["log"].read_text(encoding="utf-8").splitlines()[::-1]:
            r = json.loads(line)
            if r.get("request_id") == fb.request_id and "prediction" in r:
                rec = r
                break
    if rec is None:
        REQUESTS.labels("/feedback", "404").inc()
        raise HTTPException(404, "request_id inconnu")
    err = abs(rec["prediction"] - fb.rating)
    FEEDBACK_ERR.observe(err)
    _log({"ts": datetime.now(UTC).isoformat(timespec="seconds"), "feedback_for": fb.request_id, "rating": fb.rating,
          "abs_error": err})
    REQUESTS.labels("/feedback", "200").inc()
    return {"request_id": fb.request_id, "abs_error": round(err, 3)}


@app.get("/health")
def health() -> dict[str, Any]:
    p = STATE["predictor"]
    REQUESTS.labels("/health", "200").inc()
    return {"status": "ok" if p is not None else "loading", "model_loaded": p is not None,
            "model_version": getattr(p, "version", None), "uptime_s": round(time.time() - STATE["started"], 1)}


@app.get("/model-info")
def model_info() -> dict[str, Any]:
    p = STATE["predictor"]
    c = p.cfg
    REQUESTS.labels("/model-info", "200").inc()
    return {"model_version": p.version, "variant": c["model"], "modalities": c["modalities"], "fusion": c["fusion"],
            "trained_seed": c.get("seed"), "reference_metrics": c.get("metrics"), "git_commit": c.get("git_commit"),
            "data_version": c.get("data_version"), "source": STATE["meta"],
            "model_card": "https://github.com/BerrimaFedi/MoviesRecommendation--Deep-Learning/blob/main/docs/model_card.md",
            "limits": {"max_image_bytes": MAX_IMAGE_BYTES, "image_types": sorted(ALLOWED_IMAGE_TYPES), "max_overview_chars": 5000}}


@app.get("/movies")
def movies(q: str = "", limit: int = 20) -> list[dict[str, Any]]:
    """Recherche dans le catalogue (interface de démonstration)."""
    cat = STATE["predictor"].catalog
    hit = cat[cat["title"].str.contains(q, case=False, na=False, regex=False)] if q else cat
    hit = hit.head(max(1, min(limit, 100)))
    return [{"movie_id": int(i), "title": r["title"], "year": None if r["release_year"] != r["release_year"] else int(r["release_year"]),
             "genres": list(r["genres_unified"])} for i, r in hit.iterrows()]


@app.get("/metrics")
def metrics() -> PlainTextResponse:
    return PlainTextResponse(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.exception_handler(HTTPException)
async def _http_error(request: Request, exc: HTTPException) -> JSONResponse:
    return JSONResponse(status_code=exc.status_code, content={"error": exc.detail, "path": request.url.path})
