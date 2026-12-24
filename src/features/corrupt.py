"""Étape `corrupt_features` : représentations de versions DÉGRADÉES des films évalués (Tâche 5, robustesse).

Pour chaque film présent dans test / cold_item_test, on recalcule la représentation avec les MÊMES
encodeurs figés (ResNet-50, Sentence-BERT) après une dégradation réaliste d'intensité croissante :
  image : flou gaussien, compression JPEG, occlusion (carré gris central), assombrissement
  texte : fautes de frappe (substitutions de lettres), troncature (on garde le début du synopsis)
Le tabulaire (valeurs aberrantes, genres bruités) est perturbé à la volée dans src/evaluation/robustness.py.
L'assombrissement sert aussi au scénario de dérive de la Tâche 6.

Sortie : <paths.features>_corrupted/corrupted.npz — movie_id (K) + un tableau K×d par (modalité, type, niveau).
"""
from __future__ import annotations

import io
import string
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageFilter

from ..common.io import write_json
from ..common.stage import StageContext, main_for
from .extract import poster_path

IMAGE_CORRUPTIONS = {"blur": [1.0, 2.5, 5.0], "jpeg": [40, 15, 5], "occlusion": [0.15, 0.30, 0.50],
                     "dark": [0.75, 0.5, 0.25]}
TEXT_CORRUPTIONS = {"typos": [0.05, 0.15, 0.30], "truncate": [0.75, 0.5, 0.25]}


def corrupt_image(im: Image.Image, kind: str, level: float) -> Image.Image:
    im = im.convert("RGB")
    if kind == "blur":
        return im.filter(ImageFilter.GaussianBlur(radius=level))
    if kind == "jpeg":
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=int(level))
        return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    if kind == "occlusion":
        w, h = im.size
        s = int(np.sqrt(level) * min(w, h)) if level < 1 else min(w, h)
        out = im.copy()
        out.paste((128, 128, 128), ((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2))
        return out
    if kind == "dark":
        return ImageEnhance.Brightness(im).enhance(level)
    raise ValueError(kind)


def corrupt_text(text: str, kind: str, level: float, rng: np.random.Generator) -> str:
    if kind == "typos":
        chars = list(text)
        idx = [i for i, c in enumerate(chars) if c.isalpha()]
        for i in rng.choice(idx, size=int(len(idx) * level), replace=False) if idx else []:
            chars[i] = rng.choice(list(string.ascii_lowercase))
        return "".join(chars)
    if kind == "truncate":
        words = text.split()
        return " ".join(words[:max(1, int(len(words) * level))])
    raise ValueError(kind)


def image_features(images: list[Image.Image], batch: int = 64) -> np.ndarray:
    import torch
    from torchvision import transforms as T
    from torchvision.models import ResNet50_Weights, resnet50

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    w = ResNet50_Weights.IMAGENET1K_V2
    model = resnet50(weights=w)
    model.fc = torch.nn.Identity()
    model.eval().to(dev)
    tf = T.Compose([T.Resize(232), T.CenterCrop(224), T.ToTensor(), T.Normalize(w.transforms().mean, w.transforms().std)])
    out = []
    with torch.no_grad():
        for s in range(0, len(images), batch):
            out.append(model(torch.stack([tf(im) for im in images[s:s + batch]]).to(dev)).cpu().numpy())
    return np.concatenate(out).astype(np.float32)


def text_features(texts: list[str], model_name: str) -> np.ndarray:
    from sentence_transformers import SentenceTransformer

    m = SentenceTransformer(model_name)
    return m.encode(texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)


def build(params: dict[str, Any], log=print) -> dict[str, np.ndarray]:
    paths = params["paths"]
    movies = pd.read_parquet(Path(paths["processed"]) / "movies.parquet").set_index("movie_id")
    ratings = pd.read_parquet(Path(paths["processed"]) / "ratings.parquet")
    ids = sorted(set(ratings.loc[ratings["split"].isin(["test", "cold_item_test"]), "movie_id"]))
    m = movies.loc[ids]
    out: dict[str, np.ndarray] = {"movie_id": np.array(ids, dtype=np.int64)}
    root, interim = Path(paths["raw_posters"]).parent, Path(paths["interim"])
    has_p = m["has_poster"].to_numpy().astype(bool)
    imgs = [Image.open(poster_path(f, root, interim)).convert("RGB") if h else None
            for f, h in zip(m["poster_file"], has_p)]
    light = params["features"]["backend"] == "light"
    for kind, levels in IMAGE_CORRUPTIONS.items():
        for lvl in levels:
            present = [corrupt_image(im, kind, lvl) for im in imgs if im is not None]
            if light:
                from .extract import thumbnails
                tmp = corrupted_dir(params) / "_tmp"
                tmp.mkdir(parents=True, exist_ok=True)
                files = []
                for k, im in enumerate(present):
                    f = tmp / f"{k}.jpg"
                    im.save(f)
                    files.append(f)
                feats = thumbnails(files, params["features"]["image_thumb"])
            else:
                feats = image_features(present)
            full = np.zeros((len(ids), feats.shape[1]), dtype=np.float32)
            full[has_p] = feats
            out[f"image__{kind}__{lvl}"] = full
            log(f"image {kind} {lvl} : {len(present)} affiches")
    has_t = m["has_overview"].to_numpy().astype(bool)
    texts = [t for t, h in zip(m["overview"], has_t) if h]
    rng = np.random.default_rng(params["project"]["seed"])
    for kind, levels in TEXT_CORRUPTIONS.items():
        for lvl in levels:
            ct = [corrupt_text(t, kind, lvl, rng) for t in texts]
            if light:
                from .extract import hashed_bow
                feats = hashed_bow(ct, params["features"]["text_dim"])
            else:
                feats = text_features(ct, params["features"]["pretrained"]["text_model"])
            full = np.zeros((len(ids), feats.shape[1]), dtype=np.float32)
            full[has_t] = feats
            out[f"text__{kind}__{lvl}"] = full
            log(f"texte {kind} {lvl} : {len(ct)} synopsis")
    return out


def corrupted_dir(params: dict[str, Any]) -> Path:
    return Path(str(params["paths"]["features"]) + "_corrupted")


def stage(ctx: StageContext) -> None:
    out = build(ctx.params, log=ctx.info)
    d = corrupted_dir(ctx.params)
    d.mkdir(parents=True, exist_ok=True)
    import shutil
    shutil.rmtree(d / "_tmp", ignore_errors=True)
    np.savez_compressed(d / "corrupted.npz", **out)
    write_json(d / "corrupted.json", {"items": int(len(out["movie_id"])),
                                                          "keys": [k for k in out if k != "movie_id"]})
    ctx.metric("items", int(len(out["movie_id"])))
    ctx.metric("variants", len(out) - 1)


if __name__ == "__main__":
    main_for("corrupt_features", stage, "Représentations de films dégradés (robustesse)")
