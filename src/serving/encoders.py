"""Encodage d'un film à l'inférence, avec EXACTEMENT les fonctions du pipeline.

texte    : src.preprocessing.text.normalize_text puis Sentence-BERT (mêmes paramètres qu'extract_features)
image    : ResNet-50 ImageNet, mêmes transformations (redimension 232, recadrage 224, normalisation)
méta     : genres via src.ingestion.external.parse_genres (vocabulaire canonique), langue via
           src.preprocessing.normalize.normalize_language, vecteur via src.features.meta (stats du train)
Un test (tests/test_serving.py) vérifie que ces encodeurs redonnent les vecteurs du cache pour des films du
catalogue (cohérence entraînement / inférence).
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ..features.meta import meta_vectors
from ..ingestion.external import parse_genres
from ..preprocessing.normalize import normalize_language
from ..preprocessing.text import normalize_text


class ContentEncoder:
    def __init__(self, cfg: dict[str, Any], meta_stats: dict[str, Any], device: str | None = None) -> None:
        self.cfg, self.stats = cfg, meta_stats
        self._text = self._image = None
        self.device = device

    # --- texte -----------------------------------------------------------------------------------------
    def text(self, overview: str | None) -> np.ndarray | None:
        t = normalize_text(overview, self.cfg.get("unicode_form", "NFC"), self.cfg.get("max_len_chars", 5000))
        if not t or len(t) < self.cfg.get("min_len_chars", 20):
            return None
        if self._text is None:
            from sentence_transformers import SentenceTransformer

            self._text = SentenceTransformer(self.cfg["text_model"], device=self.device or "cpu")
        return self._text.encode([t], normalize_embeddings=True, show_progress_bar=False)[0].astype(np.float32)

    # --- image -----------------------------------------------------------------------------------------
    def _load_resnet(self):
        import torch
        from torchvision import transforms as T
        from torchvision.models import ResNet50_Weights, resnet50

        w = ResNet50_Weights.IMAGENET1K_V2
        net = resnet50(weights=w)
        net.fc = torch.nn.Identity()
        self._image = (net.eval().to(self.device or "cpu"),
                       T.Compose([T.Resize(232), T.CenterCrop(224), T.ToTensor(),
                                  T.Normalize(w.transforms().mean, w.transforms().std)]))

    def image(self, img) -> np.ndarray | None:
        if img is None:
            return None
        import torch

        if self._image is None:
            self._load_resnet()
        net, tf = self._image
        with torch.no_grad():
            return net(tf(img.convert("RGB")).unsqueeze(0).to(self.device or "cpu"))[0].cpu().numpy().astype(np.float32)

    # --- métadonnées -----------------------------------------------------------------------------------
    def meta(self, genres: list[str] | None = None, year: int | None = None, runtime_min: float | None = None,
             language: str | None = None, is_imax: bool = False) -> np.ndarray | None:
        if not genres and year is None and runtime_min is None and not language:
            return None
        unknown: dict[str, int] = {}
        canon = parse_genres("|".join(genres or []), unknown)
        lang = normalize_language(language) if language else "und"
        lang_cat = lang if lang in self.stats["langs"] else ("und" if lang == "und" else "other")
        row = pd.DataFrame([{"genres_unified": canon, "lang_cat": lang_cat, "release_year": year,
                             "runtime_min": runtime_min if runtime_min and runtime_min > 0 else None, "is_imax": int(is_imax)}])
        return meta_vectors(row, self.stats)[0]
