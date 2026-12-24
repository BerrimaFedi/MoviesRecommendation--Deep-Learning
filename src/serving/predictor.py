"""Prédicteur : une requête (utilisateur + film, modalités éventuellement absentes) -> note, confiance, version.

Gestion des modalités manquantes conforme à la Tâche 5 : une modalité absente est signalée dans le masque ;
le modèle la remplace par son jeton « absent » appris et la porte de fusion lui donne un poids nul.
Confiance (heuristique documentée) : couverture des modalités × accord entre les têtes unimodales,
  confiance = (modalités présentes / modalités du modèle) × exp(−écart-type des prédictions unimodales).
"""
from __future__ import annotations

import itertools
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from .bundle import load_config
from .encoders import ContentEncoder

CONTENT = ("text", "image", "meta")
ALL = ("text", "image", "meta", "id")


class Predictor:
    def __init__(self, bundle: str | Path, version: str = "local", device: str = "cpu") -> None:
        b = Path(bundle)
        self.cfg = load_config(b)
        self.version = version
        self.model = torch.jit.load(str(b / "model.ts"), map_location=device).eval()
        z = np.load(b / "items.npz")
        self.items = {k: z[k] for k in z.files}
        self.row = {int(m): i for i, m in enumerate(self.items["movie_id"])}
        self.catalog = pd.read_parquet(b / "catalog.parquet").set_index("movie_id")
        h = pd.read_parquet(b / "history.parquet").sort_values(["user_id", "timestamp"])
        self.history = {int(u): g[["movie_id", "rating"]].to_numpy() for u, g in h.groupby("user_id")}
        self.users = {int(k): v for k, v in self.cfg["users"].items()}
        self.encoder = ContentEncoder(self.cfg["text"], self.cfg["meta_stats"], device)
        self.mods = self.cfg["modalities"]
        r = np.load(b / "reference.npz")
        self.pca = {m: (r[f"pca_{m}_mean"], r[f"pca_{m}_comp"]) for m in ("text", "image") if f"pca_{m}_mean" in r.files}

    def drift_projection(self, item: dict[str, np.ndarray]) -> dict[str, Any]:
        """Représentation compacte pour la dérive : 16 axes ACP (texte, image) + vecteur méta. Rien de brut."""
        out: dict[str, Any] = {}
        for j, m in enumerate(("text", "image")):
            if m in self.pca and item["mask"][j] > 0:
                mu, comp = self.pca[m]
                out[f"{m}_pca"] = np.round((item[m] - mu) @ comp.T, 4).tolist()
        if item["mask"][2] > 0:
            out["meta"] = np.round(item["meta"], 4).tolist()
        return out

    # ------------------------------------------------------------------ construction des entrées
    def item_inputs(self, movie_id: int | None, content: dict[str, Any]) -> tuple[dict[str, np.ndarray], list[str]]:
        d = self.cfg["dims"]
        feats = {"text": np.zeros(d["text"], np.float32), "image": np.zeros(d["image"], np.float32),
                 "meta": np.zeros(d["meta"], np.float32)}
        present = {m: False for m in ALL}
        idx = 0
        if movie_id is not None and int(movie_id) in self.row:
            r = self.row[int(movie_id)]
            for j, m in enumerate(CONTENT):
                feats[m] = self.items[m][r].copy()
                present[m] = bool(self.items["mask"][r, j])
            idx = int(self.items["item_idx"][r])
            present["id"] = idx > 0
        enc = {"text": self.encoder.text(content.get("overview")) if content.get("overview") else None,
               "image": self.encoder.image(content.get("poster")) if content.get("poster") is not None else None,
               "meta": self.encoder.meta(content.get("genres"), content.get("year"), content.get("runtime_min"),
                                         content.get("language"), bool(content.get("is_imax", False)))
               if any(content.get(k) for k in ("genres", "year", "runtime_min", "language")) else None}
        for m, v in enc.items():                     # le contenu fourni remplace celui du catalogue
            if v is not None:
                feats[m], present[m] = v, True
        mask = np.array([present[m] for m in ALL], dtype=np.float32)
        return {**feats, "mask": mask, "item_idx": np.array(idx)}, [m for m in ALL if present[m]]

    def user_inputs(self, user_id: int | None, history: list[tuple[int, float]] | None) -> dict[str, np.ndarray]:
        L = self.cfg["history_len"]
        if history is None and user_id is not None:
            h = self.history.get(int(user_id), np.empty((0, 2)))
            history = [(int(m), float(r)) for m, r in h[-L:]]
        history = [(m, r) for m, r in (history or []) if int(m) in self.row][-L:]
        n = max(len(history), 1)
        d = self.cfg["dims"]
        out = {"h_text": np.zeros((n, d["text"]), np.float32), "h_image": np.zeros((n, d["image"]), np.float32),
               "h_meta": np.zeros((n, d["meta"]), np.float32), "h_mask": np.zeros((n, 4), np.float32),
               "h_item_idx": np.zeros(n, np.int64), "h_r": np.zeros(n, np.float32), "h_valid": np.zeros(n, np.float32)}
        for k, (m, r) in enumerate(history):
            row = self.row[int(m)]
            for j, mod in enumerate(CONTENT):
                out[f"h_{mod}"][k] = self.items[mod][row]
                out["h_mask"][k, j] = self.items["mask"][row, j]
            out["h_item_idx"][k] = self.items["item_idx"][row]
            out["h_mask"][k, 3] = float(self.items["item_idx"][row] > 0)
            out["h_r"][k], out["h_valid"][k] = r, 1.0
        out["user_idx"] = np.array(self.users.get(int(user_id), 0) if user_id is not None else 0)
        return out

    def _run(self, item: dict[str, np.ndarray], user: dict[str, np.ndarray], masks: np.ndarray | None = None):
        n = 1 if masks is None else len(masks)
        t = lambda a, dt=torch.float32: torch.as_tensor(np.repeat(a[None], n, axis=0), dtype=dt)  # noqa: E731
        mask = t(item["mask"]) if masks is None else torch.as_tensor(masks, dtype=torch.float32)
        with torch.no_grad():
            return self.model(t(item["text"]), t(item["image"]), t(item["meta"]), mask,
                              t(item["item_idx"], torch.long), t(user["user_idx"], torch.long), t(user["h_text"]),
                              t(user["h_image"]), t(user["h_meta"]), t(user["h_mask"]), t(user["h_item_idx"], torch.long),
                              t(user["h_r"]), t(user["h_valid"]))

    # ------------------------------------------------------------------ API publique
    def predict(self, user_id: int | None = None, movie_id: int | None = None, history=None, **content) -> dict[str, Any]:
        t0 = time.perf_counter()
        item, used = self.item_inputs(movie_id, content)
        user = self.user_inputs(user_id, history)
        score, weights, uni = self._run(item, user)
        present = [self.mods.index(m) for m in self.mods if m in used]
        sigma = float(np.std(uni[0, present].numpy())) if len(present) > 1 else 0.5
        conf = len(present) / len(self.mods) * math.exp(-sigma)
        return {"prediction": round(float(score[0]), 3), "confidence": round(conf, 3),
                "modalities_used": [m for m in self.mods if m in used],
                "missing_modalities": [m for m in self.mods if m not in used],
                "contributions": {m: round(float(weights[0, j]), 3) for j, m in enumerate(self.mods)},
                "known_user": bool(user_id is not None and int(user_id) in self.users),
                "history_length": int(user["h_valid"].sum()), "model_version": self.version,
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1)}

    def explain(self, user_id: int | None = None, movie_id: int | None = None, history=None, **content) -> dict[str, Any]:
        """Shapley exact par modalité (2^M combinaisons) + mots du synopsis les plus influents (occlusion)."""
        item, used = self.item_inputs(movie_id, content)
        user = self.user_inputs(user_id, history)
        mods = self.mods
        subsets = [s for r in range(len(mods) + 1) for s in itertools.combinations(mods, r)]
        masks = np.array([[float(item["mask"][ALL.index(m)] and m in s) if m in mods else 0.0 for m in ALL] for s in subsets])
        preds = self._run(item, user, masks)[0].numpy()
        idx = {frozenset(s): k for k, s in enumerate(subsets)}
        M = len(mods)
        phi = {}
        for m in mods:
            v = 0.0
            for s in subsets:
                if m not in s:
                    w = math.factorial(len(s)) * math.factorial(M - len(s) - 1) / math.factorial(M)
                    v += w * (preds[idx[frozenset(s) | {m}]] - preds[idx[frozenset(s)]])
            phi[m] = round(float(v), 4)
        words = []
        text = content.get("overview")
        if text and "text" in used:
            tokens = text.split()[:120]
            base = float(self._run(item, user)[0][0])
            for i, w in enumerate(tokens):
                v = self.encoder.text(" ".join(tokens[:i] + tokens[i + 1:]))
                if v is None:
                    continue
                it = {**item, "text": v}
                words.append((w, round(base - float(self._run(it, user)[0][0]), 4)))
            words = sorted(words, key=lambda x: -abs(x[1]))[:10]
        return {"shapley": phi, "baseline_no_modality": round(float(preds[0]), 3), "prediction": round(float(preds[-1]), 3),
                "top_words": words, "model_version": self.version}
