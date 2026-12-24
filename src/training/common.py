"""Briques partagées par l'entraînement et l'évaluation : graines, chargeurs, prédiction, chemins."""
from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..data.dataset import Collator, ItemStore, MultimodalRatingDataset, Vocab, load_ratings
from ..models.multimodal import ModelConfig, MultimodalRecommender


def seed_everything(seed: int, deterministic: bool = True) -> None:
    """Graines Python / NumPy / PyTorch ; algorithmes déterministes (CPU exact ; GPU : cuBLAS configuré)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def run_dir(params: dict[str, Any], model: str, seed: int) -> Path:
    return Path(params["paths"]["models"]) / model / f"s{seed}"


def eval_dir(params: dict[str, Any], model: str, seed: int) -> Path:
    return Path(params["paths"]["models"]) / "eval" / f"{model}_s{seed}"


class Context:
    """Données chargées une fois : index des notes, représentations figées, vocabulaire."""

    def __init__(self, params: dict[str, Any]) -> None:
        self.params = params
        self.ratings = load_ratings(Path(params["paths"]["processed"]))
        self.store = ItemStore.load(Path(params["paths"]["features"]))
        self.vocab = Vocab(self.ratings)
        self.collate = Collator(self.store, self.vocab)

    def dataset(self, split: str, train: bool = False, seed: int = 0) -> MultimodalRatingDataset:
        return MultimodalRatingDataset(self.ratings, split, self.store, self.vocab, self.params["train"], train, seed)

    def loader(self, ds: MultimodalRatingDataset, shuffle: bool, seed: int, batch_size: int | None = None) -> DataLoader:
        g = torch.Generator().manual_seed(seed)
        return DataLoader(ds, batch_size=int(batch_size or self.params["train"]["batch_size"]), shuffle=shuffle,
                          collate_fn=self.collate, num_workers=0, generator=g)

    def model_config(self, name: str) -> ModelConfig:
        return ModelConfig.from_params(self.params, name, self.store.dims, self.vocab.n_items, self.vocab.n_users,
                                       self.vocab.global_mean)


def apply_overrides(params: dict[str, Any], overrides: dict[str, Any] | None) -> dict[str, Any]:
    """Copie de la configuration avec des clés pointées remplacées (ex. {"fusion.d_model": 128})."""
    import copy

    from ..common.config import set_path

    out = copy.deepcopy(params)
    for k, v in (overrides or {}).items():
        set_path(out, k, v)
    return out


def tuned_overrides(params: dict[str, Any], model: str) -> dict[str, Any]:
    """Meilleurs hyperparamètres trouvés par Optuna (Tâche 5), si train.use_tuned est activé."""
    import yaml

    f = Path(params["train"].get("tuned_dir", "configs/tuned")) / f"{model}.yaml"
    if not params["train"].get("use_tuned") or not f.exists():
        return {}
    return (yaml.safe_load(f.read_text(encoding="utf-8")) or {}).get("overrides", {})


def to_device(batch: dict[str, Any], dev: torch.device) -> dict[str, Any]:
    out = {}
    for k, v in batch.items():
        out[k] = to_device(v, dev) if isinstance(v, dict) else (v.to(dev) if torch.is_tensor(v) else v)
    return out


@torch.no_grad()
def predict(model: MultimodalRecommender, loader: DataLoader, dev: torch.device, drop: tuple[str, ...] = (),
            with_weights: bool = False, hook=None) -> dict[str, np.ndarray]:
    """`hook(batch, i)` peut modifier un lot avant la passe avant (robustesse : masquage aléatoire, bruit…)."""
    model.eval()
    preds, weights = [], []
    for i, batch in enumerate(loader):
        if hook is not None:
            batch = hook(batch, i)
        b = to_device(batch, dev)
        out = model.forward(b, drop)
        preds.append(model.head.clip(out["score"]).float().cpu().numpy())
        if with_weights and "weights" in out:
            weights.append(out["weights"].float().cpu().numpy())
    res = {"pred": np.concatenate(preds) if preds else np.empty(0, np.float32)}
    if weights:
        res["weights"] = np.concatenate(weights)
    return res


def load_model(path: Path, dev: torch.device) -> MultimodalRecommender:
    ckpt = torch.load(path, map_location=dev, weights_only=False)
    model = MultimodalRecommender(ModelConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["state_dict"])
    return model.to(dev)
