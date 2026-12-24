"""Construit un bundle de service local (CI, tests d'image, développement hors registre).

  python -m src.serving.make_bundle --params configs/params.ci.yaml --out build/bundle
Utilise le point de contrôle models/<modèle>/s<graine>/model.pt s'il existe, sinon entraîne une époque (CI).
En production, l'API charge le bundle depuis le registre MLflow, jamais depuis ce dossier.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ..common.config import load_params
from ..training.common import device, load_model, run_dir
from ..training.train import train_one
from .bundle import build_bundle


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--params", default="configs/params.yaml")
    ap.add_argument("--model", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out", default="build/bundle")
    a = ap.parse_args()
    p = load_params(a.params)
    model, seed = a.model or p["final"]["model"], a.seed if a.seed is not None else int(p["final"]["seed"])
    ckpt = run_dir(p, model, seed) / "model.pt"
    if not ckpt.exists():
        p["train"]["epochs"], p["train"]["use_tuned"] = 1, False
        train_one(p, model, seed)
    out = build_bundle(p, load_model(ckpt, device()).cpu(), Path(a.out), {"model": model, "seed": seed, "role": "local"})
    print(f"bundle -> {out}")


if __name__ == "__main__":
    main()
