"""Boucle de réentraînement : nouvelles données → pipeline → challenger → comparaison au champion → promotion.

  python -m src.monitoring.retrain --prepare      # nouvelles données : vue « affiche dégradée » (flou) de chaque film
  python -m src.monitoring.retrain                # si monitor/retrain_requested.json existe (ou --force)

1. Nouvelles données : la dérive détectée porte sur l'image (la source d'affiches envoie des vignettes de plus en
   plus floues). On ajoute au pipeline une vue « floue » de chaque affiche (flou gaussien de rayon tiré dans [1 ; 5])
   utilisée comme augmentation d'entraînement (data/features_drift).
2. Entraînement du challenger : même variante et mêmes hyperparamètres que le champion, avec cette augmentation.
3. Comparaison sur un jeu de référence : validation (données normales) ET « production simulée » (test avec
   affiches floues, représentations de corrupted.npz) — avec les vraies notes.
4. Promotion si le challenger fait mieux en production simulée d'au moins `min_gain` sans dégrader la validation
   de plus de `max_val_loss` : nouvelle version du registre, alias « champion » déplacé, ancien champion « previous ».
"""
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

from ..common.config import load_params
from ..common.io import write_json
from ..evaluation.metrics import rmse
from ..evaluation.robustness import feature_hook
from ..features.corrupt import corrupt_image, corrupted_dir, image_features
from ..features.extract import poster_path
from ..training.common import Context, device, load_model, predict, run_dir, tuned_overrides
from ..training.train import train_one

DRIFT_DIR = Path("data/features_drift")
DRIFT_KIND, DRIFT_RANGE, DRIFT_EVAL = "blur", (1.0, 5.0), ("2.5", "5.0")   # dérive simulée (src.monitoring.simulate)


def prepare(params: dict[str, Any], log=print) -> Path:
    """Copie des représentations avec une vue augmentée « affiche dégradée » pour chaque film."""
    src = Path(params["paths"]["features"])
    z = dict(np.load(src / "items.npz"))
    movies = pd.read_parquet(Path(params["paths"]["processed"]) / "movies.parquet").set_index("movie_id")
    root, interim = Path(params["paths"]["raw_posters"]).parent, Path(params["paths"]["interim"])
    rng = np.random.default_rng(0)
    rows = np.flatnonzero(z["mask"][:, 1] > 0)
    dark = z["image"].copy()
    for s in range(0, len(rows), 512):
        chunk = rows[s:s + 512]
        imgs = [corrupt_image(Image.open(poster_path(movies.loc[int(z["movie_id"][r]), "poster_file"], root, interim)), DRIFT_KIND,
                              float(rng.uniform(*DRIFT_RANGE))) for r in chunk]
        dark[chunk] = image_features(imgs)
        log(f"[retrain] vue {DRIFT_KIND} : {min(s + 512, len(rows))}/{len(rows)}")
    z["image_aug"] = dark.astype(np.float32)
    DRIFT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(DRIFT_DIR / "items.npz", **z)
    shutil.copy(src / "features.json", DRIFT_DIR / "features.json")
    return DRIFT_DIR


def evaluate_pair(params: dict[str, Any], champion_ckpt: Path, challenger_ckpt: Path) -> dict[str, Any]:
    dev = device()
    data = Context(params)
    cz = np.load(corrupted_dir(params) / "corrupted.npz")
    lookup = np.full(len(data.store.movie_id), -1, dtype=np.int64)
    row_of = data.store.row_of()
    for k, m in enumerate(cz["movie_id"]):
        lookup[row_of[int(m)]] = k
    val, test = data.dataset("val"), data.dataset("test")
    out = {}
    for name, ckpt in (("champion", champion_ckpt), ("challenger", challenger_ckpt)):
        mdl = load_model(ckpt, dev)
        out[name] = {"val_rmse": rmse(val.y, predict(mdl, data.loader(val, False, 0), dev)["pred"]),
                     "test_rmse": rmse(test.y, predict(mdl, data.loader(test, False, 0), dev)["pred"])}
        for lvl in DRIFT_EVAL:
            out[name][f"prod_{DRIFT_KIND}_{lvl}_rmse"] = rmse(test.y, predict(
                mdl, data.loader(test, False, 0), dev, hook=feature_hook("image", cz[f"image__{DRIFT_KIND}__{lvl}"], lookup))["pred"])
    return out


def run(params: dict[str, Any], force: bool = False, min_gain: float = 0.005, max_val_loss: float = 0.01) -> dict[str, Any]:
    flag = Path("monitor/retrain_requested.json")
    if not force and not flag.exists():
        return {"status": "no_request"}
    model, seed = params["final"]["model"], int(params["final"]["seed"])
    p = json.loads(json.dumps(params))
    p["paths"]["features"] = str(DRIFT_DIR)
    p["train"]["augment_prob"] = 0.5
    tmp = Path(tempfile.mkdtemp(prefix="challenger_"))
    train_one(p, model, seed, overrides=tuned_overrides(params, model), out_dir=tmp, run_name=f"challenger-{model}-s{seed}",
              tags={"phase": "retraining", "role": "challenger"})
    res = {"trigger": json.loads(flag.read_text(encoding="utf-8")) if flag.exists() else "forced",
           "comparison": evaluate_pair(params, run_dir(params, model, seed) / "model.pt", tmp / "model.pt")}
    ch, cl = res["comparison"]["champion"], res["comparison"]["challenger"]
    # gain moyen sur TOUS les niveaux de dérive évalués (une première version ne regardait que le niveau le plus fort
    # et a promu un challenger moins bon aux niveaux intermédiaires : voir reports/monitoring/retrain_report.json)
    keys = [f"prod_{DRIFT_KIND}_{lvl}_rmse" for lvl in DRIFT_EVAL]
    gain = float(np.mean([ch[k] - cl[k] for k in keys]))
    val_loss = cl["val_rmse"] - ch["val_rmse"]
    res["criteria"] = {"min_gain": min_gain, "max_val_loss": max_val_loss, "gain_prod": gain, "val_loss": val_loss}
    res["promote"] = bool(gain >= min_gain and val_loss <= max_val_loss)
    if res["promote"] and params["tracking"]["backend"] == "mlflow":
        res["registry"] = promote(params, tmp / "model.pt", model, seed, cl)
    write_json(Path("reports/monitoring/retrain_report.json"), res)
    if flag.exists():
        flag.unlink()
    return res


def promote(params: dict[str, Any], ckpt: Path, model: str, seed: int, metrics: dict[str, float]) -> dict[str, Any]:
    import mlflow
    from mlflow.tracking import MlflowClient

    from ..evaluation.select import REGISTERED
    from ..serving.bundle import build_bundle
    from ..serving.pyfunc import RecommenderModel
    from ..training.tracking import Tracker

    client = MlflowClient()
    old = client.get_model_version_by_alias(REGISTERED, "champion")
    mdl = load_model(ckpt, device()).cpu()
    bundle = build_bundle(params, mdl, Path(tempfile.mkdtemp()) / "bundle",
                          {"model": model, "seed": seed, "metrics": {**metrics, "cold_rmse": None}, "role": "challenger-promoted"})
    with Tracker(params, run_name=f"promotion-{model}") as tr:
        tr.set_tags({"phase": "retraining", "role": "champion"})
        mlflow.pyfunc.log_model(name="model", python_model=RecommenderModel(), artifacts={"bundle": str(bundle)},
                                code_paths=["src"], registered_model_name=REGISTERED)
    new = max(client.search_model_versions(f"name='{REGISTERED}'"), key=lambda v: int(v.version))
    client.set_registered_model_alias(REGISTERED, "previous", old.version)
    client.set_registered_model_alias(REGISTERED, "champion", new.version)
    return {"previous": int(old.version), "champion": int(new.version)}


def rollback(params: dict[str, Any], reason: str) -> dict[str, Any]:
    """Retour arrière : l'alias « champion » revient sur la version « previous » (la version écartée reste tracée)."""
    from mlflow.tracking import MlflowClient

    from ..evaluation.select import REGISTERED

    client = MlflowClient(tracking_uri=params["tracking"]["tracking_uri"])
    bad = client.get_model_version_by_alias(REGISTERED, "champion")
    prev = client.get_model_version_by_alias(REGISTERED, "previous")
    client.set_registered_model_alias(REGISTERED, "champion", prev.version)
    client.set_registered_model_alias(REGISTERED, "rejected", bad.version)
    client.set_model_version_tag(REGISTERED, bad.version, "rollback_reason", reason)
    res = {"rolled_back": int(bad.version), "champion": int(prev.version), "reason": reason}
    rep = Path("reports/monitoring/retrain_report.json")
    if rep.exists():
        r = json.loads(rep.read_text(encoding="utf-8"))
        r["rollback"] = res
        write_json(rep, r)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--params", default="configs/params.yaml")
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--rollback", metavar="RAISON", help="remet la version « previous » en champion")
    a = ap.parse_args()
    params = load_params(a.params)
    if a.prepare:
        prepare(params)
        return
    if a.rollback:
        print(json.dumps(rollback(params, a.rollback), indent=2, ensure_ascii=False))
        return
    print(json.dumps(run(params, a.force), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
