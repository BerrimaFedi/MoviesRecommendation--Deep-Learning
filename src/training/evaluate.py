"""Étape `evaluate` (matrice DVC modèle × graine) : évalue UNE fois le meilleur point de contrôle.

  python -m src.training.evaluate --model gmu --seed 42
Ensembles : test (films vus, découpage chronologique) et cold_item_test (films jamais vus). Pour les modèles
à plusieurs modalités : évaluation avec chaque modalité masquée de force, et poids moyens de la fusion par
modalité (contribution). Erreur par note réelle (graphique, artefact MLflow). Reprend le run MLflow de
l'entraînement.

Sorties : reports/metrics/<modèle>_s<graine>.json ; models/eval/<modèle>_s<graine>/{preds.npz, errors.png}
"""
from __future__ import annotations

import argparse
from typing import Any

import numpy as np

from ..common.config import load_dotenv, load_params
from ..common.io import read_json, write_json
from ..common.stage import StageContext, run_stage
from ..evaluation.metrics import evaluate
from .common import Context, device, eval_dir, load_model, predict, run_dir, seed_everything
from .tracking import Tracker

SPLITS = ("test", "cold_item_test")


def error_plot(y: np.ndarray, p: np.ndarray, path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    levels = np.arange(0.5, 5.01, 0.5)
    err = [np.mean(p[y == v] - v) if (y == v).any() else np.nan for v in levels]
    rm = [np.sqrt(np.mean((p[y == v] - v) ** 2)) if (y == v).any() else np.nan for v in levels]
    fig, ax = plt.subplots(figsize=(5.5, 3.2), dpi=120)
    ax.bar(levels, rm, width=0.35, color="#7b96e0", label="RMSE")
    ax.plot(levels, err, "o-", color="#1d1d1f", label="biais moyen (prédit − réel)")
    ax.axhline(0, color="#999", lw=0.8)
    ax.set_xlabel("note réelle")
    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def evaluate_one(params: dict[str, Any], model_name: str, seed: int, data: Context | None = None) -> dict[str, Any]:
    seed_everything(seed)
    data = data or Context(params)
    dev = device()
    rdir = run_dir(params, model_name, seed)
    tinfo = read_json(rdir / "train.json")
    model = load_model(rdir / "model.pt", dev)
    thr = params["train"]["relevance_threshold"]
    out_dir = eval_dir(params, model_name, seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    res: dict[str, Any] = {"model": model_name, "seed": seed, "tag": tinfo["tag"], "modalities": tinfo["modalities"],
                           "fusion": tinfo["fusion"], "n_params": tinfo["n_params"],
                           "sec_per_epoch": tinfo["sec_per_epoch"], "best_epoch": tinfo["best_epoch"],
                           "val": tinfo["val"], "masked": {}, "contribution": {}}
    arrays: dict[str, np.ndarray] = {}
    for split in SPLITS:
        ds = data.dataset(split)
        dl = data.loader(ds, False, seed)
        pr = predict(model, dl, dev, with_weights=True)
        users = ds.rows["user_id"].to_numpy()
        res[split] = evaluate(users, ds.y, pr["pred"], thr)
        arrays[f"{split}_pred"], arrays[f"{split}_y"] = pr["pred"], ds.y
        if "weights" in pr and len(model.cfg.modalities) > 1:
            res["contribution"][split] = dict(zip(model.cfg.modalities, pr["weights"].mean(axis=0).round(4).tolist()))
        if len(model.cfg.modalities) > 1:
            res["masked"][split] = {m: evaluate(users, ds.y, predict(model, dl, dev, drop=(m,))["pred"], thr)
                                    for m in model.cfg.modalities}
    np.savez_compressed(out_dir / "preds.npz", **arrays)
    error_plot(arrays["test_y"], arrays["test_pred"], out_dir / "errors.png", f"{model_name} (graine {seed}) — test")

    with Tracker(params, run_name=f"{model_name}-s{seed}", run_id=tinfo.get("run_id")) as tr:
        for split in SPLITS:
            tr.log_metrics({f"{split}_{k}": v for k, v in res[split].items() if k != "n"})
        for split, d in res["masked"].items():
            tr.log_metrics({f"{split}_rmse_sans_{m}": v["rmse"] for m, v in d.items()})
        tr.log_artifact(out_dir / "errors.png", "plots")
        tr.log_artifact(rdir / "model.pt", "model")
        tr.log_dict(res, "eval/metrics.json")
    write_json(params_path(params, model_name, seed), res)
    return res


def params_path(params: dict[str, Any], model_name: str, seed: int):
    from pathlib import Path

    return Path(params["paths"]["reports"]) / "metrics" / f"{model_name}_s{seed}.json"


def main() -> None:
    load_dotenv()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--params", default="configs/params.yaml")
    ap.add_argument("--set", dest="overrides", action="append", default=[])
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed", type=int, required=True)
    a = ap.parse_args()
    params = load_params(a.params, a.overrides)

    def stage(ctx: StageContext) -> None:
        r = evaluate_one(ctx.params, a.model, a.seed)
        for split in SPLITS:
            ctx.metric(f"{split}_rmse", r[split]["rmse"])
            ctx.metric(f"{split}_ndcg@10", r[split]["ndcg@10"])

    raise SystemExit(run_stage(f"evaluate_{a.model}_s{a.seed}", stage, params=params))


if __name__ == "__main__":
    main()
