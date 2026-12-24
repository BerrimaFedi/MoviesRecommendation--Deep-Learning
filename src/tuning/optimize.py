"""Étape `optimize` (matrice DVC sur les modèles) : recherche d'hyperparamètres Optuna, ÉQUITABLE.

  python -m src.tuning.optimize --model gmu
- Stratégie bayésienne TPE + élagage MedianPruner (essais peu prometteurs arrêtés après quelques époques).
- Budget FIXE déclaré à l'avance (tuning.n_trials essais, tuning.max_epochs époques max par essai),
  IDENTIQUE pour toutes les variantes : les baselines sont optimisées autant que la fusion retenue.
- Objectif : RMSE de VALIDATION uniquement (le test n'est jamais regardé).
- Chaque essai est un run MLflow imbriqué sous le run de l'étude ; l'étude Optuna est stockée en SQLite.
- Espace de recherche : taux d'apprentissage (adaptateurs d'encodeurs et fusion séparément), taille de lot,
  dimension commune, dropout, modality dropout, id dropout, poids des pertes auxiliaires, weight decay.
  Les encodeurs pré-entraînés restent figés (représentations en cache) : le dégel n'est pas dans l'espace.

Sorties : configs/tuned/<modèle>.yaml (meilleurs hyperparamètres), reports/tuning/<modèle>.json (historique,
importance des hyperparamètres, sensibilité).
"""
from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path
from typing import Any

import optuna
import yaml

from ..common.config import load_dotenv, load_params
from ..common.io import write_json
from ..training.common import Context
from ..training.tracking import Tracker
from ..training.train import train_one

CONTENT_FUSION = {"concat", "late", "gmu", "attention"}


def suggest(trial: optuna.Trial, params: dict[str, Any], model: str) -> dict[str, Any]:
    """Espace de recherche justifié (voir rapport) ; seuls les paramètres pertinents pour la variante."""
    spec = params["models"][model]
    multi = len(spec["modalities"]) > 1
    content = [m for m in spec["modalities"] if m != "id"]
    o: dict[str, Any] = {
        "train.lr": trial.suggest_float("lr", 1e-4, 3e-3, log=True),
        "train.weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
        "train.batch_size": trial.suggest_categorical("batch_size", [512, 1024, 2048]),
        "fusion.d_model": trial.suggest_categorical("d_model", [64, 128, 256]),
        "fusion.dropout": trial.suggest_float("dropout", 0.0, 0.5),
    }
    if content:
        o["train.lr_encoders"] = trial.suggest_float("lr_encoders", 1e-5, 1e-3, log=True)
    if multi:
        o["fusion.modality_dropout"] = trial.suggest_float("modality_dropout", 0.0, 0.5)
        o["fusion.lambda_unimodal"] = trial.suggest_float("lambda_unimodal", 0.0, 1.0)
        if "id" in spec["modalities"]:
            o["fusion.id_dropout"] = trial.suggest_float("id_dropout", 0.2, 0.9)
        if {"text", "image"} <= set(spec["modalities"]):
            o["fusion.lambda_contrastive"] = trial.suggest_float("lambda_contrastive", 0.0, 0.3)
    return o


def run_study(params: dict[str, Any], model: str, log=print) -> dict[str, Any]:
    tu = params["tuning"]
    data = Context(params)
    out = Path(params["paths"]["reports"]) / "tuning"
    out.mkdir(parents=True, exist_ok=True)
    storage = f"sqlite:///{(out / f'optuna_{model}.db').as_posix()}"     # une base par modèle (parallélisme)
    sampler = optuna.samplers.TPESampler(seed=int(tu["seed"]))
    pruner = optuna.pruners.MedianPruner(n_startup_trials=int(tu["startup_trials"]), n_warmup_steps=int(tu["warmup_epochs"]))
    study = optuna.create_study(study_name=f"{model}-v1", direction="minimize", sampler=sampler, pruner=pruner,
                                storage=storage, load_if_exists=True)
    tmp = Path(tempfile.mkdtemp(prefix=f"optuna_{model}_"))

    def objective(trial: optuna.Trial) -> float:
        o = suggest(trial, params, model)
        o["train.epochs"] = int(tu["max_epochs"])

        def on_epoch(epoch: int, val_rmse: float) -> None:
            trial.report(val_rmse, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        try:
            s = train_one(params, model, int(tu["seed"]), ctx_data=data, log=log, overrides=o, on_epoch=on_epoch,
                          out_dir=tmp / f"t{trial.number}", run_name=f"optuna-{model}-t{trial.number:02d}",
                          tags={"optuna_study": study.study_name, "optuna_trial": trial.number, "phase": "tuning"})
        finally:
            shutil.rmtree(tmp / f"t{trial.number}", ignore_errors=True)
        trial.set_user_attr("best_epoch", s["best_epoch"])
        return float(s["val"]["rmse"])

    with Tracker(params, run_name=f"optuna-{model}") as tr:
        tr.set_tags({"phase": "tuning", "model": model, "optuna_study": study.study_name})
        tr.log_params({"tuning": tu, "model": model})
        remaining = int(tu["n_trials"]) - len([t for t in study.trials if t.state.is_finished()])
        if remaining > 0:
            study.optimize(objective, n_trials=remaining, catch=(RuntimeError,))
        best = study.best_trial
        tr.log_metrics({"best_val_rmse": best.value, "n_trials": len(study.trials),
                        "n_pruned": sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials)})
    shutil.rmtree(tmp, ignore_errors=True)

    try:
        importance = optuna.importance.get_param_importances(study, evaluator=optuna.importance.FanovaImportanceEvaluator(seed=0))
    except Exception:  # noqa: BLE001 - trop peu d'essais terminés pour fANOVA
        importance = {}
    trials = [{"number": t.number, "state": t.state.name, "value": t.value, "params": t.params,
               "epochs": max(t.intermediate_values) if t.intermediate_values else None,
               "intermediate": {int(k): v for k, v in t.intermediate_values.items()}} for t in study.trials]
    overrides = {k: v for k, v in suggest(optuna.trial.FixedTrial(best.params), params, model).items()}
    res = {"model": model, "best_value": best.value, "best_params": best.params, "best_trial": best.number,
           "best_epoch": best.user_attrs.get("best_epoch"), "overrides": overrides, "importance": importance,
           "trials": trials, "budget": tu}
    write_json(out / f"{model}.json", res)
    tuned = Path(params["train"].get("tuned_dir", "configs/tuned"))
    tuned.mkdir(parents=True, exist_ok=True)
    (tuned / f"{model}.yaml").write_text(
        f"# Meilleurs hyperparamètres Optuna pour « {model} » (val RMSE {best.value:.4f}, essai {best.number}).\n"
        "# Généré par src/tuning/optimize.py — ne pas éditer à la main.\n"
        + yaml.safe_dump({"overrides": overrides, "val_rmse": float(best.value)}, sort_keys=True), encoding="utf-8")
    return res


def main() -> None:
    load_dotenv()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--params", default="configs/params.yaml")
    ap.add_argument("--set", dest="overrides", action="append", default=[])
    ap.add_argument("--model", required=True)
    a = ap.parse_args()
    params = load_params(a.params, a.overrides)
    params["train"]["use_tuned"] = False          # la recherche part toujours de la configuration de base
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    r = run_study(params, a.model)
    print(f"[optuna] {a.model} : meilleure RMSE val {r['best_value']:.4f} (essai {r['best_trial']}) -> configs/tuned/{a.model}.yaml")


if __name__ == "__main__":
    main()
