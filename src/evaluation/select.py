"""Étape `select` : choix du modèle final selon des critères EXPLICITES, puis enregistrement MLflow.

  python -m src.evaluation.select
Critères (tous mesurés sur la VALIDATION, jamais sur le test) :
  1. performance : RMSE de validation (moyenne sur les graines) ;
  2. robustesse : RMSE de validation quand 50 % des échantillons perdent une modalité (moyenne des modalités) ;
  3. latence d'inférence : p50 / p95 pour une requête (batch 1) sur CPU et sur GPU ;
  4. taille mémoire et complexité (paramètres, taille du fichier).
Règle : candidats dont la latence p95 CPU ≤ selection.max_p95_cpu_ms et la taille ≤ selection.max_size_mb ;
parmi eux, ceux à moins de selection.tolerance de la meilleure RMSE de validation ; on retient le plus robuste,
puis le plus petit. Bonus : quantification dynamique int8 (CPU) et son effet.
Le modèle retenu (graine final.seed) est enregistré dans le registre MLflow (« movies-recommender »,
alias « champion ») sous forme de bundle déployable (pyfunc : TorchScript + catalogue + profils) avec sa configuration, la version des données et ses métriques ; docs/model_card.md.
"""
from __future__ import annotations

import argparse
import copy
import os
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..common.config import load_dotenv, load_params
from ..common.io import read_json, write_json, write_text
from ..training.common import Context, load_model, predict, run_dir, to_device
from ..training.tracking import Tracker, data_version
from .metrics import rmse
from .robustness import mask_hook

REGISTERED = "movies-recommender"


def latency(model, batch, dev: torch.device, n: int = 200) -> dict[str, float]:
    model = model.to(dev).eval()
    b = to_device(batch, dev)
    with torch.no_grad():
        for _ in range(10):
            model.predict(b)
        times = []
        for _ in range(n):
            t0 = time.perf_counter()
            model.predict(b)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000)
    return {"p50_ms": float(np.percentile(times, 50)), "p95_ms": float(np.percentile(times, 95))}


def file_size_mb(model) -> float:
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "m.pt"
        torch.save(model.state_dict(), f)
        return f.stat().st_size / 2**20


def run(params: dict[str, Any], log=print) -> dict[str, Any]:
    sp = params["selection"]
    seeds = [int(s) for s in params["train"]["seeds"]]
    data = Context(params)
    cpu, gpu = torch.device("cpu"), torch.device("cuda") if torch.cuda.is_available() else None
    val = data.dataset("val")
    vl = data.loader(val, False, 0)
    one = data.collate([val[0]])
    cands: dict[str, Any] = {}
    for m in sp["candidates"]:
        tj = [read_json(run_dir(params, m, s) / "train.json") for s in seeds]
        dev = gpu or cpu
        mdl = load_model(run_dir(params, m, int(params["final"]["seed"])) / "model.pt", dev)
        mods = mdl.cfg.modalities
        rob = []
        for mod in mods:
            rob.append(np.mean([rmse(val.y, predict(load_model(run_dir(params, m, s) / "model.pt", dev), vl, dev,
                                                     hook=mask_hook(mod, 0.5, s))["pred"]) for s in seeds[:3]]))
        c = {"val_rmse": [float(np.mean([t["val"]["rmse"] for t in tj])), float(np.std([t["val"]["rmse"] for t in tj]))],
             "val_rmse_50pct_missing": float(np.mean(rob)) if rob else None, "modalities": mods,
             "n_params": int(mdl.n_params()), "size_mb": round(file_size_mb(mdl), 2),
             "latency_cpu": latency(copy.deepcopy(mdl), one, cpu),
             "latency_gpu": latency(copy.deepcopy(mdl), one, gpu) if gpu else None}
        cands[m] = c
        log(f"[sélection] {m} : val {c['val_rmse'][0]:.4f}, robustesse {c['val_rmse_50pct_missing']}, "
            f"CPU p95 {c['latency_cpu']['p95_ms']:.1f} ms, {c['size_mb']} Mo")
    ok = {m: c for m, c in cands.items() if c["latency_cpu"]["p95_ms"] <= sp["max_p95_cpu_ms"] and c["size_mb"] <= sp["max_size_mb"]}
    best = min(c["val_rmse"][0] for c in ok.values())
    near = {m: c for m, c in ok.items() if c["val_rmse"][0] <= best + sp["tolerance"]}
    chosen = min(near, key=lambda m: (near[m]["val_rmse_50pct_missing"] or 9, near[m]["n_params"]))
    res = {"criteria": sp, "candidates": cands, "eligible": list(ok), "near_best": list(near), "chosen": chosen,
           "rule": f"latence p95 CPU ≤ {sp['max_p95_cpu_ms']} ms, taille ≤ {sp['max_size_mb']} Mo ; RMSE val ≤ meilleure "
                   f"+ {sp['tolerance']} ; puis la plus robuste (absence de 50 %), puis la plus petite"}
    # quantification dynamique int8 (CPU) du modèle retenu
    mdl = load_model(run_dir(params, chosen, int(params["final"]["seed"])) / "model.pt", cpu)
    q = torch.ao.quantization.quantize_dynamic(copy.deepcopy(mdl), {torch.nn.Linear}, dtype=torch.qint8)
    res["quantization"] = {"fp32": {"size_mb": round(file_size_mb(mdl), 2), "val_rmse": rmse(val.y, predict(mdl, vl, cpu)["pred"]),
                                    "latency_cpu": latency(copy.deepcopy(mdl), one, cpu)},
                           "int8": {"size_mb": round(file_size_mb(q), 2), "val_rmse": rmse(val.y, predict(q, vl, cpu)["pred"]),
                                    "latency_cpu": latency(q, one, cpu)}}
    log(f"[sélection] retenu : {chosen} ; int8 : {res['quantization']['int8']}")
    return res


def register(params: dict[str, Any], res: dict[str, Any], log=print) -> dict[str, Any]:
    """Enregistre le modèle retenu dans le registre MLflow (alias « champion »)."""
    import mlflow
    from mlflow.tracking import MlflowClient

    chosen, seed = res["chosen"], int(params["final"]["seed"])
    rdir = run_dir(params, chosen, seed)
    metrics = read_json(Path(params["paths"]["reports"]) / "metrics" / f"{chosen}_s{seed}.json")
    mdl = load_model(rdir / "model.pt", torch.device("cpu"))
    with Tracker(params, run_name=f"final-{chosen}") as tr:
        tr.set_tags({"phase": "selection", "model": chosen, "seed": seed, "role": "champion-candidate"})
        tr.log_params({"selection": res["criteria"], "chosen": chosen})
        tr.log_metrics({"test_rmse": metrics["test"]["rmse"], "cold_rmse": metrics["cold_item_test"]["rmse"],
                        "val_rmse": metrics["val"]["rmse"], "test_ndcg10": metrics["test"]["ndcg@10"]})
        from ..serving.bundle import build_bundle
        from ..serving.pyfunc import RecommenderModel

        bundle = build_bundle(params, mdl, Path(tempfile.mkdtemp(prefix="bundle_")) / "bundle",
                              {"model": chosen, "seed": seed, "metrics": {"val_rmse": metrics["val"]["rmse"],
                               "test_rmse": metrics["test"]["rmse"], "cold_rmse": metrics["cold_item_test"]["rmse"],
                               "test_ndcg10": metrics["test"]["ndcg@10"]},
                               "git_commit": os.popen("git rev-parse --short HEAD").read().strip(),
                               "data_version": data_version()})
        info = mlflow.pyfunc.log_model(name="model", python_model=RecommenderModel(), artifacts={"bundle": str(bundle)},
                                       code_paths=["src"], registered_model_name=REGISTERED,
                                       pip_requirements=["torch==2.15.0", "torchvision==0.29.2", "sentence-transformers==6.3.0",
                                                         "pandas", "pyarrow", "numpy", "pyyaml", "mlflow==3.18.0"])
        tr.log_artifact(rdir / "model.pt", "checkpoint")
        run_id = tr.run_id
    client = MlflowClient()
    versions = client.search_model_versions(f"name='{REGISTERED}'")
    v = max(versions, key=lambda x: int(x.version))
    client.set_registered_model_alias(REGISTERED, "champion", v.version)
    for k, val in {"git_commit": os.popen("git rev-parse --short HEAD").read().strip(), "data_version_dvc_lock": data_version(),
                   "model": chosen, "seed": seed, "test_rmse": f"{metrics['test']['rmse']:.4f}",
                   "cold_rmse": f"{metrics['cold_item_test']['rmse']:.4f}"}.items():
        client.set_model_version_tag(REGISTERED, v.version, k, str(val))
    log(f"[registre] {REGISTERED} v{v.version} -> alias champion (run {run_id})")
    return {"name": REGISTERED, "version": int(v.version), "alias": "champion", "run_id": run_id,
            "model_uri": f"models:/{REGISTERED}@champion", "logged_model": getattr(info, "model_uri", None)}


def model_card(params: dict[str, Any], res: dict[str, Any], reg: dict[str, Any] | None) -> str:
    rep = Path(params["paths"]["reports"])
    chosen, seed = res["chosen"], int(params["final"]["seed"])
    results = read_json(rep / "results.json")["summary"][chosen]
    rob = read_json(rep / "robustness.json") if (rep / "robustness.json").exists() else {}
    c = res["candidates"][chosen]
    q = res["quantization"]
    from ..training.common import tuned_overrides
    d_model = tuned_overrides(params, chosen).get("fusion.d_model", params["fusion"]["d_model"])
    f = lambda t: f"{t[0]:.3f} ± {t[1]:.3f}"  # noqa: E731
    sub = rob.get("subgroups", {}).get("test", {})
    subs = "\n".join(f"| {g} | {v['n']} | {v['rmse']:.3f} |" for g, v in sub.items() if v.get("rmse") is not None)
    return f"""# Fiche modèle — {results['label']}

> Générée par `src/evaluation/select.py` à partir des résultats ; ne pas éditer à la main.

## Détails du modèle
- **Nom / version** : `{REGISTERED}` {f"v{reg['version']} (alias `champion`)" if reg else "(non enregistré)"} — variante `{chosen}`, graine {seed}.
- **Architecture** : encodeurs figés ResNet-50 (affiche, 2 048) et Sentence-BERT all-MiniLM-L6-v2 (synopsis, 384),
  MLP de métadonnées (42), embedding d'identifiant ; adaptateurs vers d = {d_model} ;
  module de fusion `{params['models'][chosen]['fusion']}` ; tour utilisateur (identifiant + 30 notes passées) ;
  ŷ = μ + b_u + b_i + ⟨u, e⟩/√d, bornée à [0,5 ; 5]. {c['n_params']:,} paramètres, {c['size_mb']} Mo.
- **Hyperparamètres** : optimisés par Optuna (TPE, {params['tuning']['n_trials']} essais), `configs/tuned/{chosen}.yaml`.
- **Traçabilité** : commit Git et empreinte de `dvc.lock` en tags du registre MLflow.
- **Auteurs** : {params['train']['author']} — module Deep Learning, Université SESAME, 2026–2027.

## Usage prévu
Prédire la note (0,5–5) qu'un utilisateur donnerait à un film et classer des films pour lui, y compris des films
**sans aucune note** (démarrage à froid) à partir de leur affiche, synopsis et métadonnées. Usage pédagogique.
**Hors périmètre** : usage commercial (conditions TMDB), décisions à fort enjeu, profilage d'individus.

## Données
MovieLens latest-small (100 836 notes, 610 utilisateurs, 9 742 films, 1996–2018) + contenu TMDB ; découpage
chronologique 80/10/10 et 182 films froids (Tâche 3, `configs/split_spec.json`). Voir `reports/data_card.md`.

## Performances (test, {len(params['train']['seeds'])} graines)
| Ensemble | RMSE | NDCG@10 | IC 95 % RMSE |
|---|---|---|---|
| Films vus (test) | {f(results['test']['rmse'])} | {f(results['test']['ndcg@10'])} | {results['test'].get('rmse_ci95', ['?', '?'])} |
| Films froids | {f(results['cold_item_test']['rmse'])} | {f(results['cold_item_test']['ndcg@10'])} | {results['cold_item_test'].get('rmse_ci95', ['?', '?'])} |

### Par sous-groupe (test)
| Sous-groupe | n | RMSE |
|---|---|---|
{subs}

## Efficacité
Latence pour une requête : CPU p50 {c['latency_cpu']['p50_ms']:.1f} ms / p95 {c['latency_cpu']['p95_ms']:.1f} ms
{f"; GPU p50 {c['latency_gpu']['p50_ms']:.1f} ms / p95 {c['latency_gpu']['p95_ms']:.1f} ms" if c['latency_gpu'] else ''}.
Quantification int8 dynamique (CPU) : {q['fp32']['size_mb']} → {q['int8']['size_mb']} Mo, RMSE val
{q['fp32']['val_rmse']:.4f} → {q['int8']['val_rmse']:.4f}.

## Robustesse et limites connues
- Absence d'une modalité : voir `reports/robustness.json` ; le modèle se replie sur les modalités présentes.
- Les notes extrêmes (0,5–1,5 et 5) sont mal prédites (biais vers la moyenne).
- Utilisateurs sans historique : prédiction proche de la moyenne du film (biais).
- Les représentations d'affiche (ResNet ImageNet) apportent peu ; le modèle s'appuie surtout sur les métadonnées.

## Risques et biais
- **Popularité** : les films très notés et anglophones (85 % du catalogue) sont mieux servis.
- **Population** : 610 utilisateurs MovieLens volontaires, non représentatifs ; notes 1996–2018.
- **Bulle de filtre** : recommander selon l'historique renforce les goûts existants.
- **Données** : aucune donnée personnelle directe (utilisateurs pseudonymisés par MovieLens).
- **Vie privée** : les goûts peuvent révéler des caractéristiques sensibles ; en service, identifiants hachés salés,
  journal conservé 90 jours (loi organique n° 2004-63, RGPD) — voir `docs/ia_responsable.md`.

## Déploiement et surveillance
- **Format servi** : TorchScript dans un bundle *pyfunc* MLflow (`models:/movies-recommender@champion`), chargé par
  l'API FastAPI au démarrage (jamais de copie manuelle) ; tests de non-régression et de cohérence entraînement /
  inférence (`tests/test_serving.py`).
- **Entrées** : film du catalogue ou nouveau film (synopsis, affiche, genres, année, durée), toutes facultatives ;
  sortie : note, poids de fusion, confiance heuristique (non calibrée).
- **Surveillance** : MMD² sur les représentations texte / image, PSI et KS sur les métadonnées, taux d'absence par
  modalité, dérive des prédictions, RMSE sur les notes renvoyées (`/feedback`) ; alertes Prometheus.
- **Mise à jour** : boucle champion / challenger (`src/monitoring/retrain.py`) ; promotion seulement si le challenger
  gagne ≥ 0,005 de RMSE sur les données dérivées sans perdre plus de 0,01 sur la validation ; l'ancien champion
  reste disponible sous l'alias `previous` (retour arrière).
"""


def main() -> None:
    load_dotenv()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--params", default="configs/params.yaml")
    ap.add_argument("--set", dest="overrides", action="append", default=[])
    ap.add_argument("--no-register", action="store_true")
    ap.add_argument("--card-only", action="store_true", help="régénère seulement la fiche modèle (après robustness)")
    ap.add_argument("--register-only", action="store_true",
                    help="réenregistre le modèle déjà retenu (nouveau bundle) sans refaire la sélection")
    a = ap.parse_args()
    params = load_params(a.params, a.overrides)
    if a.card_only:
        res = read_json(Path(params["paths"]["reports"]) / "selection.json")
        write_text(Path("docs/model_card.md"), model_card(params, res, res.get("registry")))
        print("[sélection] fiche modèle régénérée")
        return
    if a.register_only:
        res = read_json(Path(params["paths"]["reports"]) / "selection.json")
        res["registry"] = register(params, res)
        write_json(Path(params["paths"]["reports"]) / "selection.json", res)
        write_text(Path("docs/model_card.md"), model_card(params, res, res["registry"]))
        print(f"[sélection] {res['chosen']} réenregistré : {res['registry']}")
        return
    res = run(params)
    reg = None if a.no_register or params["tracking"]["backend"] != "mlflow" else register(params, res)
    res["registry"] = reg
    rep = Path(params["paths"]["reports"])
    write_json(rep / "selection.json", res)
    write_text(Path("docs/model_card.md"), model_card(params, res, reg))
    print(f"[sélection] retenu : {res['chosen']} -> {rep / 'selection.json'}, docs/model_card.md")


if __name__ == "__main__":
    main()
