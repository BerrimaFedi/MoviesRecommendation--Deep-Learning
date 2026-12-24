"""Étape `ablation` : un seul composant retiré ou remplacé à la fois, toutes choses égales par ailleurs.

  python -m src.evaluation.ablation --model gmu
Base : le modèle final avec SES hyperparamètres optimisés (configs/tuned/<modèle>.yaml). Chaque configuration
est réentraînée sur `ablation.seeds` graines, sélectionnée sur la validation, puis évaluée une fois sur le test
et les films froids. Sorties : reports/ablation.json (+ graphique reports/plots/ablation.png).
"""
from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from ..common.config import load_dotenv, load_params
from ..common.io import write_json
from ..training.common import Context, apply_overrides, device, load_model, predict, tuned_overrides
from ..training.train import train_one
from .metrics import evaluate

ALL = ["text", "image", "meta", "id"]


def configurations(params: dict[str, Any], model: str) -> dict[str, dict[str, Any]]:
    mods = list(params["models"][model]["modalities"])
    fusion = params["models"][model]["fusion"]
    cfgs: dict[str, dict[str, Any]] = {"complet": {}}
    for m in mods:
        rest = [x for x in mods if x != m]
        cfgs[f"sans {m}"] = {f"models.{model}.modalities": rest,
                             **({f"models.{model}.fusion": "single"} if len(rest) == 1 else {})}
    for alt in ("concat", "late"):
        if alt != fusion:
            cfgs[f"fusion → {alt}"] = {f"models.{model}.fusion": alt}
    cfgs["sans modality dropout"] = {"fusion.modality_dropout": 0.0}
    if "id" in mods:
        cfgs["sans id dropout"] = {"fusion.id_dropout": 0.0}
    cfgs["sans pertes auxiliaires"] = {"fusion.lambda_unimodal": 0.0, "fusion.lambda_contrastive": 0.0}
    cfgs["sans historique utilisateur"] = {"fusion.user_history": False}
    if Path(params["ablation"]["light_features"]).exists():
        cfgs["encodeurs non pré-entraînés (light)"] = {"paths.features": params["ablation"]["light_features"]}
    return cfgs


def run(params: dict[str, Any], model: str, log=print) -> dict[str, Any]:
    seeds = [int(s) for s in params["ablation"]["seeds"]]
    base = tuned_overrides(params, model)
    thr = params["train"]["relevance_threshold"]
    dev = device()
    out: dict[str, Any] = {"model": model, "seeds": seeds, "base_overrides": base, "configs": {}}
    tmp = Path(tempfile.mkdtemp(prefix="ablation_"))
    contexts: dict[str, Context] = {}
    for name, ov in configurations(params, model).items():
        p = apply_overrides(params, {**base, **ov})
        p["train"]["use_tuned"] = False                  # base déjà appliquée explicitement
        key = p["paths"]["features"]
        data = contexts.setdefault(key, Context(p))
        res = []
        for s in seeds:
            d = tmp / name.replace(" ", "_").replace("→", "to") / f"s{s}"
            tr = train_one(p, model, s, ctx_data=data, log=log, out_dir=d, run_name=f"ablation-{model}-{name}-s{s}",
                           tags={"phase": "ablation", "ablation": name})
            mdl = load_model(d / "model.pt", dev)
            r = {"seed": s, "val_rmse": tr["val"]["rmse"], "best_epoch": tr["best_epoch"], "n_params": tr["n_params"]}
            for split in ("test", "cold_item_test"):
                ds = data.dataset(split)
                pr = predict(mdl, data.loader(ds, False, s), dev)["pred"]
                r[split] = evaluate(ds.rows["user_id"].to_numpy(), ds.y, pr, thr)
            res.append(r)
            log(f"[ablation] {name} s{s} : test RMSE {r['test']['rmse']:.4f} froids {r['cold_item_test']['rmse']:.4f}")
        agg = {}
        for split in ("test", "cold_item_test"):
            v = np.array([r[split]["rmse"] for r in res])
            agg[split] = {"rmse": [float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0], "per_seed": v.tolist()}
        out["configs"][name] = {"overrides": ov, "runs": res, **agg,
                                "val_rmse": float(np.mean([r["val_rmse"] for r in res]))}
    shutil.rmtree(tmp, ignore_errors=True)
    full = out["configs"]["complet"]
    for c in out["configs"].values():
        for split in ("test", "cold_item_test"):
            c[split]["delta_vs_full"] = c[split]["rmse"][0] - full[split]["rmse"][0]
            diffs = np.array(c[split]["per_seed"]) - np.array(full[split]["per_seed"])   # mêmes graines : apparié
            c[split]["delta_per_seed"] = [float(diffs.mean()), float(diffs.std(ddof=1)) if len(diffs) > 1 else 0.0]
    return out


def plot(res: dict[str, Any], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(res["configs"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), dpi=110, sharey=True)
    for ax, split, title in zip(axes, ("test", "cold_item_test"), ("Test (films vus)", "Films froids")):
        d = [res["configs"][n][split]["delta_per_seed"] for n in names]
        ax.barh(range(len(names)), [x[0] for x in d], xerr=[x[1] for x in d], color=["#2b8a3e" if x[0] < 0 else "#d9480f" for x in d],
                capsize=3)
        ax.axvline(0, color="#333", lw=0.8)
        ax.set_yticks(range(len(names)), names, fontsize=8)
        ax.set_title(f"{title} — Δ RMSE vs modèle complet (moy. ± é.-t.)", fontsize=8)
        ax.grid(axis="x", alpha=0.25)
    axes[0].invert_yaxis()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    load_dotenv()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--params", default="configs/params.yaml")
    ap.add_argument("--set", dest="overrides", action="append", default=[])
    ap.add_argument("--model", default=None)
    a = ap.parse_args()
    params = load_params(a.params, a.overrides)
    model = a.model or params["final"]["model"]
    res = run(params, model)
    rep = Path(params["paths"]["reports"])
    write_json(rep / "ablation.json", res)
    plot(res, rep / "plots" / "ablation.png")
    print(f"[ablation] {len(res['configs'])} configurations -> {rep / 'ablation.json'}")


if __name__ == "__main__":
    main()
