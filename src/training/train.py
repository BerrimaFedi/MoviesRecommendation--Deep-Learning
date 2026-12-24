"""Étape `train` (matrice DVC modèle × graine) : entraîne une variante, sélectionne sur la validation.

  python -m src.training.train --model gmu --seed 42
Bonnes pratiques appliquées : graines fixées et déterminisme ; sélection et arrêt anticipé sur la RMSE de
VALIDATION uniquement (le test n'est jamais regardé ici) ; meilleur point de contrôle sauvegardé ;
ReduceLROnPlateau ; écrêtage du gradient ; précision mixte si GPU ; journal par époque (pertes, métriques,
durée, mémoire) dans MLflow et dans history.csv.

Sorties : models/<modèle>/s<graine>/{model.pt, history.csv, train.json}
"""
from __future__ import annotations

import argparse
import dataclasses
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psutil
import torch

from ..common.config import load_dotenv, load_params
from ..common.io import write_json
from ..common.stage import StageContext, run_stage
from ..evaluation.metrics import evaluate
from ..models.multimodal import ModelConfig, MultimodalRecommender
from .common import Context, apply_overrides, device, predict, run_dir, seed_everything, to_device, tuned_overrides
from .tracking import Tracker


def train_one(params: dict[str, Any], model_name: str, seed: int, ctx_data: Context | None = None,
              log=print, overrides: dict[str, Any] | None = None, on_epoch=None, out_dir=None,
              run_name: str | None = None, tags: dict[str, Any] | None = None) -> dict[str, Any]:
    """`overrides` : clés pointées remplaçant la configuration (Optuna, ablations) ; si train.use_tuned,
    les meilleurs hyperparamètres de configs/tuned/<modèle>.yaml sont appliqués d'abord.
    `on_epoch(epoch, val_rmse)` : rappel par époque (élagage Optuna : peut lever optuna.TrialPruned)."""
    params = apply_overrides(params, {**tuned_overrides(params, model_name), **(overrides or {})})
    tp = params["train"]
    if tp.get("num_threads"):
        torch.set_num_threads(int(tp["num_threads"]))
    seed_everything(seed)
    data = ctx_data or Context(params)
    dev = device()
    cfg = ModelConfig.from_params(params, model_name, data.store.dims, data.vocab.n_items, data.vocab.n_users,
                                  data.vocab.global_mean)
    model = MultimodalRecommender(cfg).to(dev)
    train_ds = data.dataset("train", train=True, seed=seed)
    val_ds = data.dataset("val")
    bs = int(tp["batch_size"])
    train_dl, val_dl = data.loader(train_ds, True, seed, bs), data.loader(val_ds, False, seed, bs)
    opt = torch.optim.AdamW(model.param_groups(tp["lr"], tp["lr_encoders"], tp["weight_decay"]))
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=1)
    use_amp = bool(tp["amp"]) and dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    out_dir = Path(out_dir) if out_dir else run_dir(params, model_name, seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    proc = psutil.Process()
    history: list[dict[str, Any]] = []
    best = {"val_rmse": float("inf"), "epoch": -1}
    thr = tp["relevance_threshold"]

    with Tracker(params, run_name=run_name or f"{model_name}-s{seed}") as tr:
        if tags:
            tr.set_tags(tags)
        tr.set_tags({"model_type": cfg.tag or model_name, "model": model_name, "seed": seed, "author": tp["author"],
                     "fusion": cfg.fusion, "modalities": "+".join(cfg.modalities) or "aucune"})
        tr.log_params({"model": dataclasses.asdict(cfg), "train": tp, "features_backend": params["features"]["backend"],
                       "n_params": model.n_params(), "device": dev.type, "n_train": len(train_ds), "n_val": len(val_ds)})
        for epoch in range(1, int(tp["epochs"]) + 1):
            t0 = time.perf_counter()
            train_ds.set_epoch(epoch, seed)
            model.train()
            sums = {"loss": 0.0, "mse": 0.0, "unimodal": 0.0, "contrastive": 0.0}
            n = 0
            for batch in train_dl:
                b = to_device(batch, dev)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=dev.type, enabled=use_amp):
                    out = model(b)
                    losses = model.loss(out, b["rating"])
                scaler.scale(losses["loss"]).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), tp["grad_clip"])
                scaler.step(opt)
                scaler.update()
                k = len(b["rating"])
                for key in sums:
                    sums[key] += float(losses[key].detach()) * k
                n += k
            vp = predict(model, val_dl, dev)["pred"]
            vm = evaluate(val_ds.rows["user_id"].to_numpy(), val_ds.y, vp, thr)
            sched.step(vm["rmse"])
            dt = time.perf_counter() - t0
            row = {"epoch": epoch, **{f"train_{k}": v / max(n, 1) for k, v in sums.items()},
                   "train_rmse": float(np.sqrt(sums["mse"] / max(n, 1))), "val_rmse": vm["rmse"], "val_mae": vm["mae"],
                   "val_ndcg@10": vm["ndcg@10"], "lr": opt.param_groups[0]["lr"], "time_s": dt,
                   "rss_mb": proc.memory_info().rss / 2**20,
                   "gpu_mb": torch.cuda.max_memory_allocated() / 2**20 if dev.type == "cuda" else 0.0}
            history.append(row)
            tr.log_metrics({k: v for k, v in row.items() if k != "epoch"}, step=epoch)
            log(f"[{model_name} s{seed}] époque {epoch:2d} perte {row['train_loss']:.4f} "
                f"val RMSE {vm['rmse']:.4f} NDCG@10 {vm['ndcg@10']:.4f} ({dt:.1f} s, {row['rss_mb']:.0f} Mo)")
            if on_epoch is not None:
                on_epoch(epoch, vm["rmse"])
            if vm["rmse"] < best["val_rmse"] - 1e-4:
                best = {"val_rmse": vm["rmse"], "epoch": epoch, "val": vm}
                torch.save({"config": dataclasses.asdict(cfg), "state_dict": model.state_dict(), "epoch": epoch,
                            "seed": seed}, out_dir / "model.pt")
            elif epoch - best["epoch"] >= int(tp["patience"]):
                log(f"[{model_name} s{seed}] arrêt anticipé (meilleure époque {best['epoch']})")
                break
        pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
        summary = {"model": model_name, "seed": seed, "tag": cfg.tag, "best_epoch": best["epoch"],
                   "epochs_run": len(history), "val": best.get("val"), "n_params": model.n_params(),
                   "sec_per_epoch": float(np.mean([h["time_s"] for h in history])), "device": dev.type,
                   "run_id": tr.run_id, "modalities": cfg.modalities, "fusion": cfg.fusion}
        write_json(out_dir / "train.json", summary)
        tr.log_metrics({"best_val_rmse": best["val_rmse"], "best_epoch": best["epoch"]})
        tr.log_artifact(out_dir / "history.csv")
        tr.log_dict(dataclasses.asdict(cfg), "config/model_config.json")
        tr.log_dict(tp, "config/train_config.json")
    return summary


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
        s = train_one(ctx.params, a.model, a.seed, log=ctx.info)
        for k in ("best_epoch", "epochs_run", "n_params", "sec_per_epoch", "device"):
            ctx.metric(k, s[k])
        ctx.metric("val_rmse", s["val"]["rmse"] if s["val"] else None)

    raise SystemExit(run_stage(f"train_{a.model}_s{a.seed}", stage, params=params))


if __name__ == "__main__":
    main()
