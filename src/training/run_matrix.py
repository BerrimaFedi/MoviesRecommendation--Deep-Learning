"""Exécute la matrice train/evaluate de dvc.yaml en parallèle (plusieurs processus), puis `dvc commit`.

`dvc repro` exécute les étapes l'une après l'autre ; sur CPU, 24 entraînements séquentiels sont longs.
Ce lanceur lance EXACTEMENT les mêmes commandes que dvc.yaml (même configuration, même nombre de fils par
processus : train.num_threads), donc des résultats identiques, puis enregistre les sorties dans dvc.lock.

  python -m src.training.run_matrix --workers 3
  python -m dvc repro compare           # ensuite : tableau comparatif (les étapes déjà faites sont sautées)
"""
from __future__ import annotations

import argparse
import itertools
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from ..common.config import load_params


def run(cmd: list[str], log: Path) -> int:
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8") as f:
        return subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode


def job_optimize(model: str, logs: Path) -> tuple[str, int, float]:
    t0 = time.time()
    code = run([sys.executable, "-m", "src.tuning.optimize", "--model", model], logs / f"optimize_{model}.log")
    return f"optimize {model}", code, time.time() - t0


def job(model: str, seed: int, logs: Path) -> tuple[str, int, float]:
    t0 = time.time()
    py = sys.executable
    for step in ("train", "evaluate"):
        code = run([py, "-m", f"src.training.{step}", "--model", model, "--seed", str(seed)],
                   logs / f"{step}_{model}_s{seed}.log")
        if code:
            return f"{step} {model} s{seed}", code, time.time() - t0
    return f"{model} s{seed}", 0, time.time() - t0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--params", default="configs/params.yaml")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--step", choices=["train", "optimize"], default="train")
    a = ap.parse_args()
    params = load_params(a.params)
    if a.step == "optimize":
        models = a.models or params["tuning"]["models"]
        logs = Path("logs/matrix")
        with ThreadPoolExecutor(max_workers=a.workers) as ex:
            for f in as_completed([ex.submit(job_optimize, m, logs) for m in models]):
                name, code, dt = f.result()
                print(f"[matrice] {name} : {'ok' if code == 0 else f'ÉCHEC ({code})'} en {dt / 60:.1f} min", flush=True)
        subprocess.run([sys.executable, "-m", "dvc", "commit", "-f", "optimize"], check=True)
        return
    tp = params["train"]
    models = a.models or tp["models"]
    combos = list(itertools.product(models, tp["seeds"]))
    # les plus longs d'abord (fusions), pour équilibrer les processus
    order = {"gmu": 0, "concat": 1, "late": 2, "id": 3, "image": 4, "text": 5, "meta": 6, "bias": 7}
    combos.sort(key=lambda c: order.get(c[0], 9))
    logs = Path("logs/matrix")
    failed = []
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(job, m, s, logs) for m, s in combos]
        for f in as_completed(futs):
            name, code, dt = f.result()
            print(f"[matrice] {name} : {'ok' if code == 0 else f'ÉCHEC ({code})'} en {dt / 60:.1f} min", flush=True)
            if code:
                failed.append(name)
    if failed:
        raise SystemExit(f"échecs : {failed} (voir logs/matrix/)")
    subprocess.run([sys.executable, "-m", "dvc", "commit", "-f", "train", "evaluate"], check=True)
    print("[matrice] sorties enregistrées dans dvc.lock (dvc commit)")


if __name__ == "__main__":
    main()
