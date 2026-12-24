"""Suivi d'expériences : façade MLflow, avec repli sur des fichiers JSON si MLflow est absent.

Chaque run enregistre : configuration complète (paramètres), traçabilité (commit Git, état « dirty »,
empreinte SHA-256 de dvc.lock = version des données, empreinte de la configuration), métriques par époque
et de test, artefacts (meilleur modèle, configuration, graphiques) et tags (type de modèle, auteur).
L'évaluation reprend le run de l'entraînement (`run_id`) : un seul run par (modèle, graine).

  mlflow ui --backend-store-uri sqlite:///mlruns.db      # comparer les exécutions
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Any

from ..common.config import params_hash
from ..common.io import to_jsonable
from ..common.stage import git_commit


def data_version(lock: str | Path = "dvc.lock") -> str:
    p = Path(lock)
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16] if p.exists() else "no-dvc-lock"


def git_dirty() -> bool:
    try:
        out = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True,
                             timeout=10)
        return bool(out.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        return False


def _flatten(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, f"{key}."))
        else:
            out[key] = v
    return out


class Tracker:
    def __init__(self, params: dict[str, Any], run_name: str, run_id: str | None = None) -> None:
        tp = params["tracking"]
        self.params, self.run_name, self.run_id = params, run_name, run_id
        self._mlflow = None
        if tp["backend"] == "mlflow":
            try:
                import mlflow  # requirements-ml.txt

                mlflow.set_tracking_uri(tp["tracking_uri"])
                mlflow.set_experiment(tp["experiment"])
                self._mlflow = mlflow
            except ImportError as e:   # MLflow demandé mais inutilisable : on refuse de tracer en silence ailleurs
                raise RuntimeError(f"tracking.backend=mlflow mais MLflow est inutilisable ({e}). "
                                   "Installer requirements-ml.txt ou utiliser tracking.backend=json.") from e
        root = Path("mlruns") if "://" in tp["tracking_uri"] else Path(tp["tracking_uri"])
        self._dir = root / "local_runs" / f"{time.strftime('%Y%m%d-%H%M%S')}-{run_name}"
        self._record: dict[str, Any] = {"run_name": run_name, "params": {}, "metrics": {}, "artifacts": {}, "tags": {}}

    def __enter__(self) -> "Tracker":
        if self._mlflow:
            nested = self._mlflow.active_run() is not None          # essais Optuna sous le run de l'étude
            run = self._mlflow.start_run(run_id=self.run_id, run_name=None if self.run_id else self.run_name,
                                         nested=nested)
            self.run_id = run.info.run_id
        if not self.run_id:
            self.run_id = f"local-{self.run_name}-{int(time.time())}"
        self.set_tags({"git_commit": git_commit() or "unknown", "git_dirty": str(git_dirty()),
                       "data_version_dvc_lock": data_version(), "params_hash": params_hash(self.params),
                       "ingestion_mode": self.params["ingestion"]["mode"]})
        return self

    def set_tags(self, tags: dict[str, Any]) -> None:
        if self._mlflow:
            self._mlflow.set_tags({k: str(v) for k, v in tags.items()})
        self._record["tags"].update({k: str(v) for k, v in tags.items()})

    def log_params(self, d: dict[str, Any]) -> None:
        flat = {k: str(v)[:500] for k, v in _flatten(to_jsonable(d)).items()}
        if self._mlflow:
            self._mlflow.log_params(flat)
        self._record["params"].update(flat)

    def log_metrics(self, d: dict[str, float], step: int | None = None) -> None:
        clean = {k.replace("@", "_at_"): float(v) for k, v in d.items() if v is not None and v == v}
        if self._mlflow:
            self._mlflow.log_metrics(clean, step=step)
        for k, v in clean.items():
            self._record["metrics"].setdefault(k, []).append({"step": step, "value": v})

    def log_dict(self, d: dict[str, Any], name: str) -> None:
        if self._mlflow:
            self._mlflow.log_dict(to_jsonable(d), name)
        self._record["artifacts"][name] = to_jsonable(d)

    def log_artifact(self, path: str | Path, folder: str | None = None) -> None:
        if self._mlflow:
            self._mlflow.log_artifact(str(path), artifact_path=folder)
        self._record["artifacts"].setdefault("files", []).append(str(path))

    def __exit__(self, *exc: Any) -> None:
        if self._mlflow:
            self._mlflow.end_run(status="FAILED" if exc[0] else "FINISHED")
        else:
            self._dir.mkdir(parents=True, exist_ok=True)
            (self._dir / "run.json").write_text(json.dumps(self._record, indent=2, ensure_ascii=False), encoding="utf-8")
