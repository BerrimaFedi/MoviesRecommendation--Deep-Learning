"""Surveillance du modèle en production : dérive par modalité, absences, prédictions, performance réelle.

  python -m src.monitoring.drift_monitor --serve      # service : métriques Prometheus sur :9108, toutes les N s
  python -m src.monitoring.drift_monitor --once       # un rapport (JSON + HTML) sur la dernière fenêtre

Référence : échantillon d'entraînement du bundle déployé (reference.npz) et prédictions de validation.
Fenêtre : les `window` dernières requêtes du journal de production (MONITOR_LOG).

Tests et seuils (justifiés dans le rapport) :
  texte / image   MMD² (noyau RBF, largeur médiane) sur les 16 axes ACP ; test par permutation (200 tirages).
                  Alerte si p < 0,01 (1 % de fausses alertes par fenêtre) ET MMD² > 2 × MMD² référence/référence.
  tabulaire       année et durée : KS + PSI ; genres : PSI des fréquences. Alerte si PSI > 0,25 (convention usuelle
                  « changement important ») ou KS p < 0,01.
  absences        taux d'absence par modalité ; alerte si |Δ| > 0,20 par rapport à la référence.
  prédictions     KS entre prédictions de la fenêtre et prédictions de validation ; confiance moyenne.
  performance     RMSE sur les requêtes dont la vraie note est revenue (/feedback, ≥ 20) ; alerte si > RMSE de
                  référence + 0,15.
Une alerte qui persiste `persist` fenêtres consécutives écrit monitor/retrain_requested.json (boucle de réentraînement).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import ks_2samp

MODS = ("text", "image", "meta", "id")


def psi(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    r = np.histogram(np.clip(ref, edges[0], edges[-1]), edges)[0] / len(ref) + 1e-4
    c = np.histogram(np.clip(cur, edges[0], edges[-1]), edges)[0] / max(len(cur), 1) + 1e-4
    return float(np.sum((c - r) * np.log(c / r)))


def mmd2(x: np.ndarray, y: np.ndarray, gamma: float) -> float:
    def k(a, b):
        d = (a ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None] - 2 * a @ b.T
        return np.exp(-gamma * np.maximum(d, 0))
    return float(k(x, x).mean() + k(y, y).mean() - 2 * k(x, y).mean())


def mmd_test(ref: np.ndarray, cur: np.ndarray, n_perm: int = 200, seed: int = 0) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    ref = ref[rng.choice(len(ref), size=min(len(ref), 400), replace=False)]
    z = np.vstack([ref, cur])
    d = ((z[:, None] - z[None]) ** 2).sum(-1)
    gamma = 1.0 / (np.median(d[d > 0]) + 1e-8)
    stat = mmd2(ref, cur, gamma)
    count = 0
    for _ in range(n_perm):
        p = rng.permutation(len(z))
        count += mmd2(z[p[:len(ref)]], z[p[len(ref):]], gamma) >= stat
    half = len(ref) // 2                      # échelle de base : deux moitiés de la référence
    base = mmd2(ref[:half], ref[half:], gamma)
    return {"mmd2": stat, "p_value": (count + 1) / (n_perm + 1), "baseline_mmd2": max(base, 1e-6)}


class Monitor:
    def __init__(self, bundle: Path, log: Path, out: Path, window: int = 200, persist: int = 2) -> None:
        r = np.load(bundle / "reference.npz")
        self.ref = {k: r[k] for k in r.files}
        self.cfg = json.loads((bundle / "config.json").read_text(encoding="utf-8"))
        self.log, self.out, self.window, self.persist = log, out, window, persist
        self.names = self.cfg["meta_names"]
        self.ref_proj = {}
        for j, m in enumerate(("text", "image")):
            x = self.ref[m][self.ref["mask"][:, j] > 0]
            self.ref_proj[m] = (x - self.ref[f"pca_{m}_mean"]) @ self.ref[f"pca_{m}_comp"].T
        self.ref_missing = {m: float(1 - self.ref["mask"][:, j].mean()) for j, m in enumerate(("text", "image", "meta"))}
        self.ref_missing["id"] = float(self.cfg.get("reference_missing_id", 0.16))
        self.ref_preds = self.ref.get("val_preds")
        self.streak = 0

    def window_records(self) -> tuple[list[dict], dict[str, float]]:
        if not self.log.exists():
            return [], {}
        lines = [json.loads(x) for x in self.log.read_text(encoding="utf-8").splitlines() if x.strip()]
        preds = [r for r in lines if "prediction" in r][-self.window:]
        ids = {r["request_id"] for r in preds}
        fb = {r["feedback_for"]: r["rating"] for r in lines if r.get("feedback_for") in ids}
        return preds, fb

    def check(self) -> dict[str, Any]:
        recs, fb = self.window_records()
        rep: dict[str, Any] = {"ts": datetime.now(UTC).isoformat(timespec="seconds"), "n": len(recs), "alerts": [], "tests": {}}
        if len(recs) < 30:
            rep["status"] = "insufficient_data"
            return rep
        # embeddings
        for m in ("text", "image"):
            cur = np.array([r[f"{m}_pca"] for r in recs if r.get(f"{m}_pca")])
            if len(cur) >= 30:
                t = mmd_test(self.ref_proj[m], cur)
                t["alert"] = bool(t["p_value"] < 0.01 and t["mmd2"] > 2 * t["baseline_mmd2"])
                rep["tests"][f"{m}_embedding"] = t
        # tabulaire
        metas = np.array([r["meta"] for r in recs if r.get("meta")])
        if len(metas) >= 30:
            ref_meta = self.ref["meta"][self.ref["mask"][:, 2] > 0]
            for name in ("release_year_z", "runtime_min_z"):
                j = self.names.index(name)
                ks = ks_2samp(ref_meta[:, j], metas[:, j])
                v = psi(ref_meta[:, j], metas[:, j])
                rep["tests"][name] = {"psi": v, "ks_p": float(ks.pvalue), "alert": bool(v > 0.25 or ks.pvalue < 0.01)}
            g = [i for i, n in enumerate(self.names) if n.startswith("g_")]
            pr, pc = ref_meta[:, g].mean(0) + 1e-3, metas[:, g].mean(0) + 1e-3
            gv = float(np.sum((pc - pr) * np.log(pc / pr)))
            rep["tests"]["genres"] = {"psi": gv, "alert": bool(gv > 0.25)}
        # absences
        for j, m in enumerate(MODS):
            rate = float(np.mean([1 - r["mask"][j] for r in recs]))
            d = rate - self.ref_missing[m]
            rep["tests"][f"missing_{m}"] = {"rate": rate, "reference": self.ref_missing[m], "alert": bool(abs(d) > 0.20)}
        # prédictions
        preds = np.array([r["prediction"] for r in recs])
        conf = np.array([r["confidence"] for r in recs])
        t = {"mean": float(preds.mean()), "confidence_mean": float(conf.mean())}
        if self.ref_preds is not None:
            ks = ks_2samp(self.ref_preds, preds)
            t.update({"ks_p": float(ks.pvalue), "alert": bool(ks.pvalue < 0.01 and ks.statistic > 0.15)})
        rep["tests"]["predictions"] = t
        # performance réelle
        if len(fb) >= 20:
            pairs = [(r["prediction"], fb[r["request_id"]]) for r in recs if r["request_id"] in fb]
            rmse = float(np.sqrt(np.mean([(p - y) ** 2 for p, y in pairs])))
            ref_rmse = (self.cfg.get("metrics") or {}).get("test_rmse", 0.85)
            rep["tests"]["performance"] = {"rmse": rmse, "n_labels": len(pairs), "reference_rmse": ref_rmse,
                                           "alert": bool(rmse > ref_rmse + 0.15)}
        rep["alerts"] = [k for k, v in rep["tests"].items() if v.get("alert")]
        self.streak = self.streak + 1 if rep["alerts"] else 0
        rep["status"] = "alert" if rep["alerts"] else "ok"
        rep["consecutive_alert_windows"] = self.streak
        if self.streak >= self.persist:
            self.out.mkdir(parents=True, exist_ok=True)
            (self.out / "retrain_requested.json").write_text(json.dumps({"ts": rep["ts"], "alerts": rep["alerts"]}, indent=2),
                                                             encoding="utf-8")
            rep["retrain_requested"] = True
        self.save(rep)
        return rep

    def save(self, rep: dict[str, Any]) -> None:
        self.out.mkdir(parents=True, exist_ok=True)
        with (self.out / "drift_history.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(rep) + "\n")
        rows = "".join(f"<tr class='{'bad' if v.get('alert') else ''}'><td>{k}</td><td><code>"
                       f"{json.dumps({a: (round(b, 4) if isinstance(b, float) else b) for a, b in v.items()})}</code></td></tr>"
                       for k, v in rep["tests"].items())
        (self.out / "drift_report.html").write_text(
            f"<!doctype html><meta charset='utf-8'><title>Dérive</title><style>body{{font-family:sans-serif;margin:24px}}"
            f"td{{border-bottom:1px solid #ddd;padding:4px 8px}}.bad{{background:#fde2e1}}</style>"
            f"<h1>Surveillance — {rep['status']}</h1><p>{rep['ts']} · fenêtre de {rep['n']} requêtes · alertes : "
            f"{', '.join(rep['alerts']) or 'aucune'}</p><table>{rows}</table>", encoding="utf-8")


def serve(mon: Monitor, interval: int, port: int) -> None:
    from prometheus_client import Gauge, start_http_server

    g = {k: Gauge(f"monitor_{k}", d, ["test"]) for k, d in {
        "drift_stat": "statistique de dérive (MMD², PSI)", "drift_p_value": "p-valeur du test de dérive",
        "drift_alert": "1 si le test est en alerte", "missing_rate": "taux d'absence par modalité",
        "window_rmse": "RMSE sur les vraies notes revenues", "prediction_mean": "note prédite moyenne"}.items()}
    alerts = Gauge("monitor_alerts_total_active", "nombre de tests en alerte")
    retrain = Gauge("monitor_retrain_requested", "1 si un réentraînement est demandé")
    start_http_server(port)
    while True:
        rep = mon.check()
        for k, v in rep.get("tests", {}).items():
            for stat in ("mmd2", "psi"):
                if stat in v:
                    g["drift_stat"].labels(k).set(v[stat])
            for pk in ("p_value", "ks_p"):
                if pk in v:
                    g["drift_p_value"].labels(k).set(v[pk])
            g["drift_alert"].labels(k).set(1 if v.get("alert") else 0)
            if k.startswith("missing_"):
                g["missing_rate"].labels(k[8:]).set(v["rate"])
            if k == "performance":
                g["window_rmse"].labels("feedback").set(v["rmse"])
            if k == "predictions":
                g["prediction_mean"].labels("window").set(v["mean"])
        alerts.set(len(rep.get("alerts", [])))
        retrain.set(1 if rep.get("retrain_requested") else 0)
        time.sleep(interval)


def bundle_dir() -> Path:
    if os.environ.get("BUNDLE_DIR"):
        return Path(os.environ["BUNDLE_DIR"])
    import mlflow

    uri = os.environ.get("MODEL_URI", "models:/movies-recommender@champion")
    local = mlflow.artifacts.download_artifacts(artifact_uri=f"{uri}")
    return Path(local) / "artifacts" / "bundle"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", default=os.environ.get("MONITOR_LOG", "monitor/requests.jsonl"))
    ap.add_argument("--out", default=os.environ.get("MONITOR_OUT", "monitor"))
    ap.add_argument("--window", type=int, default=200)
    ap.add_argument("--interval", type=int, default=30)
    ap.add_argument("--port", type=int, default=9108)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--serve", action="store_true")
    g.add_argument("--once", action="store_true")
    a = ap.parse_args()
    mon = Monitor(bundle_dir(), Path(a.log), Path(a.out), a.window)
    if a.serve:
        serve(mon, a.interval, a.port)
    else:
        print(json.dumps(mon.check(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
