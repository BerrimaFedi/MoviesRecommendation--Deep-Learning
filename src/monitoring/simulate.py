"""Simule un flux de production avec une DÉRIVE PROGRESSIVE sur l'image (vignettes d'affiches de plus en plus floues).

  python -m src.monitoring.simulate --api http://localhost:8000 --phases 7 --per-phase 120
Chaque requête : un utilisateur et un film de l'ensemble de test, avec l'affiche du film dégradée (par défaut flou
gaussien de rayon croissant de phase en phase, 0 → 5), puis la vraie note est renvoyée sur /feedback.
Scénario : la source des affiches passe progressivement à des vignettes basse qualité. (Un assombrissement, essayé
aussi avec --kind dark --levels 0,0,0.8,0.6,0.45,0.3,0.2, déplace trop peu les représentations ResNet-50 pour être
détecté : voir le rapport.)
Le service de surveillance doit détecter la dérive de la modalité image et lever une alerte.
"""
from __future__ import annotations

import argparse
import io
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from PIL import Image

from ..common.config import load_params
from ..features.corrupt import corrupt_image
from ..features.extract import poster_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--api", default="http://localhost:8000")
    ap.add_argument("--params", default="configs/params.yaml")
    ap.add_argument("--phases", type=int, default=7)
    ap.add_argument("--per-phase", type=int, default=120)
    ap.add_argument("--kind", default="blur", choices=["blur", "dark", "jpeg", "occlusion"])
    ap.add_argument("--levels", default="0,0,1,1.5,2.5,3.5,5", help="intensité par phase (0 = affiche intacte)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--monitor-dir", default="monitor", help="dossier où le service de surveillance écrit drift_history.jsonl")
    ap.add_argument("--wait", type=int, default=35, help="attente après chaque phase (≥ intervalle du moniteur)")
    a = ap.parse_args()
    p = load_params(a.params)
    movies = pd.read_parquet(Path(p["paths"]["processed"]) / "movies.parquet").set_index("movie_id")
    ratings = pd.read_parquet(Path(p["paths"]["processed"]) / "ratings.parquet")
    test = ratings[(ratings["split"] == "test") & ratings["movie_id"].map(movies["has_poster"]).eq(1)]
    rng = np.random.default_rng(a.seed)
    rows = test.iloc[rng.permutation(len(test))[: a.phases * a.per_phase]]
    factors = [float(x) for x in a.levels.split(",")][: a.phases]
    root, interim = Path(p["paths"]["raw_posters"]).parent, Path(p["paths"]["interim"])
    timeline = []
    for k, factor in enumerate(factors):
        errs, lat = [], []
        for r in rows.iloc[k * a.per_phase:(k + 1) * a.per_phase].itertuples():
            img = Image.open(poster_path(movies.loc[r.movie_id, "poster_file"], root, interim))
            img = corrupt_image(img, a.kind, factor) if factor > 0 else img.convert("RGB")
            buf = io.BytesIO()
            img.save(buf, "JPEG", quality=90)
            res = requests.post(f"{a.api}/predict", data={"data": json.dumps({"user_id": int(r.user_id), "movie_id": int(r.movie_id)})},
                                files={"poster": ("poster.jpg", buf.getvalue(), "image/jpeg")}, timeout=60).json()
            requests.post(f"{a.api}/feedback", json={"request_id": res["request_id"], "rating": float(r.rating)}, timeout=30)
            errs.append((res["prediction"] - r.rating) ** 2)
            lat.append(res["latency_ms"])
        time.sleep(a.wait)
        hist = Path(a.monitor_dir) / "drift_history.jsonl"
        last = json.loads(hist.read_text(encoding="utf-8").strip().splitlines()[-1]) if hist.exists() else {}
        tests = last.get("tests", {})
        timeline.append({"phase": k, "kind": a.kind, "level": factor, "rmse": float(np.sqrt(np.mean(errs))),
                         "latency_p50_ms": float(np.percentile(lat, 50)),
                         "monitor": {"status": last.get("status"), "alerts": last.get("alerts", []),
                                     "image_mmd2": (tests.get("image_embedding") or {}).get("mmd2"),
                                     "image_p": (tests.get("image_embedding") or {}).get("p_value"),
                                     "text_mmd2": (tests.get("text_embedding") or {}).get("mmd2"),
                                     "window_rmse": (tests.get("performance") or {}).get("rmse"),
                                     "retrain_requested": bool(last.get("retrain_requested"))}})
        print(f"[simulation] phase {k} ({a.kind} {factor:g}) : RMSE {timeline[-1]['rmse']:.3f}, "
              f"latence p50 {timeline[-1]['latency_p50_ms']:.0f} ms", flush=True)
    out = Path("reports/monitoring")
    out.mkdir(parents=True, exist_ok=True)
    (out / "simulation.json").write_text(json.dumps(timeline, indent=2), encoding="utf-8")
    plot(timeline, out / "simulation.png")


def plot(timeline: list[dict], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = [t["phase"] for t in timeline]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
    ax[0].plot(x, [t["monitor"]["image_mmd2"] or 0 for t in timeline], "o-", color="#dc2626", label="MMD² image")
    ax[0].plot(x, [t["monitor"]["text_mmd2"] or 0 for t in timeline], "s--", color="#2563eb", label="MMD² texte")
    for t in timeline:
        if "image_embedding" in t["monitor"]["alerts"]:
            ax[0].axvspan(t["phase"] - 0.5, t["phase"] + 0.5, color="#fecaca", alpha=0.5, lw=0)
    ax[0].set(xlabel="phase (dégradation des affiches ↑)", ylabel="MMD²", title="Dérive des représentations (zones rouges : alerte)")
    ax[0].legend(fontsize=8)
    ax[1].plot(x, [t["rmse"] for t in timeline], "o-", color="#0f172a", label="RMSE de la phase")
    ax[1].set(xlabel="phase", ylabel="RMSE", title="Performance réelle (notes renvoyées)")
    ax2 = ax[1].twiny()
    ax2.set_xlim(ax[1].get_xlim())
    ax2.set_xticks(x, [f"{t['level']:g}" for t in timeline], fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
