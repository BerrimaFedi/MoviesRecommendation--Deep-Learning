"""Simule un flux de production avec une DÉRIVE PROGRESSIVE sur l'image (affiches de plus en plus sombres).

  python -m src.monitoring.simulate --api http://localhost:8000 --phases 7 --per-phase 120
Chaque requête : un utilisateur et un film de l'ensemble de test, avec l'affiche du film assombrie d'un facteur
qui décroît de phase en phase (1,0 → 0,2), puis la vraie note est renvoyée sur /feedback (étiquettes simulées).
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
    ap.add_argument("--factors", default="1.0,1.0,0.8,0.6,0.45,0.3,0.2")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    p = load_params(a.params)
    movies = pd.read_parquet(Path(p["paths"]["processed"]) / "movies.parquet").set_index("movie_id")
    ratings = pd.read_parquet(Path(p["paths"]["processed"]) / "ratings.parquet")
    test = ratings[(ratings["split"] == "test") & ratings["movie_id"].map(movies["has_poster"]).eq(1)]
    rng = np.random.default_rng(a.seed)
    rows = test.iloc[rng.permutation(len(test))[: a.phases * a.per_phase]]
    factors = [float(x) for x in a.factors.split(",")][: a.phases]
    root, interim = Path(p["paths"]["raw_posters"]).parent, Path(p["paths"]["interim"])
    timeline = []
    for k, factor in enumerate(factors):
        errs, lat = [], []
        for r in rows.iloc[k * a.per_phase:(k + 1) * a.per_phase].itertuples():
            img = Image.open(poster_path(movies.loc[r.movie_id, "poster_file"], root, interim))
            img = corrupt_image(img, "dark", factor) if factor < 1 else img.convert("RGB")
            buf = io.BytesIO()
            img.save(buf, "JPEG", quality=90)
            res = requests.post(f"{a.api}/predict", data={"data": json.dumps({"user_id": int(r.user_id), "movie_id": int(r.movie_id)})},
                                files={"poster": ("poster.jpg", buf.getvalue(), "image/jpeg")}, timeout=60).json()
            requests.post(f"{a.api}/feedback", json={"request_id": res["request_id"], "rating": float(r.rating)}, timeout=30)
            errs.append((res["prediction"] - r.rating) ** 2)
            lat.append(res["latency_ms"])
        timeline.append({"phase": k, "brightness_factor": factor, "rmse": float(np.sqrt(np.mean(errs))),
                         "latency_p50_ms": float(np.percentile(lat, 50))})
        print(f"[simulation] phase {k} (luminosité × {factor}) : RMSE {timeline[-1]['rmse']:.3f}, "
              f"latence p50 {timeline[-1]['latency_p50_ms']:.0f} ms", flush=True)
        time.sleep(1)
    Path("monitor").mkdir(exist_ok=True)
    Path("monitor/simulation.json").write_text(json.dumps(timeline, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
