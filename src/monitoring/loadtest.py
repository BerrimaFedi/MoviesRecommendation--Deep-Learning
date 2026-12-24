"""Mesure de performance de l'API sous charge légère : latence p50 / p95 / p99 et débit.

  python -m src.monitoring.loadtest --api http://localhost:8000 --requests 400 --concurrency 4
Scénarios : film du catalogue (le plus fréquent), nouveau film avec métadonnées seules, nouveau film avec synopsis
(encodage Sentence-BERT à la volée). Sortie : reports/loadtest.json.
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests

SCENARIOS = {
    "catalogue": lambda i: {"user_id": 1 + i % 600, "movie_id": [1, 2, 50, 296, 318, 356, 593, 2571][i % 8]},
    "nouveau_film_meta": lambda i: {"genres": ["Comedy", "Drama"], "year": 2025, "runtime_min": 105},
    "nouveau_film_texte": lambda i: {"user_id": 5, "overview": "A retired astronaut returns to space to rescue her former crew "
                                     "from a failing station orbiting a distant moon.", "genres": ["Science Fiction"]},
}


def run(api: str, n: int, conc: int) -> dict:
    res = {}
    for name, make in SCENARIOS.items():
        def call(i, make=make):
            t0 = time.perf_counter()
            r = requests.post(f"{api}/predict", data={"data": json.dumps(make(i))}, timeout=60)
            return (time.perf_counter() - t0) * 1000, r.status_code
        call(0)                                                   # échauffement
        t0 = time.perf_counter()
        with ThreadPoolExecutor(conc) as ex:
            out = list(ex.map(call, range(n)))
        dur = time.perf_counter() - t0
        lat = np.array([x[0] for x in out])
        res[name] = {"requests": n, "concurrency": conc, "errors": int(sum(x[1] != 200 for x in out)),
                     "p50_ms": float(np.percentile(lat, 50)), "p95_ms": float(np.percentile(lat, 95)),
                     "p99_ms": float(np.percentile(lat, 99)), "throughput_rps": n / dur}
        print(f"[charge] {name} : p50 {res[name]['p50_ms']:.0f} ms, p95 {res[name]['p95_ms']:.0f} ms, "
              f"{res[name]['throughput_rps']:.1f} req/s, erreurs {res[name]['errors']}")
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--api", default="http://localhost:8000")
    ap.add_argument("--requests", type=int, default=400)
    ap.add_argument("--concurrency", type=int, default=4)
    a = ap.parse_args()
    res = run(a.api, a.requests, a.concurrency)
    Path("reports").mkdir(exist_ok=True)
    Path("reports/loadtest.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
