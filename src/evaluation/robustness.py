"""Étape `robustness` : comportement du modèle final en conditions dégradées (Tâche 5, partie D).

  python -m src.evaluation.robustness --model gmu
1. Modalités manquantes à l'inférence : taux d'absence 0 / 25 / 50 / 100 % par modalité, comparé aux
   modèles unimodaux (dont la seule modalité disparaît).
2. Corruptions d'intensité croissante : image (flou, JPEG, occlusion, assombrissement) et texte (fautes,
   troncature) via les représentations recalculées (corrupted.npz) ; tabulaire : valeurs aberrantes sur
   l'année et la durée, genres bruités.
3. Incohérence entre modalités : une modalité est prise dans un AUTRE film ; on mesure l'erreur et la
   modalité que le modèle « suit » (prédiction plus proche du film d'origine ou du film donneur).
4. Décalage de distribution : erreur par sous-groupe (période de sortie, langue, utilisateur connu ou non,
   popularité du film), et films froids.
Tous les résultats sont moyennés sur les graines du modèle final. Sorties : reports/robustness.json + courbes.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from ..common.config import load_dotenv, load_params
from ..common.io import read_json, write_json
from ..models.multimodal import MASK_COL
from ..training.common import Context, device, load_model, predict, run_dir
from .metrics import rmse

RATES = [0.0, 0.25, 0.5, 1.0]


def mask_hook(modality: str, rate: float, seed: int):
    col = MASK_COL[modality]

    def hook(batch, i):
        g = torch.Generator().manual_seed(seed * 1000 + i)
        drop = torch.rand(len(batch["rating"]), generator=g) < rate
        batch["mask"][drop, col] = 0
        if modality != "id":
            batch[modality][drop] = 0
        else:
            batch["item_idx"][drop] = 0
        return batch
    return hook


def feature_hook(modality: str, corrupted: np.ndarray, lookup: np.ndarray):
    def hook(batch, i):
        k = lookup[batch["item_row"].numpy()]
        ok = (k >= 0) & (batch["mask"][:, MASK_COL[modality]].numpy() > 0)
        if ok.any():
            batch[modality][torch.from_numpy(ok)] = torch.from_numpy(corrupted[k[ok]])
        return batch
    return hook


def meta_hook(kind: str, level: float, noise_cols: list[int], genre_cols: list[int], seed: int):
    def hook(batch, i):
        g = np.random.default_rng(seed * 1000 + i)
        x = batch["meta"].numpy().copy()
        if kind == "outliers":                       # année / durée standardisées très décalées
            x[:, noise_cols] += g.normal(0, level, (len(x), len(noise_cols))).astype(np.float32)
        else:                                        # genres : chaque indicateur basculé avec proba level
            flip = g.random((len(x), len(genre_cols))) < level
            x[:, genre_cols] = np.where(flip, 1 - x[:, genre_cols], x[:, genre_cols])
        batch["meta"] = torch.from_numpy(x)
        return batch
    return hook


def swap_hook(modality: str, seed: int, donors: dict[int, np.ndarray]):
    """Remplace `modality` de chaque échantillon par celle d'un autre échantillon du lot (incohérence)."""
    def hook(batch, i):
        n = len(batch["rating"])
        perm = np.random.default_rng(seed * 1000 + i).permutation(n)
        donors[i] = perm
        col = MASK_COL[modality]
        if modality == "id":
            batch["item_idx"] = batch["item_idx"][perm]
        else:
            batch[modality] = batch[modality][perm]
        batch["mask"][:, col] = batch["mask"][perm, col]
        return batch
    return hook


def full_swap_hook(donors: dict[int, np.ndarray]):
    """Tout le contenu du film vient du donneur (référence « le modèle suit le donneur »)."""
    def hook(batch, i):
        perm = donors[i]
        for m in ("text", "image", "meta"):
            batch[m] = batch[m][perm]
        batch["item_idx"] = batch["item_idx"][perm]
        batch["mask"] = batch["mask"][perm]
        return batch
    return hook


def run(params: dict[str, Any], model: str, log=print) -> dict[str, Any]:
    seeds = [int(s) for s in params["train"]["seeds"]]
    data = Context(params)
    dev = device()
    mods = list(params["models"][model]["modalities"])
    unimodal = [m for m in ("text", "image", "meta", "id") if m in params["train"]["models"]]
    splits = {s: data.dataset(s) for s in ("test", "cold_item_test")}
    loaders = {s: data.loader(ds, False, 0) for s, ds in splits.items()}
    res: dict[str, Any] = {"model": model, "seeds": seeds, "missing": {}, "corruption": {}, "incoherence": {},
                           "subgroups": {}}

    def score(mdl, split, hook=None) -> float:
        return rmse(splits[split].y, predict(mdl, loaders[split], dev, hook=hook)["pred"])

    models = {s: load_model(run_dir(params, model, s) / "model.pt", dev) for s in seeds}
    # 1. modalités manquantes ------------------------------------------------------------------------------
    for split in splits:
        res["missing"][split] = {}
        for m in mods:
            curve = {r: [score(models[s], split, mask_hook(m, r, s)) for s in seeds] for r in RATES}
            uni = {}
            if m in unimodal:
                um = {s: load_model(run_dir(params, m, s) / "model.pt", dev) for s in seeds}
                uni = {r: [score(um[s], split, mask_hook(m, r, s)) for s in seeds] for r in RATES}
            res["missing"][split][m] = {"final": {str(r): [float(np.mean(v)), float(np.std(v))] for r, v in curve.items()},
                                        "unimodal": {str(r): [float(np.mean(v)), float(np.std(v))] for r, v in uni.items()}}
            log(f"[robustesse] absence {m} ({split}) : " + ", ".join(f"{r:.0%}={np.mean(v):.4f}" for r, v in curve.items()))
    # 2. corruptions ----------------------------------------------------------------------------------------------
    from ..features.corrupt import corrupted_dir
    cz = np.load(corrupted_dir(params) / "corrupted.npz")
    row_of = data.store.row_of()
    lookup = np.full(len(data.store.movie_id), -1, dtype=np.int64)
    for k, mid in enumerate(cz["movie_id"]):
        lookup[row_of[int(mid)]] = k
    names = read_json(Path(params["paths"]["features"]) / "features.json")["meta_names"]
    noise_cols = [i for i, n in enumerate(names) if n.endswith("_z")]
    genre_cols = [i for i, n in enumerate(names) if n.startswith("g_")]
    for split in splits:
        res["corruption"][split] = {}
        base = [score(models[s], split) for s in seeds]
        for key in cz.files:
            if key == "movie_id":
                continue
            modality, kind, lvl = key.split("__")
            if modality not in mods:
                continue
            v = [score(models[s], split, feature_hook(modality, cz[key], lookup)) for s in seeds]
            res["corruption"][split].setdefault(f"{modality}/{kind}", {"0": [float(np.mean(base)), float(np.std(base))]})[lvl] = \
                [float(np.mean(v)), float(np.std(v))]
        if "meta" in mods:
            for kind, levels in (("outliers", [1.0, 3.0, 6.0]), ("genres", [0.1, 0.3, 0.5])):
                d = {"0": [float(np.mean(base)), float(np.std(base))]}
                for lvl in levels:
                    v = [score(models[s], split, meta_hook(kind, lvl, noise_cols, genre_cols, s)) for s in seeds]
                    d[str(lvl)] = [float(np.mean(v)), float(np.std(v))]
                res["corruption"][split][f"meta/{kind}"] = d
        log(f"[robustesse] corruptions ({split}) : {len(res['corruption'][split])} familles")
    # 3. incohérence entre modalités ------------------------------------------------------------------------------
    split = "test"
    y = splits[split].y
    for m in mods:
        follow, err = [], []
        for s in seeds:
            donors: dict[int, np.ndarray] = {}
            p_swap = predict(models[s], loaders[split], dev, hook=swap_hook(m, s, donors))["pred"]
            p_orig = predict(models[s], loaders[split], dev)["pred"]
            p_donor = predict(models[s], loaders[split], dev, hook=full_swap_hook(donors))["pred"]
            changed = np.abs(p_orig - p_donor) > 0.05            # seuls les cas où les deux films diffèrent
            follow.append(float(np.mean(np.abs(p_swap - p_donor)[changed] < np.abs(p_swap - p_orig)[changed])))
            err.append(rmse(y, p_swap))
        res["incoherence"][m] = {"rmse": [float(np.mean(err)), float(np.std(err))],
                                 "share_following_donor": [float(np.mean(follow)), float(np.std(follow))]}
        log(f"[robustesse] incohérence {m} : suit le donneur dans {np.mean(follow):.0%} des cas")
    # 4. sous-groupes (décalage de distribution) ------------------------------------------------------------------
    movies = pd.read_parquet(Path(params["paths"]["processed"]) / "movies.parquet").set_index("movie_id")
    train = data.ratings[data.ratings["split"] == "train"]
    pop = train.groupby("movie_id").size()
    for split in splits:
        ds = splits[split]
        p = np.mean([predict(models[s], loaders[split], dev)["pred"] for s in seeds], axis=0)
        rows = ds.rows.assign(pred=p, err2=(p - ds.y) ** 2)
        mv = movies.reindex(rows["movie_id"])
        year = mv["release_year"].astype("float").to_numpy()
        groups = {
            "sortie < 1980": year < 1980, "sortie 1980–1999": (year >= 1980) & (year < 2000), "sortie ≥ 2000": year >= 2000,
            "langue anglaise": (mv["original_language"] == "en").to_numpy(),
            "autre langue": (mv["original_language"] != "en").to_numpy(),
            "utilisateur vu en train": rows["user_id"].isin(set(train["user_id"])).to_numpy(),
            "utilisateur nouveau": ~rows["user_id"].isin(set(train["user_id"])).to_numpy(),
            "film peu noté (≤ 5 notes train)": rows["movie_id"].map(pop).fillna(0).to_numpy() <= 5,
            "film très noté (> 50 notes train)": rows["movie_id"].map(pop).fillna(0).to_numpy() > 50,
        }
        res["subgroups"][split] = {g: {"n": int(mk.sum()), "rmse": float(np.sqrt(rows.loc[mk, "err2"].mean())) if mk.any() else None}
                                   for g, mk in groups.items()}
    return res


def plots(res: dict[str, Any], out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out.mkdir(parents=True, exist_ok=True)
    for split, title in (("test", "test"), ("cold_item_test", "films froids")):
        miss = res["missing"][split]
        fig, axes = plt.subplots(1, len(miss), figsize=(3.2 * len(miss), 3), dpi=110, sharey=True)
        for ax, (m, d) in zip(np.atleast_1d(axes), miss.items()):
            xs = [float(r) * 100 for r in d["final"]]
            ax.errorbar(xs, [v[0] for v in d["final"].values()], yerr=[v[1] for v in d["final"].values()], marker="o",
                        color="#2b8a3e", label="modèle final", capsize=2)
            if d["unimodal"]:
                ax.errorbar(xs, [v[0] for v in d["unimodal"].values()], yerr=[v[1] for v in d["unimodal"].values()],
                            marker="s", color="#7b96e0", label=f"unimodal {m}", capsize=2)
            ax.set_title(f"absence de « {m} »", fontsize=8)
            ax.set_xlabel("% d'échantillons sans la modalité", fontsize=7)
            ax.grid(alpha=0.25)
            ax.legend(fontsize=6, frameon=False)
        np.atleast_1d(axes)[0].set_ylabel(f"RMSE {title}", fontsize=8)
        fig.tight_layout()
        fig.savefig(out / f"robust_missing_{split}.png")
        plt.close(fig)
    corr = res["corruption"]["test"]
    fig, axes = plt.subplots(2, (len(corr) + 1) // 2, figsize=(13, 5.2), dpi=110)
    for ax, (name, d) in zip(axes.ravel(), corr.items()):
        ax.errorbar(range(len(d)), [v[0] for v in d.values()], yerr=[v[1] for v in d.values()], marker="o",
                    color="#d9480f", capsize=2)
        ax.set_xticks(range(len(d)), list(d), fontsize=7)
        ax.set_title(name, fontsize=8)
        ax.grid(alpha=0.25)
    for ax in axes.ravel()[len(corr):]:
        ax.axis("off")
    fig.supylabel("RMSE test", fontsize=8)
    fig.supxlabel("intensité de la dégradation (0 = aucune)", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "robust_corruptions.png")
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
    write_json(rep / "robustness.json", res)
    plots(res, rep / "plots")
    print(f"[robustesse] -> {rep / 'robustness.json'}")


if __name__ == "__main__":
    main()
