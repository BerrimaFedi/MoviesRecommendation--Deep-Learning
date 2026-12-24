"""Étape `explain` : que regarde le modèle final, et ces explications sont-elles fiables ?

  python -m src.explain.explain --model gmu
E.1 Contribution des modalités
  - valeurs de Shapley EXACTES par modalité : le modèle est évalué sur les 2^M combinaisons de modalités
    présentes / masquées (M = 4 → 16 passes), pour chaque note de test et de films froids ;
  - interactions : projection EMAP (Hessel & Lee, 2020) — meilleure approximation ADDITIVE du modèle ;
    si sa RMSE ≈ celle du modèle, le modèle se comporte comme une somme de contributions indépendantes ;
  - répartition selon le type d'exemple (film vu / froid, niveau de note, genre).
E.2 Intra-modalité
  - tabulaire : importance par permutation (groupes genres, langue, année, durée, IMAX) ;
  - texte : occlusion de mots (chaque mot retiré, synopsis ré-encodé par Sentence-BERT) ;
  - image : Grad-CAM sur la dernière couche convolutive de ResNet-50, à travers tout le modèle.
E.3 Évaluation des explications
  - fidélité : courbes de suppression (modalités par |Shapley| décroissant vs ordre aléatoire ; groupes
    tabulaires par importance vs aléatoire ; pixels Grad-CAM vs pixels aléatoires) ;
  - cohérence : les explications d'un modèle aux poids RÉINITIALISÉS doivent différer (sanity check).
Sorties : reports/explain/explain.json, reports/explain/*.png (dont la galerie d'exemples).
"""
from __future__ import annotations

import argparse
import itertools
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from ..common.config import load_dotenv, load_params
from ..common.io import read_json, write_json
from ..evaluation.metrics import rmse
from ..features.extract import poster_path
from ..models.multimodal import MASK_COL, MultimodalRecommender
from ..training.common import Context, device, load_model, predict, run_dir, seed_everything, to_device

META_GROUPS = {"genres": "g_", "langue": "lang_", "année": "release_year", "durée": "runtime", "IMAX": "is_imax"}


# ----------------------------------------------------------------------------- E.1 Shapley par modalité
def subset_predictions(model, data, split, dev) -> tuple[list[tuple[str, ...]], np.ndarray, np.ndarray]:
    mods = model.cfg.modalities
    ds = data.dataset(split)
    dl = data.loader(ds, False, 0)
    subsets = [s for r in range(len(mods) + 1) for s in itertools.combinations(mods, r)]
    preds = np.stack([predict(model, dl, dev, drop=tuple(m for m in mods if m not in s))["pred"] for s in subsets], axis=1)
    return subsets, preds, ds.y


def shapley(subsets: list[tuple[str, ...]], preds: np.ndarray, mods: list[str]) -> np.ndarray:
    """φ_m = Σ_S |S|!(M−|S|−1)!/M! · (f(S ∪ {m}) − f(S)) — exact, par échantillon. Retour (N, M)."""
    M = len(mods)
    idx = {frozenset(s): k for k, s in enumerate(subsets)}
    phi = np.zeros((preds.shape[0], M))
    for j, m in enumerate(mods):
        for s in subsets:
            if m in s:
                continue
            w = math.factorial(len(s)) * math.factorial(M - len(s) - 1) / math.factorial(M)
            phi[:, j] += w * (preds[:, idx[frozenset(s) | {m}]] - preds[:, idx[frozenset(s)]])
    return phi


def deletion_curve(subsets, preds, y, phi, mods, seed=0) -> dict[str, list[float]]:
    """RMSE après retrait de k modalités, dans l'ordre |φ| décroissant vs ordre aléatoire (fidélité)."""
    idx = {frozenset(s): k for k, s in enumerate(subsets)}
    rng = np.random.default_rng(seed)
    out = {"important_first": [], "random": []}
    order_imp = np.argsort(-np.abs(phi), axis=1)
    order_rnd = np.array([rng.permutation(len(mods)) for _ in range(len(y))])
    for name, order in (("important_first", order_imp), ("random", order_rnd)):
        for k in range(len(mods) + 1):
            p = np.array([preds[i, idx[frozenset(mods[j] for j in order[i, k:])]] for i in range(len(y))])
            out[name].append(rmse(y, p))
    return out


# ----------------------------------------------------------------------------- E.1 interactions (EMAP)
def _replace(batch: dict[str, Any], donor: dict[str, Any], perm: np.ndarray, modalities: list[str]) -> dict[str, Any]:
    b = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in batch.items()}
    for m in modalities:
        col = MASK_COL[m]
        if m == "id":
            b["item_idx"] = donor["item_idx"][perm]
        else:
            b[m] = donor[m][perm]
        b["mask"][:, col] = donor["mask"][perm, col]
    return b


@torch.no_grad()
def emap(model, data, dev, n: int = 400, k: int = 40, seed: int = 0) -> dict[str, float]:
    ds = data.dataset("test")
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(ds), size=min(n, len(ds)), replace=False)
    batch = data.collate([ds[int(i)] for i in pick])
    mods = model.cfg.modalities
    model.eval()
    f = lambda b: model.head.clip(model(to_device(b, dev))["score"]).cpu().numpy()  # noqa: E731
    full = f(batch)
    g = {m: np.zeros(len(pick)) for m in mods}
    mu = np.zeros(len(pick))
    for _ in range(k):
        perm = rng.permutation(len(pick))
        for m in mods:                                  # x_i^m fixé, autres modalités tirées ailleurs
            g[m] += f(_replace(batch, batch, perm, [x for x in mods if x != m])) / k
        mu += f(_replace(batch, batch, perm, mods)) / k
    approx = sum(g.values()) - (len(mods) - 1) * mu
    y = batch["rating"].numpy()
    return {"n": int(len(pick)), "rmse_model": rmse(y, full), "rmse_emap": rmse(y, np.clip(approx, 0.5, 5.0)),
            "mean_abs_gap": float(np.mean(np.abs(full - approx)))}


# ----------------------------------------------------------------------------- E.2 tabulaire
def permutation_importance(model, data, dev, names: list[str], repeats: int = 3) -> dict[str, list[float]]:
    ds = data.dataset("test")
    dl = data.loader(ds, False, 0)
    base = rmse(ds.y, predict(model, dl, dev)["pred"])
    out = {}
    for g, prefix in META_GROUPS.items():
        cols = [i for i, n in enumerate(names) if n.startswith(prefix)]
        vals = []
        for r in range(repeats):
            def hook(batch, i, cols=cols, r=r):
                x = batch["meta"].clone()
                perm = torch.from_numpy(np.random.default_rng(r * 977 + i).permutation(len(x)))
                x[:, cols] = x[perm][:, cols]
                batch["meta"] = x
                return batch
            vals.append(rmse(ds.y, predict(model, dl, dev, hook=hook)["pred"]) - base)
        out[g] = [float(np.mean(vals)), float(np.std(vals))]
    return out


def meta_deletion(model, data, dev, names, importance, seed=0) -> dict[str, list[float]]:
    ds = data.dataset("test")
    dl = data.loader(ds, False, 0)
    groups = list(META_GROUPS)
    orders = {"important_first": sorted(groups, key=lambda g: -importance[g][0]),
              "random": list(np.random.default_rng(seed).permutation(groups))}
    out = {}
    for name, order in orders.items():
        curve = []
        for k in range(len(order) + 1):
            cols = [i for i, n in enumerate(names) for g in order[:k] if n.startswith(META_GROUPS[g])]

            def hook(batch, i, cols=cols):
                x = batch["meta"].clone()
                perm = torch.from_numpy(np.random.default_rng(i).permutation(len(x)))
                x[:, cols] = x[perm][:, cols]
                batch["meta"] = x
                return batch
            curve.append(rmse(ds.y, predict(model, dl, dev, hook=hook)["pred"]))
        out[name] = curve
    return out


# ----------------------------------------------------------------------------- E.2 image (Grad-CAM) et texte
class PosterExplainer:
    """ResNet-50 figé + modèle : Grad-CAM de la note prédite par rapport à la couche layer4."""

    def __init__(self, dev):
        from torchvision import transforms as T
        from torchvision.models import ResNet50_Weights, resnet50

        w = ResNet50_Weights.IMAGENET1K_V2
        net = resnet50(weights=w).eval().to(dev)
        self.body = torch.nn.Sequential(*list(net.children())[:-2])
        self.tf = T.Compose([T.Resize(232), T.CenterCrop(224), T.ToTensor(), T.Normalize(w.transforms().mean, w.transforms().std)])
        self.dev = dev

    def features(self, img) -> torch.Tensor:
        with torch.no_grad():
            return self.body(self.tf(img).unsqueeze(0).to(self.dev)).mean(dim=(2, 3))

    def gradcam(self, model, batch, img) -> tuple[np.ndarray, float]:
        x = self.tf(img).unsqueeze(0).to(self.dev)
        a = self.body(x)
        a.retain_grad()
        b = dict(batch)
        b["image"] = a.mean(dim=(2, 3))
        score = model(b)["score"].sum()
        model.zero_grad()
        score.backward()
        alpha = a.grad.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((alpha * a).sum(dim=1)).squeeze(0).detach().cpu().numpy()
        return cam / (cam.max() + 1e-8), float(score.detach())


def occlude(img, cam: np.ndarray, frac: float, random_rng=None):
    """Grise la fraction `frac` des cellules 7×7 les plus importantes (ou aléatoires)."""
    from PIL import Image

    arr = np.asarray(img.convert("RGB").resize((224, 224))).copy()
    cells = cam.ravel()
    k = int(round(frac * len(cells)))
    order = random_rng.permutation(len(cells)) if random_rng is not None else np.argsort(-cells)
    cs = 224 // cam.shape[0]
    for c in order[:k]:
        r, q = divmod(int(c), cam.shape[1])
        arr[r * cs:(r + 1) * cs, q * cs:(q + 1) * cs] = 128
    return Image.fromarray(arr)


def word_importance(model, batch, text: str, model_name: str, dev) -> list[tuple[str, float]]:
    from sentence_transformers import SentenceTransformer

    st = SentenceTransformer(model_name, device=str(dev))
    words = text.split()
    variants = [text] + [" ".join(words[:i] + words[i + 1:]) for i in range(len(words))]
    emb = torch.from_numpy(st.encode(variants, normalize_embeddings=True, show_progress_bar=False)).to(dev)
    b = {k: (v.repeat(len(variants), *[1] * (v.dim() - 1)) if torch.is_tensor(v) and v.dim() > 0 and k != "hist_items"
             else v) for k, v in batch.items()}
    b["hist_items"] = batch["hist_items"]
    b["text"] = emb
    with torch.no_grad():
        s = model(b)["score"].cpu().numpy()
    return [(w, float(s[0] - s[i + 1])) for i, w in enumerate(words)]   # > 0 : le mot fait monter la note


def gallery(params, model, data, dev, n_each: int = 4) -> list[dict[str, Any]]:
    """Exemples bien et mal prédits (toutes modalités présentes) avec explications côte à côte."""
    from PIL import Image

    movies = pd.read_parquet(Path(params["paths"]["processed"]) / "movies.parquet").set_index("movie_id")
    ds = data.dataset("test")
    pr = predict(model, data.loader(ds, False, 0), dev)["pred"]
    full = data.store.mask[ds.item_rows].all(axis=1)
    err = np.abs(pr - ds.y)
    cand = np.flatnonzero(full)
    good = cand[np.argsort(err[cand])][:200]
    bad = cand[np.argsort(-err[cand])][:200]
    rng = np.random.default_rng(0)
    picks = [("bien prédit", int(i)) for i in rng.choice(good, n_each, replace=False)] + \
            [("mal prédit", int(i)) for i in bad[:n_each]]
    pe = PosterExplainer(dev)
    out_dir = Path(params["paths"]["reports"]) / "explain"
    out_dir.mkdir(parents=True, exist_ok=True)
    root, interim = Path(params["paths"]["raw_posters"]).parent, Path(params["paths"]["interim"])
    items = []
    mods = model.cfg.modalities
    for kind, i in picks:
        row = ds.rows.iloc[i]
        mv = movies.loc[int(row["movie_id"])]
        batch = to_device(data.collate([ds[i]]), dev)
        img = Image.open(poster_path(mv["poster_file"], root, interim)).convert("RGB")
        model.eval()
        cam, score = pe.gradcam(model, batch, img)
        fig_path = out_dir / f"gallery_{len(items)}.png"
        _overlay(img, cam, fig_path, f"{mv['title']} — réel {row['rating']:.1f} / prédit {np.clip(score, .5, 5):.2f}")
        words = word_importance(model, batch, mv["overview"], params["features"]["pretrained"]["text_model"], dev)
        with torch.no_grad():
            sub = {s: float(model.head.clip(model(batch, drop=tuple(m for m in mods if m not in s))["score"]))
                   for r in range(len(mods) + 1) for s in itertools.combinations(mods, r)}
        phi = shapley(list(sub), np.array([list(sub.values())]), mods)[0]
        items.append({"kind": kind, "title": str(mv["title"]), "year": int(mv["release_year"]) if pd.notna(mv["release_year"]) else None,
                      "genres": list(mv["genres_unified"]), "true": float(row["rating"]), "pred": float(pr[i]),
                      "shapley": dict(zip(mods, phi.round(3).tolist())), "image": fig_path.name,
                      "top_up": sorted(words, key=lambda t: -t[1])[:5], "top_down": sorted(words, key=lambda t: t[1])[:5]})
    return items


def _overlay(img, cam, path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    base = img.resize((224, 224))
    heat = np.asarray(Image.fromarray((cam * 255).astype(np.uint8)).resize((224, 224), Image.BILINEAR)) / 255
    fig, axes = plt.subplots(1, 2, figsize=(4.4, 3.1), dpi=110)
    axes[0].imshow(base)
    axes[1].imshow(base)
    axes[1].imshow(heat, cmap="jet", alpha=0.45)
    for ax in axes:
        ax.axis("off")
    fig.suptitle(title[:70], fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def gradcam_fidelity_and_sanity(params, model, data, dev, n: int = 40) -> dict[str, Any]:
    """Suppression des zones Grad-CAM vs zones aléatoires ; corrélation CAM modèle entraîné vs réinitialisé."""
    from PIL import Image
    from scipy.stats import spearmanr

    movies = pd.read_parquet(Path(params["paths"]["processed"]) / "movies.parquet").set_index("movie_id")
    ds = data.dataset("test")
    rng = np.random.default_rng(1)
    cand = np.flatnonzero(data.store.mask[ds.item_rows, 1])
    picks = rng.choice(cand, size=min(n, len(cand)), replace=False)
    pe = PosterExplainer(dev)
    root, interim = Path(params["paths"]["raw_posters"]).parent, Path(params["paths"]["interim"])
    seed_everything(123)
    rand_model = MultimodalRecommender(model.cfg).to(dev).eval()    # même architecture, poids aléatoires
    fracs = [0.0, 0.1, 0.2, 0.4, 0.6]
    drop_imp = {f: [] for f in fracs}
    drop_rnd = {f: [] for f in fracs}
    corr = []
    for i in picks:
        batch = to_device(data.collate([ds[int(i)]]), dev)
        mv = movies.loc[int(ds.rows.iloc[int(i)]["movie_id"])]
        img = Image.open(poster_path(mv["poster_file"], root, interim)).convert("RGB")
        model.eval()
        cam, s0 = pe.gradcam(model, batch, img)
        cam_r, _ = pe.gradcam(rand_model, batch, img)
        corr.append(spearmanr(cam.ravel(), cam_r.ravel()).statistic)
        for f in fracs:
            for store, rr in ((drop_imp, None), (drop_rnd, np.random.default_rng(int(i)))):
                b = dict(batch)
                b["image"] = pe.features(occlude(img, cam, f, rr))
                with torch.no_grad():
                    store[f].append(abs(float(model(b)["score"]) - s0))
    return {"n_images": int(len(picks)), "fractions": fracs,
            "mean_abs_change_important": [float(np.mean(drop_imp[f])) for f in fracs],
            "mean_abs_change_random": [float(np.mean(drop_rnd[f])) for f in fracs],
            "sanity_spearman_trained_vs_random": [float(np.nanmean(corr)), float(np.nanstd(corr))]}


# ----------------------------------------------------------------------------- orchestration
def run(params: dict[str, Any], model_name: str, log=print) -> dict[str, Any]:
    seed = int(params["final"]["seed"])
    dev = device()
    data = Context(params)
    model = load_model(run_dir(params, model_name, seed) / "model.pt", dev)
    mods = model.cfg.modalities
    names = read_json(Path(params["paths"]["features"]) / "features.json")["meta_names"]
    movies = pd.read_parquet(Path(params["paths"]["processed"]) / "movies.parquet").set_index("movie_id")
    res: dict[str, Any] = {"model": model_name, "seed": seed, "modalities": mods, "shapley": {}}
    for split in ("test", "cold_item_test"):
        subsets, preds, y = subset_predictions(model, data, split, dev)
        phi = shapley(subsets, preds, mods)
        ds = data.dataset(split)
        genres = movies.reindex(ds.rows["movie_id"])["genres_unified"]
        by_level = {lvl: np.abs(phi[(y >= lo) & (y <= hi)]).mean(axis=0).round(4).tolist()
                    for lvl, (lo, hi) in {"notes 0,5–2": (0.5, 2), "notes 2,5–3,5": (2.5, 3.5), "notes 4–5": (4, 5)}.items()}
        by_genre = {}
        for g in ("Drama", "Comedy", "Action", "Horror", "Animation", "Documentary"):
            mk = genres.map(lambda L, g=g: g in list(L) if isinstance(L, (list, np.ndarray)) else False).to_numpy()
            if mk.sum() >= 30:
                by_genre[g] = np.abs(phi[mk]).mean(axis=0).round(4).tolist()
        res["shapley"][split] = {"mean_abs": dict(zip(mods, np.abs(phi).mean(axis=0).round(4).tolist())),
                                 "mean_signed": dict(zip(mods, phi.mean(axis=0).round(4).tolist())),
                                 "share": dict(zip(mods, (np.abs(phi).mean(axis=0) / np.abs(phi).mean(axis=0).sum()).round(4).tolist())),
                                 "by_rating_level": by_level, "by_genre": by_genre,
                                 "deletion": deletion_curve(subsets, preds, y, phi, mods),
                                 "rmse_full": rmse(y, preds[:, -1]), "rmse_none": rmse(y, preds[:, 0])}
        log(f"[explain] Shapley {split} : {res['shapley'][split]['share']}")
        if split == "test":
            seed_everything(123)
            rnd = MultimodalRecommender(model.cfg).to(dev).eval()
            s_r, p_r, _ = subset_predictions(rnd, data, split, dev)
            phi_r = shapley(s_r, p_r, mods)
            from scipy.stats import spearmanr
            res["shapley"]["sanity_random_weights"] = {
                "mean_abs_random": dict(zip(mods, np.abs(phi_r).mean(axis=0).round(4).tolist())),
                "spearman_per_sample_phi": float(np.nanmean([spearmanr(a, b).statistic for a, b in zip(phi[:2000], phi_r[:2000])]))}
    res["emap"] = emap(model, data, dev)
    log(f"[explain] EMAP : {res['emap']}")
    if "meta" in mods:
        imp = permutation_importance(model, data, dev, names)
        res["meta_permutation_importance"] = imp
        res["meta_deletion"] = meta_deletion(model, data, dev, names, imp)
    if "image" in mods and params["features"]["backend"] == "pretrained":
        res["gradcam"] = gradcam_fidelity_and_sanity(params, model, data, dev)
        log(f"[explain] Grad-CAM : {res['gradcam']}")
    if {"image", "text"} <= set(mods) and params["features"]["backend"] == "pretrained":
        res["gallery"] = gallery(params, model, data, dev)
    return res


def plots(res: dict[str, Any], out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out.mkdir(parents=True, exist_ok=True)
    mods = res["modalities"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4), dpi=110)
    for ax, split, t in zip(axes[:2], ("test", "cold_item_test"), ("test", "films froids")):
        v = res["shapley"][split]["mean_abs"]
        ax.bar(mods, [v[m] for m in mods], color="#7b96e0")
        ax.set_title(f"|Shapley| moyen par modalité — {t}", fontsize=8)
        ax.grid(axis="y", alpha=0.25)
    d = res["shapley"]["test"]["deletion"]
    axes[2].plot(range(len(d["important_first"])), d["important_first"], "o-", color="#d9480f", label="|φ| décroissant")
    axes[2].plot(range(len(d["random"])), d["random"], "s--", color="#868e96", label="ordre aléatoire")
    axes[2].set_xlabel("modalités retirées", fontsize=8)
    axes[2].set_ylabel("RMSE test", fontsize=8)
    axes[2].set_title("Fidélité : courbe de suppression (modalités)", fontsize=8)
    axes[2].legend(fontsize=7, frameon=False)
    axes[2].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "shapley.png")
    plt.close(fig)
    panels = [k for k in ("meta_permutation_importance", "meta_deletion", "gradcam") if k in res]
    if panels:
        fig, axes = plt.subplots(1, len(panels), figsize=(4.4 * len(panels), 3.3), dpi=110)
        axes = np.atleast_1d(axes)
        for ax, k in zip(axes, panels):
            if k == "meta_permutation_importance":
                imp = res[k]
                ax.barh(list(imp), [v[0] for v in imp.values()], xerr=[v[1] for v in imp.values()], color="#f08c00")
                ax.set_title("Métadonnées : importance par permutation (Δ RMSE)", fontsize=8)
            elif k == "meta_deletion":
                for name, st in (("important_first", "o-"), ("random", "s--")):
                    ax.plot(res[k][name], st, label="importance décroissante" if name == "important_first" else "aléatoire")
                ax.set_title("Fidélité : suppression des groupes tabulaires", fontsize=8)
                ax.set_xlabel("groupes permutés", fontsize=7)
                ax.legend(fontsize=7, frameon=False)
            else:
                g = res[k]
                ax.plot(g["fractions"], g["mean_abs_change_important"], "o-", color="#d9480f", label="zones Grad-CAM")
                ax.plot(g["fractions"], g["mean_abs_change_random"], "s--", color="#868e96", label="zones aléatoires")
                ax.set_title("Fidélité : occultation de l'affiche (|Δ note|)", fontsize=8)
                ax.set_xlabel("fraction de l'affiche grisée", fontsize=7)
                ax.legend(fontsize=7, frameon=False)
            ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(out / "intra_modalite.png")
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
    out = Path(params["paths"]["reports"]) / "explain"
    write_json(out / "explain.json", res)
    plots(res, out)
    print(f"[explain] -> {out}")


if __name__ == "__main__":
    main()
