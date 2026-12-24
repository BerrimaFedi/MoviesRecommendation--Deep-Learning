"""Étape `compare` : tableau « unimodal vs fusion simple vs fusion retenue » et analyse.

- moyenne ± écart-type sur les graines (test et films froids), paramètres, temps par époque ;
- baseline de popularité (classement par nombre de notes d'entraînement) ;
- significativité : différence de RMSE par graine + bootstrap apparié (2 000 tirages) sur les prédictions
  moyennées sur les graines, intervalle de confiance à 95 % ;
- masquage d'une modalité au test (fusions) et contributions moyennes de la porte ;
- courbes d'apprentissage (train / validation par époque).

Sorties : reports/metrics.json (métriques DVC), reports/results.{json,md}, reports/plots/*.png|csv
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..common.io import read_json, write_json, write_text
from ..common.stage import StageContext, main_for
from ..evaluation.metrics import evaluate, rmse
from .common import eval_dir, run_dir

LABEL = {"bias": "Biais (μ + b_u + b_i)", "text": "Unimodal — texte", "image": "Unimodal — image",
         "meta": "Unimodal — métadonnées", "id": "Collaboratif — identifiant", "concat": "Fusion simple — concaténation",
         "late": "Fusion simple — tardive", "gmu": "Fusion retenue — GMU masquée"}
MOD_FR = {"text": "texte", "image": "image", "meta": "méta", "id": "identifiant"}


def _ms(values: list[float]) -> tuple[float, float]:
    a = np.array([v for v in values if v is not None and v == v], dtype=float)
    return (float(a.mean()), float(a.std(ddof=1)) if len(a) > 1 else 0.0) if len(a) else (float("nan"), 0.0)


def bootstrap_diff(y: np.ndarray, pa: np.ndarray, pb: np.ndarray, n: int = 2000, seed: int = 0) -> dict[str, float]:
    """RMSE(a) − RMSE(b) sur des tirages appariés des mêmes lignes (négatif = a meilleur)."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), size=(n, len(y)))
    ea, eb = (pa - y) ** 2, (pb - y) ** 2
    d = np.sqrt(ea[idx].mean(axis=1)) - np.sqrt(eb[idx].mean(axis=1))
    return {"diff": float(rmse(y, pa) - rmse(y, pb)), "ci_low": float(np.percentile(d, 2.5)),
            "ci_high": float(np.percentile(d, 97.5)), "p_a_not_better": float((d >= 0).mean())}


def bootstrap_ci(y: np.ndarray, p: np.ndarray, n: int = 2000, seed: int = 0) -> list[float]:
    """IC 95 % de la RMSE par bootstrap sur les lignes de test."""
    rng = np.random.default_rng(seed)
    e = (p - y) ** 2
    idx = rng.integers(0, len(y), size=(n, len(y)))
    r = np.sqrt(e[idx].mean(axis=1))
    return [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))]


def wilcoxon_users(users: np.ndarray, y: np.ndarray, pa: np.ndarray, pb: np.ndarray) -> dict[str, float]:
    """Wilcoxon apparié sur la RMSE par utilisateur (a vs b) : unités indépendantes = utilisateurs."""
    from scipy.stats import wilcoxon

    df = pd.DataFrame({"u": users, "ea": (pa - y) ** 2, "eb": (pb - y) ** 2}).groupby("u").mean()
    d = np.sqrt(df["ea"]) - np.sqrt(df["eb"])
    d = d[d != 0]
    if len(d) < 10:
        return {"n_users": int(len(d)), "p": float("nan")}
    return {"n_users": int(len(d)), "p": float(wilcoxon(d).pvalue), "share_a_better": float((d < 0).mean())}


def wilcoxon_seeds(diffs: list[float]) -> float:
    """Wilcoxon sur les différences par graine (n = 5 : p minimal exact = 0,0625 en bilatéral)."""
    from scipy.stats import wilcoxon

    d = [x for x in diffs if x != 0]
    return float(wilcoxon(d).pvalue) if len(d) >= 2 else float("nan")


def popularity(ratings: pd.DataFrame, thr: float) -> dict[str, Any]:
    counts = ratings[ratings["split"] == "train"].groupby("movie_id").size()
    out = {}
    for split in ("test", "cold_item_test"):
        r = ratings[ratings["split"] == split]
        score = r["movie_id"].map(counts).fillna(0).to_numpy(float)
        m = evaluate(r["user_id"].to_numpy(), r["rating"].to_numpy(), score, thr)
        out[split] = {k: m[k] for k in ("ndcg@5", "ndcg@10", "recall@5", "recall@10")}
    return out


def plots(params: dict[str, Any], models: list[str], seeds: list[int], summary: dict, plot_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    fig, axes = plt.subplots(2, (len(models) + 1) // 2, figsize=(13, 5.2), dpi=110, sharey=True)
    for ax, m in zip(axes.ravel(), models):
        for s in seeds:
            f = run_dir(params, m, s) / "history.csv"
            if not f.exists():
                continue
            h = pd.read_csv(f)
            rows += [{"model": m, "seed": s, **r} for r in h[["epoch", "train_rmse", "val_rmse"]].to_dict("records")]
            ax.plot(h["epoch"], h["train_rmse"], color="#7b96e0", lw=1, alpha=0.8, label="train" if s == seeds[0] else None)
            ax.plot(h["epoch"], h["val_rmse"], color="#d9480f", lw=1.2, alpha=0.8, label="validation" if s == seeds[0] else None)
        ax.set_title(LABEL[m], fontsize=8)
        ax.grid(alpha=0.25)
    for ax in axes.ravel()[len(models):]:
        ax.axis("off")
    axes.ravel()[0].legend(fontsize=7, frameon=False)
    fig.supxlabel("époque", fontsize=8)
    fig.supylabel("RMSE", fontsize=8)
    fig.tight_layout()
    fig.savefig(plot_dir / "learning_curves.png")
    plt.close(fig)
    pd.DataFrame(rows).to_csv(plot_dir / "learning_curves.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), dpi=110)
    for ax, split, title in zip(axes, ("test", "cold_item_test"), ("Test (films vus)", "Films froids")):
        means = [summary[m][split]["rmse"][0] for m in models]
        stds = [summary[m][split]["rmse"][1] for m in models]
        colors = ["#bbb" if m == "bias" else "#7b96e0" if m in ("text", "image", "meta", "id") else
                  "#f08c00" if m in ("concat", "late") else "#2b8a3e" for m in models]
        ax.bar(range(len(models)), means, yerr=stds, color=colors, capsize=3)
        ax.set_xticks(range(len(models)), [m for m in models], fontsize=8)
        lo = np.nanmin(means)
        ax.set_ylim(lo * 0.95, np.nanmax(means) * 1.02)
        ax.set_title(f"{title} — RMSE (moyenne ± écart-type, {len(seeds)} graines)", fontsize=8)
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(plot_dir / "results_rmse.png")
    plt.close(fig)


def compare(params: dict[str, Any]) -> dict[str, Any]:
    tp = params["train"]
    models, seeds, thr = list(tp["models"]), [int(s) for s in tp["seeds"]], tp["relevance_threshold"]
    runs = {m: {s: read_json(Path(params["paths"]["reports"]) / "metrics" / f"{m}_s{s}.json") for s in seeds}
            for m in models}
    summary: dict[str, Any] = {}
    for m in models:
        rs = list(runs[m].values())
        summary[m] = {"label": LABEL.get(m, m), "modalities": rs[0]["modalities"], "n_params": rs[0]["n_params"],
                      "sec_per_epoch": _ms([r["sec_per_epoch"] for r in rs]),
                      "best_epoch": _ms([r["best_epoch"] for r in rs])}
        for split in ("test", "cold_item_test"):
            summary[m][split] = {k: _ms([r[split][k] for r in rs]) for k in ("rmse", "mae", "ndcg@5", "ndcg@10",
                                                                              "recall@5", "recall@10")}
        summary[m]["val_rmse"] = _ms([r["val"]["rmse"] for r in rs if r.get("val")])
        if rs[0]["masked"]:
            summary[m]["masked"] = {split: {mod: _ms([r["masked"][split][mod]["rmse"] for r in rs])
                                            for mod in rs[0]["masked"][split]} for split in rs[0]["masked"]}
            summary[m]["contribution"] = {split: {mod: _ms([r["contribution"][split][mod] for r in rs])[0]
                                                  for mod in rs[0]["contribution"].get(split, {})}
                                          for split in rs[0]["contribution"]}

    def avg_pred(m: str, split: str) -> tuple[np.ndarray, np.ndarray]:
        arr = [np.load(eval_dir(params, m, s) / "preds.npz") for s in seeds]
        return arr[0][f"{split}_y"], np.mean([a[f"{split}_pred"] for a in arr], axis=0)

    ratings = pd.read_parquet(Path(params["paths"]["processed"]) / "ratings.parquet")
    ratings = ratings.sort_values(["timestamp", "user_id", "movie_id"], kind="stable")
    for m in models:                                    # IC 95 % bootstrap (prédictions moyennées sur les graines)
        for split in ("test", "cold_item_test"):
            y, pm = avg_pred(m, split)
            summary[m][split]["rmse_ci95"] = bootstrap_ci(y, pm)
    unimodal = [m for m in models if m in ("text", "image", "meta", "id")]
    sig: dict[str, Any] = {}
    if "gmu" in models and unimodal:
        best_uni = min(unimodal, key=lambda m: summary[m]["test"]["rmse"][0])
        pairs = [("gmu", best_uni)] + [("gmu", m) for m in ("concat", "late") if m in models]
        if "concat" in models and best_uni:
            pairs.append(("concat", best_uni))
        for a, b in pairs:
            for split in ("test", "cold_item_test"):
                ref = b
                if split == "cold_item_test" and b == "id":      # l'identifiant est inutilisable à froid
                    ref = min([m for m in unimodal if m != "id"], key=lambda m: summary[m][split]["rmse"][0])
                y, pa = avg_pred(a, split)
                _, pb = avg_pred(ref, split)
                per_seed = [runs[a][s][split]["rmse"] - runs[ref][s][split]["rmse"] for s in seeds]
                users = ratings.loc[ratings["split"] == split, "user_id"].to_numpy()
                if len(users) != len(y):
                    users = np.arange(len(y))
                sig[f"{a}_vs_{ref}_{split}"] = {"a": a, "b": ref, "split": split, **bootstrap_diff(y, pa, pb),
                                                "per_seed_diff": _ms(per_seed), "wilcoxon_seeds_p": wilcoxon_seeds(per_seed),
                                                "wilcoxon_users": wilcoxon_users(users, y, pa, pb)}
        summary["_best_unimodal"] = best_uni
    result = {"models": models, "seeds": seeds, "summary": summary, "significance": sig,
              "popularity": popularity(ratings, thr)}
    return result


def to_markdown(res: dict[str, Any]) -> str:
    s, seeds = res["summary"], res["seeds"]
    f = lambda t, d=4: f"{t[0]:.{d}f} ± {t[1]:.{d}f}"  # noqa: E731
    lines = [f"# Résultats — Tâche 4 ({len(seeds)} graines : {', '.join(map(str, seeds))})", "",
             "## Test (films vus) et films froids", "",
             "| Modèle | Modalités | RMSE test ↓ | NDCG@10 test ↑ | RMSE froids ↓ | NDCG@10 froids ↑ | Paramètres | s / époque |",
             "|---|---|---|---|---|---|---|---|"]
    for m in res["models"]:
        r = s[m]
        mods = " + ".join(MOD_FR[x] for x in r["modalities"]) or "—"
        lines.append(f"| {r['label']} | {mods} | {f(r['test']['rmse'])} | {f(r['test']['ndcg@10'])} | "
                     f"{f(r['cold_item_test']['rmse'])} | {f(r['cold_item_test']['ndcg@10'])} | {r['n_params']:,} | "
                     f"{r['sec_per_epoch'][0]:.1f} |".replace(",", " "))
    pop = res["popularity"]
    lines.append(f"| Popularité (classement seul) | — | — | {pop['test']['ndcg@10']:.4f} | — | "
                 f"{pop['cold_item_test']['ndcg@10']:.4f} | 0 | — |")
    lines += ["", "## Significativité (bootstrap apparié, IC 95 % de RMSE(a) − RMSE(b))", ""]
    for v in res["significance"].values():
        lines.append(f"- {v['a']} vs {v['b']} ({v['split']}) : Δ = {v['diff']:+.4f} "
                     f"[{v['ci_low']:+.4f} ; {v['ci_high']:+.4f}] ; par graine {v['per_seed_diff'][0]:+.4f} ± "
                     f"{v['per_seed_diff'][1]:.4f} (Wilcoxon graines p = {v.get('wilcoxon_seeds_p', float('nan')):.3f} ; "
                     f"Wilcoxon utilisateurs p = {v.get('wilcoxon_users', {}).get('p', float('nan')):.2g})")
    for m in res["models"]:
        if "masked" in s[m]:
            lines += ["", f"## Masquage d'une modalité au test — {s[m]['label']}", "",
                      "| Ensemble | complet | " + " | ".join(f"sans {MOD_FR[x]}" for x in s[m]["modalities"]) + " |",
                      "|---|---|" + "---|" * len(s[m]["modalities"])]
            for split in ("test", "cold_item_test"):
                lines.append(f"| {split} | {s[m][split]['rmse'][0]:.4f} | " +
                             " | ".join(f"{s[m]['masked'][split][x][0]:.4f}" for x in s[m]["modalities"]) + " |")
            if s[m].get("contribution"):
                c = s[m]["contribution"]
                lines.append("")
                lines.append("Poids moyens de la fusion : " + " ; ".join(
                    f"{split} : " + ", ".join(f"{MOD_FR[k]} {v:.2f}" for k, v in c[split].items()) for split in c))
    return "\n".join(lines) + "\n"


def stage(ctx: StageContext) -> None:
    res = compare(ctx.params)
    rep = ctx.reports
    write_json(rep / "results.json", res)
    write_text(rep / "results.md", to_markdown(res))
    plots(ctx.params, res["models"], res["seeds"], res["summary"], rep / "plots")
    metrics = {m: {"test_rmse": res["summary"][m]["test"]["rmse"][0], "test_ndcg10": res["summary"][m]["test"]["ndcg@10"][0],
                   "cold_rmse": res["summary"][m]["cold_item_test"]["rmse"][0],
                   "cold_ndcg10": res["summary"][m]["cold_item_test"]["ndcg@10"][0]} for m in res["models"]}
    write_json(rep / "metrics.json", metrics)
    best = min(res["models"], key=lambda m: res["summary"][m]["test"]["rmse"][0])
    ctx.metric("best_model_test_rmse", best)
    ctx.info("tableau comparatif écrit", path=(rep / "results.md").as_posix())


if __name__ == "__main__":
    main_for("compare", stage, "Compare les modèles (tableau, significativité, masquage, courbes)")
