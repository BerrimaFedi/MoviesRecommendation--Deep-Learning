"""Génère le rapport de la Tâche 5 (HTML au style des rapports précédents + PDF) à partir des résultats.

  python docs/report/build_tache5.py
Entrées : reports/{results,ablation,robustness,selection}.json, reports/tuning/*.json, reports/explain/*,
docs/model_card.md, docs/report/tache5_body.html. Sorties : rapport_tache5.html, rapport_tache5.pdf.
Tous les tableaux sont remplis depuis les fichiers de résultats : aucun chiffre recopié à la main.
"""
from __future__ import annotations

import html
import json
import re
from pathlib import Path

import numpy as np
from build_tache4 import ROOT, img, ms, results_table, to_pdf  # noqa: E402  (même dossier)

MOD_FR = {"text": "texte", "image": "image", "meta": "méta", "id": "identifiant"}
PARAM_FR = {"lr": "lr fusion", "lr_encoders": "lr adaptateurs", "batch_size": "lot", "d_model": "d", "dropout": "dropout",
            "weight_decay": "weight decay", "modality_dropout": "modality dropout", "id_dropout": "id dropout",
            "lambda_unimodal": "λ uni", "lambda_contrastive": "λ con"}


def load(p: str):
    return json.loads((ROOT / p).read_text(encoding="utf-8"))


def fmt_param(k: str, v) -> str:
    if isinstance(v, float):
        return f"{PARAM_FR.get(k, k)} = {v:.2g}" if (v < 0.01 or k.startswith("lr") or k == "weight_decay") else f"{PARAM_FR.get(k, k)} = {v:.2f}"
    return f"{PARAM_FR.get(k, k)} = {v}"


def tuning_table(models: list[str]) -> str:
    rows = []
    for m in models:
        t = load(f"reports/tuning/{m}.json")
        states = [x["state"] for x in t["trials"]]
        imp = sorted(t["importance"].items(), key=lambda kv: -kv[1])[:3]
        rows.append(f"<tr><td><strong>{m}</strong></td><td>{t['best_value']:.4f}</td>"
                    f"<td>{states.count('COMPLETE')} / {states.count('PRUNED')}</td>"
                    f"<td>{'<br>'.join(fmt_param(k, v) for k, v in sorted(t['best_params'].items()))}</td>"
                    f"<td>{', '.join(f'{PARAM_FR.get(k, k)} ({v:.0%})' for k, v in imp) or '—'}</td></tr>")
    return ("<table class='res'><tr><th>Variante</th><th>Meilleure RMSE val</th><th>Essais terminés / élagués</th>"
            "<th>Meilleurs hyperparamètres</th><th>Importance (fANOVA, top 3)</th></tr>" + "".join(rows) + "</table>")


def tuning_plot(models: list[str], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4), dpi=110)
    for m in models:
        t = load(f"reports/tuning/{m}.json")
        vals = [x["value"] if x["state"] == "COMPLETE" else np.nan for x in t["trials"]]
        best = np.fmin.accumulate(np.where(np.isnan(vals), np.inf, vals))
        axes[0].plot(range(len(best)), np.where(np.isinf(best), np.nan, best), marker=".", label=m)
    axes[0].set_xlabel("essai", fontsize=8)
    axes[0].set_ylabel("meilleure RMSE de validation", fontsize=8)
    axes[0].set_title("Historique de l'optimisation (meilleur à ce stade)", fontsize=8)
    axes[0].legend(fontsize=7, frameon=False, ncol=2)
    axes[0].grid(alpha=0.25)
    t = load("reports/tuning/gmu.json")
    imp = sorted(t["importance"].items(), key=lambda kv: kv[1])
    axes[1].barh([PARAM_FR.get(k, k) for k, _ in imp], [v for _, v in imp], color="#2b8a3e")
    axes[1].set_title("GMU : importance des hyperparamètres (fANOVA)", fontsize=8)
    axes[1].grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def significance_table(res: dict) -> str:
    rows = []
    for v in res["significance"].values():
        wu = v.get("wilcoxon_users", {})
        sig = (v["ci_high"] < 0 or v["ci_low"] > 0) and wu.get("p", 1) < 0.05
        rows.append(f"<tr><td>{v['a']} vs {v['b']}</td><td>{'test' if v['split'] == 'test' else 'froids'}</td>"
                    f"<td>{v['diff']:+.4f}</td><td>[{v['ci_low']:+.4f} ; {v['ci_high']:+.4f}]</td>"
                    f"<td>{v['per_seed_diff'][0]:+.4f} ± {v['per_seed_diff'][1]:.4f}</td>"
                    f"<td>{v.get('wilcoxon_seeds_p', float('nan')):.3f}</td><td>{wu.get('p', float('nan')):.2g} "
                    f"<span class='pm'>({wu.get('share_a_better', float('nan')):.0%} des utilisateurs mieux servis par a)</span></td>"
                    f"<td>{'<span class=ok>significatif</span>' if sig else '<span class=warn>non établi</span>'}</td></tr>")
    return ("<table class='res'><tr><th>a vs b</th><th>Ensemble</th><th>Δ RMSE</th><th>IC 95 % bootstrap</th>"
            "<th>Δ par graine</th><th>Wilcoxon graines (p)</th><th>Wilcoxon utilisateurs (p)</th><th>Conclusion</th></tr>"
            + "".join(rows) + "</table>")


def ci_table(res: dict) -> str:
    s = res["summary"]
    rows = "".join(f"<tr><td>{s[m]['label']}</td><td>{ms(s[m]['test']['rmse'])}</td>"
                   f"<td>[{s[m]['test']['rmse_ci95'][0]:.4f} ; {s[m]['test']['rmse_ci95'][1]:.4f}]</td>"
                   f"<td>{ms(s[m]['cold_item_test']['rmse'])}</td>"
                   f"<td>[{s[m]['cold_item_test']['rmse_ci95'][0]:.4f} ; {s[m]['cold_item_test']['rmse_ci95'][1]:.4f}]</td></tr>"
                   for m in res["models"])
    return ("<table class='res'><tr><th>Modèle (optimisé)</th><th>RMSE test</th><th>IC 95 % test</th><th>RMSE froids</th>"
            "<th>IC 95 % froids</th></tr>" + rows + "</table>")


def ablation_table() -> str:
    a = load("reports/ablation.json")
    rows = []
    for name, c in a["configs"].items():
        dt, dc = c["test"]["delta_per_seed"], c["cold_item_test"]["delta_per_seed"]
        cls = lambda d: "" if name == "complet" else (" class='bad'" if d[0] > d[1] else (" class='best'" if d[0] < -d[1] else ""))  # noqa: E731, B023
        rows.append(f"<tr><td>{html.escape(name)}</td><td>{ms(c['test']['rmse'])}</td>"
                    f"<td{cls(dt)}>{'—' if name == 'complet' else f'{dt[0]:+.4f} ± {dt[1]:.4f}'}</td>"
                    f"<td>{ms(c['cold_item_test']['rmse'])}</td>"
                    f"<td{cls(dc)}>{'—' if name == 'complet' else f'{dc[0]:+.4f} ± {dc[1]:.4f}'}</td></tr>")
    return (f"<table class='res'><tr><th>Configuration ({a['model']}, {len(a['seeds'])} graines)</th><th>RMSE test</th>"
            "<th>Écart vs complet (apparié)</th><th>RMSE froids</th><th>Écart froids</th></tr>" + "".join(rows) + "</table>")


def robustness_tables() -> tuple[str, str]:
    r = load("reports/robustness.json")
    inc = "".join(f"<tr><td>{MOD_FR.get(m, m)} prise dans un autre film</td><td>{v['rmse'][0]:.4f}</td>"
                  f"<td>{v['share_following_donor'][0]:.0%}</td></tr>" for m, v in r["incoherence"].items())
    inc = ("<table><tr><th>Incohérence</th><th>RMSE test</th><th>Prédiction plus proche du film donneur</th></tr>"
           + inc + "</table>")
    sub = r["subgroups"]["test"]
    sg = "".join(f"<tr><td>{g}</td><td class='num'>{v['n']}</td><td>{v['rmse']:.4f}</td></tr>" for g, v in sub.items() if v["rmse"])
    return inc, ("<table><tr><th>Sous-groupe (test)</th><th>n</th><th>RMSE</th></tr>" + sg + "</table>")


def explain_parts() -> dict[str, str]:
    e = load("reports/explain/explain.json")
    mods = e["modalities"]
    sh = e["shapley"]
    share = "".join(f"<tr><td>{MOD_FR[m]}</td><td>{sh['test']['share'][m]:.0%}</td><td>{sh['test']['mean_abs'][m]:.3f}</td>"
                    f"<td>{sh['cold_item_test']['share'][m]:.0%}</td><td>{sh['cold_item_test']['mean_abs'][m]:.3f}</td>"
                    f"<td>{sh['sanity_random_weights']['mean_abs_random'][m]:.3f}</td></tr>" for m in mods)
    share = ("<table><tr><th>Modalité</th><th>Part (test)</th><th>|φ| moyen (test)</th><th>Part (froids)</th>"
             "<th>|φ| moyen (froids)</th><th>|φ| modèle aléatoire</th></tr>" + share + "</table>")
    genre = "".join(f"<tr><td>{g}</td>" + "".join(f"<td>{x:.3f}</td>" for x in v) + "</tr>"
                    for g, v in sh["test"]["by_genre"].items())
    genre = ("<table><tr><th>Genre (test)</th>" + "".join(f"<th>|φ| {MOD_FR[m]}</th>" for m in mods) + "</tr>" + genre + "</table>")
    gal = []
    for it in e.get("gallery", []):
        phis = " · ".join(f"{MOD_FR[m]} {v:+.2f}" for m, v in it["shapley"].items())
        up = ", ".join(f"« {html.escape(w)} » ({d:+.2f})" for w, d in it["top_up"][:4])
        down = ", ".join(f"« {html.escape(w)} » ({d:+.2f})" for w, d in it["top_down"][:4])
        gal.append(f"<div class='gal'><div>{img(ROOT / 'reports/explain' / it['image'], '100%')}</div><div><strong>"
                   f"{html.escape(it['title'])}</strong> ({it['year']}) — {it['kind']}<br>note réelle {it['true']:.1f}, "
                   f"prédite {it['pred']:.2f}<br><span class='pm'>Shapley : {phis}</span><br>"
                   f"<span class='pm'>mots qui montent la note : {up}</span><br><span class='pm'>mots qui la baissent : {down}</span>"
                   f"</div></div>")
    return {"SHAPLEY_TABLE": share, "SHAPLEY_GENRE": genre, "GALLERY": "".join(gal),
            "EMAP_MODEL": f"{e['emap']['rmse_model']:.4f}", "EMAP_ADD": f"{e['emap']['rmse_emap']:.4f}",
            "EMAP_GAP": f"{e['emap']['mean_abs_gap']:.3f}", "EMAP_N": str(e["emap"]["n"]),
            "SANITY_PHI": f"{sh['sanity_random_weights']['spearman_per_sample_phi']:.2f}",
            "SANITY_CAM": f"{e['gradcam']['sanity_spearman_trained_vs_random'][0]:.2f}" if "gradcam" in e else "n/d"}


def selection_table() -> str:
    s = load("reports/selection.json")
    rows = []
    for m, c in s["candidates"].items():
        mark = " class='best'" if m == s["chosen"] else ""
        g = c.get("latency_gpu") or {}
        rows.append(f"<tr><td{mark}><strong>{m}</strong></td><td>{c['val_rmse'][0]:.4f}</td>"
                    f"<td>{c['val_rmse_50pct_missing']:.4f}</td><td>{c['latency_cpu']['p50_ms']:.1f} / {c['latency_cpu']['p95_ms']:.1f}</td>"
                    f"<td>{g.get('p50_ms', float('nan')):.1f} / {g.get('p95_ms', float('nan')):.1f}</td>"
                    f"<td class='num'>{c['n_params']:,}</td><td>{c['size_mb']}</td></tr>".replace(",", " "))
    q = s["quantization"]
    return ("<table class='res'><tr><th>Candidat</th><th>RMSE val</th><th>RMSE val, 50 % d'absences</th>"
            "<th>CPU p50 / p95 (ms)</th><th>GPU p50 / p95 (ms)</th><th>Paramètres</th><th>Taille (Mo)</th></tr>"
            + "".join(rows) + "</table>"
            f"<p class='pm'>Règle : {html.escape(s['rule'])}. Quantification int8 (CPU) du modèle retenu : "
            f"{q['fp32']['size_mb']} → {q['int8']['size_mb']} Mo ; RMSE val {q['fp32']['val_rmse']:.4f} → {q['int8']['val_rmse']:.4f} ; "
            f"latence CPU p95 {q['fp32']['latency_cpu']['p95_ms']:.1f} → {q['int8']['latency_cpu']['p95_ms']:.1f} ms.</p>")


def md_to_html(md: str) -> str:
    """Conversion minimale (titres, listes, tableaux, gras, code) pour l'annexe model card."""
    out, in_list, table = [], False, []

    def inline(t: str) -> str:
        t = html.escape(t)
        t = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", t)
        return re.sub(r"`(.+?)`", r"<code>\1</code>", t)

    def flush_table():
        if table:
            rows = [r for r in table if not re.match(r"^\|[-| ]+\|$", r)]
            cells = [[c.strip() for c in r.strip("|").split("|")] for r in rows]
            out.append("<table><tr>" + "".join(f"<th>{inline(c)}</th>" for c in cells[0]) + "</tr>" +
                       "".join("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>" for r in cells[1:]) + "</table>")
            table.clear()

    for line in md.splitlines():
        if line.startswith("|"):
            table.append(line)
            continue
        flush_table()
        if line.startswith("- "):
            if not in_list:
                out.append("<ul>")
                in_list = True
            out.append(f"<li>{inline(line[2:])}</li>")
            continue
        if in_list and not line.startswith("  "):
            out.append("</ul>")
            in_list = False
        if line.startswith("### "):
            out.append(f"<h3>{inline(line[4:])}</h3>")
        elif line.startswith("## "):
            out.append(f"<h3>{inline(line[3:])}</h3>")
        elif line.startswith("# "):
            out.append(f"<h3>{inline(line[2:])}</h3>")
        elif line.startswith("> ") or not line.strip():
            continue
        elif in_list:
            out[-1] = out[-1].replace("</li>", " " + inline(line.strip()) + "</li>")
        else:
            out.append(f"<p>{inline(line)}</p>")
    flush_table()
    if in_list:
        out.append("</ul>")
    return "\n".join(out)


EXTRA_CSS = """
  table.res td, table.res th { font-size: 7.6pt; padding: 4px 6px; }
  td.best { background: #ecfdf5; font-weight: 700; } td.bad { background: #fef2f2; }
  .pm { color: #64748b; font-size: 7pt; } td.num { text-align: right; white-space: nowrap; }
  .ok { color: #059669; font-weight: 600; } .warn { color: #d97706; font-weight: 600; }
  h3 { font-size: 9.8pt; color: #0f172a; margin: 10px 0 5px; } ul { margin: 0 0 6px 18px; padding: 0; }
  .gal { display: grid; grid-template-columns: 46% 54%; gap: 8px; align-items: center; border: 1px solid #e2e8f0;
         border-radius: 6px; padding: 6px; margin: 6px 0; break-inside: avoid; font-size: 8pt; }
  .annex { font-size: 8.4pt; }
"""


def fill_values() -> dict[str, str]:
    res = load("reports/results.json")
    tuned = sorted(p.stem for p in (ROOT / "reports/tuning").glob("*.json"))
    tuning_plot(tuned, ROOT / "reports/plots/tuning.png")
    inc, sub = robustness_tables()
    sel = load("reports/selection.json")
    fill = {"TUNING_TABLE": tuning_table(tuned), "IMG_TUNING": img(ROOT / "reports/plots/tuning.png"),
            "RESULTS_TABLE": results_table(res), "CI_TABLE": ci_table(res), "SIGNIFICANCE_TABLE": significance_table(res),
            "ABLATION_TABLE": ablation_table(), "IMG_ABLATION": img(ROOT / "reports/plots/ablation.png"),
            "IMG_MISSING_T": img(ROOT / "reports/plots/robust_missing_test.png"),
            "IMG_MISSING_C": img(ROOT / "reports/plots/robust_missing_cold_item_test.png"),
            "IMG_CORRUPT": img(ROOT / "reports/plots/robust_corruptions.png"), "INCOHERENCE_TABLE": inc, "SUBGROUP_TABLE": sub,
            "IMG_SHAPLEY": img(ROOT / "reports/explain/shapley.png"), "IMG_INTRA": img(ROOT / "reports/explain/intra_modalite.png"),
            "SELECTION_TABLE": selection_table(), "MODEL_CARD": md_to_html((ROOT / "docs/model_card.md").read_text(encoding="utf-8")),
            "CHOSEN": sel["chosen"], "N_TRIALS": str(sum(len(load(f"reports/tuning/{m}.json")["trials"]) for m in tuned)),
            "N_SEEDS": str(len(res["seeds"])), "REG_VERSION": str((sel.get("registry") or {}).get("version", "?")),
            **explain_parts()}
    s = res["summary"]
    for m in res["models"]:
        fill[f"{m}_T_RMSE"] = f"{s[m]['test']['rmse'][0]:.3f}"
        fill[f"{m}_C_RMSE"] = f"{s[m]['cold_item_test']['rmse'][0]:.3f}"
    return fill


def build() -> Path:
    fill = fill_values()
    body = (ROOT / "docs/report/tache5_body.html").read_text(encoding="utf-8")
    missing = set(re.findall(r"\{\{(\w+)\}\}", body)) - set(fill)
    if missing:
        raise KeyError(f"marqueurs non remplis : {sorted(missing)}")
    body = re.sub(r"\{\{(\w+)\}\}", lambda mt: fill[mt.group(1)], body)
    ana = ROOT / "docs/report/tache5_analysis.json"
    for k, v in (json.loads(ana.read_text(encoding="utf-8")) if ana.exists() else {}).items():
        body = body.replace(f"<!--{k}-->", v)
    src = (ROOT / "bilan_projet.html").read_text(encoding="utf-8")
    head = src[:src.index("</style>")].replace("<title>Bilan & Synthèse — Tâches 1 & 2 (Projet 10 Deep Learning)</title>",
                                               "<title>Rapport — Tâche 5 (Projet 10 Deep Learning)</title>")
    extra = EXTRA_CSS
    out = ROOT / "rapport_tache5.html"
    out.write_text(head + extra + "</style>\n</head>\n<body>\n" + body + "\n</body>\n</html>\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    h = build()
    print(h, to_pdf(h))
