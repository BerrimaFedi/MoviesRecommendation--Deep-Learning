"""Génère le rapport final (Tâche 6) : HTML au style des rapports précédents + PDF.

  python docs/report/build_final.py
Assemble : page de titre, chapitres 1–5 et 8 (final_part1.html), chapitres 6–7 (final_ch6_9.html, remplis depuis
reports/*.json comme le rapport de la Tâche 5), chapitre 9 et annexes (final_ch9.html : model card, data card,
guide de reproduction, références). Les textes d'analyse sont dans docs/report/final_analysis.json.
Sortie : rapport_final.html, rapport_final.pdf
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from build_tache4 import ROOT, img, to_pdf  # noqa: E402  (même dossier)
from build_tache5 import EXTRA_CSS, fill_values, load, md_to_html  # noqa: E402

HEADER = """
<div class="print-bar">
  <button class="btn-print" onclick="window.print()">🖨️ Enregistrer ce rapport en PDF (Ctrl+P)</button>
</div>
<div class="container">
  <div class="header">
    <div class="header-left">
      <h1>Projet 10 — Système de Recommandation Multimédia</h1>
      <p class="sub">Rapport final : recommandation de films multimodale (texte, image, métadonnées), de la collecte au
      service surveillé</p>
    </div>
    <div class="header-right">
      <strong>Membres :</strong> Fedi Berrima &amp; Nadia Akhsay<br>
      <strong>Classe :</strong> ING5 DS-A<br>
      <strong>Module :</strong> Deep Learning — Université SESAME<br>
      <strong>Encadrante :</strong> Aroua Hedhili<br>
      <strong>A.U. :</strong> 2026–2027
    </div>
  </div>
  <div class="kpi-grid">
    <div class="kpi-card"><div class="val">{{KPI_COLD}}</div><div class="lbl">RMSE films froids ({{CHOSEN}})</div></div>
    <div class="kpi-card"><div class="val">{{KPI_TEST}}</div><div class="lbl">RMSE test ({{CHOSEN}})</div></div>
    <div class="kpi-card"><div class="val">{{KPI_P95}}</div><div class="lbl">Latence API p95 (catalogue)</div></div>
    <div class="kpi-card"><div class="val">v{{REG_VERSION}}</div><div class="lbl">Champion MLflow servi</div></div>
  </div>
  <h3>Sommaire</h3>
  <ol style="columns:2;font-size:9pt">
    <li>Introduction : problème, enjeux, multimodalité</li><li>Données : sources, collecte, préparation</li>
    <li>Architecture DataOps / MLOps</li><li>État de l'art et choix de la fusion</li>
    <li>Modèles, entraînement, premiers résultats</li><li>Évaluation approfondie, optimisation, explicabilité</li>
    <li>Industrialisation, déploiement, surveillance</li><li>IA responsable</li><li>Bilan, limites, perspectives</li>
    <li style="list-style:none">Annexes : A. model card · B. data card · C. reproduction · D. références</li>
  </ol>
  <div class="page-break"></div>
"""

CSS = EXTRA_CSS + """
  .box { display: inline-block; border: 1px solid #94a3b8; border-radius: 6px; padding: 4px 10px; margin: 4px;
         background: #f8fafc; font-size: 8.4pt; } .box small { color: #64748b; }
  .grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; } .note { color: #64748b; font-size: 7.8pt; }
  pre { background: #0f172a; color: #e2e8f0; padding: 8px 10px; border-radius: 6px; font-size: 7.6pt; white-space: pre-wrap; }
"""


def optional(path: str) -> dict | None:
    p = ROOT / path
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def loadtest_table() -> tuple[str, str]:
    lt = optional("reports/loadtest.json")
    if not lt:
        return "<p class='note'>(test de charge non exécuté)</p>", "n/d"
    names = {"catalogue": "Film du catalogue", "nouveau_film_meta": "Nouveau film, méta seules",
             "nouveau_film_texte": "Nouveau film, synopsis (encodage SBERT)"}
    rows = "".join(f"<tr><td>{names.get(k, k)}</td><td class='num'>{v['requests']}</td><td>{v['concurrency']}</td>"
                   f"<td>{v['p50_ms']:.0f}</td><td>{v['p95_ms']:.0f}</td><td>{v['p99_ms']:.0f}</td>"
                   f"<td>{v['throughput_rps']:.1f}</td><td>{v['errors']}</td></tr>" for k, v in lt.items())
    return ("<table><tr><th>Scénario (POST /predict, CPU)</th><th>Requêtes</th><th>Concurrence</th><th>p50 (ms)</th>"
            "<th>p95 (ms)</th><th>p99 (ms)</th><th>Débit (req/s)</th><th>Erreurs</th></tr>" + rows + "</table>",
            f"{lt['catalogue']['p95_ms']:.0f} ms")


def simulation_parts() -> dict[str, str]:
    sim = optional("reports/monitoring/simulation.json")
    if not sim:
        return {"SIM_TABLE": "<p class='note'>(simulation non exécutée)</p>", "IMG_SIM": "", "SIM_N": "?", "SIM_PHASES": "?"}
    rows = []
    for t in sim:
        m = t["monitor"]
        f = lambda x, d=4: "—" if x is None else f"{x:.{d}f}"  # noqa: E731
        st = "<span class='warn'>alerte</span>" if m["alerts"] else "<span class='ok'>ok</span>"
        rows.append(f"<tr><td>{t['phase']}</td><td>{t['level']:g}</td><td>{t['rmse']:.3f}</td>"
                    f"<td>{f(m['image_mmd2'])}</td><td>{f(m['image_p'], 3)}</td><td>{f(m['text_mmd2'])}</td>"
                    f"<td>{st} {', '.join(m['alerts'])}</td><td>{'oui' if m['retrain_requested'] else ''}</td></tr>")
    p = ROOT / "reports/monitoring/simulation.png"
    return {"SIM_TABLE": "<table><tr><th>Phase</th><th>Flou (rayon)</th><th>RMSE phase</th><th>MMD² image</th><th>p image</th>"
                         "<th>MMD² texte</th><th>Moniteur</th><th>Réentraînement demandé</th></tr>" + "".join(rows) + "</table>",
            "IMG_SIM": img(p) if p.exists() else "", "SIM_N": str(len(sim) * 120), "SIM_PHASES": str(len(sim))}


def retrain_table() -> str:
    r = optional("reports/monitoring/retrain_report.json")
    if not r or "comparison" not in r:
        return "<p class='note'>(boucle de réentraînement non exécutée)</p>"
    ch, cl = r["comparison"]["champion"], r["comparison"]["challenger"]
    keys = [k for k in ch if isinstance(ch[k], (int, float))]
    rows = "".join(f"<tr><td>{k}</td><td>{ch[k]:.4f}</td><td>{cl[k]:.4f}</td><td>{cl[k] - ch[k]:+.4f}</td></tr>" for k in keys)
    c = r["criteria"]
    dec = ("<span class='ok'>promu</span>" + (f" (champion v{r['registry']['champion']}, previous v{r['registry']['previous']})"
                                               if r.get("registry") else "")) if r["promote"] else "<span class='warn'>non promu</span>"
    return ("<table><tr><th>RMSE</th><th>Champion</th><th>Challenger</th><th>Δ</th></tr>" + rows + "</table>"
            f"<p class='pm'>Gain sur les données dérivées : {c['gain_prod']:+.4f} (seuil ≥ {c['min_gain']}) ; perte sur la "
            f"validation propre : {c['val_loss']:+.4f} (seuil ≤ {c['max_val_loss']}). Décision : {dec}."
            + (f" Retour arrière : v{r['rollback']['rolled_back']} écartée, champion v{r['rollback']['champion']}."
               if r.get("rollback") else "")
            + (f" Règle révisée (gain moyen sur les niveaux de dérive) : {r['criteria_revised']['gain_prod_mean']:+.4f} → "
               f"{'promu' if r['criteria_revised']['promote'] else 'non promu'}." if r.get("criteria_revised") else "") + "</p>")


def build() -> Path:
    fill = fill_values()
    tuned = sorted(p.stem for p in (ROOT / "reports/tuning").glob("*.json"))
    fill["N_TRIALS_PER"] = str(round(int(fill["N_TRIALS"]) / max(len(tuned), 1)))
    lt, p95 = loadtest_table()
    fill.update({"LOADTEST_TABLE": lt, "KPI_P95": p95, "RETRAIN_TABLE": retrain_table(), **simulation_parts(),
                 "DATA_CARD": md_to_html((ROOT / "reports/data_card.md").read_text(encoding="utf-8"))})
    res, chosen = load("reports/results.json"), fill["CHOSEN"]
    fill["KPI_TEST"] = f"{res['summary'][chosen]['test']['rmse'][0]:.3f}"
    fill["KPI_COLD"] = f"{res['summary'][chosen]['cold_item_test']['rmse'][0]:.3f}"

    part1 = (ROOT / "docs/report/final_part1.html").read_text(encoding="utf-8")
    mid = (ROOT / "docs/report/final_ch6_9.html").read_text(encoding="utf-8")
    end = (ROOT / "docs/report/final_ch9.html").read_text(encoding="utf-8")
    body = HEADER + part1.replace("<!--INSERT_CH6_CH7-->", mid) + end + "\n</div>\n"
    missing = set(re.findall(r"\{\{(\w+)\}\}", body)) - set(fill)
    if missing:
        raise KeyError(f"marqueurs non remplis : {sorted(missing)}")
    body = re.sub(r"\{\{(\w+)\}\}", lambda mt: fill[mt.group(1)], body)
    analysis = optional("docs/report/final_analysis.json") or {}
    for k, v in analysis.items():
        body = body.replace(f"<!--{k}-->", v)
    src = (ROOT / "bilan_projet.html").read_text(encoding="utf-8")
    head = src[:src.index("</style>")].replace("<title>Bilan & Synthèse — Tâches 1 & 2 (Projet 10 Deep Learning)</title>",
                                               "<title>Rapport final — Projet 10 Deep Learning</title>")
    out = ROOT / "rapport_final.html"
    out.write_text(head + CSS + "</style>\n</head>\n<body>\n" + body + "\n</body>\n</html>\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    h = build()
    print(h, to_pdf(h))
