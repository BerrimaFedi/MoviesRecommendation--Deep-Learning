"""Génère le rapport de la Tâche 6 (HTML au style des rapports précédents + PDF).

  python docs/report/build_tache6.py
Reprend le chapitre 7 (industrialisation, déploiement, surveillance) et le chapitre 8 (IA responsable) du rapport
final, remplis depuis reports/*.json, avec les fiches modèle et données et le guide de reproduction en annexe.
Sortie : rapport_tache6.html (le PDF est imprimé depuis ce HTML, comme pour les autres rapports).
"""
from __future__ import annotations

import re
from pathlib import Path

from build_final import CSS, loadtest_table, optional, retrain_table, simulation_parts  # noqa: E402  (même dossier)
from build_tache4 import ROOT, to_pdf  # noqa: E402
from build_tache5 import load, md_to_html  # noqa: E402

HEADER = """
<div class="print-bar">
  <button class="btn-print" onclick="window.print()">🖨️ Enregistrer ce rapport en PDF (Ctrl+P)</button>
</div>
<div class="container">
  <div class="header">
    <div class="header-left">
      <h1>Projet 10 — Système de Recommandation Multimédia</h1>
      <p class="sub">Tâche 6 : Industrialisation, déploiement et surveillance</p>
    </div>
    <div class="header-right">
      <strong>Membres :</strong> Fedi Berrima &amp; Nadia Akhsay<br>
      <strong>Classe :</strong> ING5 DS-A<br>
      <strong>Module :</strong> Deep Learning (2026–2027)
    </div>
  </div>
  <div class="kpi-grid">
    <div class="kpi-card"><div class="val">{{KPI_P95}}</div><div class="lbl">Latence p95 (film du catalogue)</div></div>
    <div class="kpi-card"><div class="val">{{KPI_RPS}}</div><div class="lbl">Débit (4 clients, CPU)</div></div>
    <div class="kpi-card"><div class="val">6</div><div class="lbl">Services Docker Compose</div></div>
    <div class="kpi-card"><div class="val">v{{REG_VERSION}}</div><div class="lbl">Champion MLflow servi</div></div>
  </div>
  <p>La Tâche 5 a retenu la <strong>fusion tardive</strong> ({{CHOSEN}}) et l'a enregistrée dans le registre MLflow. La
  Tâche 6 la met en service : export testé, API FastAPI chargée depuis le registre, interface Streamlit, conteneurs,
  CI/CD, surveillance de la dérive par modalité et boucle de réentraînement champion / challenger. Tout se lance avec
  <code>docker compose up -d</code> (guide en annexe C). Les chiffres de ce rapport viennent de
  <code>reports/loadtest.json</code> et <code>reports/monitoring/*.json</code>.</p>
"""

CONCLUSION = """
  <h2><span class="badge">3</span> Conclusion</h2>
  <ul>
    <li><strong>Service reproductible</strong> : le modèle est chargé depuis le registre MLflow (alias
    <code>champion</code>), jamais copié à la main ; export TorchScript et cohérence entraînement / inférence testés.</li>
    <li><strong>Rapide sur CPU</strong> : {{KPI_P95}} au p95 pour un film du catalogue ; le coût d'un nouveau film vient
    des encodeurs (Sentence-BERT, ResNet-50), pas du modèle de fusion.</li>
    <li><strong>Industrialisé</strong> : images multi-étapes sans root, six services Compose, CI/CD GitHub Actions
    (tests → construction → test de l'image → publication GHCR → release).</li>
    <li><strong>Surveillé</strong> : une dérive des affiches (vignettes floues) est détectée par le test MMD sur les
    représentations ; l'assombrissement, presque invisible pour ResNet-50, ne l'est pas — limite documentée.</li>
    <li><strong>Boucle de réentraînement</strong> complète, avec traçabilité et retour arrière : la promotion automatique
    d'un challenger moins bon nous a conduits à corriger la règle de promotion et à recommander une validation humaine.</li>
  </ul>
  <div class="page-break"></div>
"""


def section(text: str, start: str, end: str | None) -> str:
    i = text.index(start)
    return text[i:text.index(end, i)] if end else text[i:]


def build() -> Path:
    sel, res = load("reports/selection.json"), load("reports/results.json")
    lt, p95 = loadtest_table()
    ltj = optional("reports/loadtest.json") or {}
    fill = {"LOADTEST_TABLE": lt, "KPI_P95": p95, "RETRAIN_TABLE": retrain_table(), **simulation_parts(),
            "KPI_RPS": f"{ltj['catalogue']['throughput_rps']:.0f} req/s" if ltj else "n/d",
            "CHOSEN": sel["chosen"], "REG_VERSION": str((sel.get("registry") or {}).get("version", "?")),
            "MODEL_CARD": md_to_html((ROOT / "docs/model_card.md").read_text(encoding="utf-8")),
            "DATA_CARD": md_to_html((ROOT / "reports/data_card.md").read_text(encoding="utf-8")),
            "N_SEEDS": str(len(res["seeds"]))}
    mid = (ROOT / "docs/report/final_ch6_9.html").read_text(encoding="utf-8")
    part1 = (ROOT / "docs/report/final_part1.html").read_text(encoding="utf-8")
    end = (ROOT / "docs/report/final_ch9.html").read_text(encoding="utf-8")
    ch7 = section(mid, "<!-- ======================================================================== 7 -->", None)
    ch8 = section(part1, "<!-- ======================================================================== 8 -->", None)
    annexes = section(end, '<h2><span class="badge">A</span>', '<h2><span class="badge">D</span>')
    # numérotation propre au rapport de la tâche : 7 → 1, 8 → 2
    ch7 = ch7.replace('<span class="badge">7</span>', '<span class="badge">1</span>')
    ch7 = re.sub(r"<h3>7\.(\d)", r"<h3>1.\1", ch7).replace("§ 7.", "§ 1.").replace("(§ 6.6)", "(rapport Tâche 5, § 6)")
    ch7 = ch7.replace("(§ 6.4)", "(rapport Tâche 5, § 4)")
    ch8 = ch8.replace('<span class="badge">8</span>', '<span class="badge">2</span>')
    ch8 = re.sub(r"<h3>8\.(\d)", r"<h3>2.\1", ch8).replace("(§ 7.5)", "(§ 1.5)").replace("(chapitre 7)", "(§ 1)")
    body = HEADER + ch7 + ch8 + CONCLUSION + annexes + "\n</div>\n"
    analysis = optional("docs/report/final_analysis.json") or {}
    for k, v in analysis.items():
        v = v.replace("§ 7.", "§ 1.").replace("(§ 6.6)", "(rapport Tâche 5, § 6)").replace("(§ 6.4)", "(rapport Tâche 5, § 4)")
        body = body.replace(f"<!--{k}-->", v)
    missing = set(re.findall(r"\{\{(\w+)\}\}", body)) - set(fill)
    if missing:
        raise KeyError(f"marqueurs non remplis : {sorted(missing)}")
    body = re.sub(r"\{\{(\w+)\}\}", lambda mt: fill[mt.group(1)], body)
    src = (ROOT / "bilan_projet.html").read_text(encoding="utf-8")
    head = src[:src.index("</style>")].replace("<title>Bilan & Synthèse — Tâches 1 & 2 (Projet 10 Deep Learning)</title>",
                                               "<title>Rapport — Tâche 6 (Projet 10 Deep Learning)</title>")
    out = ROOT / "rapport_tache6.html"
    out.write_text(head + CSS + "</style>\n</head>\n<body>\n" + body + "\n</body>\n</html>\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    h = build()
    print(h, to_pdf(h))
