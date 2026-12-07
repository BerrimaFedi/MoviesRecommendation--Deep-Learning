"""Génère le rapport de la Tâche 4 (HTML au style des rapports précédents + PDF) à partir des résultats.

  python docs/report/build_tache4.py
Entrées : reports/results.json, reports/plots/*.png, models/eval/gmu_s42/errors.png, docs/report/tache4_body.html
Sorties : rapport_tache4.html, rapport_tache4.pdf
Les tableaux sont remplis depuis results.json : aucun chiffre n'est recopié à la main.
"""
from __future__ import annotations

import base64
import json
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MOD_FR = {"text": "texte", "image": "image", "meta": "méta", "id": "identifiant"}


def img(path: Path, width: str = "100%") -> str:
    data = base64.b64encode(path.read_bytes()).decode()
    return f'<img src="data:image/png;base64,{data}" style="width:{width}">'


def ms(t, d=4) -> str:
    return f"{t[0]:.{d}f} <span class='pm'>± {t[1]:.{d}f}</span>"


def results_table(res: dict) -> str:
    s = res["summary"]
    best_test = min(res["models"], key=lambda m: s[m]["test"]["rmse"][0])
    best_cold = min(res["models"], key=lambda m: s[m]["cold_item_test"]["rmse"][0])
    rows = []
    for m in res["models"]:
        r = s[m]
        mods = " + ".join(MOD_FR[x] for x in r["modalities"]) or "—"
        bt = " class='best'" if m == best_test else ""
        bc = " class='best'" if m == best_cold else ""
        rows.append(f"<tr><td><strong>{r['label']}</strong></td><td>{mods}</td><td{bt}>{ms(r['test']['rmse'])}</td>"
                    f"<td>{ms(r['test']['ndcg@10'])}</td><td{bc}>{ms(r['cold_item_test']['rmse'])}</td>"
                    f"<td>{ms(r['cold_item_test']['ndcg@10'])}</td><td class='num'>{r['n_params']:,}</td>"
                    f"<td class='num'>{r['sec_per_epoch'][0]:.1f}</td></tr>".replace(",", " "))
    pop = res["popularity"]
    rows.append(f"<tr><td>Popularité (classement seul)</td><td>—</td><td>—</td><td>{pop['test']['ndcg@10']:.4f}</td>"
                f"<td>—</td><td>{pop['cold_item_test']['ndcg@10']:.4f}</td><td class='num'>0</td><td>—</td></tr>")
    return ("<table class='res'><tr><th>Modèle</th><th>Modalités</th><th>RMSE test ↓</th><th>NDCG@10 test ↑</th>"
            "<th>RMSE froids ↓</th><th>NDCG@10 froids ↑</th><th>Paramètres</th><th>s / époque</th></tr>"
            + "".join(rows) + "</table>")


def secondary_table(res: dict) -> str:
    s = res["summary"]
    rows = []
    for m in res["models"]:
        r = s[m]
        rows.append(f"<tr><td>{r['label']}</td><td>{ms(r['test']['mae'])}</td><td>{ms(r['test']['recall@10'])}</td>"
                    f"<td>{ms(r['test']['ndcg@5'])}</td><td>{ms(r['cold_item_test']['mae'])}</td>"
                    f"<td>{ms(r['cold_item_test']['recall@10'])}</td><td>{r['best_epoch'][0]:.1f}</td></tr>")
    return ("<table class='res'><tr><th>Modèle</th><th>MAE test</th><th>Recall@10 test</th><th>NDCG@5 test</th>"
            "<th>MAE froids</th><th>Recall@10 froids</th><th>Meilleure époque</th></tr>" + "".join(rows) + "</table>")


def significance_table(res: dict) -> str:
    rows = []
    for v in res["significance"].values():
        sig = v["ci_high"] < 0 or v["ci_low"] > 0
        verdict = ("<span class='ok'>significatif</span>" if sig else "<span class='warn'>non significatif</span>")
        better = "a meilleur" if v["diff"] < 0 else "b meilleur"
        rows.append(f"<tr><td>{v['a']} vs {v['b']}</td><td>{'test' if v['split'] == 'test' else 'froids'}</td>"
                    f"<td>{v['diff']:+.4f}</td><td>[{v['ci_low']:+.4f} ; {v['ci_high']:+.4f}]</td>"
                    f"<td>{v['per_seed_diff'][0]:+.4f} ± {v['per_seed_diff'][1]:.4f}</td><td>{better}, {verdict}</td></tr>")
    return ("<table><tr><th>Comparaison (a vs b)</th><th>Ensemble</th><th>Δ RMSE (a − b)</th><th>IC 95 % bootstrap</th>"
            "<th>Δ par graine (moy. ± é.-t.)</th><th>Conclusion</th></tr>" + "".join(rows) + "</table>")


def masking_table(res: dict, m: str) -> str:
    r = res["summary"][m]
    mods = r["modalities"]
    head = "".join(f"<th>sans {MOD_FR[x]}</th>" for x in mods)
    rows = []
    for split, name in (("test", "Test"), ("cold_item_test", "Films froids")):
        full = r[split]["rmse"][0]
        cells = "".join(f"<td>{r['masked'][split][x][0]:.4f} "
                        f"<span class='pm'>({r['masked'][split][x][0] - full:+.4f})</span></td>" for x in mods)
        rows.append(f"<tr><td>{name}</td><td>{full:.4f}</td>{cells}</tr>")
    contrib = ""
    if r.get("contribution"):
        contrib = "<tr><td>Poids moyen (test)</td><td>—</td>" + "".join(
            f"<td>{r['contribution']['test'].get(x, 0):.2f}</td>" for x in mods) + "</tr>"
        contrib += "<tr><td>Poids moyen (froids)</td><td>—</td>" + "".join(
            f"<td>{r['contribution']['cold_item_test'].get(x, 0):.2f}</td>" for x in mods) + "</tr>"
    return f"<table><tr><th>{r['label']}</th><th>complet</th>{head}</tr>{''.join(rows)}{contrib}</table>"


def build() -> Path:
    res = json.loads((ROOT / "reports/results.json").read_text(encoding="utf-8"))
    body = (ROOT / "docs/report/tache4_body.html").read_text(encoding="utf-8")
    s = res["summary"]
    fill = {
        "RESULTS_TABLE": results_table(res), "SECONDARY_TABLE": secondary_table(res),
        "SIGNIFICANCE_TABLE": significance_table(res),
        "MASK_GMU": masking_table(res, "gmu"), "MASK_CONCAT": masking_table(res, "concat"),
        "MASK_LATE": masking_table(res, "late"),
        "IMG_CURVES": img(ROOT / "reports/plots/learning_curves.png"),
        "IMG_RMSE": img(ROOT / "reports/plots/results_rmse.png"),
        "IMG_ERRORS": img(ROOT / "models/eval/gmu_s42/errors.png", "62%"),
        "N_SEEDS": str(len(res["seeds"])), "SEEDS": ", ".join(map(str, res["seeds"])),
        "N_RUNS": str(len(res["seeds"]) * len(res["models"])),
    }
    for m in res["models"]:
        for split, key in (("test", "T"), ("cold_item_test", "C")):
            fill[f"{m}_{key}_RMSE"] = f"{s[m][split]['rmse'][0]:.3f}"
            fill[f"{m}_{key}_NDCG"] = f"{s[m][split]['ndcg@10'][0]:.3f}"
        fill[f"{m}_PARAMS"] = f"{s[m]['n_params']:,}".replace(",", " ")
        fill[f"{m}_SEC"] = f"{s[m]['sec_per_epoch'][0]:.1f}"
    missing = set(re.findall(r"\{\{(\w+)\}\}", body)) - set(fill)
    if missing:
        raise KeyError(f"marqueurs non remplis : {sorted(missing)}")
    body = re.sub(r"\{\{(\w+)\}\}", lambda mt: fill[mt.group(1)], body)
    src = (ROOT / "bilan_projet.html").read_text(encoding="utf-8")
    head = src[:src.index("</style>")]
    head = head.replace("<title>Bilan & Synthèse — Tâches 1 & 2 (Projet 10 Deep Learning)</title>",
                        "<title>Rapport — Tâche 4 (Projet 10 Deep Learning)</title>")
    extra = """
  table.res td, table.res th { font-size: 7.8pt; padding: 4px 6px; }
  td.best { background: #ecfdf5; font-weight: 700; }
  .pm { color: #64748b; font-size: 7pt; }
  td.num { text-align: right; white-space: nowrap; }
  .ok { color: #059669; font-weight: 600; } .warn { color: #d97706; font-weight: 600; }
  pre { background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 6px; padding: 7px 9px; font-size: 7.6pt;
        line-height: 1.35; white-space: pre-wrap; }
  h3 { font-size: 9.8pt; color: #0f172a; margin: 10px 0 5px; }
  ul { margin: 0 0 6px 18px; padding: 0; } li { margin-bottom: 2px; }
"""
    html = head + extra + "</style>\n</head>\n<body>\n" + body + "\n</body>\n</html>\n"
    out = ROOT / "rapport_tache4.html"
    out.write_text(html, encoding="utf-8")
    return out


def to_pdf(html: Path) -> Path | None:
    for exe in (shutil.which("msedge"), r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
                r"C:\Program Files\Google\Chrome\Application\chrome.exe"):
        if exe and Path(exe).exists():
            pdf = html.with_suffix(".pdf")
            subprocess.run([exe, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={pdf}",
                            html.resolve().as_uri()], check=True, capture_output=True, timeout=180)
            return pdf
    return None


if __name__ == "__main__":
    h = build()
    print(h, to_pdf(h))
