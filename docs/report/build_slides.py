"""Génère les diapositives de soutenance (HTML 16:9 → PDF), remplies depuis reports/*.json.

  python docs/report/build_slides.py
Sortie : soutenance.html, soutenance.pdf
"""
from __future__ import annotations

import json
from pathlib import Path

from build_tache4 import ROOT, img, to_pdf  # noqa: E402

CSS = """
@page { size: 1280px 720px; margin: 0; }
* { box-sizing: border-box; }
body { margin: 0; font-family: 'Segoe UI', Roboto, Arial, sans-serif; color: #0f172a; }
.s { width: 1280px; height: 720px; padding: 44px 60px; page-break-after: always; position: relative; overflow: hidden; }
.s h2 { font-size: 30px; margin: 0 0 18px; color: #1e3a8a; border-bottom: 3px solid #3b82f6; padding-bottom: 8px; }
.s p, .s li { font-size: 20px; line-height: 1.45; } .s ul { margin: 0; padding-left: 26px; }
.foot { position: absolute; bottom: 16px; left: 60px; right: 60px; font-size: 12px; color: #94a3b8;
        display: flex; justify-content: space-between; }
.title { background: linear-gradient(135deg, #1e3a8a, #3b82f6); color: white; }
.title h1 { font-size: 46px; margin: 150px 0 12px; } .title p { font-size: 22px; color: #dbeafe; }
.cols { display: grid; grid-template-columns: 1fr 1fr; gap: 30px; align-items: start; }
.kpis { display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; margin: 10px 0 24px; }
.kpi { border: 1px solid #cbd5e1; border-radius: 10px; padding: 14px; text-align: center; background: #f8fafc; }
.kpi b { display: block; font-size: 30px; color: #1d4ed8; } .kpi span { font-size: 14px; color: #475569; }
table { border-collapse: collapse; width: 100%; font-size: 16px; } th, td { border-bottom: 1px solid #e2e8f0; padding: 6px 8px; text-align: left; }
th { background: #eff6ff; } td.best { background: #ecfdf5; font-weight: 700; }
.box { display: inline-block; border: 2px solid #3b82f6; border-radius: 8px; padding: 8px 14px; margin: 6px; font-size: 18px; background: #eff6ff; }
img { max-height: 470px; object-fit: contain; }
.stack img { display: block; width: auto !important; max-width: 100%; height: 270px; margin: 0 auto 10px; }
"""

MOD_LABEL = {"bias": "Biais", "text": "Texte", "image": "Image", "meta": "Méta", "id": "Identifiant (CF)",
             "concat": "Concat", "late": "Fusion tardive", "gmu": "GMU"}


def load(p: str) -> dict:
    return json.loads((ROOT / p).read_text(encoding="utf-8"))


def opt(p: str) -> dict | None:
    q = ROOT / p
    return json.loads(q.read_text(encoding="utf-8")) if q.exists() else None


def build() -> Path:
    res, sel = load("reports/results.json"), load("reports/selection.json")
    s, chosen = res["summary"], sel["chosen"]
    lt, sim, rt = opt("reports/loadtest.json"), opt("reports/monitoring/simulation.json"), opt("reports/monitoring/retrain_report.json")
    best_c = min(res["models"], key=lambda m: s[m]["cold_item_test"]["rmse"][0])
    best_t = min(res["models"], key=lambda m: s[m]["test"]["rmse"][0])
    rows = "".join(f"<tr><td>{MOD_LABEL.get(m, m)}</td><td{' class=best' if m == best_t else ''}>{s[m]['test']['rmse'][0]:.3f} ± "
                   f"{s[m]['test']['rmse'][1]:.3f}</td><td{' class=best' if m == best_c else ''}>{s[m]['cold_item_test']['rmse'][0]:.3f} ± "
                   f"{s[m]['cold_item_test']['rmse'][1]:.3f}</td><td>{s[m]['test']['ndcg@10'][0]:.3f}</td></tr>" for m in res["models"])
    p95 = f"{lt['catalogue']['p95_ms']:.0f} ms" if lt else "n/d"
    rps = f"{lt['catalogue']['throughput_rps']:.0f} req/s" if lt else "n/d"
    first_alert = next((t["phase"] for t in sim or [] if "image_embedding" in t["monitor"]["alerts"]), None)
    sim_txt = (f"Alerte de dérive image levée à la phase {first_alert} (affiches floues, rayon {sim[first_alert]['level']:g})"
               if sim and first_alert is not None else "Simulation : voir rapport")
    rt_txt = "n/d"
    if rt and "promote" in rt:
        rt_txt = "challenger promu (v3)" if rt["promote"] else "challenger non promu"
        if rt.get("rollback"):
            rt_txt += (f", puis retour arrière vers v{rt['rollback']['champion']} après revue (moins bon à flou modéré) ; "
                       "règle corrigée : gain moyen sur tous les niveaux de dérive")
    P = lambda path, w="100%": img(ROOT / path, w) if (ROOT / path).exists() else ""  # noqa: E731
    foot = "<div class='foot'><span>Projet 10 — Recommandation multimodale · F. Berrima &amp; N. Akhsay · ING5 DS-A</span><span>{n}</span></div>"
    slides = [
        ("title", "<h1>Recommandation de films multimodale</h1><p>Texte · Image · Métadonnées · Filtrage collaboratif — "
                  "de la collecte au service surveillé</p><p style='margin-top:120px'>Fedi Berrima &amp; Nadia Akhsay — ING5 DS-A<br>"
                  "Module Deep Learning · Université SESAME · Encadrante : Aroua Hedhili · 2026–2027</p>"),
        ("", "<h2>Le problème : le démarrage à froid</h2><div class='kpis'><div class='kpi'><b>1,70 %</b><span>matrice remplie</span></div>"
             "<div class='kpi'><b>3</b><span>notes médianes par film</span></div><div class='kpi'><b>66 %</b><span>films ≤ 5 notes</span></div>"
             "<div class='kpi'><b>9 742</b><span>films MovieLens</span></div></div><ul><li>Le filtrage collaboratif ne sait rien d'un "
             "film jamais noté.</li><li>Idée : décrire le film par son <b>contenu</b> — synopsis (Sentence-BERT), affiche "
             "(ResNet-50), métadonnées (genres, année, durée…) — et fusionner avec l'identifiant quand il existe.</li>"
             "<li>Évaluation stricte : films <b>froids</b> absents de l'entraînement.</li></ul>"),
        ("", "<h2>Données et pipeline</h2><div class='cols'><ul><li>MovieLens latest-small : 610 utilisateurs, 100 836 notes</li>"
             "<li>TMDB : synopsis, affiches, métadonnées (API, jeton en variable d'environnement)</li><li>DVC : ingestion → nettoyage "
             "→ découpage figé → caractéristiques → entraînement → évaluation</li><li>Données jamais redistribuées</li></ul>"
             "<div><span class='box'>MovieLens + TMDB</span>→<span class='box'>DVC</span>→<span class='box'>Caractéristiques figées</span><br>"
             "→<span class='box'>Entraînement (Optuna, MLflow)</span>→<span class='box'>Registre</span>→<span class='box'>API + monitoring</span></div></div>"),
        ("", "<h2>Les modèles : fusion masquée à 4 voies</h2><ul><li>Projection de chaque modalité (texte 384, image 2048, "
             "méta 42, identifiant) dans un espace commun</li><li>Trois fusions comparées : <b>tardive</b> (têtes unimodales pondérées, retenue), concaténation, <b>GMU</b> (porte apprise) ; modalités absentes "
             "masquées → robustesse aux manques</li><li>Utilisateur : identifiant + 30 dernières notes</li><li>Note = μ + b<sub>u</sub> + "
             "w·e + ⟨u, e⟩/√d ; pertes auxiliaires unimodales et contrastive ; <i>modality dropout</i></li>"
             "<li>Baselines : biais, unimodales (texte, image, méta, identifiant)</li></ul>"),
        ("", f"<h2>Optimisation équitable (Optuna)</h2><div class='cols'><ul><li>TPE + MedianPruner</li><li>Même budget "
             f"pour chaque modèle, baselines comprises</li><li>Chaque essai suivi dans MLflow</li><li>Importance des "
             f"hyperparamètres (fANOVA)</li></ul>{P('reports/plots/tuning.png')}</div>"),
        ("", f"<h2>Résultats sur {len(res['seeds'])} graines</h2><table><tr><th>Modèle</th><th>RMSE test</th><th>RMSE froids</th>"
             f"<th>NDCG@10 test</th></tr>{rows}</table><p style='font-size:15px'>IC 95 % bootstrap, Wilcoxon par graine et par "
             f"utilisateur : voir rapport.</p>"),
        ("", f"<h2>Ablations et robustesse</h2><div class='stack'>{P('reports/plots/ablation.png')}{P('reports/plots/robust_missing_cold_item_test.png')}</div>"),
        ("", f"<h2>Explicabilité</h2><div class='stack'>{P('reports/explain/shapley.png')}{P('reports/explain/intra_modalite.png')}</div>"),
        ("", f"<h2>Choix du modèle final : {chosen}</h2><ul><li>Règle fixée à l'avance : {sel['rule']}</li>"
             f"<li>Meilleure RMSE validation (0,857), meilleure à froid et la plus robuste à 50 % d'absences</li><li>Quantification int8 testée</li>"
             f"<li>Enregistré dans le registre MLflow : <code>movies-recommender@champion</code></li></ul>"),
        ("", f"<h2>Service en production</h2><div class='kpis'><div class='kpi'><b>{p95}</b><span>p95 /predict (catalogue)</span></div>"
             f"<div class='kpi'><b>{rps}</b><span>débit (4 clients)</span></div><div class='kpi'><b>6</b><span>services Compose</span></div>"
             f"<div class='kpi'><b>TorchScript</b><span>export testé</span></div></div><ul><li>FastAPI : /predict, /explain, /feedback, "
             f"/health, /model-info, /metrics</li><li>Modèle chargé depuis l'alias <code>champion</code>, jamais copié à la main</li>"
             f"<li>Images multi-étapes non-root ; CI/CD GitHub Actions → GHCR</li><li>Interface Streamlit</li></ul>"),
        ("", f"<h2>Surveillance et réentraînement</h2><div class='cols'><div>{P('reports/monitoring/simulation.png')}</div><ul>"
             f"<li>MMD² sur les représentations, PSI/KS sur les métadonnées, taux d'absence, dérive des prédictions, RMSE réelle</li>"
             f"<li>{sim_txt}</li><li>Boucle champion / challenger : {rt_txt}</li><li>Prometheus + Grafana, règles d'alerte</li></ul></div>"),
        ("", "<h2>IA responsable</h2><ul><li>Risques : inférence d'attributs sensibles, ré-identification, biais de popularité "
             "et de langue, bulle de filtre</li><li>Pseudonymisation SHA-256 salée, minimisation, conservation 90 jours</li>"
             "<li>Loi organique tunisienne n° 2004-63 (déclaration INPDP) et RGPD</li><li>Model card et data card à jour</li></ul>"),
        ("", "<h2>Bilan et perspectives</h2><ul><li>Système complet et reproductible : DVC, MLflow, Docker, CI/CD, surveillance</li>"
             "<li>Le contenu aide surtout sur les films froids</li><li>Limites : petit jeu de données, encodeurs figés, "
             "confiance non calibrée</li><li>Suite : CLIP, calibration, test A/B, diversité</li></ul>"
             "<p style='margin-top:40px;font-size:26px;text-align:center'><b>Merci — démonstration</b></p>"),
    ]
    html = "".join(f"<section class='s {c}'>{b}{foot.format(n=i + 1) if c != 'title' else ''}</section>" for i, (c, b) in enumerate(slides))
    out = ROOT / "soutenance.html"
    out.write_text(f"<!doctype html><html lang='fr'><head><meta charset='utf-8'><title>Soutenance — Projet 10</title>"
                   f"<style>{CSS}</style></head><body>{html}</body></html>", encoding="utf-8")
    return out


if __name__ == "__main__":
    h = build()
    print(h, to_pdf(h))
