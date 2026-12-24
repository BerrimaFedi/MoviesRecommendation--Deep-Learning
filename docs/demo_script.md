# Script de la démonstration (vidéo de secours + soutenance) — 8 à 10 minutes

Enregistrement : **Win + Alt + R** (Xbox Game Bar) ou OBS Studio, écran complet, micro activé.
Avant de commencer : Docker Desktop lancé, terminal dans le dossier du projet, `docker compose up -d` déjà fait
(attendre que http://localhost:8000/health réponde `"status": "ok"`).

| Temps | À l'écran | À dire (résumé) |
|---|---|---|
| 0:00–0:45 | Diapositive titre puis schéma d'architecture (`docs/architecture.md`) | Problème : recommander des films jamais notés ; 3 modalités (affiche, synopsis, métadonnées) + historique. Chaîne complète : collecte → DataOps → entraînement → registre → API → surveillance → réentraînement. |
| 0:45–2:00 | Terminal : `docker/run.sh python -m dvc dag` puis `docker/run.sh python -m dvc status` | Une commande (`dvc repro`) reconstruit tout ; DVC ne relance que ce qui a changé. Données versionnées, 213 contrôles de qualité bloquants. |
| 2:00–2:45 | Terminal : `python -m src.validation.demo_fail` | Échec contrôlé : une note à 7 étoiles injectée → la porte de qualité arrête le pipeline (code 1). |
| 2:45–4:00 | MLflow http://localhost:5000 : expérience `movies-multimodal-t5`, étude Optuna (runs `optuna-gmu-tXX`), puis **Models → movies-recommender** (alias `champion`, tags commit + version des données) | Optimisation équitable (12 essais par variante), 5 graines, modèle final choisi sur des critères explicites et enregistré dans le registre. |
| 4:00–5:30 | Interface http://localhost:8501 : 1) un film du catalogue pour l'utilisateur 1 ; 2) « Nouveau film » avec seulement une affiche et des genres ; cocher « Expliquer » | La prédiction, la confiance, les modalités utilisées / absentes ; un film froid est prédit sans identifiant ; explication par valeurs de Shapley et mots influents. |
| 5:30–6:15 | http://localhost:8000/docs : `POST /predict` avec `{"year": 1500}` → 422 | Validation des entrées (Pydantic), messages d'erreur explicites ; `/health`, `/model-info`, `/metrics`. |
| 6:15–8:00 | Terminal : `python -m src.monitoring.simulate --api http://localhost:8000` ; en parallèle Grafana http://localhost:3000 (tableau « Projet 10 ») et Prometheus http://localhost:9090/alerts | Flux de production dont les affiches deviennent progressivement floues (vignettes basse qualité) : la statistique MMD de l'image monte, l'alerte « DeriveDetectee » se déclenche, puis « ReentrainementDemande ». |
| 8:00–9:00 | Terminal : `cat reports/monitoring/retrain_report.json` (ou lancer `docker/run.sh python -m src.monitoring.retrain`) | Boucle : nouvelles données → challenger → comparaison au champion sur un jeu de référence → promotion dans le registre si le critère est rempli. |
| 9:00–9:30 | Diapositive de conclusion | Résultats clés, limites (notes extrêmes, biais de popularité), perspectives. |

**Si quelque chose échoue pendant la soutenance**, montrer la vidéo et les rapports : `rapport_tache5.pdf`,
`rapport_final.pdf`, `reports/quality_report.html`, `monitor/drift_report.html`.
