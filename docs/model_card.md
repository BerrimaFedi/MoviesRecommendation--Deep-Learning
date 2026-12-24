# Fiche modèle — Fusion simple — tardive

> Générée par `src/evaluation/select.py` à partir des résultats ; ne pas éditer à la main.

## Détails du modèle
- **Nom / version** : `movies-recommender` v2 (alias `champion`) — variante `late`, graine 42.
- **Architecture** : encodeurs figés ResNet-50 (affiche, 2 048) et Sentence-BERT all-MiniLM-L6-v2 (synopsis, 384),
  MLP de métadonnées (42), embedding d'identifiant ; adaptateurs vers d = 128 ;
  module de fusion `late` ; tour utilisateur (identifiant + 30 notes passées) ;
  ŷ = μ + b_u + b_i + ⟨u, e⟩/√d, bornée à [0,5 ; 5]. 1,441,256 paramètres, 5.51 Mo.
- **Hyperparamètres** : optimisés par Optuna (TPE, 12 essais), `configs/tuned/late.yaml`.
- **Traçabilité** : commit Git et empreinte de `dvc.lock` en tags du registre MLflow.
- **Auteurs** : Fedi Berrima & Nadia Akhsay — module Deep Learning, Université SESAME, 2026–2027.

## Usage prévu
Prédire la note (0,5–5) qu'un utilisateur donnerait à un film et classer des films pour lui, y compris des films
**sans aucune note** (démarrage à froid) à partir de leur affiche, synopsis et métadonnées. Usage pédagogique.
**Hors périmètre** : usage commercial (conditions TMDB), décisions à fort enjeu, profilage d'individus.

## Données
MovieLens latest-small (100 836 notes, 610 utilisateurs, 9 742 films, 1996–2018) + contenu TMDB ; découpage
chronologique 80/10/10 et 182 films froids (Tâche 3, `configs/split_spec.json`). Voir `reports/data_card.md`.

## Performances (test, 5 graines)
| Ensemble | RMSE | NDCG@10 | IC 95 % RMSE |
|---|---|---|---|
| Films vus (test) | 0.820 ± 0.016 | 0.759 ± 0.006 | [0.7939092516899109, 0.8256189823150635] |
| Films froids | 0.861 ± 0.007 | 0.874 ± 0.003 | [0.8281542062759399, 0.869945764541626] |

### Par sous-groupe (test)
| Sous-groupe | n | RMSE |
|---|---|---|
| sortie < 1980 | 722 | 0.840 |
| sortie 1980–1999 | 2981 | 0.763 |
| sortie ≥ 2000 | 5922 | 0.829 |
| langue anglaise | 8778 | 0.815 |
| autre langue | 853 | 0.756 |
| utilisateur vu en train | 888 | 0.778 |
| utilisateur nouveau | 8743 | 0.813 |
| film peu noté (≤ 5 notes train) | 3492 | 0.833 |
| film très noté (> 50 notes train) | 2316 | 0.835 |

## Efficacité
Latence pour une requête : CPU p50 1.1 ms / p95 1.4 ms
; GPU p50 3.2 ms / p95 9.6 ms.
Quantification int8 dynamique (CPU) : 5.51 → 4.42 Mo, RMSE val
0.8617 → 0.8618.

## Robustesse et limites connues
- Absence d'une modalité : voir `reports/robustness.json` ; le modèle se replie sur les modalités présentes.
- Les notes extrêmes (0,5–1,5 et 5) sont mal prédites (biais vers la moyenne).
- Utilisateurs sans historique : prédiction proche de la moyenne du film (biais).
- Les représentations d'affiche (ResNet ImageNet) apportent peu ; le modèle s'appuie surtout sur les métadonnées.

## Risques et biais
- **Popularité** : les films très notés et anglophones (85 % du catalogue) sont mieux servis.
- **Population** : 610 utilisateurs MovieLens volontaires, non représentatifs ; notes 1996–2018.
- **Bulle de filtre** : recommander selon l'historique renforce les goûts existants.
- **Données** : aucune donnée personnelle directe (utilisateurs pseudonymisés par MovieLens).
- **Vie privée** : les goûts peuvent révéler des caractéristiques sensibles ; en service, identifiants hachés salés,
  journal conservé 90 jours (loi organique n° 2004-63, RGPD) — voir `docs/ia_responsable.md`.

## Déploiement et surveillance
- **Format servi** : TorchScript dans un bundle *pyfunc* MLflow (`models:/movies-recommender@champion`), chargé par
  l'API FastAPI au démarrage (jamais de copie manuelle) ; tests de non-régression et de cohérence entraînement /
  inférence (`tests/test_serving.py`).
- **Entrées** : film du catalogue ou nouveau film (synopsis, affiche, genres, année, durée), toutes facultatives ;
  sortie : note, poids de fusion, confiance heuristique (non calibrée).
- **Surveillance** : MMD² sur les représentations texte / image, PSI et KS sur les métadonnées, taux d'absence par
  modalité, dérive des prédictions, RMSE sur les notes renvoyées (`/feedback`) ; alertes Prometheus.
- **Mise à jour** : boucle champion / challenger (`src/monitoring/retrain.py`) ; promotion seulement si le challenger
  gagne ≥ 0,005 de RMSE sur les données dérivées sans perdre plus de 0,01 sur la validation ; l'ancien champion
  reste disponible sous l'alias `previous` (retour arrière).
