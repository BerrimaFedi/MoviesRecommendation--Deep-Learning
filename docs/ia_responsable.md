# IA responsable — risques, biais et données personnelles

> Projet 10 (recommandation multimodale de films) — Tâche 6, partie E. Document de référence du rapport final.

## 1. Usage prévu et limites à communiquer

**Usage prévu** : prédire la note qu'un utilisateur donnerait à un film et classer des films pour lui, y compris des
films sans aucune note (démarrage à froid), à partir de l'affiche, du synopsis, des métadonnées et de l'historique de
notes. Contexte pédagogique (Université SESAME, module Deep Learning).

**Limites à afficher aux utilisateurs** (interface et `/model-info`) :
- la note prédite est une **estimation** (erreur typique ≈ 0,8 étoile) ; la confiance renvoyée est une heuristique
  (couverture des modalités × accord entre têtes unimodales), **non calibrée** ;
- les notes extrêmes (≤ 1,5 ou 5) sont mal prédites : le modèle tire vers la moyenne ;
- sans historique, la prédiction repose surtout sur le film (peu personnalisée) ;
- le modèle a appris sur 610 utilisateurs MovieLens (1996–2018) : goûts anciens, majoritairement anglophones.

## 2. Analyse des risques

| Risque | Description | Gravité | Mesures |
|---|---|---|---|
| Inférence de caractéristiques sensibles | Les goûts cinématographiques peuvent révéler des opinions, une religion ou l'orientation sexuelle (attaque connue sur des notes de films « anonymisées »). | Élevée | Pas d'export des profils ; journaux pseudonymisés ; aucune donnée démographique traitée ; usage de profilage hors périmètre. |
| Ré-identification | Une suite de notes datées est quasi unique et peut être recoupée avec des notes publiques. | Moyenne | Identifiants hachés salés dans les journaux ; durée de conservation limitée ; pas de publication des journaux. |
| Biais de popularité | Les films très notés et anglophones (85 % du catalogue) sont mieux prédits ; les films rares le sont moins (RMSE plus élevée, voir rapport Tâche 5). | Moyenne | Évaluation par sous-groupe publiée dans la fiche modèle ; modalités de contenu pour les films froids. |
| Bulle de filtre | Recommander d'après l'historique renforce les goûts existants. | Faible à moyenne | Usage pédagogique ; diversification possible (hors périmètre). |
| Manipulation | Une affiche ou un synopsis conçus pour obtenir une note haute (contenu adverse). | Faible | Validation des entrées ; surveillance de dérive des représentations ; pas d'enjeu financier. |
| Conséquence d'une erreur | Mauvaise recommandation de film : faible enjeu individuel, aucune décision juridique ou financière. | Faible | Aucune décision automatisée à effet significatif. |
| Propriété des données | Affiches et synopsis TMDB : usage soumis aux conditions de l'API (usage commercial interdit sans accord) ; MovieLens interdit la redistribution. | Moyenne | Pas de redistribution des données ; images de service publiées sans données ; attribution TMDB. |
| Dérive silencieuse | Les entrées de production changent (affiches, vocabulaire) et la qualité baisse sans alerte. | Moyenne | Surveillance par modalité, alertes Prometheus, boucle de réentraînement. |

## 3. Données personnelles

### 3.1 Données traitées

| Donnée | Source | Personnelle ? | Traitement |
|---|---|---|---|
| Identifiant utilisateur, notes, horodatages | MovieLens (GroupLens) | Oui : pseudonymes (aucun nom ni courriel), mais comportement ré-identifiable | Entraînement ; profils (30 dernières notes) dans le bundle du modèle |
| Requêtes de l'API (identifiant, historique fourni, affiche, synopsis) | Utilisateurs du service | L'identifiant et l'historique oui ; affiche et synopsis décrivent un film | Prédiction en mémoire ; **rien de brut n'est conservé** |
| Journal de production | API | Pseudonymisé | Haché salé de l'identifiant, film, prédiction, confiance, masques, 16 axes ACP des représentations, latence |
| Vraies notes (/feedback) | Utilisateurs | Oui, liées à une requête | Mesure de performance, réentraînement |
| Contenu TMDB (affiches, synopsis, métadonnées) | API TMDB | Non (œuvres) — les affiches montrent des personnalités publiques | Représentations figées ; données brutes non redistribuées |

### 3.2 Minimisation et protection
- **Minimisation** : pas de donnée démographique ; l'API n'exige aucun identifiant (nouvel utilisateur accepté) ;
  l'affiche et le synopsis reçus ne sont jamais écrits sur disque ; le journal ne garde qu'une projection ACP à 16
  dimensions, non inversible vers l'image ou le texte.
- **Pseudonymisation** : identifiant remplacé par SHA-256(sel + identifiant) tronqué ; le sel (`PSEUDO_SALT`) est un
  secret de déploiement. Une donnée pseudonymisée reste une donnée personnelle.
- **Conservation** : journal de production conservé **90 jours** (fenêtres de surveillance et réentraînement), puis
  agrégé (statistiques par fenêtre) ; les vraies notes ne servent au réentraînement qu'avec l'accord de l'utilisateur.
- **Sécurité** : conteneurs sans privilèges root ; identifiants (TMDB, Grafana, sel) en variables d'environnement,
  jamais dans le dépôt ; journaux dans un volume Docker non exposé ; accès Grafana anonyme en lecture seule.
- **Droits** : accès, rectification et opposition via l'identifiant MovieLens ; suppression = retrait des notes de
  l'historique du bundle puis réentraînement.

### 3.3 Cadre légal
- **Tunisie — loi organique n° 2004-63 du 27 juillet 2004** : le traitement de données à caractère personnel doit
  servir une **finalité déterminée et légitime**, se limiter aux données **nécessaires** à cette finalité, reposer en
  principe sur le **consentement** de la personne, garantir ses droits d'**accès, de rectification et d'opposition**,
  assurer la **sécurité** des données et limiter leur **durée de conservation**. Le traitement doit être déclaré au
  préalable à l'**Instance nationale de protection des données personnelles (INPDP)**. Dans un déploiement réel, ce
  service relèverait de cette déclaration (profils de préférences d'utilisateurs).
- **Comparaison RGPD (UE 2016/679)** : principes de l'article 5 (licéité, limitation des finalités, minimisation,
  limitation de la conservation, intégrité et confidentialité) ; base légale de l'article 6 (consentement ou intérêt
  légitime) ; protection des données dès la conception (article 25) ; les données pseudonymisées restent des données
  personnelles (considérant 26) ; la recommandation de films n'est pas une décision produisant des effets juridiques
  ou significatifs au sens de l'article 22. Une analyse d'impact (article 35) ne serait probablement pas obligatoire,
  sauf profilage à grande échelle.
- **Données d'entraînement** : MovieLens est fourni pour la recherche, sans redistribution ; TMDB impose l'attribution
  et restreint l'usage commercial. Le projet reste académique et ne redistribue aucune donnée.
