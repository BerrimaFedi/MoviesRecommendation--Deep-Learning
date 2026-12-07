# Résultats — Tâche 4 (3 graines : 42, 43, 44)

## Test (films vus) et films froids

| Modèle | Modalités | RMSE test ↓ | NDCG@10 test ↑ | RMSE froids ↓ | NDCG@10 froids ↑ | Paramètres | s / époque |
|---|---|---|---|---|---|---|---|
| Biais (μ + b_u + b_i) | — | 0.8633 ± 0.0295 | 0.7265 ± 0.0088 | 0.9193 ± 0.0103 | 0.8368 ± 0.0014 | 142 362 | 9.4 |
| Unimodal — texte | texte | 0.8647 ± 0.0264 | 0.7317 ± 0.0008 | 0.8962 ± 0.0018 | 0.8556 ± 0.0014 | 432 144 | 23.5 |
| Unimodal — image | image | 0.8655 ± 0.0373 | 0.7260 ± 0.0036 | 0.9146 ± 0.0041 | 0.8358 ± 0.0064 | 861 456 | 30.0 |
| Unimodal — métadonnées | méta | 0.8434 ± 0.0060 | 0.7578 ± 0.0221 | 0.8627 ± 0.0359 | 0.8790 ± 0.0088 | 371 428 | 16.2 |
| Collaboratif — identifiant | identifiant | 0.9527 ± 0.0299 | 0.7286 ± 0.0156 | 1.1884 ± 0.2313 | 0.8270 ± 0.0069 | 2 300 944 | 13.9 |
| Fusion simple — concaténation | texte + image + méta + identifiant | 0.8129 ± 0.0151 | 0.7549 ± 0.0125 | 0.8713 ± 0.0120 | 0.8742 ± 0.0049 | 3 298 532 | 30.8 |
| Fusion simple — tardive | texte + image + méta + identifiant | 0.8276 ± 0.0232 | 0.7582 ± 0.0090 | 0.8654 ± 0.0037 | 0.8737 ± 0.0041 | 2 969 832 | 29.8 |
| Fusion retenue — GMU masquée | texte + image + méta + identifiant | 0.8426 ± 0.0415 | 0.7497 ± 0.0274 | 0.8595 ± 0.0084 | 0.8738 ± 0.0056 | 4 348 900 | 40.2 |
| Popularité (classement seul) | — | — | 0.6926 | — | 0.8242 | 0 | — |

## Significativité (bootstrap apparié, IC 95 % de RMSE(a) − RMSE(b))

- gmu vs meta (test) : Δ = -0.0100 [-0.0163 ; -0.0037] ; par graine -0.0008 ± 0.0355
- gmu vs meta (cold_item_test) : Δ = -0.0009 [-0.0081 ; +0.0066] ; par graine -0.0032 ± 0.0335
- gmu vs concat (test) : Δ = +0.0286 [+0.0250 ; +0.0322] ; par graine +0.0297 ± 0.0416
- gmu vs concat (cold_item_test) : Δ = -0.0076 [-0.0123 ; -0.0032] ; par graine -0.0118 ± 0.0163
- gmu vs late (test) : Δ = +0.0044 [-0.0004 ; +0.0088] ; par graine +0.0150 ± 0.0241
- gmu vs late (cold_item_test) : Δ = -0.0079 [-0.0132 ; -0.0020] ; par graine -0.0059 ± 0.0076
- concat vs meta (test) : Δ = -0.0386 [-0.0449 ; -0.0327] ; par graine -0.0306 ± 0.0152
- concat vs meta (cold_item_test) : Δ = +0.0068 [+0.0003 ; +0.0135] ; par graine +0.0086 ± 0.0478

## Masquage d'une modalité au test — Fusion simple — concaténation

| Ensemble | complet | sans texte | sans image | sans méta | sans identifiant |
|---|---|---|---|---|---|
| test | 0.8129 | 0.8127 | 0.8136 | 0.8304 | 0.8137 |
| cold_item_test | 0.8713 | 0.8749 | 0.8678 | 0.9027 | 0.8713 |

Poids moyens de la fusion : test : texte 0.27, image 0.27, méta 0.27, identifiant 0.20 ; cold_item_test : texte 0.33, image 0.33, méta 0.33, identifiant 0.00

## Masquage d'une modalité au test — Fusion simple — tardive

| Ensemble | complet | sans texte | sans image | sans méta | sans identifiant |
|---|---|---|---|---|---|
| test | 0.8276 | 0.8424 | 0.8434 | 0.8507 | 0.8153 |
| cold_item_test | 0.8654 | 0.8730 | 0.8551 | 0.9122 | 0.8654 |

Poids moyens de la fusion : test : texte 0.28, image 0.27, méta 0.31, identifiant 0.15 ; cold_item_test : texte 0.33, image 0.31, méta 0.36, identifiant 0.00

## Masquage d'une modalité au test — Fusion retenue — GMU masquée

| Ensemble | complet | sans texte | sans image | sans méta | sans identifiant |
|---|---|---|---|---|---|
| test | 0.8426 | 0.8400 | 0.8381 | 0.8515 | 0.8380 |
| cold_item_test | 0.8595 | 0.8640 | 0.8551 | 0.8900 | 0.8595 |

Poids moyens de la fusion : test : texte 0.24, image 0.16, méta 0.25, identifiant 0.35 ; cold_item_test : texte 0.37, image 0.26, méta 0.38, identifiant 0.00
