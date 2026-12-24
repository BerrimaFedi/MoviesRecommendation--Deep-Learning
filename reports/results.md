# Résultats — Tâche 4 (5 graines : 42, 43, 44, 45, 46)

## Test (films vus) et films froids

| Modèle | Modalités | RMSE test ↓ | NDCG@10 test ↑ | RMSE froids ↓ | NDCG@10 froids ↑ | Paramètres | s / époque |
|---|---|---|---|---|---|---|---|
| Biais (μ + b_u + b_i) | — | 0.8764 ± 0.0489 | 0.7268 ± 0.0064 | 0.9232 ± 0.0126 | 0.8362 ± 0.0016 | 142 362 | 7.5 |
| Unimodal — texte | texte | 0.8354 ± 0.0150 | 0.7285 ± 0.0080 | 0.8958 ± 0.0038 | 0.8537 ± 0.0017 | 432 144 | 15.1 |
| Unimodal — image | image | 0.8456 ± 0.0148 | 0.7262 ± 0.0084 | 0.8988 ± 0.0049 | 0.8410 ± 0.0055 | 181 968 | 9.9 |
| Unimodal — métadonnées | méta | 0.8174 ± 0.0069 | 0.7406 ± 0.0117 | 0.8689 ± 0.0106 | 0.8725 ± 0.0063 | 60 580 | 10.2 |
| Collaboratif — identifiant | identifiant | 0.9087 ± 0.0713 | 0.7309 ± 0.0138 | 0.9869 ± 0.0702 | 0.8161 ± 0.0315 | 2 300 944 | 13.0 |
| Fusion simple — concaténation | texte + image + méta + identifiant | 0.8116 ± 0.0052 | 0.7555 ± 0.0063 | 0.8669 ± 0.0026 | 0.8699 ± 0.0032 | 1 523 684 | 21.3 |
| Fusion simple — tardive | texte + image + méta + identifiant | 0.8204 ± 0.0162 | 0.7593 ± 0.0062 | 0.8613 ± 0.0074 | 0.8739 ± 0.0034 | 1 441 256 | 26.7 |
| Fusion retenue — GMU masquée | texte + image + méta + identifiant | 0.8237 ± 0.0225 | 0.7493 ± 0.0084 | 0.8656 ± 0.0083 | 0.8669 ± 0.0030 | 1 786 724 | 32.8 |
| Popularité (classement seul) | — | — | 0.6926 | — | 0.8242 | 0 | — |

## Significativité (bootstrap apparié, IC 95 % de RMSE(a) − RMSE(b))

- gmu vs meta (test) : Δ = -0.0063 [-0.0118 ; -0.0004] ; par graine +0.0063 ± 0.0250 (Wilcoxon graines p = 0.625 ; Wilcoxon utilisateurs p = 0.067)
- gmu vs meta (cold_item_test) : Δ = -0.0085 [-0.0139 ; -0.0032] ; par graine -0.0032 ± 0.0106 (Wilcoxon graines p = 0.625 ; Wilcoxon utilisateurs p = 0.05)
- gmu vs concat (test) : Δ = +0.0035 [+0.0012 ; +0.0059] ; par graine +0.0121 ± 0.0234 (Wilcoxon graines p = 0.438 ; Wilcoxon utilisateurs p = 0.57)
- gmu vs concat (cold_item_test) : Δ = -0.0048 [-0.0079 ; -0.0019] ; par graine -0.0013 ± 0.0069 (Wilcoxon graines p = 1.000 ; Wilcoxon utilisateurs p = 0.52)
- gmu vs late (test) : Δ = -0.0099 [-0.0130 ; -0.0070] ; par graine +0.0033 ± 0.0353 (Wilcoxon graines p = 0.812 ; Wilcoxon utilisateurs p = 0.46)
- gmu vs late (cold_item_test) : Δ = +0.0036 [-0.0010 ; +0.0084] ; par graine +0.0043 ± 0.0118 (Wilcoxon graines p = 0.812 ; Wilcoxon utilisateurs p = 0.0019)
- concat vs meta (test) : Δ = -0.0099 [-0.0158 ; -0.0037] ; par graine -0.0058 ± 0.0090 (Wilcoxon graines p = 0.438 ; Wilcoxon utilisateurs p = 0.079)
- concat vs meta (cold_item_test) : Δ = -0.0037 [-0.0083 ; +0.0011] ; par graine -0.0019 ± 0.0107 (Wilcoxon graines p = 0.812 ; Wilcoxon utilisateurs p = 0.17)

## Masquage d'une modalité au test — Fusion simple — concaténation

| Ensemble | complet | sans texte | sans image | sans méta | sans identifiant |
|---|---|---|---|---|---|
| test | 0.8116 | 0.8169 | 0.8146 | 0.8308 | 0.8086 |
| cold_item_test | 0.8669 | 0.8696 | 0.8619 | 0.8997 | 0.8669 |

Poids moyens de la fusion : test : texte 0.27, image 0.27, méta 0.27, identifiant 0.20 ; cold_item_test : texte 0.33, image 0.33, méta 0.33, identifiant 0.00

## Masquage d'une modalité au test — Fusion simple — tardive

| Ensemble | complet | sans texte | sans image | sans méta | sans identifiant |
|---|---|---|---|---|---|
| test | 0.8204 | 0.8300 | 0.8244 | 0.8350 | 0.8310 |
| cold_item_test | 0.8613 | 0.8650 | 0.8575 | 0.9044 | 0.8613 |

Poids moyens de la fusion : test : texte 0.21, image 0.24, méta 0.31, identifiant 0.25 ; cold_item_test : texte 0.27, image 0.32, méta 0.41, identifiant 0.00

## Masquage d'une modalité au test — Fusion retenue — GMU masquée

| Ensemble | complet | sans texte | sans image | sans méta | sans identifiant |
|---|---|---|---|---|---|
| test | 0.8237 | 0.8228 | 0.8236 | 0.8275 | 0.8182 |
| cold_item_test | 0.8656 | 0.8680 | 0.8619 | 0.8947 | 0.8656 |

Poids moyens de la fusion : test : texte 0.19, image 0.19, méta 0.22, identifiant 0.40 ; cold_item_test : texte 0.32, image 0.32, méta 0.36, identifiant 0.00
