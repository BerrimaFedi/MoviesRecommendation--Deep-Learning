"""Modèles (Tâche 4) : encodeurs, modules de fusion, têtes et assemblage par configuration.

  encoders/   une représentation de dimension d par modalité (adaptateurs sur encodeurs figés, identifiant)
  fusion/     single, concat, late, gmu, attention — même interface : (p, masque) -> (e, poids)
  heads/      tête de régression de la note
  user.py     tour utilisateur (identifiant + historique)
  multimodal.py  assemble le tout à partir de params.yaml (models.<nom>, fusion.*)
"""
