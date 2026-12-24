"""Modèle MLflow « pyfunc » : le bundle complet, chargé depuis le registre par l'API.

  m = mlflow.pyfunc.load_model("models:/movies-recommender@champion")
  m.predict(pd.DataFrame({"user_id": [1], "movie_id": [1]}))      # notes prédites (catalogue)
  m.unwrap_python_model().predictor.predict(...)                   # requête complète (API)
"""
from __future__ import annotations

from typing import Any

import mlflow.pyfunc
import pandas as pd


class RecommenderModel(mlflow.pyfunc.PythonModel):
    def load_context(self, context: Any) -> None:
        from src.serving.predictor import Predictor

        version = context.model_config.get("version", "registry") if getattr(context, "model_config", None) else "registry"
        self.predictor = Predictor(context.artifacts["bundle"], version=version)

    def predict(self, context: Any, model_input: pd.DataFrame, params: dict | None = None) -> pd.Series:
        return pd.Series([self.predictor.predict(user_id=int(r.user_id), movie_id=int(r.movie_id))["prediction"]
                          for r in model_input.itertuples()], name="prediction")
