# Architecture du système

```mermaid
flowchart LR
  subgraph Collecte["Collecte (T1–T2)"]
    ML[MovieLens] --> ING[ingest_*]
    TMDB[API TMDB + affiches] --> ING
    KAG[Kaggle] --> ING
    INBOX[inbox/ données tierces] --> ING
  end
  subgraph DataOps["DataOps (T3) — DVC"]
    ING --> VR[validate_raw] --> PRE[preprocess_* par modalité] --> AL[align] --> SP[split figé] --> VP[validate_processed]
    VP --> FE[extract_features ResNet-50 / MiniLM]
  end
  subgraph Modelisation["Modélisation (T4–T5)"]
    FE --> OPT[optimize Optuna] --> TR[train × graines] --> EV[evaluate] --> CMP[compare]
    EV --> ABL[ablation] & ROB[robustness] & XAI[explain]
    CMP --> SEL[select]
    TR -. runs .-> MLF[(MLflow tracking)]
  end
  subgraph Service["Service (T6) — docker compose"]
    SEL --> REG[(Registre MLflow<br/>alias champion)]
    REG --> API[API FastAPI<br/>/predict /explain /health /metrics]
    UI[Streamlit] --> API
    API --> LOG[(journal pseudonymisé)]
    LOG --> MON[drift_monitor<br/>MMD, PSI, KS, RMSE]
    API --> PROM[Prometheus] --> GRAF[Grafana]
    MON --> PROM
  end
  MON -- alerte persistante --> RT[retrain.py<br/>challenger vs champion]
  RT -- promotion --> REG
  RT -- nouvelles données --> FE
```

| Brique | Technologie | Rôle |
|---|---|---|
| Versionnement données / pipeline | DVC 3 (`dvc.yaml`, `dvc.lock`, remote) | Reproductibilité, ré-exécution sélective |
| Environnement | Docker (`docker/Dockerfile.gpu`, `Dockerfile.api`, `Dockerfile.ui`) | Identique en local, CI et production |
| Suivi d'expériences | MLflow tracking + registre de modèles | Runs, artefacts, version « champion » |
| Optimisation | Optuna (TPE + élagage médian) | Budget fixe, équitable entre variantes |
| Service | FastAPI + Uvicorn, Pydantic | Inférence multimodale, validation |
| Interface | Streamlit | Démonstration |
| Surveillance | prometheus_client, Prometheus, Grafana, moniteur maison (MMD, PSI, KS) | Service et modèle |
| CI/CD | GitHub Actions (`ci.yml`, `docker.yml`, `deploy.yml`) | Tests, image testée, ghcr.io, release |
