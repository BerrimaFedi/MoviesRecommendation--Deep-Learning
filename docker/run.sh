#!/usr/bin/env bash
# Lance une commande dans l'environnement GPU conteneurisé, avec le dépôt monté sur /app.
#   docker/run.sh python -m dvc repro
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
command -v cygpath >/dev/null && ROOT="$(cygpath -m "$ROOT")"     # Git Bash sous Windows
export MSYS_NO_PATHCONV=1
exec docker run --rm --gpus all --shm-size=2g -v "$ROOT:/app" -w /app -e PYTHONUTF8=1 movies-gpu "$@"
