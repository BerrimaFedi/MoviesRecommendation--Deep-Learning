#!/usr/bin/env bash
# Enchaînement de la Tâche 5 (calculs) : attend la fin d'Optuna, entraîne, compare, sélectionne,
# puis ablation / robustesse / explicabilité sur le modèle retenu. Journal : logs/t5_chain.log
set -uo pipefail
cd "$(dirname "$0")/.."
R=docker/run.sh
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a logs/t5_chain.log; }
log "attente de la fin d'Optuna (7 fichiers configs/tuned)"
while [ "$(ls configs/tuned/*.yaml 2>/dev/null | wc -l)" -lt 7 ] || docker ps --no-trunc --format '{{.Command}}' | grep -q 'run_matrix --step optimize'; do sleep 60; done
log "Optuna terminé"
$R python -m dvc commit -f optimize >> logs/t5_chain.log 2>&1
log "entraînement 8 modèles x 5 graines"
$R python -m src.training.run_matrix --workers 3 >> logs/t5_chain.log 2>&1 || { log "ÉCHEC run_matrix"; exit 1; }
log "comparaison"
$R python -m dvc repro compare >> logs/t5_chain.log 2>&1 || { log "ÉCHEC compare"; exit 1; }
log "sélection + registre"
$R python -m src.evaluation.select >> logs/t5_chain.log 2>&1 || { log "ÉCHEC select"; exit 1; }
CHOSEN=$($R python -c "import json;print(json.load(open('reports/selection.json'))['chosen'])" | tail -1)
log "modèle retenu : $CHOSEN"
sed -i "s/^  model: [a-z]*  *# fixé après la sélection/  model: $CHOSEN                      # fixé après la sélection/" configs/params.yaml
log "robustesse + ablation (parallèle)"
$R python -m src.evaluation.robustness >> logs/t5_robust.log 2>&1 &
P1=$!
$R python -m src.evaluation.ablation >> logs/t5_ablation.log 2>&1 &
P2=$!
wait $P1 || log "ÉCHEC robustness"
log "robustesse terminée ; explicabilité"
$R python -m src.explain.explain >> logs/t5_explain.log 2>&1 || log "ÉCHEC explain"
wait $P2 || log "ÉCHEC ablation"
log "ablation terminée ; fiche modèle"
$R python -m src.evaluation.select --card-only >> logs/t5_chain.log 2>&1
$R python -m dvc commit -f select robustness explain ablation >> logs/t5_chain.log 2>&1
log "FIN"
