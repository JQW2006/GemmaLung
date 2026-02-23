#!/usr/bin/env bash
set -euo pipefail

ROOT="${GEMMALUNG_PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
SESSION="${1:-gemmalung-postprocess}"
LOG="${ROOT}/logs/postprocess_latest.log"
WORKERS="${WORKERS:-8}"
CONDA_SH="${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
CONDA_ENV="${CONDA_ENV:-dcld}"

cmd="if [[ ! -f \"${CONDA_SH}\" ]]; then echo \"missing conda init script: ${CONDA_SH}\"; exit 1; fi && \
source \"${CONDA_SH}\" && conda activate \"${CONDA_ENV}\" && cd \"${ROOT}\" && \
python run_batch.py --workers ${WORKERS} --skip-segmentation 2>&1 | tee ${LOG}"

tmux kill-session -t "${SESSION}" 2>/dev/null || true
tmux new-session -d -s "${SESSION}" "bash -lc '${cmd}'"
echo "started ${SESSION}"
echo "log: ${LOG}"
