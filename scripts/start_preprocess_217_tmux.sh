#!/usr/bin/env bash
set -euo pipefail

ROOT="${GEMMALUNG_PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
LOG_DIR="${ROOT}/logs"
SESSION="${1:-gemmalung-preprocess-217}"
WORKERS="${WORKERS:-6}"
SKIP_GPUS="${SKIP_GPUS:-6}"
CONDA_SH="${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
CONDA_ENV="${CONDA_ENV:-dcld}"

mkdir -p "${LOG_DIR}"

CMD="if [[ ! -f \"${CONDA_SH}\" ]]; then echo \"missing conda init script: ${CONDA_SH}\"; exit 1; fi && \
source \"${CONDA_SH}\" && \
conda activate \"${CONDA_ENV}\" && \
cd \"${ROOT}\" && \
python run_batch.py --workers ${WORKERS} --skip-gpus ${SKIP_GPUS} 2>&1 | tee ${LOG_DIR}/batch_latest.log"

if tmux has-session -t "${SESSION}" 2>/dev/null; then
  tmux kill-session -t "${SESSION}"
fi

tmux new-session -d -s "${SESSION}" "bash -lc '${CMD}'"
echo "Started tmux session: ${SESSION}"
echo "Tail log: tail -f ${LOG_DIR}/batch_latest.log"
