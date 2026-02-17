#!/usr/bin/env bash
set -euo pipefail

ROOT="/staff/jiaqiwei/DCLD/GemmaLung"
LOG_DIR="${ROOT}/logs"
SESSION="${1:-gemmalung-preprocess-217}"
WORKERS="${WORKERS:-6}"
SKIP_GPUS="${SKIP_GPUS:-6}"

mkdir -p "${LOG_DIR}"

CMD="source /staff/jiaqiwei/miniconda3/etc/profile.d/conda.sh && \
conda activate dcld && \
cd ${ROOT} && \
python run_batch.py --workers ${WORKERS} --skip-gpus ${SKIP_GPUS} 2>&1 | tee ${LOG_DIR}/batch_latest.log"

if tmux has-session -t "${SESSION}" 2>/dev/null; then
  tmux kill-session -t "${SESSION}"
fi

tmux new-session -d -s "${SESSION}" "bash -lc '${CMD}'"
echo "Started tmux session: ${SESSION}"
echo "Tail log: tail -f ${LOG_DIR}/batch_latest.log"
