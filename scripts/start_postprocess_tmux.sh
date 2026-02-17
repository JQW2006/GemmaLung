#!/usr/bin/env bash
set -euo pipefail

ROOT="/staff/jiaqiwei/DCLD/GemmaLung"
SESSION="${1:-gemmalung-postprocess}"
LOG="${ROOT}/logs/postprocess_latest.log"
WORKERS="${WORKERS:-8}"

cmd="source /staff/jiaqiwei/miniconda3/etc/profile.d/conda.sh && \
conda activate dcld && cd ${ROOT} && \
python run_batch.py --workers ${WORKERS} --skip-segmentation 2>&1 | tee ${LOG}"

tmux kill-session -t "${SESSION}" 2>/dev/null || true
tmux new-session -d -s "${SESSION}" "bash -lc '${cmd}'"
echo "started ${SESSION}"
echo "log: ${LOG}"
