#!/usr/bin/env bash
set -euo pipefail

ROOT="/staff/jiaqiwei/DCLD/GemmaLung"
LOG_DIR="${ROOT}/logs/task_batches"
mkdir -p "${LOG_DIR}"

declare -a TASKS=("total" "lung_vessels" "pleural_pericard_effusion")
declare -a GPUS_A=(0 1 2)
declare -a GPUS_B=(4 5 7)

for i in "${!TASKS[@]}"; do
  task="${TASKS[$i]}"
  gpu_a="${GPUS_A[$i]}"
  gpu_b="${GPUS_B[$i]}"

  for shard in 0 1; do
    if [[ "${shard}" == "0" ]]; then
      gpu="${gpu_a}"
    else
      gpu="${gpu_b}"
    fi
    session="ts-${task//_/-}-g${gpu}-s${shard}"
    log_file="${LOG_DIR}/${session}.log"
    cmd="source /staff/jiaqiwei/miniconda3/etc/profile.d/conda.sh && \
conda activate dcld && cd ${ROOT} && \
python run_totalseg_task_batch.py --task ${task} --gpu-id ${gpu} --shard-idx ${shard} --shard-total 2 2>&1 | tee ${log_file}"
    tmux kill-session -t "${session}" 2>/dev/null || true
    tmux new-session -d -s "${session}" "bash -lc '${cmd}'"
    echo "started ${session}"
  done
done

tmux kill-session -t ts-nodule-labelmask 2>/dev/null || true
tmux new-session -d -s ts-nodule-labelmask "bash -lc 'source /staff/jiaqiwei/miniconda3/etc/profile.d/conda.sh && conda activate dcld && cd ${ROOT} && python run_nodule_from_labelmask_batch.py --force 2>&1 | tee ${LOG_DIR}/ts-nodule-labelmask.log'"
echo "started ts-nodule-labelmask"

echo "all task-batch sessions started"
echo "check: tmux ls | rg '^ts-'"
echo "logs: ${LOG_DIR}"
