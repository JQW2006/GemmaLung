from __future__ import annotations

import argparse
import csv
import multiprocessing as mp
import os
import queue
from datetime import datetime
from pathlib import Path
from typing import List

import pandas as pd

from preprocess_pipeline.case_processor import process_case
from preprocess_pipeline.config import PipelineConfig
from preprocess_pipeline.io_utils import write_json


def _detect_idle_gpus(skip_ids: List[int]) -> List[int]:
    import subprocess

    cmd = [
        "nvidia-smi",
        "--query-gpu=index,memory.used,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    out = subprocess.check_output(cmd, text=True)
    gpus = []
    for line in out.strip().splitlines():
        idx_s, mem_s, util_s = [x.strip() for x in line.split(",")]
        idx, mem, util = int(idx_s), int(mem_s), int(util_s)
        if idx in skip_ids:
            continue
        if mem < 200 and util < 10:
            gpus.append(idx)
    return gpus


def _worker(gpu_id: int, task_q: mp.Queue, result_q: mp.Queue, cfg: PipelineConfig) -> None:
    if gpu_id >= 0:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    while True:
        try:
            case_id = task_q.get_nowait()
        except queue.Empty:
            return
        result = process_case(case_id=case_id, gpu_id=gpu_id, cfg=cfg)
        result_q.put(result)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--skip-gpus", type=str, default="6")
    parser.add_argument("--case-id", type=str, default="")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-segmentation", action="store_true")
    args = parser.parse_args()

    cfg = PipelineConfig()
    cfg.workers = args.workers
    cfg.skip_gpu_ids = [int(x) for x in args.skip_gpus.split(",") if x.strip() != ""]
    cfg.force = args.force
    cfg.dry_run = args.dry_run
    cfg.skip_segmentation = args.skip_segmentation
    cfg.ensure_dirs()

    df = pd.read_csv(cfg.cases_csv)
    case_ids = sorted(df["case_id"].unique().tolist())
    if args.case_id:
        case_ids = [args.case_id]
    if not case_ids:
        raise RuntimeError("empty case list")

    if cfg.skip_segmentation:
        gpus = [-1] * max(1, cfg.workers)
    else:
        gpus = _detect_idle_gpus(cfg.skip_gpu_ids)
        if not gpus:
            raise RuntimeError(f"no idle gpu found (skip={cfg.skip_gpu_ids})")
        gpus = gpus[: max(1, min(len(gpus), cfg.workers))]

    task_q: mp.Queue = mp.Queue()
    result_q: mp.Queue = mp.Queue()
    for cid in case_ids:
        task_q.put(cid)

    procs = []
    for gpu in gpus:
        p = mp.Process(target=_worker, args=(gpu, task_q, result_q, cfg), daemon=False)
        p.start()
        procs.append(p)

    results = []
    done = 0
    total = len(case_ids)
    while done < total:
        r = result_q.get()
        results.append(r)
        done += 1
        print(f"[{done}/{total}] case={r['case_id']} status={r['status']} gpu={r['gpu_id']}", flush=True)

    for p in procs:
        p.join()

    summary_path = cfg.logs_dir / f"batch_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["case_id", "status", "gpu_id"])
        writer.writeheader()
        writer.writerows(results)

    write_json(
        cfg.logs_dir / "latest_batch_summary.json",
        {
            "total": total,
            "ready": sum(1 for x in results if x["status"] == "READY"),
            "failed": sum(1 for x in results if x["status"] == "FAILED"),
            "skip_ready": sum(1 for x in results if x["status"] == "SKIP_READY"),
            "gpus": gpus,
            "summary_csv": str(summary_path),
        },
    )
    print(f"summary: {summary_path}", flush=True)


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
