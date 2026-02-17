from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import List

import pandas as pd

from preprocess_pipeline.config import PipelineConfig
from preprocess_pipeline.segmentation import run_totalseg_task


TASK_TO_DIR = {
    "total": "totalseg_total",
    "lung_vessels": "totalseg_lung_vessels",
    "pleural_pericard_effusion": "totalseg_pleural_pericard_effusion",
    "lung_nodules": "totalseg_lung_nodules",
}


def load_cases(
    cfg: PipelineConfig,
    case_id: str,
    shard_idx: int,
    shard_total: int,
    max_cases: int,
) -> List[str]:
    if case_id:
        return [case_id]
    df = pd.read_csv(cfg.cases_csv)
    cases = sorted(df["case_id"].unique().tolist())
    if shard_total <= 1:
        out = cases
    else:
        out = [c for i, c in enumerate(cases) if i % shard_total == shard_idx]
    if max_cases > 0:
        out = out[:max_cases]
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, choices=list(TASK_TO_DIR.keys()))
    parser.add_argument("--gpu-id", type=int, required=True)
    parser.add_argument("--case-id", type=str, default="")
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--shard-total", type=int, default=1)
    parser.add_argument("--max-cases", type=int, default=0)
    parser.add_argument("--force-fast-fs", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cfg = PipelineConfig()
    cfg.ensure_dirs()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)

    cases = load_cases(cfg, args.case_id, args.shard_idx, args.shard_total, args.max_cases)
    roi_subset = cfg.total_roi_subset if args.task == "total" else None
    out_name = TASK_TO_DIR[args.task]

    print(
        f"task={args.task} gpu={args.gpu_id} shard={args.shard_idx}/{args.shard_total} "
        f"cases={len(cases)} force={args.force}",
        flush=True,
    )
    for idx, case_id in enumerate(cases, start=1):
        ct_path = cfg.ct_dir / f"{case_id}_0000.nii.gz"
        out_dir = cfg.out_cases_dir / case_id / "masks" / out_name
        done_flag = out_dir.exists() and any(out_dir.glob("*.nii.gz"))
        if done_flag and not args.force:
            print(f"[{idx}/{len(cases)}] {case_id} skip_done", flush=True)
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        result = run_totalseg_task(
            ct_path=ct_path,
            out_dir=out_dir,
            task=args.task,
            gpu_id=args.gpu_id,
            timeout_sec=cfg.segment_timeout_sec,
            roi_subset=roi_subset,
            retry_with_force_split=True,
            force_fast_fs=args.force_fast_fs,
        )
        if result.get("success") == "1":
            print(f"[{idx}/{len(cases)}] {case_id} ok", flush=True)
        else:
            print(f"[{idx}/{len(cases)}] {case_id} fail {result.get('error','')}", flush=True)


if __name__ == "__main__":
    main()
