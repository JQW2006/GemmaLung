from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from preprocess_pipeline.config import PipelineConfig
from preprocess_pipeline.segmentation import extract_label_to_binary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-cases", type=int, default=0)
    parser.add_argument("--case-id", type=str, default="")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cfg = PipelineConfig()
    df = pd.read_csv(cfg.cases_csv)
    cases = sorted(df["case_id"].unique().tolist())
    if args.case_id:
        cases = [args.case_id]
    if args.max_cases > 0:
        cases = cases[: args.max_cases]

    print(f"labelmask_nodule_extract cases={len(cases)} force={args.force}", flush=True)
    for idx, case_id in enumerate(cases, start=1):
        src = cfg.labelmask_dir / f"{case_id}.nii.gz"
        dst = cfg.out_cases_dir / case_id / "masks" / "fixed" / "lung_nodules.nii.gz"
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists() and not args.force:
            print(f"[{idx}/{len(cases)}] {case_id} skip_done", flush=True)
            continue
        extract_label_to_binary(src, dst, label_value=3)
        print(f"[{idx}/{len(cases)}] {case_id} ok", flush=True)


if __name__ == "__main__":
    main()
