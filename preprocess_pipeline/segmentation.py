from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List

import nibabel as nib
import numpy as np

from .io_utils import run_cmd, save_nifti_like


def run_totalseg_task(
    ct_path: Path,
    out_dir: Path,
    task: str,
    gpu_id: int,
    timeout_sec: int,
    roi_subset: List[str] | None = None,
    retry_with_force_split: bool = True,
    force_fast_fs: bool = False,
) -> Dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "2"
    env["MKL_NUM_THREADS"] = "2"
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

    base_cmd = [
        "python",
        "-m",
        "totalsegmentator.bin.TotalSegmentator",
        "-i",
        str(ct_path),
        "-o",
        str(out_dir),
        "-ta",
        task,
        "-d",
        "gpu",
        "-q",
    ]
    if roi_subset:
        base_cmd += ["-rs", *roi_subset]

    if force_fast_fs:
        if task == "lung_nodules":
            trials = [base_cmd + ["-fs"]]
        else:
            trials = [base_cmd + ["-f", "-fs"]]
    else:
        trials = [base_cmd]
        if retry_with_force_split:
            trials.append(base_cmd + ["-fs"])

    errors = []
    for cmd in trials:
        code, out, err = run_cmd(cmd, env=env, timeout=timeout_sec)
        if code == 0:
            return {"success": "1", "stdout": out, "stderr": err}
        errors.append(err[-600:])

    joined = " | ".join(errors).lower()
    if ("out of memory" in joined or "cuda" in joined or "cudnn" in joined) and task != "lung_nodules":
        # OOM 或 CUDA 资源紧张时启用更省显存配置。
        fast_cmd = base_cmd + ["-f", "-fs"]
        code3, out3, err3 = run_cmd(fast_cmd, env=env, timeout=timeout_sec)
        if code3 == 0:
            return {"success": "1", "stdout": out3, "stderr": err3}
        errors.append(err3[-600:])
    return {
        "success": "0",
        "stdout": "",
        "stderr": "",
        "error": f"{task} failed after retries: {' | '.join(errors)}",
    }


def binary_nifti(src_path: Path, dst_path: Path) -> None:
    img = nib.load(str(src_path))
    arr = img.get_fdata()
    out = (arr > 0).astype(np.uint8)
    save_nifti_like(img, out, dst_path)


def extract_label_to_binary(src_path: Path, dst_path: Path, label_value: int) -> None:
    img = nib.load(str(src_path))
    arr = img.get_fdata()
    out = (arr == float(label_value)).astype(np.uint8)
    save_nifti_like(img, out, dst_path)


def merge_lobe_lung(total_dir: Path, dst_path: Path) -> None:
    lobe_files = [
        "lung_upper_lobe_left.nii.gz",
        "lung_lower_lobe_left.nii.gz",
        "lung_upper_lobe_right.nii.gz",
        "lung_middle_lobe_right.nii.gz",
        "lung_lower_lobe_right.nii.gz",
    ]
    ref = None
    merged = None
    for fn in lobe_files:
        p = total_dir / fn
        if not p.exists():
            continue
        img = nib.load(str(p))
        arr = img.get_fdata() > 0
        if ref is None:
            ref = img
            merged = np.zeros(arr.shape, dtype=np.uint8)
        merged[arr] = 1
    if ref is None or merged is None:
        raise FileNotFoundError(f"no lung lobe masks found in {total_dir}")
    save_nifti_like(ref, merged, dst_path)


def build_clinical_targets(
    lung_path: Path,
    cyst_path: Path,
    nodule_path: Path,
    out_path: Path,
) -> None:
    lung_img = nib.load(str(lung_path))
    lung = lung_img.get_fdata() > 0
    cyst = nib.load(str(cyst_path)).get_fdata() > 0
    nodule = nib.load(str(nodule_path)).get_fdata() > 0
    merged = np.zeros(lung.shape, dtype=np.uint8)
    merged[lung] = 1
    merged[cyst] = 2
    merged[nodule] = 3
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_nifti_like(lung_img, merged, out_path)
