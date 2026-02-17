from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
from dataclasses import asdict, is_dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any, Dict, Iterable, Tuple

import nibabel as nib
import numpy as np


def setup_case_logger(log_path: Path) -> logging.Logger:
    logger = logging.getLogger(str(log_path))
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(log_path)
    fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    logger.addHandler(fh)
    return logger


def run_cmd(cmd: Iterable[str], env: Dict[str, str], timeout: int) -> Tuple[int, str, str]:
    process = subprocess.run(
        list(cmd),
        env=env,
        timeout=timeout,
        text=True,
        capture_output=True,
    )
    return process.returncode, process.stdout, process.stderr


def load_nifti(path: Path) -> Tuple[nib.Nifti1Image, np.ndarray]:
    img = nib.load(str(path))
    arr = img.get_fdata()
    return img, arr


def save_nifti_like(ref_img: nib.Nifti1Image, arr: np.ndarray, out_path: Path) -> None:
    out = nib.Nifti1Image(arr, affine=ref_img.affine, header=ref_img.header.copy())
    nib.save(out, str(out_path))


def ensure_symlink_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.symlink(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def to_jsonable(obj: Any) -> Any:
    if is_dataclass(obj):
        return to_jsonable(asdict(obj))
    if isinstance(obj, dict):
        return {k: to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_jsonable(x) for x in obj]
    if isinstance(obj, Path):
        return str(obj)
    return obj


def write_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(to_jsonable(data), f, ensure_ascii=False, indent=2)


def file_sha256(path: Path) -> str:
    h = sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()
