from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np


def _window_lung(img: np.ndarray) -> np.ndarray:
    lo, hi = -1000.0, 400.0
    x = np.clip(img, lo, hi)
    return (x - lo) / (hi - lo)


def _extract_plane(arr: np.ndarray, axis: int, idx: int) -> np.ndarray:
    if axis == 0:
        return arr[idx, :, :]
    if axis == 1:
        return arr[:, idx, :]
    return arr[:, :, idx]


def _save_slice(raw: np.ndarray, mask: np.ndarray, out_raw: Path, out_overlay: Path) -> None:
    out_raw.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6, 6))
    plt.imshow(raw.T, cmap="gray", origin="lower")
    plt.axis("off")
    plt.tight_layout(pad=0)
    plt.savefig(out_raw, dpi=150, bbox_inches="tight", pad_inches=0)
    plt.close()

    plt.figure(figsize=(6, 6))
    plt.imshow(raw.T, cmap="gray", origin="lower")
    if mask.any():
        plt.contour(mask.T.astype(np.uint8), levels=[0.5], colors="r", linewidths=0.8)
    plt.axis("off")
    plt.tight_layout(pad=0)
    plt.savefig(out_overlay, dpi=150, bbox_inches="tight", pad_inches=0)
    plt.close()


def generate_key_slices(ct_path: Path, targets: Dict[str, Path], out_dir: Path) -> Dict[str, Dict[str, int]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    ct = nib.load(str(ct_path)).get_fdata()
    ct_w = _window_lung(ct)
    indices: Dict[str, Dict[str, int]] = {}
    axis_map = {"sagittal": 0, "coronal": 1, "axial": 2}

    for name, path in targets.items():
        mask = nib.load(str(path)).get_fdata() > 0
        indices[name] = {}
        for plane, axis in axis_map.items():
            proj_axes = tuple(i for i in range(3) if i != axis)
            idx = int(np.argmax(mask.sum(axis=proj_axes))) if mask.any() else int(ct.shape[axis] // 2)
            indices[name][plane] = idx
            raw2d = _extract_plane(ct_w, axis, idx)
            m2d = _extract_plane(mask.astype(np.uint8), axis, idx)
            out_raw = out_dir / f"{name}_{plane}_{idx}_raw.png"
            out_ov = out_dir / f"{name}_{plane}_{idx}_overlay.png"
            _save_slice(raw2d, m2d, out_raw, out_ov)
    return indices
