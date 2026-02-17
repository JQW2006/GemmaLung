from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import nibabel as nib
import numpy as np
from scipy import ndimage


def _mask_stats(mask: np.ndarray, spacing_xyz: Tuple[float, float, float]) -> Dict[str, float]:
    voxel_vol = float(np.prod(spacing_xyz))
    voxels = int(mask.sum())
    labeled, n_cc = ndimage.label(mask)
    cc_sizes = []
    if n_cc > 0:
        cc_sizes = ndimage.sum(mask, labeled, range(1, n_cc + 1)).tolist()
    max_cc_voxels = max(cc_sizes) if cc_sizes else 0
    return {
        "voxels": voxels,
        "volume_mm3": voxels * voxel_vol,
        "connected_components": int(n_cc),
        "max_component_volume_mm3": float(max_cc_voxels * voxel_vol),
    }


def _max_burden_slice(mask: np.ndarray) -> Dict[str, int]:
    return {
        "axial": int(np.argmax(mask.sum(axis=(0, 1)))) if mask.any() else -1,
        "coronal": int(np.argmax(mask.sum(axis=(0, 2)))) if mask.any() else -1,
        "sagittal": int(np.argmax(mask.sum(axis=(1, 2)))) if mask.any() else -1,
    }


def compute_metrics(case_id: str, ct_path: Path, targets: Dict[str, Path]) -> Dict:
    ct_img = nib.load(str(ct_path))
    spacing = tuple(float(x) for x in ct_img.header.get_zooms()[:3])
    shape = tuple(int(x) for x in ct_img.shape[:3])

    result: Dict = {
        "case_id": case_id,
        "shape": shape,
        "spacing": spacing,
        "targets": {},
    }
    lung_mask = nib.load(str(targets["lung"])).get_fdata() > 0
    lung_voxels = int(lung_mask.sum())
    for name, path in targets.items():
        mask = nib.load(str(path)).get_fdata() > 0
        st = _mask_stats(mask, spacing)
        st["burden_slices"] = _max_burden_slice(mask)
        st["fraction_in_lung"] = float(mask.sum() / max(lung_voxels, 1))
        if mask.any():
            coords = np.where(mask)
            st["bbox_xyz_min"] = [int(coords[0].min()), int(coords[1].min()), int(coords[2].min())]
            st["bbox_xyz_max"] = [int(coords[0].max()), int(coords[1].max()), int(coords[2].max())]
        else:
            st["bbox_xyz_min"] = [-1, -1, -1]
            st["bbox_xyz_max"] = [-1, -1, -1]
        result["targets"][name] = st
    return result

