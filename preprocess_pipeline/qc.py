from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import nibabel as nib


def run_qc(case_dir: Path, target_masks: Dict[str, Path]) -> Dict:
    flags: List[str] = []
    required = [
        case_dir / "ct" / "original.nii.gz",
        case_dir / "metrics" / "metrics.json",
        case_dir / "masks" / "merged" / "clinical_targets.nii.gz",
    ]
    for p in required:
        if not p.exists():
            flags.append(f"missing:{p}")

    ct_path = case_dir / "ct" / "original.nii.gz"
    if ct_path.exists():
        ct_shape = nib.load(str(ct_path)).shape[:3]
        for name, p in target_masks.items():
            if not p.exists():
                flags.append(f"missing_mask:{name}")
                continue
            ms = nib.load(str(p)).shape[:3]
            if tuple(ms) != tuple(ct_shape):
                flags.append(f"shape_mismatch:{name}")

    for combo_dir in (case_dir / "renders").glob("combo_*"):
        for fn in ["axial.png", "coronal.png", "sagittal.png", "render_meta.json"]:
            p = combo_dir / fn
            if not p.exists() or p.stat().st_size == 0:
                flags.append(f"bad_render:{p}")

    return {"pass": len(flags) == 0, "quality_flags": flags}
