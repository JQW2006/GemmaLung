from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Dict

from .config import PipelineConfig
from .io_utils import ensure_symlink_or_copy, file_sha256, setup_case_logger, write_json
from .metrics import compute_metrics
from .qc import run_qc
from .render import render_combo
from .segmentation import (
    binary_nifti,
    build_clinical_targets,
    extract_label_to_binary,
    merge_lobe_lung,
    run_totalseg_task,
)
from .slices import generate_key_slices


def _manifest_base(case_id: str, ct_path: Path) -> Dict:
    return {
        "case_id": case_id,
        "generated_at": datetime.now().isoformat(),
        "source_type": "case_library",
        "source_ct_path": str(ct_path),
        "status": "PENDING",
        "tasks_completed": [],
        "tasks_failed": [],
        "shape": None,
        "spacing": None,
        "quality_flags": [],
        "hashes": {},
    }


def process_case(case_id: str, gpu_id: int, cfg: PipelineConfig) -> Dict:
    case_dir = cfg.out_cases_dir / case_id
    log = setup_case_logger(cfg.logs_dir / f"{case_id}.log")
    ct_src = cfg.ct_dir / f"{case_id}_0000.nii.gz"
    cyst_src = cfg.cyst_dir / f"{case_id}.nii.gz"
    labelmask_src = cfg.labelmask_dir / f"{case_id}.nii.gz"
    ct_dst = case_dir / "ct" / "original.nii.gz"
    manifest_path = case_dir / "manifest.json"
    manifest = _manifest_base(case_id, ct_src)

    if manifest_path.exists() and cfg.only_missing and not cfg.force:
        try:
            import json

            current = json.loads(manifest_path.read_text(encoding="utf-8"))
            if current.get("status") == "READY":
                return {"case_id": case_id, "status": "SKIP_READY", "gpu_id": gpu_id}
        except Exception:
            pass

    case_dir.mkdir(parents=True, exist_ok=True)
    write_json(manifest_path, manifest)
    log.info(f"[{case_id}] start on gpu={gpu_id}")
    if cfg.dry_run:
        return {"case_id": case_id, "status": "DRY_RUN", "gpu_id": gpu_id}

    try:
        ensure_symlink_or_copy(ct_src, ct_dst)
        manifest["tasks_completed"].append("ct_linked")

        cyst_out = case_dir / "masks" / "nnunet_cyst" / "cyst.nii.gz"
        cyst_out.parent.mkdir(parents=True, exist_ok=True)
        binary_nifti(cyst_src, cyst_out)
        manifest["tasks_completed"].append("cyst_preloaded")

        seg_tasks = [
            ("totalseg_total", "total", cfg.total_roi_subset),
            ("totalseg_lung_vessels", "lung_vessels", None),
            ("totalseg_pleural_pericard_effusion", "pleural_pericard_effusion", None),
        ]
        seg_ready_files = [
            case_dir / "masks" / "totalseg_total" / "trachea.nii.gz",
            case_dir / "masks" / "totalseg_lung_vessels" / "lung_vessels.nii.gz",
            case_dir / "masks" / "totalseg_pleural_pericard_effusion" / "pleural_effusion.nii.gz",
        ]
        if cfg.skip_segmentation:
            if not all(x.exists() for x in seg_ready_files):
                raise RuntimeError("skip_segmentation=true but required segmentation masks are missing")
            manifest["tasks_completed"].append("segmentation_reused")
        else:
            for out_name, task, roi_subset in seg_tasks:
                seg_dir = case_dir / "masks" / out_name
                result = run_totalseg_task(
                    ct_path=ct_dst,
                    out_dir=seg_dir,
                    task=task,
                    gpu_id=gpu_id,
                    timeout_sec=cfg.segment_timeout_sec,
                    roi_subset=roi_subset,
                )
                if result.get("success") != "1":
                    manifest["tasks_failed"].append(task)
                    raise RuntimeError(result.get("error", f"{task} failed"))
                manifest["tasks_completed"].append(task)
                log.info(f"[{case_id}] {task} done")

        # normalize several outputs to fixed names
        fixed = case_dir / "masks" / "fixed"
        fixed.mkdir(parents=True, exist_ok=True)
        merge_lobe_lung(case_dir / "masks" / "totalseg_total", fixed / "lung.nii.gz")
        extract_label_to_binary(labelmask_src, fixed / "lung_nodules.nii.gz", label_value=3)
        binary_nifti(case_dir / "masks" / "totalseg_lung_vessels" / "lung_vessels.nii.gz", fixed / "lung_vessels.nii.gz")
        binary_nifti(case_dir / "masks" / "totalseg_lung_vessels" / "lung_trachea_bronchia.nii.gz", fixed / "airway.nii.gz")
        binary_nifti(
            case_dir / "masks" / "totalseg_pleural_pericard_effusion" / "pleural_effusion.nii.gz",
            fixed / "pleural_effusion.nii.gz",
        )
        build_clinical_targets(
            fixed / "lung.nii.gz",
            cyst_out,
            fixed / "lung_nodules.nii.gz",
            case_dir / "masks" / "merged" / "clinical_targets.nii.gz",
        )
        manifest["tasks_completed"].append("mask_fixed_and_merged")

        targets = {
            "lung": fixed / "lung.nii.gz",
            "cyst": cyst_out,
            "lung_nodules": fixed / "lung_nodules.nii.gz",
            "airway": fixed / "airway.nii.gz",
            "lung_vessels": fixed / "lung_vessels.nii.gz",
            "pleural_effusion": fixed / "pleural_effusion.nii.gz",
        }
        metrics = compute_metrics(case_id, ct_dst, targets)
        write_json(case_dir / "metrics" / "metrics.json", metrics)
        manifest["shape"] = metrics.get("shape")
        manifest["spacing"] = metrics.get("spacing")
        manifest["tasks_completed"].append("metrics")

        for combo_id, combo_targets in cfg.combos.items():
            out_dir = case_dir / "renders" / combo_id
            rr = render_combo(
                combo_id=combo_id,
                targets=combo_targets,
                masks=targets,
                colors=cfg.colors,
                spacing=tuple(metrics["spacing"]),
                out_dir=out_dir,
                window_size=cfg.render_window_size,
            )
            if not rr.get("success"):
                raise RuntimeError(f"render failed {combo_id}: {rr.get('error')}")
        manifest["tasks_completed"].append("renders")

        key_idx = generate_key_slices(ct_dst, targets, case_dir / "slices" / "key")
        write_json(case_dir / "slices" / "key" / "slice_index.json", key_idx)
        manifest["tasks_completed"].append("key_slices")

        qc = run_qc(case_dir, targets)
        manifest["quality_flags"] = qc["quality_flags"]
        manifest["status"] = "READY" if qc["pass"] else "FAILED"
        manifest["tasks_completed"].append("qc")

        hash_paths = [
            case_dir / "metrics" / "metrics.json",
            case_dir / "masks" / "merged" / "clinical_targets.nii.gz",
            case_dir / "renders" / "combo_lung_overview" / "coronal.png",
        ]
        for hp in hash_paths:
            if hp.exists():
                manifest["hashes"][str(hp.relative_to(case_dir))] = file_sha256(hp)

    except Exception as e:  # noqa: BLE001
        manifest["status"] = "FAILED"
        manifest["tasks_failed"].append(str(e))
        log.exception(f"[{case_id}] failed: {e}")
    finally:
        manifest["generated_at"] = datetime.now().isoformat()
        write_json(manifest_path, manifest)
    return {"case_id": case_id, "status": manifest["status"], "gpu_id": gpu_id}
