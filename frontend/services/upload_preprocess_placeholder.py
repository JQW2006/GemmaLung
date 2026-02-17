"""Placeholder upload + preprocess pipeline for future online segmentation entry."""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List


ProgressCallback = Callable[[Dict[str, Any]], None]


@dataclass(frozen=True)
class PlaceholderStep:
    task: str
    title: str
    detail: str
    duration_sec: float
    weight: float


PLACEHOLDER_STEPS: tuple[PlaceholderStep, ...] = (
    PlaceholderStep(
        task="ingest_upload",
        title="Ingest Uploaded CT",
        detail="Validate file extension and persist source volume.",
        duration_sec=0.8,
        weight=0.10,
    ),
    PlaceholderStep(
        task="normalize_orientation",
        title="Normalize Orientation",
        detail="Placeholder for canonical orientation / spacing harmonization.",
        duration_sec=0.9,
        weight=0.12,
    ),
    PlaceholderStep(
        task="dispatch_segmentation",
        title="Dispatch Segmentation Services",
        detail="Placeholder only. Real segmentation services are not connected yet.",
        duration_sec=1.2,
        weight=0.20,
    ),
    PlaceholderStep(
        task="postprocess_masks",
        title="Post-process Masks",
        detail="Placeholder for mask merge, cleanup and consistency checks.",
        duration_sec=0.9,
        weight=0.14,
    ),
    PlaceholderStep(
        task="compute_metrics",
        title="Compute Quant Metrics",
        detail="Placeholder for lesion/lung quantitative metrics computation.",
        duration_sec=0.8,
        weight=0.14,
    ),
    PlaceholderStep(
        task="render_previews",
        title="Generate Preview Artifacts",
        detail="Placeholder for 3D renders and key slice previews.",
        duration_sec=1.0,
        weight=0.16,
    ),
    PlaceholderStep(
        task="qc_manifest",
        title="Quality Check & Manifest",
        detail="Finalize placeholder manifest for traceability.",
        duration_sec=0.7,
        weight=0.14,
    ),
)


def run_placeholder_pipeline(
    *,
    uploaded_bytes: bytes,
    original_filename: str,
    preview_case_id: str,
    upload_root: Path,
    callback: ProgressCallback | None = None,
) -> Dict[str, Any]:
    upload_root.mkdir(parents=True, exist_ok=True)
    virtual_case_id = _build_virtual_case_id(original_filename=original_filename, payload=uploaded_bytes)
    session_dir = upload_root / virtual_case_id
    session_dir.mkdir(parents=True, exist_ok=True)

    source_suffix = ".nii.gz" if original_filename.lower().endswith(".nii.gz") else Path(original_filename).suffix
    source_name = f"uploaded_input{source_suffix or '.bin'}"
    source_path = session_dir / source_name
    source_path.write_bytes(uploaded_bytes)

    steps_state: List[Dict[str, Any]] = [
        {"task": step.task, "title": step.title, "status": "pending", "detail": step.detail}
        for step in PLACEHOLDER_STEPS
    ]
    progress_base = 0.0

    _emit_progress(
        callback=callback,
        progress=0.0,
        current_step="Pipeline queued",
        steps_state=steps_state,
    )

    for idx, step in enumerate(PLACEHOLDER_STEPS):
        steps_state[idx]["status"] = "running"
        _emit_progress(
            callback=callback,
            progress=progress_base,
            current_step=step.title,
            steps_state=steps_state,
        )

        loops = max(int(step.duration_sec / 0.1), 1)
        sleep_unit = step.duration_sec / loops
        for tick in range(loops):
            frac = float(tick + 1) / float(loops)
            running_progress = min(progress_base + step.weight * frac, 0.995)
            _emit_progress(
                callback=callback,
                progress=running_progress,
                current_step=step.title,
                steps_state=steps_state,
            )
            time.sleep(sleep_unit)

        steps_state[idx]["status"] = "completed"
        progress_base += step.weight

    manifest = {
        "virtual_case_id": virtual_case_id,
        "source_filename": original_filename,
        "source_path": str(source_path),
        "pipeline_mode": "placeholder",
        "preview_case_id": preview_case_id,
        "status": "READY",
        "tasks": steps_state,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    manifest_path = session_dir / "placeholder_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    _emit_progress(
        callback=callback,
        progress=1.0,
        current_step="Completed",
        steps_state=steps_state,
    )

    return {
        "virtual_case_id": virtual_case_id,
        "source_filename": original_filename,
        "source_path": str(source_path),
        "manifest_path": str(manifest_path),
        "preview_case_id": preview_case_id,
        "status": "READY",
        "can_enter_chat": True,
        "tasks": steps_state,
        "message": (
            "Placeholder preprocessing completed. "
            "Previews and chat are mapped to the selected existing case."
        ),
    }


def _build_virtual_case_id(*, original_filename: str, payload: bytes) -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    digest = hashlib.sha1((original_filename + str(len(payload))).encode("utf-8")).hexdigest()[:8]
    return f"case_upload_{ts}_{digest}"


def _emit_progress(
    *,
    callback: ProgressCallback | None,
    progress: float,
    current_step: str,
    steps_state: List[Dict[str, Any]],
) -> None:
    if callback is None:
        return
    callback(
        {
            "progress": float(max(0.0, min(progress, 1.0))),
            "current_step": current_step,
            "steps": [dict(item) for item in steps_state],
        }
    )

