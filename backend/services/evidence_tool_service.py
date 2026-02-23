from __future__ import annotations

import base64
import hashlib
import json
import mimetypes
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import nibabel as nib
import numpy as np
from PIL import Image
from scipy import ndimage

from backend.core.config import AppConfig
from backend.repositories.case_repository import CaseRepository
from backend.schemas.tools import ToolError, ToolResult
from backend.services.metrics_compute import compute_metrics
from backend.services.report_service import ReportService

AXIS_MAP = {"sagittal": 0, "coronal": 1, "axial": 2}
ASPECT_CACHE_VERSION = "aspect_v2"
SUPPORTED_TARGETS = {"lung", "cyst", "lung_nodules", "airway", "lung_vessels", "pleural_effusion", "lung_lesions"}
MEASURE_TARGETS = {"cyst", "lung_nodules", "pleural_effusion"}
LEFT_RIGHT_TARGETS = {"cyst", "lung_nodules", "pleural_effusion", "lung_vessels", "lung_lesions"}
GALLERY_TARGETS = {"cyst", "lung_nodules", "pleural_effusion"}
COMPOSITE_TARGETS = {
    "lung_lesions": ("cyst", "lung_nodules", "pleural_effusion"),
}
TARGET_ALIASES = {
    "nodule": "lung_nodules",
    "nodules": "lung_nodules",
    "lung_nodule": "lung_nodules",
    "pulmonary_nodule": "lung_nodules",
    "cysts": "cyst",
    "cystic_lesions": "cyst",
    "effusion": "pleural_effusion",
    "pleural": "pleural_effusion",
    "pleural_fluid": "pleural_effusion",
    "vessel": "lung_vessels",
    "vessels": "lung_vessels",
    "lung_vessel": "lung_vessels",
    "bronchi": "airway",
    "bronchus": "airway",
    "airways": "airway",
    "lesion": "lung_lesions",
    "lesions": "lung_lesions",
    "lung_lesion": "lung_lesions",
    "lung_lesions": "lung_lesions",
    "overall_lesions": "lung_lesions",
    "abnormality": "lung_lesions",
    "abnormalities": "lung_lesions",
}


class EvidenceToolService:
    def __init__(self, repo: CaseRepository, config: AppConfig) -> None:
        self._repo = repo
        self._config = config
        self._report_service = ReportService(repo=repo, config=config)

    def load_case_context(self, case_id: str, session_id: str | None = None) -> ToolResult:
        tool = "load_case_context"
        case_dir = self._repo.case_dir(case_id)
        if not case_dir.is_dir():
            return self._tool_error(tool, "case_not_found", f"case not found: {case_id}")

        manifest = self._repo.load_manifest(case_id)
        ct_path = case_dir / "ct" / "original.nii.gz"
        if not ct_path.exists():
            return self._tool_error(tool, "ct_missing", "ct file is missing")

        metrics_path = case_dir / "metrics" / "metrics.json"
        metrics = self._read_json(metrics_path) if metrics_path.exists() else {}
        return self._tool_ok(
            tool=tool,
            text="case context loaded",
            data={
                "case_id": case_id,
                "session_id": session_id,
                "source_type": manifest.get("source_type", "case_library"),
                "ct_shape": metrics.get("shape"),
                "spacing": metrics.get("spacing"),
                "clinical_info": manifest.get("clinical_info"),
                "preprocess_ready": manifest.get("status") == "READY",
                "available_tasks": manifest.get("tasks_completed", []),
            },
        )

    def artifact_data_url(self, case_id: str, artifact_id: str) -> str | None:
        token = self._sanitize_string(artifact_id)
        if not token or token == "[redacted_path]" or token.startswith("/"):
            return None

        case_dir = self._repo.case_dir(case_id).resolve()
        try:
            candidate = (case_dir / token).resolve()
        except Exception:  # noqa: BLE001
            return None
        if case_dir != candidate and case_dir not in candidate.parents:
            return None
        if not candidate.is_file():
            return None

        try:
            blob = candidate.read_bytes()
        except Exception:  # noqa: BLE001
            return None
        if not blob:
            return None
        mime = mimetypes.guess_type(str(candidate))[0] or "application/octet-stream"
        payload = base64.b64encode(blob).decode("ascii")
        return f"data:{mime};base64,{payload}"

    def list_available_masks(self, case_id: str) -> ToolResult:
        tool = "list_available_masks"
        case_dir = self._repo.case_dir(case_id)
        if not case_dir.is_dir():
            return self._tool_error(tool, "case_not_found", f"case not found: {case_id}")
        manifest = self._repo.load_manifest(case_id)
        target_paths = self._existing_target_paths(case_id)
        masks: List[Dict[str, Any]] = []
        missing_tasks: List[str] = []
        for target in sorted(SUPPORTED_TARGETS):
            path = target_paths.get(target)
            exists = path is not None and path.exists()
            voxel_count = 0
            if exists:
                try:
                    voxel_count = int((nib.load(str(path)).get_fdata() > 0).sum())
                except Exception:  # noqa: BLE001
                    voxel_count = -1
            else:
                missing_tasks.append(target)
            masks.append(
                {
                    "task": target,
                    "exists": exists,
                    "voxel_count": voxel_count,
                    "quality_flags": manifest.get("quality_flags", []),
                }
            )
        return self._tool_ok(
            tool=tool,
            text="mask inventory loaded",
            data={
                "masks": masks,
                "missing_tasks": missing_tasks,
                "all_required_ready": len(missing_tasks) == 0,
            },
        )

    def get_quant_table(
        self,
        case_id: str,
        targets: List[str] | None,
        use_cached: bool = True,
        force_recompute: bool = False,
    ) -> ToolResult:
        tool = "get_quant_table"
        case_dir = self._repo.case_dir(case_id)
        if not case_dir.is_dir():
            return self._tool_error(tool, "case_not_found", f"case not found: {case_id}")

        metrics_path = case_dir / "metrics" / "metrics.json"
        from_cache = bool(use_cached and metrics_path.exists() and not force_recompute)
        if from_cache:
            metrics = self._read_json(metrics_path)
        else:
            ct_path = case_dir / "ct" / "original.nii.gz"
            if not ct_path.exists():
                return self._tool_error(tool, "ct_missing", "ct file is missing")

            target_map = self._existing_target_paths(case_id)
            if "lung" not in target_map:
                return self._tool_error(
                    tool,
                    "mask_missing_for_metrics",
                    "lung mask is required to compute metrics",
                )
            try:
                metrics = compute_metrics(case_id=case_id, ct_path=ct_path, targets=target_map)
            except Exception as exc:  # noqa: BLE001
                return self._tool_error(
                    tool,
                    "metrics_compute_failed",
                    "failed to compute metrics",
                    {"error": str(exc)},
                )
            metrics_path.parent.mkdir(parents=True, exist_ok=True)
            metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

        metrics_targets = metrics.get("targets", {})
        requested_targets = targets or sorted(metrics_targets.keys())
        filtered: Dict[str, Any] = {}
        missing_targets: List[str] = []
        for target in requested_targets:
            if target in metrics_targets:
                filtered[target] = metrics_targets[target]
            else:
                missing_targets.append(target)

        total_target_volume = float(
            sum(float(v.get("volume_mm3", 0.0)) for k, v in filtered.items() if k != "lung")
        )
        global_summary = {
            "case_id": case_id,
            "shape": metrics.get("shape"),
            "spacing": metrics.get("spacing"),
            "available_targets": sorted(metrics_targets.keys()),
            "requested_targets": requested_targets,
            "missing_targets": missing_targets,
            "total_target_volume_mm3": total_target_volume,
        }
        computed_at = self._iso_mtime(metrics_path) if metrics_path.exists() else datetime.utcnow().isoformat()
        return self._tool_ok(
            tool=tool,
            text="quant metrics loaded",
            data={
                "metrics_by_target": filtered,
                "global_summary": global_summary,
                "computed_at": computed_at,
                "from_cache": from_cache,
            },
            artifacts=[str(metrics_path)] if metrics_path.exists() else [],
        )

    def get_case_profile(self, case_id: str) -> ToolResult:
        tool = "get_case_profile"
        ctx = self.load_case_context(case_id=case_id, session_id=None)
        if not ctx.success:
            err = ctx.error
            return self._tool_error(
                tool=tool,
                code=err.code if err else "tool_internal_error",
                message=ctx.text,
                details=err.details if err else {},
            )
        masks = self.list_available_masks(case_id=case_id)
        if not masks.success:
            err = masks.error
            return self._tool_error(
                tool=tool,
                code=err.code if err else "tool_internal_error",
                message=masks.text,
                details=err.details if err else {},
            )

        profile = {
            "case_id": ctx.data.get("case_id", case_id),
            "shape": ctx.data.get("ct_shape"),
            "spacing": ctx.data.get("spacing"),
            "preprocess_ready": ctx.data.get("preprocess_ready", False),
            "available_targets": [m.get("task") for m in masks.data.get("masks", []) if m.get("exists")],
            "missing_targets": list(masks.data.get("missing_tasks", [])),
            "clinical_info_summary": ctx.data.get("clinical_info"),
            "available_tasks": ctx.data.get("available_tasks", []),
        }
        return self._tool_ok(tool=tool, text="case profile loaded", data=profile)

    def get_case_overview(self, case_id: str) -> ToolResult:
        """Combined case profile + all quantitative metrics in one call."""
        tool = "get_case_overview"
        profile = self.get_case_profile(case_id=case_id)
        if not profile.success:
            err = profile.error
            return self._tool_error(
                tool=tool,
                code=err.code if err else "tool_internal_error",
                message=profile.text,
                details=err.details if err else {},
            )
        quant = self.get_quant_table(case_id=case_id, targets=None, use_cached=True, force_recompute=False)
        quant_data: Dict[str, Any] = {}
        if quant.success:
            quant_data = quant.data.get("metrics_by_target", {})

        overview: Dict[str, Any] = dict(profile.data)
        overview["metrics_by_target"] = quant_data
        return self._tool_ok(tool=tool, text="case overview loaded", data=overview)

    def get_max_burden_slices(self, case_id: str, target: str, plane: str = "auto") -> ToolResult:
        """Find max-burden slice indices for a target across planes. Returns indices only (no images)."""
        tool = "get_max_burden_slices"
        plane_hint = None if plane == "auto" else plane
        result = self.find_max_burden_slice(case_id=case_id, target=target, plane=plane_hint)
        if not result.success:
            err = result.error
            return self._tool_error(
                tool=tool,
                code=err.code if err else "tool_internal_error",
                message=result.text,
                details=err.details if err else {},
            )
        max_by_plane = result.data.get("max_slice_by_plane", {})
        effective = result.data.get("effective_targets", [target])
        norm_target = result.data.get("target", target)
        # Build next-step hint so the model knows how to call get_slice
        next_steps = []
        for p, idx in max_by_plane.items():
            next_steps.append(
                f"get_slice(plane='{p}', index={idx}, view_mode='overlay', overlay_targets={effective})"
            )
        return self._tool_ok(
            tool=tool,
            text=(
                f"Max burden slices located for {norm_target}. "
                f"To retrieve images, call get_slice for each plane with the indices below."
            ),
            data={
                "target": norm_target,
                "effective_targets": effective,
                "max_slice_by_plane": max_by_plane,
                "burden_value_by_plane": result.data.get("burden_value_by_plane", {}),
                "next_step_hint": next_steps,
            },
        )

    def get_quant_metrics(
        self,
        case_id: str,
        targets: List[str] | None = None,
        use_cached: bool = True,
    ) -> ToolResult:
        tool = "get_quant_metrics"
        quant = self.get_quant_table(
            case_id=case_id,
            targets=targets,
            use_cached=use_cached,
            force_recompute=not use_cached,
        )
        if not quant.success:
            err = quant.error
            return self._tool_error(
                tool=tool,
                code=err.code if err else "tool_internal_error",
                message=quant.text,
                details=err.details if err else {},
            )
        return self._tool_ok(
            tool=tool,
            text="quant metrics loaded",
            data=quant.data,
            artifacts=quant.artifacts,
        )

    def get_slice(
        self,
        case_id: str,
        plane: str,
        index: int,
        view_mode: str = "raw",
        overlay_targets: List[str] | None = None,
        alpha: float = 0.4,
        window_center: float = -600.0,
        window_width: float = 1500.0,
    ) -> ToolResult:
        tool = "get_slice"
        mode = str(view_mode or "raw").strip().lower()
        targets = list(overlay_targets or [])
        if mode not in {"raw", "overlay"}:
            return self._tool_error(tool, "invalid_argument", f"unsupported view_mode: {view_mode}")

        if mode == "raw":
            raw = self.extract_slice(
                case_id=case_id,
                plane=plane,
                index=index,
                window_center=window_center,
                window_width=window_width,
            )
            if not raw.success:
                err = raw.error
                return self._tool_error(
                    tool=tool,
                    code=err.code if err else "tool_internal_error",
                    message=raw.text,
                    details=err.details if err else {},
                )
            return self._tool_ok(
                tool=tool,
                text="slice loaded",
                data={
                    "plane": plane,
                    "index": index,
                    "view_mode": "raw",
                    "artifact_id": raw.data.get("slice_path"),
                    "valid_range": raw.data.get("valid_range"),
                },
                artifacts=raw.artifacts,
            )

        if not targets:
            return self._tool_error(
                tool=tool,
                code="invalid_argument",
                message="overlay_targets is required when view_mode=overlay",
            )
        overlay = self.extract_slice_overlay(
            case_id=case_id,
            plane=plane,
            index=index,
            overlay_targets=targets,
            alpha=alpha,
            window_center=window_center,
            window_width=window_width,
        )
        if not overlay.success:
            err = overlay.error
            return self._tool_error(
                tool=tool,
                code=err.code if err else "tool_internal_error",
                message=overlay.text,
                details=err.details if err else {},
            )
        return self._tool_ok(
            tool=tool,
            text="slice loaded",
            data={
                "plane": plane,
                "index": index,
                "view_mode": "overlay",
                "artifact_id": overlay.data.get("overlay_slice_path"),
                "raw_artifact_id": overlay.data.get("raw_slice_path"),
                "overlay_targets": targets,
                "overlay_stats": overlay.data.get("overlay_stats", {}),
                "combined_slice_voxels": overlay.data.get("combined_slice_voxels"),
                "combined_slice_pixel_fraction": overlay.data.get("combined_slice_pixel_fraction"),
                "valid_range": overlay.data.get("valid_range"),
            },
            artifacts=overlay.artifacts,
        )

    def get_lesion_index(
        self,
        case_id: str,
        target: str,
        mode: str,
        plane: str = "auto",
        top_k: int = 3,
    ) -> ToolResult:
        tool = "get_lesion_index"
        mode_norm = str(mode or "").strip().lower()
        if plane not in {"axial", "coronal", "sagittal", "auto"}:
            return self._tool_error(tool, "invalid_plane", f"invalid plane: {plane}")
        plane_hint = None if plane == "auto" else plane
        if mode_norm not in {"max_burden", "topk_lesions", "centroid"}:
            return self._tool_error(tool, "invalid_argument", f"unsupported mode: {mode}")

        if mode_norm == "max_burden":
            result = self.find_max_burden_slice(case_id=case_id, target=target, plane=plane_hint)
            if not result.success:
                err = result.error
                return self._tool_error(
                    tool=tool,
                    code=err.code if err else "tool_internal_error",
                    message=result.text,
                    details=err.details if err else {},
                )
            by_plane = result.data.get("max_slice_by_plane", {})
            scores = result.data.get("burden_value_by_plane", {})
            if plane_hint is not None and plane_hint in by_plane:
                selected = [
                    {
                        "plane": plane_hint,
                        "index": int(by_plane[plane_hint]),
                        "score": float(scores.get(plane_hint, 0.0)),
                    }
                ]
            else:
                picked_plane = max(by_plane.keys(), key=lambda p: float(scores.get(p, 0.0)))
                selected = [
                    {
                        "plane": picked_plane,
                        "index": int(by_plane[picked_plane]),
                        "score": float(scores.get(picked_plane, 0.0)),
                    }
                ]
            return self._tool_ok(
                tool=tool,
                text="lesion index computed",
                data={
                    "target": result.data.get("target", target),
                    "effective_targets": result.data.get("effective_targets", [target]),
                    "mode": mode_norm,
                    "selected_slices": selected,
                    "burden_value_definition": result.data.get("burden_value_definition"),
                },
            )

        measure = self.measure_lesion(case_id=case_id, target=target, top_k=max(1, int(top_k)), sort_by="volume_mm3")
        if not measure.success:
            err = measure.error
            return self._tool_error(
                tool=tool,
                code=err.code if err else "tool_internal_error",
                message=measure.text,
                details=err.details if err else {},
            )
        lesions = list(measure.data.get("lesions", []))
        selected: List[Dict[str, Any]] = []
        if mode_norm == "centroid":
            lesions = lesions[:1]
        for lesion in lesions:
            centroid = lesion.get("centroid_xyz", [])
            if not isinstance(centroid, list) or len(centroid) < 3:
                continue
            i = int(round(float(centroid[0])))
            j = int(round(float(centroid[1])))
            k = int(round(float(centroid[2])))
            if plane_hint == "sagittal":
                selected.append({"plane": "sagittal", "index": i, "score": float(lesion.get("volume_mm3", 0.0)), "lesion_id": lesion.get("lesion_id")})
            elif plane_hint == "coronal":
                selected.append({"plane": "coronal", "index": j, "score": float(lesion.get("volume_mm3", 0.0)), "lesion_id": lesion.get("lesion_id")})
            else:
                selected.append({"plane": "axial", "index": k, "score": float(lesion.get("volume_mm3", 0.0)), "lesion_id": lesion.get("lesion_id")})

        return self._tool_ok(
            tool=tool,
            text="lesion index computed",
            data={
                "target": measure.data.get("target", target),
                "mode": mode_norm,
                "selected_slices": selected,
                "lesions": lesions,
                "total_lesion_count": measure.data.get("total_lesion_count"),
            },
        )

    def get_laterality(self, case_id: str, target: str, metric: str = "burden") -> ToolResult:
        tool = "get_laterality"
        laterality = self.compare_left_right(case_id=case_id, target=target, metric=metric)
        if not laterality.success:
            err = laterality.error
            return self._tool_error(
                tool=tool,
                code=err.code if err else "tool_internal_error",
                message=laterality.text,
                details=err.details if err else {},
            )
        return self._tool_ok(tool=tool, text="laterality computed", data=laterality.data)

    def get_lesion_instances(
        self,
        case_id: str,
        target: str,
        sort_by: str = "volume_mm3",
        top_k: int = 10,
    ) -> ToolResult:
        tool = "get_lesion_instances"
        lesions = self.measure_lesion(case_id=case_id, target=target, top_k=max(1, int(top_k)), sort_by=sort_by)
        if not lesions.success:
            err = lesions.error
            return self._tool_error(
                tool=tool,
                code=err.code if err else "tool_internal_error",
                message=lesions.text,
                details=err.details if err else {},
            )
        return self._tool_ok(tool=tool, text="lesion instances loaded", data=lesions.data)

    def render_3d_combo(
        self,
        case_id: str,
        combo_id: str,
        views: List[str],
        need_rotation_series: bool = True,
        force_rerender: bool = False,
    ) -> ToolResult:
        tool = "render_3d_combo"
        case_dir = self._repo.case_dir(case_id)
        if not case_dir.is_dir():
            return self._tool_error(tool, "case_not_found", f"case not found: {case_id}")

        if combo_id not in self._config.render_combos:
            return self._tool_error(
                tool,
                "invalid_combo",
                f"unsupported combo id: {combo_id}",
                {"allowed": sorted(self._config.render_combos.keys())},
            )

        if not all(view in AXIS_MAP for view in views):
            return self._tool_error(
                tool,
                "invalid_view",
                "views must be axial/coronal/sagittal",
                {"views": views},
            )

        combo_dir = case_dir / "renders" / combo_id
        image_paths = {view: combo_dir / f"{view}.png" for view in views}
        rotation_dir = combo_dir / "rotate_z_series"
        slider_html = combo_dir / "rotate_z_slider.html"
        render_meta_path = combo_dir / "render_meta.json"

        missing_assets = [str(path) for path in image_paths.values() if not path.exists()]
        if need_rotation_series:
            if not slider_html.exists():
                missing_assets.append(str(slider_html))
            if not rotation_dir.exists():
                missing_assets.append(str(rotation_dir))

        from_cache = len(missing_assets) == 0
        if missing_assets and not force_rerender:
            return self._tool_error(
                tool,
                "render_not_precomputed",
                "render assets are missing and force_rerender is disabled",
                {"missing_assets": missing_assets},
            )

        if missing_assets and force_rerender:
            from preprocess_pipeline.render import render_combo

            ct_metrics = self.get_quant_table(case_id, targets=None, use_cached=True, force_recompute=False)
            if not ct_metrics.success:
                details = ct_metrics.model_dump() if hasattr(ct_metrics, "model_dump") else ct_metrics.dict()
                return self._tool_error(tool, "render_failed", "failed to load spacing for rerender", details)
            spacing = ct_metrics.data.get("global_summary", {}).get("spacing")
            if not spacing:
                return self._tool_error(tool, "render_failed", "spacing is unavailable for rerender")

            target_paths = self._existing_target_paths(case_id)
            combo_targets = list(self._config.render_combos[combo_id])
            missing_combo_targets = [target for target in combo_targets if target not in target_paths]
            if missing_combo_targets:
                return self._tool_error(
                    tool,
                    "render_failed",
                    "required masks for combo are missing",
                    {"missing_targets": missing_combo_targets},
                )
            try:
                rr = render_combo(
                    combo_id=combo_id,
                    targets=combo_targets,
                    masks=target_paths,
                    colors=self._config.target_colors,
                    spacing=tuple(float(x) for x in spacing),
                    out_dir=combo_dir,
                    window_size=1024,
                )
                if not rr.get("success"):
                    return self._tool_error(tool, "render_failed", "rerender failed", {"detail": rr})
            except Exception as exc:  # noqa: BLE001
                return self._tool_error(tool, "render_failed", "rerender failed", {"error": str(exc)})
            from_cache = False

        rotation_series_paths = []
        if rotation_dir.exists():
            rotation_series_paths = sorted(str(path) for path in rotation_dir.glob("angle_*.png"))
        render_meta: Dict[str, Any] = {}
        if render_meta_path.exists():
            render_meta = self._read_json(render_meta_path)

        artifacts = [str(image_paths[view]) for view in views if image_paths[view].exists()]
        if need_rotation_series:
            artifacts.extend(rotation_series_paths)
            if slider_html.exists():
                artifacts.append(str(slider_html))

        return self._tool_ok(
            tool=tool,
            text="render combo loaded",
            data={
                "combo_id": combo_id,
                "image_paths": {k: str(v) for k, v in image_paths.items() if v.exists()},
                "rotation_series_paths": rotation_series_paths,
                "rotation_slider_html": str(slider_html) if slider_html.exists() else None,
                "render_meta": render_meta,
                "from_cache": from_cache,
            },
            artifacts=artifacts,
        )

    def extract_slice(
        self,
        case_id: str,
        plane: str,
        index: int,
        window_center: float,
        window_width: float,
    ) -> ToolResult:
        tool = "extract_slice"
        ct_path = self._repo.case_dir(case_id) / "ct" / "original.nii.gz"
        if not ct_path.exists():
            return self._tool_error(tool, "ct_missing", "ct file is missing")
        if plane not in AXIS_MAP:
            return self._tool_error(tool, "invalid_plane", f"invalid plane: {plane}")
        if window_width <= 0:
            return self._tool_error(tool, "invalid_window", "window_width must be > 0")

        ct_img = nib.load(str(ct_path))
        ct_arr = ct_img.get_fdata()
        spacing_xyz = self._spacing_xyz(ct_img)
        axis = AXIS_MAP[plane]
        valid_range = [0, int(ct_arr.shape[axis] - 1)]
        if index < valid_range[0] or index > valid_range[1]:
            return self._tool_error(
                tool,
                "index_out_of_range",
                "index is out of range",
                {"valid_range": valid_range, "index": index},
            )

        cache_dir = self._repo.case_dir(case_id) / "slices" / "cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_key = self._cache_key(
            [
                tool,
                ASPECT_CACHE_VERSION,
                plane,
                str(index),
                f"{window_center:.3f}",
                f"{window_width:.3f}",
                f"{spacing_xyz[0]:.6f}",
                f"{spacing_xyz[1]:.6f}",
                f"{spacing_xyz[2]:.6f}",
            ]
        )
        slice_path = cache_dir / f"raw_{cache_key}.png"
        from_cache = slice_path.exists()
        aspect_applied = False
        display_scale = 1.0
        if not from_cache:
            raw2d = self._extract_plane(ct_arr, axis, index)
            gray = self._window_to_uint8(raw2d, window_center, window_width)
            display = self._to_display(gray)
            new_h, display_scale, aspect_applied = self._target_display_height(
                height=display.shape[0],
                plane=plane,
                spacing_xyz=spacing_xyz,
            )
            display = self._resize_height(display, new_height=new_h, resample=Image.BILINEAR)
            Image.fromarray(display, mode="L").save(slice_path)
        else:
            _, display_scale, aspect_applied = self._target_display_height(
                height=1,
                plane=plane,
                spacing_xyz=spacing_xyz,
            )

        return self._tool_ok(
            tool=tool,
            text="slice extracted",
            data={
                "plane": plane,
                "index": index,
                "slice_path": str(slice_path),
                "valid_range": valid_range,
                "from_cache": from_cache,
                "physical_aspect_applied": aspect_applied,
                "display_height_scale": display_scale,
            },
            artifacts=[str(slice_path)],
        )

    def extract_slice_overlay(
        self,
        case_id: str,
        plane: str,
        index: int,
        overlay_targets: List[str],
        alpha: float,
        window_center: float,
        window_width: float,
    ) -> ToolResult:
        tool = "extract_slice_overlay"
        if plane not in AXIS_MAP:
            return self._tool_error(tool, "invalid_plane", f"invalid plane: {plane}")
        if not overlay_targets:
            return self._tool_error(tool, "invalid_overlay_targets", "overlay_targets can not be empty")
        if alpha < 0.0 or alpha > 1.0:
            return self._tool_error(tool, "invalid_alpha", "alpha must be in [0, 1]")

        ct_path = self._repo.case_dir(case_id) / "ct" / "original.nii.gz"
        if not ct_path.exists():
            return self._tool_error(tool, "ct_missing", "ct file is missing")

        target_paths = self._existing_target_paths(case_id)
        missing_masks = [target for target in overlay_targets if target not in target_paths]
        if missing_masks:
            return self._tool_error(
                tool,
                "mask_missing",
                "some overlay masks are missing",
                {"missing_targets": missing_masks},
            )

        ct_img = nib.load(str(ct_path))
        ct_arr = ct_img.get_fdata()
        spacing_xyz = self._spacing_xyz(ct_img)
        axis = AXIS_MAP[plane]
        valid_range = [0, int(ct_arr.shape[axis] - 1)]
        if index < valid_range[0] or index > valid_range[1]:
            return self._tool_error(
                tool,
                "index_out_of_range",
                "index is out of range",
                {"valid_range": valid_range, "index": index},
            )

        cache_dir = self._repo.case_dir(case_id) / "slices" / "cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        key_fields = [
            tool,
            ASPECT_CACHE_VERSION,
            plane,
            str(index),
            ",".join(sorted(overlay_targets)),
            f"{alpha:.3f}",
            f"{spacing_xyz[0]:.6f}",
            f"{spacing_xyz[1]:.6f}",
            f"{spacing_xyz[2]:.6f}",
        ]
        key_fields.extend([f"{window_center:.3f}", f"{window_width:.3f}"])
        cache_key = self._cache_key(key_fields)
        raw_path = cache_dir / f"overlay_raw_{cache_key}.png"
        overlay_path = cache_dir / f"overlay_{cache_key}.png"
        from_cache = raw_path.exists() and overlay_path.exists()
        _, display_scale, aspect_applied = self._target_display_height(
            height=1,
            plane=plane,
            spacing_xyz=spacing_xyz,
        )

        if not from_cache:
            raw2d = self._extract_plane(ct_arr, axis, index)
            gray = self._window_to_uint8(raw2d, window_center, window_width)
            display_gray = self._to_display(gray)
            new_h, display_scale, aspect_applied = self._target_display_height(
                height=display_gray.shape[0],
                plane=plane,
                spacing_xyz=spacing_xyz,
            )
            display_gray_out = self._resize_height(display_gray, new_height=new_h, resample=Image.BILINEAR)
            Image.fromarray(display_gray_out, mode="L").save(raw_path)

            rgb = np.repeat(display_gray[:, :, None], 3, axis=2).astype(np.float32)
            overlay_stats: Dict[str, Dict[str, float | int]] = {}
            union_mask = np.zeros(display_gray.shape, dtype=bool)
            total_pixels = int(display_gray.size)
            for target in overlay_targets:
                mask_arr = nib.load(str(target_paths[target])).get_fdata() > 0
                m2d = self._extract_plane(mask_arr, axis, index).astype(bool)
                mdisp = self._to_display(m2d.astype(np.uint8)) > 0
                color = np.asarray(self._hex_to_rgb(self._config.target_colors.get(target, "#FF0000")), dtype=np.float32)
                rgb[mdisp] = (1.0 - alpha) * rgb[mdisp] + alpha * color
                union_mask |= mdisp

                slice_voxels = int(mdisp.sum())
                total_voxels = int(mask_arr.sum())
                overlay_stats[target] = {
                    "slice_voxels": slice_voxels,
                    "slice_pixel_fraction": float(slice_voxels / max(total_pixels, 1)),
                    "target_total_voxels": total_voxels,
                    "slice_share_of_target": float(slice_voxels / max(total_voxels, 1)),
                }
            rgb_out = self._resize_height(
                np.clip(rgb, 0, 255).astype(np.uint8),
                new_height=new_h,
                resample=Image.BILINEAR,
            )
            Image.fromarray(rgb_out, mode="RGB").save(overlay_path)
        else:
            overlay_stats = {}
            union_mask = None
            total_pixels = 0

        legend = {target: self._config.target_colors.get(target, "#FF0000") for target in overlay_targets}
        if from_cache:
            # Lightweight stats reconstruction on cache hit.
            overlay_stats = {}
            total_pixels = 0
            union_mask_cache: np.ndarray | None = None
            for target in overlay_targets:
                mask_arr = nib.load(str(target_paths[target])).get_fdata() > 0
                m2d = self._extract_plane(mask_arr, axis, index).astype(bool)
                mdisp = self._to_display(m2d.astype(np.uint8)) > 0
                if total_pixels == 0:
                    total_pixels = int(mdisp.size)
                    union_mask_cache = np.zeros(mdisp.shape, dtype=bool)
                slice_voxels = int(mdisp.sum())
                total_voxels = int(mask_arr.sum())
                if union_mask_cache is not None:
                    union_mask_cache |= mdisp
                overlay_stats[target] = {
                    "slice_voxels": slice_voxels,
                    "slice_pixel_fraction": float(slice_voxels / max(total_pixels, 1)),
                    "target_total_voxels": total_voxels,
                    "slice_share_of_target": float(slice_voxels / max(total_voxels, 1)),
                }
            union_count = int(union_mask_cache.sum()) if union_mask_cache is not None else 0
        else:
            union_count = int(union_mask.sum()) if union_mask is not None else 0

        return self._tool_ok(
            tool=tool,
            text="slice overlay extracted",
            data={
                "plane": plane,
                "index": index,
                "raw_slice_path": str(raw_path),
                "overlay_slice_path": str(overlay_path),
                "legend": legend,
                "overlay_stats": overlay_stats,
                "combined_slice_voxels": union_count,
                "combined_slice_pixel_fraction": float(union_count / max(total_pixels, 1)),
                "from_cache": from_cache,
                "physical_aspect_applied": aspect_applied,
                "display_height_scale": display_scale,
            },
            artifacts=[str(raw_path), str(overlay_path)],
        )

    def build_structured_report(
        self,
        case_id: str,
        question_context: str | None = None,
        include_sections: List[str] | None = None,
        tool_traces: List[Dict[str, Any]] | None = None,
        assistant_answer: str | None = None,
    ) -> ToolResult:
        tool = "build_structured_report"
        try:
            report = self._report_service.build_structured_report(
                case_id=case_id,
                question_context=question_context,
                include_sections=include_sections,
                tool_traces=tool_traces,
                assistant_answer=assistant_answer,
            )
        except FileNotFoundError as exc:
            return self._tool_error(tool, "missing_required_evidence", str(exc))
        except Exception as exc:  # noqa: BLE001
            return self._tool_error(tool, "report_build_failed", "failed to build report", {"error": str(exc)})

        artifacts = []
        md_path = report.get("report_markdown_path")
        json_path = report.get("report_json_path")
        if md_path:
            artifacts.append(str(md_path))
        if json_path:
            artifacts.append(str(json_path))
        return self._tool_ok(
            tool=tool,
            text="structured report generated",
            data=report,
            artifacts=artifacts,
        )

    def find_max_burden_slice(self, case_id: str, target: str, plane: str | None) -> ToolResult:
        tool = "find_max_burden_slice"
        target_norm = self._normalize_target(target)
        if target_norm not in SUPPORTED_TARGETS:
            return self._tool_error(
                tool,
                "target_not_supported",
                f"unsupported target: {target}",
                {"normalized_target": target_norm, "allowed_targets": sorted(SUPPORTED_TARGETS)},
            )
        if plane is not None and plane not in AXIS_MAP:
            return self._tool_error(tool, "invalid_plane", f"invalid plane: {plane}")

        mask, effective_targets, load_error = self._load_target_mask(case_id=case_id, target=target_norm)
        if load_error is not None:
            return self._tool_error(tool, load_error[0], load_error[1], load_error[2])
        if not mask.any():
            return self._tool_error(
                tool,
                "no_target_voxel",
                "target has no positive voxels",
                {"target": target_norm, "effective_targets": effective_targets},
            )

        burden_idx = {
            "axial": int(np.argmax(mask.sum(axis=(0, 1)))),
            "coronal": int(np.argmax(mask.sum(axis=(0, 2)))),
            "sagittal": int(np.argmax(mask.sum(axis=(1, 2)))),
        }
        burden_val = {
            "axial": float(mask.sum(axis=(0, 1)).max()),
            "coronal": float(mask.sum(axis=(0, 2)).max()),
            "sagittal": float(mask.sum(axis=(1, 2)).max()),
        }
        if plane is not None:
            burden_idx = {plane: burden_idx[plane]}
            burden_val = {plane: burden_val[plane]}

        return self._tool_ok(
            tool=tool,
            text="max burden slice located",
            data={
                "target": target_norm,
                "effective_targets": effective_targets,
                "max_slice_by_plane": burden_idx,
                "burden_value_by_plane": burden_val,
                "burden_value_definition": "number of positive voxels on the most affected slice, not lesion count",
            },
        )

    def measure_lesion(self, case_id: str, target: str, top_k: int, sort_by: str) -> ToolResult:
        tool = "measure_lesion"
        target_norm = self._normalize_target(target)
        if target_norm not in MEASURE_TARGETS:
            return self._tool_error(
                tool,
                "target_not_supported",
                f"unsupported target: {target}",
                {"normalized_target": target_norm, "allowed_targets": sorted(MEASURE_TARGETS)},
            )

        target_path = self._existing_target_paths(case_id).get(target_norm)
        if target_path is None:
            return self._tool_error(tool, "mask_missing", "target mask is missing", {"target": target_norm})

        img = nib.load(str(target_path))
        mask = img.get_fdata() > 0
        if not mask.any():
            return self._tool_error(tool, "no_lesion_found", "no lesion found", {"target": target_norm})

        voxel_volume = float(np.prod(img.header.get_zooms()[:3]))
        labeled, n_cc = ndimage.label(mask)
        lesions: List[Dict[str, Any]] = []
        for lesion_id in range(1, int(n_cc) + 1):
            coords = np.where(labeled == lesion_id)
            voxel_count = int(coords[0].size)
            volume_mm3 = float(voxel_count * voxel_volume)
            centroid_xyz = [float(coords[0].mean()), float(coords[1].mean()), float(coords[2].mean())]
            bbox_xyz = [
                [int(coords[0].min()), int(coords[1].min()), int(coords[2].min())],
                [int(coords[0].max()), int(coords[1].max()), int(coords[2].max())],
            ]
            lesions.append(
                {
                    "lesion_id": f"{target_norm}_{lesion_id}",
                    "volume_mm3": volume_mm3,
                    "voxel_count": voxel_count,
                    "centroid_xyz": centroid_xyz,
                    "bbox_xyz": bbox_xyz,
                }
            )
        key = "volume_mm3" if sort_by not in {"volume_mm3", "voxel_count"} else sort_by
        lesions.sort(key=lambda item: float(item[key]), reverse=True)
        top_lesions = lesions[:top_k]

        return self._tool_ok(
            tool=tool,
            text="lesion measurements computed",
            data={
                "target": target_norm,
                "lesions": top_lesions,
                "total_lesion_count": len(lesions),
            },
        )

    def compare_left_right(self, case_id: str, target: str, metric: str) -> ToolResult:
        tool = "compare_left_right"
        target_norm = self._normalize_target(target)
        if target_norm not in LEFT_RIGHT_TARGETS:
            return self._tool_error(
                tool,
                "target_not_supported",
                f"unsupported target: {target}",
                {"normalized_target": target_norm, "allowed_targets": sorted(LEFT_RIGHT_TARGETS)},
            )

        target_paths = self._existing_target_paths(case_id)
        lung_path = target_paths.get("lung")
        if lung_path is None:
            return self._tool_error(tool, "midline_estimation_failed", "lung mask is missing")

        target_arr, effective_targets, load_error = self._load_target_mask(case_id=case_id, target=target_norm)
        if load_error is not None:
            return self._tool_error(tool, load_error[0], load_error[1], load_error[2])

        target_img = nib.load(str(lung_path))
        lung_arr = nib.load(str(lung_path)).get_fdata() > 0
        if not lung_arr.any():
            return self._tool_error(tool, "midline_estimation_failed", "lung mask is empty")

        xs = np.where(lung_arr)[0]
        midline = float((float(xs.min()) + float(xs.max())) / 2.0)
        coords_x = np.indices(target_arr.shape)[0]
        left_region = coords_x < midline
        right_region = ~left_region
        left_mask = target_arr & left_region
        right_mask = target_arr & right_region

        if metric == "volume":
            voxel_volume = float(np.prod(target_img.header.get_zooms()[:3]))
            left_value = float(left_mask.sum() * voxel_volume)
            right_value = float(right_mask.sum() * voxel_volume)
        elif metric == "count":
            left_value = float(ndimage.label(left_mask)[1])
            right_value = float(ndimage.label(right_mask)[1])
        elif metric == "burden":
            left_lung = max(int((lung_arr & left_region).sum()), 1)
            right_lung = max(int((lung_arr & right_region).sum()), 1)
            left_value = float(left_mask.sum() / left_lung)
            right_value = float(right_mask.sum() / right_lung)
        else:
            return self._tool_error(tool, "invalid_metric", f"unsupported metric: {metric}")

        ratio = None if right_value == 0 else float(left_value / right_value)
        if abs(left_value - right_value) < 1e-12:
            dominant_side = "balanced"
        else:
            dominant_side = "left" if left_value > right_value else "right"

        return self._tool_ok(
            tool=tool,
            text="left-right comparison completed",
            data={
                "target": target_norm,
                "effective_targets": effective_targets,
                "left_value": left_value,
                "right_value": right_value,
                "left_right_ratio": ratio,
                "dominant_side": dominant_side,
                "metric": metric,
                "midline_x": midline,
            },
        )

    def get_target_burden_triplet(
        self,
        case_id: str,
        target: str,
        include_raw: bool = False,
        include_overlay: bool = True,
        alpha: float = 0.4,
        window_center: float = -600.0,
        window_width: float = 1500.0,
    ) -> ToolResult:
        tool = "get_target_burden_triplet"
        target_norm = self._normalize_target(target)
        if target_norm not in SUPPORTED_TARGETS:
            return self._tool_error(
                tool,
                "target_not_supported",
                f"unsupported target: {target}",
                {"normalized_target": target_norm, "allowed_targets": sorted(SUPPORTED_TARGETS)},
            )
        if not include_raw and not include_overlay:
            return self._tool_error(tool, "invalid_request", "at least one of include_raw/include_overlay must be true")
        if alpha < 0.0 or alpha > 1.0:
            return self._tool_error(tool, "invalid_alpha", "alpha must be in [0, 1]")

        burden_result = self.find_max_burden_slice(case_id=case_id, target=target_norm, plane=None)
        if not burden_result.success:
            return burden_result

        max_slice_by_plane = burden_result.data.get("max_slice_by_plane", {})
        if not isinstance(max_slice_by_plane, dict):
            return self._tool_error(tool, "invalid_state", "max_slice_by_plane is unavailable")
        effective_targets = burden_result.data.get("effective_targets", [target_norm])
        if not isinstance(effective_targets, list) or not effective_targets:
            effective_targets = [target_norm]

        triplet: List[Dict[str, Any]] = []
        artifacts: List[str] = []
        plane_order = ("axial", "coronal", "sagittal")
        for plane in plane_order:
            if plane not in max_slice_by_plane:
                continue
            index = int(max_slice_by_plane[plane])
            if index < 0:
                continue

            item: Dict[str, Any] = {
                "plane": plane,
                "index": index,
                "target": target_norm,
            }

            if include_raw:
                raw_result = self.extract_slice(
                    case_id=case_id,
                    plane=plane,
                    index=index,
                    window_center=window_center,
                    window_width=window_width,
                )
                if raw_result.success:
                    raw_path = raw_result.data.get("slice_path")
                    if isinstance(raw_path, str) and raw_path:
                        item["raw_artifact_id"] = raw_path
                    artifacts.extend(raw_result.artifacts)

            if include_overlay:
                overlay_result = self.extract_slice_overlay(
                    case_id=case_id,
                    plane=plane,
                    index=index,
                    overlay_targets=effective_targets,
                    alpha=alpha,
                    window_center=window_center,
                    window_width=window_width,
                )
                if overlay_result.success:
                    overlay_path = overlay_result.data.get("overlay_slice_path")
                    if isinstance(overlay_path, str) and overlay_path:
                        item["overlay_artifact_id"] = overlay_path
                    artifacts.extend(overlay_result.artifacts)

            if "raw_artifact_id" in item or "overlay_artifact_id" in item:
                triplet.append(item)

        return self._tool_ok(
            tool=tool,
            text="target burden triplet prepared",
            data={
                "target": target_norm,
                "effective_targets": effective_targets,
                "triplet": triplet,
            },
            artifacts=artifacts,
        )

    def get_max_burden_slice_bundle(
        self,
        case_id: str,
        target: str,
        plane: str = "auto",
        include_raw: bool = True,
        include_overlay: bool = True,
        alpha: float = 0.4,
        window_center: float = -600.0,
        window_width: float = 1500.0,
    ) -> ToolResult:
        tool = "get_max_burden_slice_bundle"
        target_norm = self._normalize_target(target)
        if target_norm not in SUPPORTED_TARGETS:
            return self._tool_error(
                tool,
                "target_not_supported",
                f"unsupported target: {target}",
                {"normalized_target": target_norm, "allowed_targets": sorted(SUPPORTED_TARGETS)},
            )
        if not include_raw and not include_overlay:
            return self._tool_error(tool, "invalid_request", "at least one of include_raw/include_overlay must be true")
        if alpha < 0.0 or alpha > 1.0:
            return self._tool_error(tool, "invalid_alpha", "alpha must be in [0, 1]")
        if plane != "auto" and plane not in AXIS_MAP:
            return self._tool_error(tool, "invalid_plane", f"invalid plane: {plane}")

        plane_hint = None if plane == "auto" else plane
        burden_result = self.find_max_burden_slice(case_id=case_id, target=target_norm, plane=plane_hint)
        if not burden_result.success:
            return burden_result

        max_slice_by_plane = burden_result.data.get("max_slice_by_plane", {})
        burden_value_by_plane = burden_result.data.get("burden_value_by_plane", {})
        effective_targets = burden_result.data.get("effective_targets", [target_norm])
        if not isinstance(max_slice_by_plane, dict) or not max_slice_by_plane:
            return self._tool_error(tool, "invalid_state", "max_slice_by_plane is unavailable")
        if not isinstance(effective_targets, list) or not effective_targets:
            effective_targets = [target_norm]

        if plane_hint is not None:
            selected_plane = plane_hint
        else:
            selected_plane = max(
                max_slice_by_plane.keys(),
                key=lambda p: float(burden_value_by_plane.get(p, 0.0)),
            )
        selected_index = int(max_slice_by_plane[selected_plane])
        selected_burden = float(burden_value_by_plane.get(selected_plane, 0.0))

        images: Dict[str, str] = {}
        artifacts: List[str] = []
        overlay_stats: Dict[str, Any] = {}

        if include_raw:
            raw_result = self.extract_slice(
                case_id=case_id,
                plane=selected_plane,
                index=selected_index,
                window_center=window_center,
                window_width=window_width,
            )
            if raw_result.success:
                raw_id = raw_result.data.get("slice_path")
                if isinstance(raw_id, str) and raw_id:
                    images["raw_artifact_id"] = raw_id
                artifacts.extend(raw_result.artifacts)

        if include_overlay:
            overlay_result = self.extract_slice_overlay(
                case_id=case_id,
                plane=selected_plane,
                index=selected_index,
                overlay_targets=effective_targets,
                alpha=alpha,
                window_center=window_center,
                window_width=window_width,
            )
            if overlay_result.success:
                overlay_id = overlay_result.data.get("overlay_slice_path")
                if isinstance(overlay_id, str) and overlay_id:
                    images["overlay_artifact_id"] = overlay_id
                artifacts.extend(overlay_result.artifacts)
                raw_id = overlay_result.data.get("raw_slice_path")
                if include_raw and "raw_artifact_id" not in images and isinstance(raw_id, str) and raw_id:
                    images["raw_artifact_id"] = raw_id
                stats = overlay_result.data.get("overlay_stats")
                if isinstance(stats, dict):
                    overlay_stats = stats

        if not images:
            return self._tool_error(tool, "bundle_build_failed", "failed to build max burden slice bundle")

        return self._tool_ok(
            tool=tool,
            text="max burden slice bundle prepared",
            data={
                "target": target_norm,
                "effective_targets": effective_targets,
                "selected_plane": selected_plane,
                "selected_index": selected_index,
                "burden_value": selected_burden,
                "burden_value_definition": burden_result.data.get(
                    "burden_value_definition",
                    "number of positive voxels on the selected slice",
                ),
                "images": images,
                "overlay_stats": overlay_stats,
                "text_summary": f"Selected {selected_plane} slice {selected_index} as max-burden slice for {target_norm}.",
            },
            artifacts=artifacts,
        )

    def get_target_overview_bundle(
        self,
        case_id: str,
        target: str,
        top_k: int = 3,
        include_raw: bool = True,
        include_overlay: bool = True,
        alpha: float = 0.4,
        window_center: float = -600.0,
        window_width: float = 1500.0,
    ) -> ToolResult:
        tool = "get_target_overview_bundle"
        target_norm = self._normalize_target(target)
        if target_norm not in SUPPORTED_TARGETS:
            return self._tool_error(
                tool,
                "target_not_supported",
                f"unsupported target: {target}",
                {"normalized_target": target_norm, "allowed_targets": sorted(SUPPORTED_TARGETS)},
            )
        if not include_raw and not include_overlay:
            return self._tool_error(tool, "invalid_request", "at least one of include_raw/include_overlay must be true")
        if alpha < 0.0 or alpha > 1.0:
            return self._tool_error(tool, "invalid_alpha", "alpha must be in [0, 1]")

        k = int(top_k) if int(top_k) > 0 else 3
        k = min(k, 10)

        triplet_result = self.get_target_burden_triplet(
            case_id=case_id,
            target=target_norm,
            include_raw=include_raw,
            include_overlay=include_overlay,
            alpha=alpha,
            window_center=window_center,
            window_width=window_width,
        )
        if not triplet_result.success:
            return triplet_result

        triplet = triplet_result.data.get("triplet", [])
        effective_targets = triplet_result.data.get("effective_targets", [target_norm])
        if not isinstance(triplet, list) or not triplet:
            return self._tool_error(tool, "bundle_build_failed", "representative triplet is unavailable")
        if not isinstance(effective_targets, list) or not effective_targets:
            effective_targets = [target_norm]

        top_lesions: List[Dict[str, Any]] = []
        lesion_measure_status = "not_supported_for_target"
        if target_norm in MEASURE_TARGETS:
            lesion_result = self.measure_lesion(case_id=case_id, target=target_norm, top_k=k, sort_by="volume_mm3")
            if lesion_result.success:
                lesions = lesion_result.data.get("lesions")
                if isinstance(lesions, list):
                    top_lesions = lesions
                lesion_measure_status = "ok"
            else:
                lesion_measure_status = lesion_result.error.code if lesion_result.error else "measure_failed"

        quant_result = self.get_quant_table(
            case_id=case_id,
            targets=None,
            use_cached=True,
            force_recompute=False,
        )
        quant_summary: Dict[str, Any] = {"target": target_norm}
        if quant_result.success:
            metrics_by_target = quant_result.data.get("metrics_by_target", {})
            if isinstance(metrics_by_target, dict):
                target_metric = metrics_by_target.get(target_norm)
                if target_metric is None and target_norm in COMPOSITE_TARGETS:
                    components = [metrics_by_target.get(name) for name in effective_targets if name in metrics_by_target]
                    volume_mm3 = float(
                        sum(float(item.get("volume_mm3", 0.0)) for item in components if isinstance(item, dict))
                    )
                    voxels = int(sum(int(item.get("voxels", 0)) for item in components if isinstance(item, dict)))
                    target_metric = {
                        "volume_mm3": volume_mm3,
                        "voxels": voxels,
                        "components": [name for name in effective_targets if name in metrics_by_target],
                    }
                quant_summary["target_metrics"] = target_metric
            quant_summary["global_summary"] = quant_result.data.get("global_summary", {})

        return self._tool_ok(
            tool=tool,
            text="target overview bundle prepared",
            data={
                "target": target_norm,
                "effective_targets": effective_targets,
                "triplet": triplet,
                "top_lesions": top_lesions,
                "lesion_measure_status": lesion_measure_status,
                "global_quant_summary": quant_summary,
                "text_summary": f"Prepared representative slices and top-{k} lesion summary for {target_norm}.",
            },
            artifacts=triplet_result.artifacts,
        )

    def get_laterality_evidence_bundle(
        self,
        case_id: str,
        target: str,
        metric: str = "burden",
        plane: str = "auto",
        include_raw: bool = True,
        include_overlay: bool = True,
        alpha: float = 0.4,
        window_center: float = -600.0,
        window_width: float = 1500.0,
    ) -> ToolResult:
        tool = "get_laterality_evidence_bundle"
        target_norm = self._normalize_target(target)
        if target_norm not in LEFT_RIGHT_TARGETS:
            return self._tool_error(
                tool,
                "target_not_supported",
                f"unsupported target: {target}",
                {"normalized_target": target_norm, "allowed_targets": sorted(LEFT_RIGHT_TARGETS)},
            )
        if plane != "auto" and plane not in AXIS_MAP:
            return self._tool_error(tool, "invalid_plane", f"invalid plane: {plane}")
        if metric not in {"burden", "volume", "count"}:
            return self._tool_error(tool, "invalid_metric", f"unsupported metric: {metric}")
        if not include_raw and not include_overlay:
            return self._tool_error(tool, "invalid_request", "at least one of include_raw/include_overlay must be true")
        if alpha < 0.0 or alpha > 1.0:
            return self._tool_error(tool, "invalid_alpha", "alpha must be in [0, 1]")

        compare_result = self.compare_left_right(case_id=case_id, target=target_norm, metric=metric)
        if not compare_result.success:
            if compare_result.error is not None:
                return self._tool_error(
                    tool,
                    compare_result.error.code,
                    compare_result.error.message,
                    compare_result.error.details,
                )
            return self._tool_error(tool, "laterality_failed", compare_result.text)

        target_arr, effective_targets, left_mask, right_mask, midline, context_error = self._laterality_context(
            case_id=case_id,
            target=target_norm,
        )
        if context_error is not None:
            return self._tool_error(tool, context_error[0], context_error[1], context_error[2])
        if target_arr is None or left_mask is None or right_mask is None:
            return self._tool_error(tool, "laterality_failed", "failed to build laterality context")

        evidence_slices: List[Dict[str, Any]] = []
        artifacts: List[str] = []
        plane_hint = None if plane == "auto" else plane

        for side, side_mask in (("left", left_mask), ("right", right_mask)):
            side_pick = self._find_max_slice_for_mask(mask=side_mask, plane_hint=plane_hint)
            if side_pick is None:
                continue
            side_plane, side_index, side_burden = side_pick
            evidence_item: Dict[str, Any] = {
                "side": side,
                "plane": side_plane,
                "index": side_index,
                "burden_value": side_burden,
            }
            if include_raw:
                raw_result = self.extract_slice(
                    case_id=case_id,
                    plane=side_plane,
                    index=side_index,
                    window_center=window_center,
                    window_width=window_width,
                )
                if raw_result.success:
                    raw_path = raw_result.data.get("slice_path")
                    if isinstance(raw_path, str) and raw_path:
                        evidence_item["raw_artifact_id"] = raw_path
                    artifacts.extend(raw_result.artifacts)
            if include_overlay:
                overlay_result = self.extract_slice_overlay(
                    case_id=case_id,
                    plane=side_plane,
                    index=side_index,
                    overlay_targets=effective_targets,
                    alpha=alpha,
                    window_center=window_center,
                    window_width=window_width,
                )
                if overlay_result.success:
                    overlay_path = overlay_result.data.get("overlay_slice_path")
                    if isinstance(overlay_path, str) and overlay_path:
                        evidence_item["overlay_artifact_id"] = overlay_path
                    artifacts.extend(overlay_result.artifacts)
                    if include_raw and "raw_artifact_id" not in evidence_item:
                        raw_path = overlay_result.data.get("raw_slice_path")
                        if isinstance(raw_path, str) and raw_path:
                            evidence_item["raw_artifact_id"] = raw_path
            if "raw_artifact_id" in evidence_item or "overlay_artifact_id" in evidence_item:
                evidence_slices.append(evidence_item)

        return self._tool_ok(
            tool=tool,
            text="laterality evidence bundle prepared",
            data={
                "target": target_norm,
                "effective_targets": effective_targets,
                "metric": metric,
                "left_value": compare_result.data.get("left_value"),
                "right_value": compare_result.data.get("right_value"),
                "left_right_ratio": compare_result.data.get("left_right_ratio"),
                "dominant_side": compare_result.data.get("dominant_side"),
                "midline_x": midline,
                "evidence_slices": evidence_slices,
                "text_summary": f"Laterality computed for {target_norm} using metric={metric}.",
            },
            artifacts=artifacts,
        )

    def get_top_lesion_gallery_bundle(
        self,
        case_id: str,
        target: str,
        top_k: int = 3,
        views_per_lesion: str = "axial_only",
        include_raw: bool = True,
        include_overlay: bool = True,
        alpha: float = 0.4,
        window_center: float = -600.0,
        window_width: float = 1500.0,
    ) -> ToolResult:
        tool = "get_top_lesion_gallery_bundle"
        target_norm = self._normalize_target(target)
        if target_norm not in GALLERY_TARGETS:
            return self._tool_error(
                tool,
                "target_not_supported",
                f"unsupported target: {target}",
                {"normalized_target": target_norm, "allowed_targets": sorted(GALLERY_TARGETS)},
            )
        if views_per_lesion not in {"axial_only", "tri_planar"}:
            return self._tool_error(tool, "invalid_views_per_lesion", f"unsupported views_per_lesion: {views_per_lesion}")
        if not include_raw and not include_overlay:
            return self._tool_error(tool, "invalid_request", "at least one of include_raw/include_overlay must be true")
        if alpha < 0.0 or alpha > 1.0:
            return self._tool_error(tool, "invalid_alpha", "alpha must be in [0, 1]")

        k = min(max(int(top_k), 1), 10)
        measure_result = self.measure_lesion(case_id=case_id, target=target_norm, top_k=k, sort_by="volume_mm3")
        if not measure_result.success:
            if measure_result.error is not None:
                return self._tool_error(
                    tool,
                    measure_result.error.code,
                    measure_result.error.message,
                    measure_result.error.details,
                )
            return self._tool_error(tool, "measure_failed", measure_result.text)

        lesions_raw = measure_result.data.get("lesions", [])
        if not isinstance(lesions_raw, list) or not lesions_raw:
            return self._tool_error(tool, "no_lesion_found", "no lesion found")

        target_path = self._existing_target_paths(case_id).get(target_norm)
        if target_path is None:
            return self._tool_error(tool, "mask_missing", "target mask is missing", {"target": target_norm})
        target_shape = nib.load(str(target_path)).shape[:3]
        nx, ny, nz = int(target_shape[0]), int(target_shape[1]), int(target_shape[2])

        lesions_out: List[Dict[str, Any]] = []
        artifacts: List[str] = []
        for lesion in lesions_raw:
            if not isinstance(lesion, dict):
                continue
            centroid = lesion.get("centroid_xyz", [])
            if not isinstance(centroid, list) or len(centroid) < 3:
                continue
            ci = int(np.clip(int(round(float(centroid[0]))), 0, nx - 1))
            cj = int(np.clip(int(round(float(centroid[1]))), 0, ny - 1))
            ck = int(np.clip(int(round(float(centroid[2]))), 0, nz - 1))
            planes = [("axial", ck)]
            if views_per_lesion == "tri_planar":
                planes = [("axial", ck), ("coronal", cj), ("sagittal", ci)]

            rep_slices: List[Dict[str, Any]] = []
            for plane_name, index in planes:
                item: Dict[str, Any] = {
                    "plane": plane_name,
                    "index": int(index),
                }
                if include_raw:
                    raw_result = self.extract_slice(
                        case_id=case_id,
                        plane=plane_name,
                        index=int(index),
                        window_center=window_center,
                        window_width=window_width,
                    )
                    if raw_result.success:
                        raw_id = raw_result.data.get("slice_path")
                        if isinstance(raw_id, str) and raw_id:
                            item["raw_artifact_id"] = raw_id
                        artifacts.extend(raw_result.artifacts)
                if include_overlay:
                    overlay_result = self.extract_slice_overlay(
                        case_id=case_id,
                        plane=plane_name,
                        index=int(index),
                        overlay_targets=[target_norm],
                        alpha=alpha,
                        window_center=window_center,
                        window_width=window_width,
                    )
                    if overlay_result.success:
                        overlay_id = overlay_result.data.get("overlay_slice_path")
                        if isinstance(overlay_id, str) and overlay_id:
                            item["overlay_artifact_id"] = overlay_id
                        artifacts.extend(overlay_result.artifacts)
                        if include_raw and "raw_artifact_id" not in item:
                            raw_id = overlay_result.data.get("raw_slice_path")
                            if isinstance(raw_id, str) and raw_id:
                                item["raw_artifact_id"] = raw_id
                if "raw_artifact_id" in item or "overlay_artifact_id" in item:
                    rep_slices.append(item)

            lesion_out = {
                "lesion_id": lesion.get("lesion_id"),
                "volume_mm3": lesion.get("volume_mm3"),
                "voxel_count": lesion.get("voxel_count"),
                "centroid_xyz": lesion.get("centroid_xyz"),
                "bbox_xyz": lesion.get("bbox_xyz"),
                "representative_slices": rep_slices,
            }
            lesions_out.append(lesion_out)

        return self._tool_ok(
            tool=tool,
            text="top lesion gallery bundle prepared",
            data={
                "target": target_norm,
                "rank_rule": "volume_mm3_desc",
                "top_k_requested": k,
                "total_lesion_count": measure_result.data.get("total_lesion_count"),
                "lesions": lesions_out,
                "text_summary": f"Prepared top-{len(lesions_out)} lesion gallery for {target_norm}.",
            },
            artifacts=artifacts,
        )

    def _laterality_context(
        self,
        case_id: str,
        target: str,
    ) -> Tuple[
        np.ndarray | None,
        List[str],
        np.ndarray | None,
        np.ndarray | None,
        float | None,
        Tuple[str, str, Dict[str, Any]] | None,
    ]:
        target_paths = self._existing_target_paths(case_id)
        lung_path = target_paths.get("lung")
        if lung_path is None:
            return None, [target], None, None, None, ("midline_estimation_failed", "lung mask is missing", {})

        target_arr, effective_targets, load_error = self._load_target_mask(case_id=case_id, target=target)
        if load_error is not None:
            return None, effective_targets, None, None, None, load_error

        lung_arr = nib.load(str(lung_path)).get_fdata() > 0
        if not lung_arr.any():
            return None, effective_targets, None, None, None, ("midline_estimation_failed", "lung mask is empty", {})

        xs = np.where(lung_arr)[0]
        midline = float((float(xs.min()) + float(xs.max())) / 2.0)
        coords_x = np.indices(target_arr.shape)[0]
        left_region = coords_x < midline
        right_region = ~left_region
        left_mask = target_arr & left_region
        right_mask = target_arr & right_region
        return target_arr, effective_targets, left_mask, right_mask, midline, None

    def _find_max_slice_for_mask(
        self,
        mask: np.ndarray,
        plane_hint: str | None,
    ) -> Tuple[str, int, float] | None:
        if not mask.any():
            return None
        burden_by_plane = {
            "axial": mask.sum(axis=(0, 1)),
            "coronal": mask.sum(axis=(0, 2)),
            "sagittal": mask.sum(axis=(1, 2)),
        }
        if plane_hint is not None:
            burden_1d = burden_by_plane[plane_hint]
            index = int(np.argmax(burden_1d))
            value = float(burden_1d[index])
            return plane_hint, index, value

        best_plane = "axial"
        best_index = 0
        best_value = -1.0
        for plane_name, burden_1d in burden_by_plane.items():
            idx = int(np.argmax(burden_1d))
            val = float(burden_1d[idx])
            if val > best_value:
                best_plane = plane_name
                best_index = idx
                best_value = val
        return best_plane, best_index, best_value

    def _normalize_target(self, target: str) -> str:
        key = str(target or "").strip().lower()
        if key in TARGET_ALIASES:
            return TARGET_ALIASES[key]
        return key

    def _load_target_mask(
        self,
        case_id: str,
        target: str,
    ) -> Tuple[np.ndarray, List[str], Tuple[str, str, Dict[str, Any]] | None]:
        target_paths = self._existing_target_paths(case_id)
        if target in COMPOSITE_TARGETS:
            component_targets = list(COMPOSITE_TARGETS[target])
            existing_components = [name for name in component_targets if name in target_paths]
            if not existing_components:
                return (
                    np.zeros((1, 1, 1), dtype=bool),
                    component_targets,
                    (
                        "mask_missing",
                        "all component masks are missing",
                        {"target": target, "component_targets": component_targets},
                    ),
                )
            masks = [nib.load(str(target_paths[name])).get_fdata() > 0 for name in existing_components]
            merged = np.logical_or.reduce(masks)
            return merged.astype(bool), existing_components, None

        target_path = target_paths.get(target)
        if target_path is None:
            return (
                np.zeros((1, 1, 1), dtype=bool),
                [target],
                ("mask_missing", "target mask is missing", {"target": target}),
            )
        mask = nib.load(str(target_path)).get_fdata() > 0
        return mask.astype(bool), [target], None

    def _existing_target_paths(self, case_id: str) -> Dict[str, Path]:
        case_dir = self._repo.case_dir(case_id)
        candidates = {
            "lung": [
                case_dir / "masks" / "fixed" / "lung.nii.gz",
            ],
            "cyst": [
                case_dir / "masks" / "nnunet_cyst" / "cyst.nii.gz",
                case_dir / "masks" / "fixed" / "cyst.nii.gz",
            ],
            "lung_nodules": [
                case_dir / "masks" / "fixed" / "lung_nodules.nii.gz",
            ],
            "airway": [
                case_dir / "masks" / "fixed" / "airway.nii.gz",
                case_dir / "masks" / "totalseg_lung_vessels" / "lung_trachea_bronchia.nii.gz",
            ],
            "lung_vessels": [
                case_dir / "masks" / "fixed" / "lung_vessels.nii.gz",
                case_dir / "masks" / "totalseg_lung_vessels" / "lung_vessels.nii.gz",
            ],
            "pleural_effusion": [
                case_dir / "masks" / "fixed" / "pleural_effusion.nii.gz",
                case_dir / "masks" / "totalseg_pleural_pericard_effusion" / "pleural_effusion.nii.gz",
            ],
        }
        resolved: Dict[str, Path] = {}
        for target, paths in candidates.items():
            for path in paths:
                if path.exists():
                    resolved[target] = path
                    break
        return resolved

    def _tool_ok(
        self,
        tool: str,
        text: str,
        data: Dict[str, Any],
        artifacts: List[str] | None = None,
    ) -> ToolResult:
        sanitized_data = self._sanitize_payload(data)
        sanitized_artifacts = self._sanitize_artifact_list(artifacts or [])
        return ToolResult(
            tool=tool,
            success=True,
            text=text,
            data=sanitized_data,
            artifacts=sanitized_artifacts,
            error=None,
        )

    def _tool_error(self, tool: str, code: str, message: str, details: Dict[str, Any] | None = None) -> ToolResult:
        sanitized_details = self._sanitize_payload(details or {})
        return ToolResult(
            tool=tool,
            success=False,
            text=message,
            data={},
            artifacts=[],
            error=ToolError(code=code, message=message, details=sanitized_details),
        )

    def _sanitize_artifact_list(self, artifacts: List[str]) -> List[str]:
        out: List[str] = []
        seen = set()
        for item in artifacts:
            token = self._sanitize_string(item)
            if not token or token == "[redacted_path]" or token in seen:
                continue
            out.append(token)
            seen.add(token)
        return out

    def _sanitize_payload(self, value: Any) -> Any:
        if isinstance(value, dict):
            return {str(k): self._sanitize_payload(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self._sanitize_payload(v) for v in value]
        if isinstance(value, tuple):
            return [self._sanitize_payload(v) for v in value]
        if isinstance(value, str):
            return self._sanitize_string(value)
        return value

    def _sanitize_string(self, value: str) -> str:
        token = str(value or "").strip()
        if not token:
            return token
        marker = "/data/cases/"
        if marker in token:
            tail = token.split(marker, 1)[1]
            parts = tail.split("/", 1)
            if len(parts) == 2 and parts[1]:
                return parts[1]
        if token.startswith("/"):
            return "[redacted_path]"
        return token

    def _cache_key(self, fields: Iterable[str]) -> str:
        joined = "|".join(fields)
        return hashlib.sha1(joined.encode("utf-8")).hexdigest()[:16]

    def _extract_plane(self, arr: np.ndarray, axis: int, index: int) -> np.ndarray:
        if axis == 0:
            return arr[index, :, :]
        if axis == 1:
            return arr[:, index, :]
        return arr[:, :, index]

    def _window_to_uint8(self, arr: np.ndarray, wc: float, ww: float) -> np.ndarray:
        lo = wc - ww / 2.0
        hi = wc + ww / 2.0
        clipped = np.clip(arr, lo, hi)
        norm = (clipped - lo) / max(hi - lo, 1e-9)
        return np.round(norm * 255.0).astype(np.uint8)

    def _to_display(self, arr2d: np.ndarray) -> np.ndarray:
        return np.flipud(arr2d.T)

    def _spacing_xyz(self, nifti_img: nib.Nifti1Image) -> Tuple[float, float, float]:
        zooms = tuple(float(v) for v in nifti_img.header.get_zooms()[:3])
        if len(zooms) >= 3:
            return (
                max(zooms[0], 1e-6),
                max(zooms[1], 1e-6),
                max(zooms[2], 1e-6),
            )
        if len(zooms) == 2:
            return (max(zooms[0], 1e-6), max(zooms[1], 1e-6), 1.0)
        if len(zooms) == 1:
            return (max(zooms[0], 1e-6), 1.0, 1.0)
        return (1.0, 1.0, 1.0)

    def _display_pixel_spacing(self, plane: str, spacing_xyz: Tuple[float, float, float]) -> Tuple[float, float]:
        sx, sy, sz = spacing_xyz
        if plane == "axial":
            return sy, sx
        if plane == "coronal":
            return sz, sx
        return sz, sy

    def _target_display_height(
        self,
        height: int,
        plane: str,
        spacing_xyz: Tuple[float, float, float],
    ) -> Tuple[int, float, bool]:
        row_spacing, col_spacing = self._display_pixel_spacing(plane=plane, spacing_xyz=spacing_xyz)
        scale = float(row_spacing / max(col_spacing, 1e-6))
        if not np.isfinite(scale):
            return max(int(height), 1), 1.0, False
        if abs(scale - 1.0) < 0.02:
            return max(int(height), 1), scale, False
        base_h = max(int(height), 1)
        new_h = max(int(round(base_h * scale)), 1)
        return new_h, scale, new_h != base_h

    def _resize_height(self, arr: np.ndarray, new_height: int, resample: int) -> np.ndarray:
        if new_height <= 0:
            return arr
        if arr.ndim not in (2, 3):
            return arr
        h, w = arr.shape[:2]
        if h == new_height:
            return arr
        mode = "L" if arr.ndim == 2 else "RGB"
        pil = Image.fromarray(arr, mode=mode)
        resized = pil.resize((w, int(new_height)), resample=resample)
        return np.asarray(resized, dtype=arr.dtype)

    def _hex_to_rgb(self, hex_color: str) -> Tuple[int, int, int]:
        value = hex_color.strip().lstrip("#")
        if len(value) != 6:
            return (255, 0, 0)
        return tuple(int(value[i : i + 2], 16) for i in (0, 2, 4))

    def _read_json(self, path: Path) -> Dict[str, Any]:
        return json.loads(path.read_text(encoding="utf-8"))

    def _iso_mtime(self, path: Path) -> str:
        return datetime.utcfromtimestamp(path.stat().st_mtime).isoformat()
