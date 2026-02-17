from __future__ import annotations

import hashlib
import json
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
SUPPORTED_TARGETS = {"lung", "cyst", "lung_nodules", "airway", "lung_vessels", "pleural_effusion", "lung_lesions"}
MEASURE_TARGETS = {"cyst", "lung_nodules", "pleural_effusion"}
LEFT_RIGHT_TARGETS = {"cyst", "lung_nodules", "pleural_effusion", "lung_vessels", "lung_lesions"}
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
                    "path": str(path) if exists else None,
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
            [tool, plane, str(index), f"{window_center:.3f}", f"{window_width:.3f}"]
        )
        slice_path = cache_dir / f"raw_{cache_key}.png"
        from_cache = slice_path.exists()
        if not from_cache:
            raw2d = self._extract_plane(ct_arr, axis, index)
            gray = self._window_to_uint8(raw2d, window_center, window_width)
            display = self._to_display(gray)
            Image.fromarray(display, mode="L").save(slice_path)

        return self._tool_ok(
            tool=tool,
            text="slice extracted",
            data={
                "plane": plane,
                "index": index,
                "slice_path": str(slice_path),
                "valid_range": valid_range,
                "from_cache": from_cache,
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
        key_fields = [tool, plane, str(index), ",".join(sorted(overlay_targets)), f"{alpha:.3f}"]
        key_fields.extend([f"{window_center:.3f}", f"{window_width:.3f}"])
        cache_key = self._cache_key(key_fields)
        raw_path = cache_dir / f"overlay_raw_{cache_key}.png"
        overlay_path = cache_dir / f"overlay_{cache_key}.png"
        from_cache = raw_path.exists() and overlay_path.exists()

        if not from_cache:
            raw2d = self._extract_plane(ct_arr, axis, index)
            gray = self._window_to_uint8(raw2d, window_center, window_width)
            display_gray = self._to_display(gray)
            Image.fromarray(display_gray, mode="L").save(raw_path)

            rgb = np.repeat(display_gray[:, :, None], 3, axis=2).astype(np.float32)
            for target in overlay_targets:
                mask_arr = nib.load(str(target_paths[target])).get_fdata() > 0
                m2d = self._extract_plane(mask_arr, axis, index).astype(bool)
                mdisp = self._to_display(m2d.astype(np.uint8)) > 0
                color = np.asarray(self._hex_to_rgb(self._config.target_colors.get(target, "#FF0000")), dtype=np.float32)
                rgb[mdisp] = (1.0 - alpha) * rgb[mdisp] + alpha * color
            Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), mode="RGB").save(overlay_path)

        legend = {target: self._config.target_colors.get(target, "#FF0000") for target in overlay_targets}
        return self._tool_ok(
            tool=tool,
            text="slice overlay extracted",
            data={
                "plane": plane,
                "index": index,
                "raw_slice_path": str(raw_path),
                "overlay_slice_path": str(overlay_path),
                "legend": legend,
                "from_cache": from_cache,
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

    def _hex_to_rgb(self, hex_color: str) -> Tuple[int, int, int]:
        value = hex_color.strip().lstrip("#")
        if len(value) != 6:
            return (255, 0, 0)
        return tuple(int(value[i : i + 2], 16) for i in (0, 2, 4))

    def _read_json(self, path: Path) -> Dict[str, Any]:
        return json.loads(path.read_text(encoding="utf-8"))

    def _iso_mtime(self, path: Path) -> str:
        return datetime.utcfromtimestamp(path.stat().st_mtime).isoformat()
