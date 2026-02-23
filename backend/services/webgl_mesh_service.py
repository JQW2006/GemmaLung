from __future__ import annotations

import base64
import io
import json
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import nibabel as nib
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from skimage import measure

from backend.core.config import AppConfig
from backend.repositories.case_repository import CaseRepository

SUPPORTED_TARGETS = (
    "lung",
    "cyst",
    "lung_nodules",
    "airway",
    "lung_vessels",
    "pleural_effusion",
)
TARGET_ALIASES = {
    "nodule": "lung_nodules",
    "nodules": "lung_nodules",
    "vessel": "lung_vessels",
    "vessels": "lung_vessels",
    "airways": "airway",
}
TARGET_DEFAULT_OPACITY = {
    "lung": 0.08,
    "cyst": 0.96,
    "lung_nodules": 0.98,
    "airway": 0.86,
    "lung_vessels": 0.84,
    "pleural_effusion": 0.92,
}


class WebGLMeshService:
    MESH_CACHE_VERSION = "v2_worldaxis"

    def __init__(self, repo: CaseRepository, config: AppConfig) -> None:
        self._repo = repo
        self._config = config

    def get_mesh_bundle(
        self,
        case_id: str,
        targets: Sequence[str] | None,
        max_faces: int,
        smooth_iters: int,
        force_rebuild: bool = False,
    ) -> Dict:
        case_dir = self._repo.case_dir(case_id)
        if not case_dir.is_dir():
            raise ValueError(f"case not found: {case_id}")

        target_list = self._normalize_targets(targets)
        target_paths = self._existing_target_paths(case_id)
        spacing = self._resolve_spacing(case_dir, target_paths)
        axis_meta = self._resolve_axis_meta(target_paths)

        meshes: List[Dict] = []
        from_cache = True
        total_faces = 0
        for target in target_list:
            path = target_paths.get(target)
            if path is None:
                continue
            mesh_data, mesh_from_cache = self._load_or_build_mesh(
                case_dir=case_dir,
                target=target,
                mask_path=path,
                spacing=spacing,
                max_faces=max_faces,
                smooth_iters=smooth_iters,
                force_rebuild=force_rebuild,
            )
            if mesh_data is None:
                continue
            meshes.append(mesh_data)
            from_cache = from_cache and mesh_from_cache
            total_faces += int(mesh_data["n_faces"])

        return {
            "case_id": case_id,
            "targets_requested": target_list,
            "targets_served": [m["target"] for m in meshes],
            "max_faces": int(max_faces),
            "smooth_iters": int(smooth_iters),
            "total_faces": int(total_faces),
            "from_cache": bool(from_cache),
            "axis_codes": axis_meta["axis_codes"],
            "axis_origin": axis_meta["axis_origin"],
            "axis_vectors": axis_meta["axis_vectors"],
            "affine": axis_meta["affine"],
            "inverse_affine": axis_meta["inverse_affine"],
            "volume_shape": axis_meta["volume_shape"],
            "generated_at": datetime.utcnow(),
            "meshes": meshes,
        }

    def get_linked_pick_slices(
        self,
        case_id: str,
        i: int,
        j: int,
        k: int,
        window_center: float = -600.0,
        window_width: float = 1500.0,
    ) -> Dict:
        case_dir = self._repo.case_dir(case_id)
        if not case_dir.is_dir():
            raise ValueError(f"case not found: {case_id}")
        if window_width <= 0:
            raise ValueError("window_width must be > 0")

        ct_path = case_dir / "ct" / "original.nii.gz"
        if not ct_path.exists():
            raise ValueError(f"ct not found: {ct_path}")

        source_sig = self._source_signature(ct_path)
        volume = self._load_ct_volume_cached(str(ct_path), source_sig)
        spacing_xyz = self._load_ct_spacing_cached(str(ct_path), source_sig)
        if volume.ndim != 3:
            raise ValueError(f"ct volume must be 3D, got shape={tuple(volume.shape)}")

        nx, ny, nz = int(volume.shape[0]), int(volume.shape[1]), int(volume.shape[2])
        i = int(np.clip(i, 0, nx - 1))
        j = int(np.clip(j, 0, ny - 1))
        k = int(np.clip(k, 0, nz - 1))

        views = {
            "axial": self._build_pick_slice_item(
                volume=volume,
                plane="axial",
                slice_index=k,
                marker_a=i,
                marker_b=j,
                b_size=ny,
                wc=float(window_center),
                ww=float(window_width),
                spacing_xyz=spacing_xyz,
            ),
            "coronal": self._build_pick_slice_item(
                volume=volume,
                plane="coronal",
                slice_index=j,
                marker_a=i,
                marker_b=k,
                b_size=nz,
                wc=float(window_center),
                ww=float(window_width),
                spacing_xyz=spacing_xyz,
            ),
            "sagittal": self._build_pick_slice_item(
                volume=volume,
                plane="sagittal",
                slice_index=i,
                marker_a=j,
                marker_b=k,
                b_size=nz,
                wc=float(window_center),
                ww=float(window_width),
                spacing_xyz=spacing_xyz,
            ),
        }

        return {
            "case_id": case_id,
            "i": int(i),
            "j": int(j),
            "k": int(k),
            "window_center": float(window_center),
            "window_width": float(window_width),
            "views": views,
        }

    def _normalize_targets(self, targets: Sequence[str] | None) -> List[str]:
        raw = list(targets) if targets else ["lung", "cyst", "lung_nodules"]
        normalized: List[str] = []
        for item in raw:
            token = TARGET_ALIASES.get(str(item).strip().lower(), str(item).strip().lower())
            if token in SUPPORTED_TARGETS and token not in normalized:
                normalized.append(token)
        if not normalized:
            raise ValueError("no valid targets requested")
        return normalized

    def _resolve_spacing(self, case_dir: Path, target_paths: Dict[str, Path]) -> Tuple[float, float, float]:
        metrics_path = case_dir / "metrics" / "metrics.json"
        if metrics_path.exists():
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            spacing = metrics.get("spacing")
            if isinstance(spacing, list) and len(spacing) == 3:
                return float(spacing[0]), float(spacing[1]), float(spacing[2])

        for path in target_paths.values():
            img = nib.load(str(path))
            zooms = img.header.get_zooms()[:3]
            return float(zooms[0]), float(zooms[1]), float(zooms[2])
        return 1.0, 1.0, 1.0

    def _resolve_axis_meta(self, target_paths: Dict[str, Path]) -> Dict[str, List]:
        if not target_paths:
            return {
                "axis_codes": [],
                "axis_origin": [0.0, 0.0, 0.0],
                "axis_vectors": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                "affine": np.eye(4, dtype=np.float64).reshape(-1).tolist(),
                "inverse_affine": np.eye(4, dtype=np.float64).reshape(-1).tolist(),
                "volume_shape": [],
            }

        ref_path = target_paths.get("lung")
        if ref_path is None:
            ref_path = next(iter(target_paths.values()))

        try:
            img = nib.load(str(ref_path))
            affine = np.asarray(img.affine, dtype=np.float64)
            try:
                inv_affine = np.linalg.inv(affine)
            except np.linalg.LinAlgError:
                inv_affine = np.eye(4, dtype=np.float64)
            linear = affine[:3, :3]
            axis_codes = [str(c) for c in nib.aff2axcodes(affine)]
            axis_origin = affine[:3, 3].astype(np.float64).tolist()
            shape = [int(x) for x in img.shape[:3]]

            axis_vectors: List[List[float]] = []
            for i in range(3):
                v = linear[:, i]
                norm = float(np.linalg.norm(v))
                if norm < 1e-8:
                    axis_vectors.append([1.0 if i == 0 else 0.0, 1.0 if i == 1 else 0.0, 1.0 if i == 2 else 0.0])
                else:
                    axis_vectors.append((v / norm).astype(np.float64).tolist())
            return {
                "axis_codes": axis_codes,
                "axis_origin": axis_origin,
                "axis_vectors": axis_vectors,
                "affine": affine.reshape(-1).astype(np.float64).tolist(),
                "inverse_affine": inv_affine.reshape(-1).astype(np.float64).tolist(),
                "volume_shape": shape,
            }
        except Exception:
            return {
                "axis_codes": [],
                "axis_origin": [0.0, 0.0, 0.0],
                "axis_vectors": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                "affine": np.eye(4, dtype=np.float64).reshape(-1).tolist(),
                "inverse_affine": np.eye(4, dtype=np.float64).reshape(-1).tolist(),
                "volume_shape": [],
            }

    def _load_or_build_mesh(
        self,
        case_dir: Path,
        target: str,
        mask_path: Path,
        spacing: Tuple[float, float, float],
        max_faces: int,
        smooth_iters: int,
        force_rebuild: bool,
    ) -> Tuple[Dict | None, bool]:
        cache_dir = case_dir / "webgl_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        stem = f"{target}_{self.MESH_CACHE_VERSION}_f{int(max_faces)}_s{int(smooth_iters)}"
        npz_path = cache_dir / f"{stem}.npz"
        meta_path = cache_dir / f"{stem}.json"

        source_sig = self._source_signature(mask_path)
        if not force_rebuild and npz_path.exists() and meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if meta.get("source_sig") == source_sig:
                    loaded = np.load(npz_path)
                    points = loaded["points"].astype(np.float32, copy=False)
                    polys = loaded["polys"].astype(np.uint32, copy=False)
                    normals = loaded["normals"].astype(np.float32, copy=False)
                    return self._pack_mesh(target, points, polys, normals), True
            except Exception:
                pass

        img = nib.load(str(mask_path))
        mask = img.get_fdata() > 0
        affine = np.asarray(img.affine, dtype=np.float64)
        zooms = img.header.get_zooms()[:3]
        spacing_for_surface = (
            float(zooms[0]) if len(zooms) > 0 and zooms[0] > 0 else float(spacing[0]),
            float(zooms[1]) if len(zooms) > 1 and zooms[1] > 0 else float(spacing[1]),
            float(zooms[2]) if len(zooms) > 2 and zooms[2] > 0 else float(spacing[2]),
        )
        if int(mask.sum()) == 0:
            return None, False

        verts, faces, normals = self._build_surface(
            mask.astype(np.float32),
            spacing_for_surface,
            max_faces,
            smooth_iters,
        )
        if faces.size == 0:
            return None, False
        verts, normals = self._transform_to_world_coordinates(
            verts=verts,
            normals=normals,
            spacing=spacing_for_surface,
            affine=affine,
        )

        points = np.asarray(verts, dtype=np.float32)
        normals = np.asarray(normals, dtype=np.float32) if normals.size else np.zeros((0, 3), dtype=np.float32)
        vtk_faces = np.hstack(
            [np.full((faces.shape[0], 1), 3, dtype=np.uint32), faces.astype(np.uint32)]
        ).reshape(-1)
        polys = vtk_faces.astype(np.uint32, copy=False)

        np.savez_compressed(npz_path, points=points, polys=polys, normals=normals)
        meta_path.write_text(
            json.dumps(
                {
                    "target": target,
                    "source_sig": source_sig,
                    "n_points": int(points.shape[0]),
                    "n_faces": int(polys.size // 4),
                    "max_faces": int(max_faces),
                    "smooth_iters": int(smooth_iters),
                    "mesh_cache_version": self.MESH_CACHE_VERSION,
                    "generated_at": datetime.utcnow().isoformat(),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return self._pack_mesh(target, points, polys, normals), False

    def _pack_mesh(
        self,
        target: str,
        points: np.ndarray,
        polys: np.ndarray,
        normals: np.ndarray,
    ) -> Dict:
        return {
            "target": target,
            "color_hex": self._config.target_colors.get(target, "#888888"),
            "opacity": float(TARGET_DEFAULT_OPACITY.get(target, 0.9)),
            "n_points": int(points.shape[0]),
            "n_faces": int(polys.size // 4),
            "points": points.reshape(-1).tolist(),
            "polys": polys.reshape(-1).tolist(),
            "normals": normals.reshape(-1).tolist(),
        }

    def _build_surface(
        self,
        mask: np.ndarray,
        spacing: Tuple[float, float, float],
        max_faces: int,
        smooth_iters: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        sigma = min(2.0, max(0.0, float(smooth_iters) / 18.0))
        smoothed = ndimage.gaussian_filter(mask, sigma=sigma) if sigma > 0 else mask
        scales = [1.0, 1.2, 1.35, 1.5, 1.75, 2.0, 2.4, 2.8, 3.2]

        best_verts = np.zeros((0, 3), dtype=np.float32)
        best_faces = np.zeros((0, 3), dtype=np.int32)
        best_normals = np.zeros((0, 3), dtype=np.float32)
        for scale in scales:
            if scale == 1.0:
                vol = smoothed
            else:
                zoom = 1.0 / float(scale)
                vol = ndimage.zoom(smoothed, zoom=(zoom, zoom, zoom), order=1)
            if min(vol.shape) < 4:
                continue
            try:
                verts, faces, normals, _ = measure.marching_cubes(
                    vol,
                    level=0.5,
                    spacing=(spacing[0] * scale, spacing[1] * scale, spacing[2] * scale),
                )
            except Exception:
                continue
            if faces.size == 0:
                continue
            best_verts = verts.astype(np.float32, copy=False)
            best_faces = faces.astype(np.int32, copy=False)
            best_normals = normals.astype(np.float32, copy=False)
            if best_faces.shape[0] <= max_faces:
                break

        if best_faces.shape[0] > max_faces:
            best_verts, best_faces, best_normals = self._subsample_faces(
                best_verts,
                best_faces,
                best_normals,
                max_faces=max_faces,
            )
        return best_verts, best_faces, best_normals

    def _subsample_faces(
        self,
        verts: np.ndarray,
        faces: np.ndarray,
        normals: np.ndarray,
        max_faces: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        n_faces = faces.shape[0]
        if n_faces <= max_faces:
            return verts, faces, normals

        idx = np.linspace(0, n_faces - 1, num=max_faces, dtype=np.int64)
        sel_faces = faces[idx]
        used = np.unique(sel_faces.reshape(-1))
        new_index = np.full((verts.shape[0],), -1, dtype=np.int32)
        new_index[used] = np.arange(used.shape[0], dtype=np.int32)
        remapped_faces = new_index[sel_faces]
        remapped_verts = verts[used]
        if normals.size == 0:
            remapped_normals = np.zeros((0, 3), dtype=np.float32)
        else:
            remapped_normals = normals[used]
        return remapped_verts, remapped_faces, remapped_normals

    def _source_signature(self, path: Path) -> str:
        stat = path.stat()
        return f"{stat.st_size}_{int(stat.st_mtime)}"

    def _transform_to_world_coordinates(
        self,
        verts: np.ndarray,
        normals: np.ndarray,
        spacing: Tuple[float, float, float],
        affine: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        sx, sy, sz = float(spacing[0]), float(spacing[1]), float(spacing[2])
        denom = np.array(
            [sx if sx > 1e-8 else 1.0, sy if sy > 1e-8 else 1.0, sz if sz > 1e-8 else 1.0],
            dtype=np.float64,
        )
        ijk = verts.astype(np.float64, copy=False) / denom[None, :]
        homo = np.concatenate([ijk, np.ones((ijk.shape[0], 1), dtype=np.float64)], axis=1)
        world = (homo @ affine.T)[:, :3]

        if normals.size == 0:
            return world.astype(np.float32), np.zeros((0, 3), dtype=np.float32)
        linear = affine[:3, :3]
        try:
            inv_t = np.linalg.inv(linear).T
        except np.linalg.LinAlgError:
            inv_t = linear
        n_world = normals.astype(np.float64, copy=False) @ inv_t
        n_norm = np.linalg.norm(n_world, axis=1, keepdims=True)
        n_world = n_world / np.clip(n_norm, 1e-8, None)
        return world.astype(np.float32), n_world.astype(np.float32)

    def _build_pick_slice_item(
        self,
        volume: np.ndarray,
        plane: str,
        slice_index: int,
        marker_a: int,
        marker_b: int,
        b_size: int,
        wc: float,
        ww: float,
        spacing_xyz: Tuple[float, float, float],
    ) -> Dict:
        axis = {"sagittal": 0, "coronal": 1, "axial": 2}[plane]
        raw2d = self._extract_plane(volume, axis=axis, index=int(slice_index))
        gray = self._window_to_uint8(raw2d, wc=wc, ww=ww)
        disp = self._to_display(gray)

        marker_x = int(marker_a)
        marker_y = int(b_size - 1 - marker_b)
        marker_x = int(np.clip(marker_x, 0, disp.shape[1] - 1))
        marker_y = int(np.clip(marker_y, 0, disp.shape[0] - 1))

        scaled_h, scale_y = self._target_display_height(
            height=int(disp.shape[0]),
            plane=plane,
            spacing_xyz=spacing_xyz,
        )
        if scaled_h != int(disp.shape[0]):
            disp = self._resize_height(disp, new_height=scaled_h, resample=Image.BILINEAR)
            marker_y = int(round(marker_y * scale_y))
            marker_y = int(np.clip(marker_y, 0, disp.shape[0] - 1))

        rgb = np.repeat(disp[:, :, None], 3, axis=2)
        marked = self._draw_marker(rgb, x=marker_x, y=marker_y)
        b64 = self._encode_png_base64(marked)
        return {
            "plane": plane,
            "slice_index": int(slice_index),
            "width": int(marked.shape[1]),
            "height": int(marked.shape[0]),
            "marker": {"x": marker_x, "y": marker_y},
            "image_base64": b64,
        }

    def _draw_marker(self, rgb: np.ndarray, x: int, y: int) -> np.ndarray:
        image = Image.fromarray(np.asarray(rgb, dtype=np.uint8), mode="RGB")
        draw = ImageDraw.Draw(image)
        width, height = image.size
        arm = max(10, int(min(width, height) * 0.05))
        arm = min(24, arm)

        # Black halo for better contrast on bright background.
        draw.line((max(0, x - arm), y, min(width - 1, x + arm), y), fill=(0, 0, 0), width=3)
        draw.line((x, max(0, y - arm), x, min(height - 1, y + arm)), fill=(0, 0, 0), width=3)
        # Yellow crosshair + center dot.
        draw.line((max(0, x - arm), y, min(width - 1, x + arm), y), fill=(255, 224, 64), width=1)
        draw.line((x, max(0, y - arm), x, min(height - 1, y + arm)), fill=(255, 224, 64), width=1)
        r = 3
        draw.ellipse((x - r, y - r, x + r, y + r), fill=(255, 224, 64), outline=(20, 20, 20), width=1)
        return np.asarray(image, dtype=np.uint8)

    def _encode_png_base64(self, rgb: np.ndarray) -> str:
        buf = io.BytesIO()
        Image.fromarray(np.asarray(rgb, dtype=np.uint8), mode="RGB").save(buf, format="PNG", optimize=True)
        return base64.b64encode(buf.getvalue()).decode("ascii")

    @staticmethod
    @lru_cache(maxsize=2)
    def _load_ct_volume_cached(ct_path: str, source_sig: str) -> np.ndarray:  # noqa: ARG004
        img = nib.load(ct_path)
        return np.asarray(img.get_fdata(dtype=np.float32), dtype=np.float32)

    @staticmethod
    @lru_cache(maxsize=8)
    def _load_ct_spacing_cached(ct_path: str, source_sig: str) -> Tuple[float, float, float]:  # noqa: ARG004
        img = nib.load(ct_path)
        zooms = img.header.get_zooms()[:3]
        sx = float(zooms[0]) if len(zooms) > 0 else 1.0
        sy = float(zooms[1]) if len(zooms) > 1 else 1.0
        sz = float(zooms[2]) if len(zooms) > 2 else 1.0
        return max(sx, 1e-6), max(sy, 1e-6), max(sz, 1e-6)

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
    ) -> Tuple[int, float]:
        row_spacing, col_spacing = self._display_pixel_spacing(plane=plane, spacing_xyz=spacing_xyz)
        scale = float(row_spacing / max(col_spacing, 1e-6))
        if not np.isfinite(scale) or abs(scale - 1.0) < 0.02:
            return max(int(height), 1), 1.0
        new_h = max(int(round(max(int(height), 1) * scale)), 1)
        return new_h, scale

    def _resize_height(self, arr: np.ndarray, new_height: int, resample: int) -> np.ndarray:
        if arr.ndim != 2:
            return arr
        h, w = arr.shape
        if new_height <= 0 or h == new_height:
            return arr
        img = Image.fromarray(arr, mode="L")
        out = img.resize((w, int(new_height)), resample=resample)
        return np.asarray(out, dtype=arr.dtype)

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
