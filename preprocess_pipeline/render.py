from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import nibabel as nib
import numpy as np
import pyvista as pv
from PIL import Image, ImageDraw
from skimage import measure

from .io_utils import write_json

os.environ.setdefault("PYVISTA_OFF_SCREEN", "true")
os.environ.setdefault("PYVISTA_USE_IPYVTK", "false")
os.environ.setdefault("VTK_USE_LEGACY_RENDERING", "1")
pv.OFF_SCREEN = True


def _mesh_from_mask(mask: np.ndarray, spacing: Tuple[float, float, float]) -> pv.PolyData | None:
    if mask.sum() == 0:
        return None
    verts, faces, _, _ = measure.marching_cubes(mask.astype(np.uint8), level=0.5, spacing=spacing)
    faces_flat = np.hstack([np.full((faces.shape[0], 1), 3), faces]).astype(np.int64).ravel()
    mesh = pv.PolyData(verts, faces_flat)
    if mesh.n_points > 1000:
        mesh = mesh.decimate(0.5)
    return mesh


def _camera_position(bounds: Tuple[float, ...], view: str) -> Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]]:
    xmin, xmax, ymin, ymax, zmin, zmax = bounds
    cx, cy, cz = (xmin + xmax) / 2, (ymin + ymax) / 2, (zmin + zmax) / 2
    max_len = max(xmax - xmin, ymax - ymin, zmax - zmin)
    dist = max(1.0, max_len * 2.5)
    if view == "axial":
        pos = (cx, cy, cz + dist)
        up = (0, 1, 0)
    elif view == "coronal":
        pos = (cx, cy - dist, cz)
        up = (0, 0, 1)
    else:
        pos = (cx + dist, cy, cz)
        up = (0, 0, 1)
    return pos, (cx, cy, cz), up


def _annotate_orientation(img_path: Path, view: str) -> None:
    img = Image.open(img_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    w, h = img.size
    if view == "axial":
        labels = [("A", (w // 2, 20)), ("P", (w // 2, h - 30)), ("R", (20, h // 2)), ("L", (w - 30, h // 2))]
    elif view == "coronal":
        labels = [("S", (w // 2, 20)), ("I", (w // 2, h - 30)), ("R", (20, h // 2)), ("L", (w - 30, h // 2))]
    else:
        labels = [("S", (w // 2, 20)), ("I", (w // 2, h - 30)), ("P", (20, h // 2)), ("A", (w - 30, h // 2))]
    for txt, xy in labels:
        draw.text(xy, txt, fill=(0, 0, 0))
    img.save(img_path)


def _add_meshes(plotter: pv.Plotter, targets: List[str], meshes: Dict[str, pv.PolyData], colors: Dict[str, str]) -> None:
    for name in targets:
        mesh = meshes.get(name)
        if mesh is None:
            continue
        if name == "lung":
            # Keep wireframe thin and low-opacity to match reference appearance.
            plotter.add_mesh(mesh, style="wireframe", color=colors.get(name, "#34A853"), line_width=0.5, opacity=0.075)
        else:
            plotter.add_mesh(mesh, style="surface", color=colors.get(name, "#D93025"), opacity=0.9)


def render_combo(
    combo_id: str,
    targets: List[str],
    masks: Dict[str, Path],
    colors: Dict[str, str],
    spacing: Tuple[float, float, float],
    out_dir: Path,
    window_size: int = 1024,
) -> Dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    meshes: Dict[str, pv.PolyData] = {}
    for name in targets:
        if name not in masks or not masks[name].exists():
            continue
        arr = nib.load(str(masks[name])).get_fdata() > 0
        mesh = _mesh_from_mask(arr, spacing)
        if mesh is not None:
            meshes[name] = mesh
    if not meshes:
        return {"success": False, "error": "empty meshes"}

    bounds = None
    for m in meshes.values():
        bounds = m.bounds if bounds is None else (
            min(bounds[0], m.bounds[0]),
            max(bounds[1], m.bounds[1]),
            min(bounds[2], m.bounds[2]),
            max(bounds[3], m.bounds[3]),
            min(bounds[4], m.bounds[4]),
            max(bounds[5], m.bounds[5]),
        )
    assert bounds is not None

    for view in ["axial", "coronal", "sagittal"]:
        p = pv.Plotter(off_screen=True, window_size=(window_size, window_size))
        p.set_background("white")
        p.enable_depth_peeling(number_of_peels=10, occlusion_ratio=0.1)
        _add_meshes(p, targets, meshes, colors)
        p.camera_position = _camera_position(bounds, view)
        p.show(screenshot=str(out_dir / f"{view}.png"), auto_close=True)
        _annotate_orientation(out_dir / f"{view}.png", view)

    write_json(
        out_dir / "render_meta.json",
        {
            "combo_id": combo_id,
            "targets": targets,
            "colors": {k: colors[k] for k in targets if k in colors},
            "window_size": window_size,
            "generated_at": datetime.now().isoformat(),
            "rotation": {},
            "version": "v3_static_views_only",
            "interactive_recommendation": "webgl_vtkjs",
        },
    )
    return {"success": True}
