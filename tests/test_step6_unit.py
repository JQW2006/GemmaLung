from __future__ import annotations

import numpy as np
import nibabel as nib
import pytest
from pydantic import ValidationError
from PIL import Image

from backend.core.config import AppConfig
from backend.repositories.case_repository import CaseRepository
from backend.schemas.tools import ExtractSliceRequest, ExtractSliceOverlayRequest
from backend.schemas.tools import (
    LateralityEvidenceBundleRequest,
    MaxBurdenSliceBundleRequest,
    TargetOverviewBundleRequest,
    TopLesionGalleryBundleRequest,
)
from backend.services.evidence_tool_service import EvidenceToolService
from backend.services.metrics_compute import compute_metrics
from backend.services.webgl_mesh_service import WebGLMeshService


def _write_nifti(path, arr: np.ndarray, spacing=(1.0, 1.0, 1.0)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = nib.Nifti1Image(arr.astype(np.float32), affine=np.eye(4))
    img.header.set_zooms(tuple(float(x) for x in spacing))
    nib.save(img, str(path))


@pytest.fixture()
def toy_case(tmp_path):
    cases_root = tmp_path / "cases"
    case_id = "case_unit0001"
    case_dir = cases_root / case_id

    ct = np.zeros((6, 6, 6), dtype=np.float32)
    lung = np.zeros((6, 6, 6), dtype=np.uint8)
    cyst = np.zeros((6, 6, 6), dtype=np.uint8)
    nodule = np.zeros((6, 6, 6), dtype=np.uint8)

    lung[1:5, 1:5, 1:5] = 1
    cyst[2, 2, 2] = 1
    cyst[3, 2, 2] = 1
    nodule[4, 4, 4] = 1

    _write_nifti(case_dir / "ct" / "original.nii.gz", ct, spacing=(2.0, 2.0, 2.0))
    _write_nifti(case_dir / "masks" / "fixed" / "lung.nii.gz", lung, spacing=(2.0, 2.0, 2.0))
    _write_nifti(case_dir / "masks" / "nnunet_cyst" / "cyst.nii.gz", cyst, spacing=(2.0, 2.0, 2.0))
    _write_nifti(case_dir / "masks" / "fixed" / "lung_nodules.nii.gz", nodule, spacing=(2.0, 2.0, 2.0))

    (case_dir / "manifest.json").write_text('{"status":"READY"}', encoding="utf-8")

    return cases_root, case_id


@pytest.fixture()
def tool_service(toy_case):
    cases_root, _ = toy_case
    config = AppConfig(
        project_root=cases_root.parent,
        cases_root=cases_root,
        required_chat_artifacts=("manifest.json",),
        render_combos={
            "combo_lung_only": ("lung",),
            "combo_lung_cyst": ("lung", "cyst"),
            "combo_lung_nodule": ("lung", "lung_nodules"),
        },
        target_colors={
            "lung": "#34A853",
            "cyst": "#D93025",
            "lung_nodules": "#FBBC04",
        },
        llm_base_url="http://127.0.0.1:8000",
        llm_model="local-llm",
        llm_timeout_sec=60.0,
        agent_max_steps=4,
    )
    repo = CaseRepository(cases_root)
    return EvidenceToolService(repo=repo, config=config)


def test_tool_schema_validation_invalid_plane():
    with pytest.raises(ValidationError):
        ExtractSliceRequest(plane="bad_plane", index=12)


def test_tool_schema_validation_missing_overlay_targets():
    with pytest.raises(ValidationError):
        ExtractSliceOverlayRequest(plane="axial", index=10)


def test_tool_schema_validation_bundle_plane():
    with pytest.raises(ValidationError):
        MaxBurdenSliceBundleRequest(target="cyst", plane="invalid")


def test_tool_schema_validation_overview_defaults():
    req = TargetOverviewBundleRequest(target="cyst")
    assert req.top_k == 3
    assert req.include_raw is True
    assert req.include_overlay is True


def test_tool_schema_validation_laterality_defaults():
    req = LateralityEvidenceBundleRequest(target="cyst")
    assert req.metric == "burden"
    assert req.plane == "auto"


def test_tool_schema_validation_top_gallery_view_mode():
    with pytest.raises(ValidationError):
        TopLesionGalleryBundleRequest(target="lung_nodules", views_per_lesion="bad_mode")


def test_tool_param_validation_alpha(tool_service: EvidenceToolService, toy_case):
    _, case_id = toy_case
    result = tool_service.extract_slice_overlay(
        case_id=case_id,
        plane="axial",
        index=2,
        overlay_targets=["cyst"],
        alpha=1.2,
        window_center=-600.0,
        window_width=1500.0,
    )
    assert result.success is False
    assert result.error is not None
    assert result.error.code == "invalid_alpha"


def test_metrics_compute_correctness(toy_case):
    cases_root, case_id = toy_case
    case_dir = cases_root / case_id
    metrics = compute_metrics(
        case_id=case_id,
        ct_path=case_dir / "ct" / "original.nii.gz",
        targets={
            "lung": case_dir / "masks" / "fixed" / "lung.nii.gz",
            "cyst": case_dir / "masks" / "nnunet_cyst" / "cyst.nii.gz",
            "lung_nodules": case_dir / "masks" / "fixed" / "lung_nodules.nii.gz",
        },
    )
    cyst = metrics["targets"]["cyst"]
    assert cyst["voxels"] == 2
    assert cyst["volume_mm3"] == pytest.approx(16.0)
    assert cyst["connected_components"] == 1
    assert cyst["bbox_xyz_min"] == [2, 2, 2]
    assert cyst["bbox_xyz_max"] == [3, 2, 2]
    assert cyst["fraction_in_lung"] == pytest.approx(2.0 / 64.0)


def test_get_quant_table_cache_strategy(tool_service: EvidenceToolService, toy_case):
    _, case_id = toy_case
    first = tool_service.get_quant_table(case_id=case_id, targets=None, use_cached=True, force_recompute=False)
    second = tool_service.get_quant_table(case_id=case_id, targets=None, use_cached=True, force_recompute=False)
    forced = tool_service.get_quant_table(case_id=case_id, targets=None, use_cached=True, force_recompute=True)

    assert first.success is True
    assert second.success is True
    assert forced.success is True
    assert first.data["from_cache"] is False
    assert second.data["from_cache"] is True
    assert forced.data["from_cache"] is False


def test_extract_slice_cache_strategy(tool_service: EvidenceToolService, toy_case):
    _, case_id = toy_case
    first = tool_service.extract_slice(
        case_id=case_id,
        plane="axial",
        index=2,
        window_center=-600.0,
        window_width=1500.0,
    )
    second = tool_service.extract_slice(
        case_id=case_id,
        plane="axial",
        index=2,
        window_center=-600.0,
        window_width=1500.0,
    )
    assert first.success is True
    assert second.success is True
    assert first.data["from_cache"] is False
    assert second.data["from_cache"] is True


def test_extract_slice_preserves_physical_aspect_for_coronal(tmp_path):
    cases_root = tmp_path / "cases"
    case_id = "case_aspect0001"
    case_dir = cases_root / case_id

    ct = np.zeros((10, 8, 5), dtype=np.float32)
    lung = np.ones((10, 8, 5), dtype=np.uint8)
    _write_nifti(case_dir / "ct" / "original.nii.gz", ct, spacing=(1.0, 1.0, 2.0))
    _write_nifti(case_dir / "masks" / "fixed" / "lung.nii.gz", lung, spacing=(1.0, 1.0, 2.0))
    (case_dir / "manifest.json").write_text('{"status":"READY"}', encoding="utf-8")

    config = AppConfig(
        project_root=cases_root.parent,
        cases_root=cases_root,
        required_chat_artifacts=("manifest.json",),
        render_combos={"combo_lung_only": ("lung",)},
        target_colors={"lung": "#34A853"},
        llm_base_url="http://127.0.0.1:8000",
        llm_model="local-llm",
        llm_timeout_sec=60.0,
        agent_max_steps=4,
    )
    repo = CaseRepository(cases_root)
    service = EvidenceToolService(repo=repo, config=config)

    result = service.extract_slice(
        case_id=case_id,
        plane="coronal",
        index=2,
        window_center=-600.0,
        window_width=1500.0,
    )
    assert result.success is True
    assert result.data.get("physical_aspect_applied") is True
    png_files = sorted((case_dir / "slices" / "cache").glob("raw_*.png"))
    assert png_files, "expected raw slice png in cache directory"
    img_path = png_files[-1]
    with Image.open(img_path) as img:
        w, h = img.size
    # Native coronal output would be h=5, w=10; after spacing correction (sz/sx=2), h should become 10.
    assert w == 10
    assert h == 10


def test_webgl_pick_slices_preserve_physical_aspect(tmp_path):
    cases_root = tmp_path / "cases"
    case_id = "case_webgl_aspect0001"
    case_dir = cases_root / case_id

    ct = np.zeros((10, 8, 5), dtype=np.float32)
    _write_nifti(case_dir / "ct" / "original.nii.gz", ct, spacing=(1.0, 1.0, 2.0))
    (case_dir / "manifest.json").write_text('{"status":"READY"}', encoding="utf-8")

    config = AppConfig(
        project_root=cases_root.parent,
        cases_root=cases_root,
        required_chat_artifacts=("manifest.json",),
        render_combos={"combo_lung_only": ("lung",)},
        target_colors={"lung": "#34A853"},
        llm_base_url="http://127.0.0.1:8000",
        llm_model="local-llm",
        llm_timeout_sec=60.0,
        agent_max_steps=4,
    )
    repo = CaseRepository(cases_root)
    service = WebGLMeshService(repo=repo, config=config)

    payload = service.get_linked_pick_slices(case_id=case_id, i=4, j=3, k=2)
    coronal = payload["views"]["coronal"]
    sagittal = payload["views"]["sagittal"]
    axial = payload["views"]["axial"]

    # coronal native display is 5x10; with sz/sx=2, expected 10x10
    assert coronal["width"] == 10
    assert coronal["height"] == 10
    # sagittal native display is 5x8; with sz/sy=2, expected 10x8
    assert sagittal["width"] == 8
    assert sagittal["height"] == 10
    # axial keeps in-plane ratio because sx==sy
    assert axial["width"] == 10
    assert axial["height"] == 8
