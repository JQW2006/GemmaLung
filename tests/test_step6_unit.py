from __future__ import annotations

import numpy as np
import nibabel as nib
import pytest
from pydantic import ValidationError

from backend.core.config import AppConfig
from backend.repositories.case_repository import CaseRepository
from backend.schemas.tools import MeasureLesionRequest, Render3DComboRequest
from backend.services.evidence_tool_service import EvidenceToolService
from backend.services.metrics_compute import compute_metrics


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


def test_tool_schema_validation_top_k():
    with pytest.raises(ValidationError):
        MeasureLesionRequest(target="cyst", top_k=0)


def test_tool_schema_validation_render_views():
    with pytest.raises(ValidationError):
        Render3DComboRequest(combo_id="combo_lung_only", views=["axial", "bad_view"])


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
