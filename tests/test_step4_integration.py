"""Step 4 integration tests – run against the live FastAPI backend.

Usage:
    cd /path/to/GemmaLung
    python -m pytest tests/test_step4_integration.py -v

Requires the backend to be running:
    uvicorn backend.main:app --host 0.0.0.0 --port 8100
"""
from __future__ import annotations

import json
import os
import shutil
import uuid
from pathlib import Path

import httpx
import pytest

BASE = os.environ.get("GEMMALUNG_TEST_BASE_URL", "http://127.0.0.1:8100")
TEST_CASE = os.environ.get("GEMMALUNG_TEST_CASE", "case0001")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CASES_ROOT = PROJECT_ROOT / "data" / "cases"
CASES_ROOT = Path(os.environ.get("GEMMALUNG_CASES_ROOT", str(DEFAULT_CASES_ROOT)))
REGRESSION_CASES_FILE = Path(
    os.environ.get(
        "GEMMALUNG_REGRESSION_CASES_FILE",
        str(PROJECT_ROOT / "tests" / "regression_cases_step6.json"),
    )
)

@pytest.fixture(scope="module")
def client():
    with httpx.Client(base_url=BASE, timeout=30.0) as c:
        yield c


@pytest.fixture(scope="module")
def regression_cases() -> list[dict]:
    data = json.loads(REGRESSION_CASES_FILE.read_text(encoding="utf-8"))
    assert isinstance(data, list)
    return data


@pytest.fixture(scope="module")
def gated_case_id():
    case_id = f"case_gate_{uuid.uuid4().hex[:8]}"
    case_dir = CASES_ROOT / case_id
    case_dir.mkdir(parents=True, exist_ok=False)
    (case_dir / "manifest.json").write_text(
        json.dumps(
            {
                "status": "RUNNING",
                "tasks_completed": [],
                "tasks_failed": [],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    try:
        yield case_id
    finally:
        shutil.rmtree(case_dir, ignore_errors=True)


# ---- health ----

def test_healthz(client: httpx.Client):
    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_healthz_v1(client: httpx.Client):
    r = client.get("/api/v1/healthz")
    assert r.status_code == 200


# ---- cases ----

def test_list_cases(client: httpx.Client):
    r = client.get("/api/v1/cases")
    assert r.status_code == 200
    body = r.json()
    assert body["total"] > 0
    assert TEST_CASE in body["cases"]


def test_select_case(client: httpx.Client):
    r = client.post("/api/v1/cases/select", json={"case_id": TEST_CASE})
    assert r.status_code == 200
    body = r.json()
    assert body["case_id"] == TEST_CASE
    assert body["status"] == "READY"
    assert body["can_enter_chat"] is True


def test_select_case_404(client: httpx.Client):
    r = client.post("/api/v1/cases/select", json={"case_id": "case_nonexistent"})
    assert r.status_code == 404


def test_case_status(client: httpx.Client):
    r = client.get(f"/api/v1/cases/{TEST_CASE}/status")
    assert r.status_code == 200
    assert r.json()["status"] == "READY"


# ---- prepare ----

def test_prepare_case(client: httpx.Client):
    r = client.post(f"/api/v1/cases/{TEST_CASE}/prepare")
    assert r.status_code == 200
    body = r.json()
    assert body["case_id"] == TEST_CASE
    assert body["can_enter_chat"] is True
    assert isinstance(body["tasks"], list)
    assert len(body["tasks"]) > 0
    for task in body["tasks"]:
        assert task["status"] in ("completed", "failed", "missing")


def test_prepare_case_404(client: httpx.Client):
    r = client.post("/api/v1/cases/case_nonexistent/prepare")
    assert r.status_code == 404


# ---- metrics ----

def test_case_metrics(client: httpx.Client):
    r = client.get(f"/api/v1/cases/{TEST_CASE}/metrics")
    assert r.status_code == 200
    body = r.json()
    assert body["case_id"] == TEST_CASE
    assert body["from_cache"] is True
    assert "targets" in body
    assert "lung" in body["targets"]
    assert body["shape"] is not None
    assert body["spacing"] is not None


def test_case_metrics_404(client: httpx.Client):
    r = client.get("/api/v1/cases/case_nonexistent/metrics")
    assert r.status_code == 404


# ---- render ----

def test_case_render(client: httpx.Client):
    r = client.post(
        f"/api/v1/cases/{TEST_CASE}/render",
        json={"combo_id": "combo_lung_cyst"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["combo_id"] == "combo_lung_cyst"
    assert "axial" in body["image_urls"]
    assert body["image_urls"]["axial"].startswith("/api/v1/artifacts/")


def test_case_render_invalid_combo(client: httpx.Client):
    r = client.post(
        f"/api/v1/cases/{TEST_CASE}/render",
        json={"combo_id": "invalid_combo"},
    )
    assert r.status_code == 400


# ---- artifacts ----

def test_artifact_render_image(client: httpx.Client):
    r = client.get(f"/api/v1/artifacts/{TEST_CASE}/renders/combo_lung_cyst/axial.png")
    assert r.status_code == 200
    assert "image/png" in r.headers.get("content-type", "")


def test_artifact_metrics_json(client: httpx.Client):
    r = client.get(f"/api/v1/artifacts/{TEST_CASE}/metrics/metrics.json")
    assert r.status_code == 200
    assert "json" in r.headers.get("content-type", "")


def test_artifact_path_traversal_blocked(client: httpx.Client):
    r = client.get(f"/api/v1/artifacts/{TEST_CASE}/../../etc/passwd")
    assert r.status_code in (400, 403, 404)


def test_artifact_dotdot_case_id(client: httpx.Client):
    r = client.get("/api/v1/artifacts/..%2F..%2Fetc/passwd")
    assert r.status_code in (400, 403, 404)


def test_artifact_not_found(client: httpx.Client):
    r = client.get(f"/api/v1/artifacts/{TEST_CASE}/nonexistent.png")
    assert r.status_code == 404


def test_artifact_disallowed_extension(client: httpx.Client):
    r = client.get(f"/api/v1/artifacts/{TEST_CASE}/ct/original.nii.gz")
    assert r.status_code == 403


# ---- tools (minimal v1) ----


def test_tool_load_case_context(client: httpx.Client):
    r = client.post(f"/api/v1/cases/{TEST_CASE}/tools/load_case_context")
    assert r.status_code == 200
    assert r.json()["success"] is True
    assert r.json()["data"]["case_id"] == TEST_CASE


def test_tool_extract_slice(client: httpx.Client):
    r = client.post(
        f"/api/v1/cases/{TEST_CASE}/tools/extract_slice",
        json={"plane": "axial", "index": 100},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["success"] is True
    assert body["data"]["plane"] == "axial"
    assert body["data"]["index"] == 100
    assert isinstance(body["data"].get("slice_path"), str)


def test_tool_extract_slice_overlay(client: httpx.Client):
    r = client.post(
        f"/api/v1/cases/{TEST_CASE}/tools/extract_slice_overlay",
        json={"plane": "axial", "index": 100, "overlay_targets": ["cyst"], "alpha": 0.4},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["success"] is True
    assert body["data"]["plane"] == "axial"
    assert body["data"]["index"] == 100
    assert isinstance(body["data"].get("raw_slice_path"), str)
    assert isinstance(body["data"].get("overlay_slice_path"), str)


def test_tool_get_max_burden_slice_bundle(client: httpx.Client):
    r = client.post(
        f"/api/v1/cases/{TEST_CASE}/tools/get_max_burden_slice_bundle",
        json={"target": "cyst", "plane": "auto", "include_raw": True, "include_overlay": True},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["success"] is True
    assert body["data"]["target"] == "cyst"
    assert isinstance(body["data"].get("selected_plane"), str)
    assert isinstance(body["data"].get("selected_index"), int)


def test_tool_get_target_overview_bundle(client: httpx.Client):
    r = client.post(
        f"/api/v1/cases/{TEST_CASE}/tools/get_target_overview_bundle",
        json={"target": "cyst", "top_k": 3, "include_raw": True, "include_overlay": True},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["success"] is True
    assert body["data"]["target"] == "cyst"
    triplet = body["data"].get("triplet", [])
    assert isinstance(triplet, list)
    assert len(triplet) >= 1


def test_tool_get_laterality_evidence_bundle(client: httpx.Client):
    r = client.post(
        f"/api/v1/cases/{TEST_CASE}/tools/get_laterality_evidence_bundle",
        json={"target": "cyst", "metric": "burden", "plane": "auto", "include_raw": True, "include_overlay": True},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["success"] is True
    assert body["data"]["target"] == "cyst"
    assert body["data"]["metric"] == "burden"
    assert isinstance(body["data"].get("evidence_slices", []), list)


def test_tool_get_top_lesion_gallery_bundle(client: httpx.Client):
    r = client.post(
        f"/api/v1/cases/{TEST_CASE}/tools/get_top_lesion_gallery_bundle",
        json={
            "target": "lung_nodules",
            "top_k": 3,
            "views_per_lesion": "axial_only",
            "include_raw": True,
            "include_overlay": True,
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["success"] is True
    assert body["data"]["target"] == "lung_nodules"
    assert isinstance(body["data"].get("lesions", []), list)


# ---- gate ----

def test_case_gate_non_ready(client: httpx.Client, gated_case_id: str):
    r = client.post("/api/v1/cases/select", json={"case_id": gated_case_id})
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "RUNNING"
    assert body["can_enter_chat"] is False

    chat = client.post(
        f"/api/v1/cases/{gated_case_id}/chat/turn",
        json={"question": "can I enter diagnosis chat?"},
    )
    assert chat.status_code == 409
    detail = chat.json().get("detail", {})
    assert detail.get("code") == "case_not_ready"


# ---- regression set ----

def test_regression_set_coverage(regression_cases: list[dict]):
    assert len(regression_cases) == 10
    ids = [item["case_id"] for item in regression_cases]
    centers = {item["center"] for item in regression_cases}
    classes = {item["class"] for item in regression_cases}
    assert len(set(ids)) == 10
    assert {"ustc", "xiangya"}.issubset(centers)
    assert {"BHD", "LAM", "LIP", "PLCH"}.issubset(classes)


def test_regression_cases_ready_and_cache(client: httpx.Client, regression_cases: list[dict]):
    for item in regression_cases:
        case_id = item["case_id"]

        status_resp = client.get(f"/api/v1/cases/{case_id}/status")
        assert status_resp.status_code == 200
        status_body = status_resp.json()
        assert status_body["status"] == "READY"
        assert status_body["can_enter_chat"] is True

        metrics_resp = client.get(f"/api/v1/cases/{case_id}/metrics")
        assert metrics_resp.status_code == 200
        metrics_body = metrics_resp.json()
        assert "lung" in metrics_body.get("targets", {})

        context_resp = client.post(f"/api/v1/cases/{case_id}/tools/load_case_context")
        assert context_resp.status_code == 200
        assert context_resp.json().get("success") is True


# ---- OpenAPI docs ----

def test_openapi_schema(client: httpx.Client):
    r = client.get("/openapi.json")
    assert r.status_code == 200
    schema = r.json()
    paths = schema.get("paths", {})
    expected_paths = [
        "/healthz",
        "/api/v1/healthz",
        "/api/v1/cases",
        "/api/v1/cases/select",
        f"/api/v1/cases/{{case_id}}/status",
        f"/api/v1/cases/{{case_id}}/prepare",
        f"/api/v1/cases/{{case_id}}/metrics",
        f"/api/v1/cases/{{case_id}}/render",
        f"/api/v1/cases/{{case_id}}/chat/turn",
        f"/api/v1/artifacts/{{case_id}}/{{artifact_path}}",
    ]
    for ep in expected_paths:
        assert ep in paths, f"missing endpoint in OpenAPI: {ep}"
