# GemmaLung System Design (Handover-Ready)

Version: v2.0  
Last Updated: 2026-02-17  
Project Root: `/staff/jiaqiwei/DCLD/GemmaLung`

## 1. Purpose

GemmaLung is a self-contained research application for lung CT evidence exploration and diagnostic assistant prototyping.

Current priority:
1. Keep preprocessing/evidence features stable.
2. Rebuild `Diagnosis Chat` from a clean baseline with a model-agnostic LLM agent stack.

Out of scope for this version:
1. Any disease-classification benchmark logic hardcoded into the runtime.
2. Any model-specific coupling in core architecture.

## 2. Self-Contained Boundary

GemmaLung is developed and executed only inside `GemmaLung/`.

Single source of truth:
1. Case data: `GemmaLung/data/cases/`
2. Backend code: `GemmaLung/backend/`
3. Frontend code: `GemmaLung/frontend/`
4. Preprocessing pipeline: `GemmaLung/preprocess_pipeline/`
5. Tests: `GemmaLung/tests/`

No runtime dependency should require external dataset paths outside `GemmaLung/`.

## 3. Runtime Architecture

## 3.1 Components

1. `Streamlit frontend`
- Multi-page UI (`Upload & Preprocess`, `Case Setup`, `Diagnosis Chat`).
- Calls backend through HTTP API.

2. `FastAPI backend`
- Case state gate.
- Evidence tools.
- Chat orchestration and report generation.
- Artifact secure file serving.

3. `Case artifact store`
- Every case follows a fixed folder contract under `data/cases/{case_id}`.
- Backend reads artifacts from this store.

4. `Model endpoint (externalized)`
- Chat uses an OpenAI-compatible endpoint via configurable LLM client.
- Model identity is not fixed in code.

## 3.2 Request Flow

1. User selects a case in frontend.
2. Frontend asks backend for case status and metrics.
3. If case is `READY`, frontend unlocks chat.
4. Chat turn hits backend `/chat/turn`.
5. Agent controller executes tool-driven reasoning loop.
6. Backend returns answer, evidence references, and optional report paths.

## 4. Case Folder Contract

Required minimum for `READY`:
1. `manifest.json`
2. `metrics/metrics.json`
3. `renders/combo_lung_only/axial.png`
4. `renders/combo_lung_only/coronal.png`
5. `renders/combo_lung_only/sagittal.png`

Typical full structure:
```text
data/cases/{case_id}/
  ct/original.nii.gz
  manifest.json
  metrics/metrics.json
  masks/.../*.nii.gz
  renders/combo_*/{axial,coronal,sagittal}.png
  slices/key/*.png
  slices/cache/*.png
  reports/report_*.json
  reports/report_*.md
  webgl_cache/*.npz
```

## 5. Backend Modules

## 5.1 Core

1. `backend/core/config.py`
- Central runtime config.
- Case root, render combos, target colors.
- LLM endpoint settings and agent max steps.

2. `backend/core/logging.py`
- Unified logging setup.

## 5.2 Repository + Services

1. `backend/repositories/case_repository.py`
- Case path resolution.
- Artifact lookup and normalization.

2. `backend/services/case_state_service.py`
- Determines `READY` and chat gate.

3. `backend/services/evidence_tool_service.py`
- Core imaging tools (`metrics`, `slice`, `overlay`, `lesion`, `laterality`, report build).

4. `backend/services/webgl_mesh_service.py`
- Mask-to-mesh conversion.
- WebGL payload generation.
- Picked-point linked tri-planar slice generation.

5. `backend/services/report_service.py`
- Structured report output (`json` + `md`).

## 5.3 Agent Runtime (Model-Agnostic)

1. `backend/agent/llm_client.py`
- Generic OpenAI-compatible chat completion client.

2. `backend/agent/prompt_builder.py`
- Prompt and tool protocol assembly.

3. `backend/agent/tool_registry.py`
- Tool dispatch from action JSON to service methods.

4. `backend/agent/controller.py`
- Main turn loop.
- Parse/repair cycle.
- Tool trace collection.
- Optional report trigger.

## 5.4 API Routes

1. `backend/api/v1/routes/cases.py`
- Case listing, selection, status, metrics, render prep.

2. `backend/api/v1/routes/tools.py`
- Direct evidence tool endpoints.

3. `backend/api/v1/routes/webgl.py`
- Mesh and picked-point linked slices APIs.

4. `backend/api/v1/routes/chat.py`
- Chat turn endpoint with case gate.

5. `backend/api/v1/routes/artifacts.py`
- Secure artifact file delivery.

## 6. Frontend Modules

1. `frontend/app.py`
- Sidebar navigation and page routing.

2. `frontend/pages/upload_preprocess.py`
- Upload/preprocess workflow shell.

3. `frontend/pages/case_setup.py`
- Case selection and readiness inspection.

4. `frontend/pages/diagnosis_chat.py`
- Left evidence panel + right chat panel.

5. `frontend/ui_components/webgl_viewer.py`
- Embedded vtk.js viewer.
- 3D double-click pick -> linked 2D slices.
- Adaptive iframe height and multi-path API fallback for remote deployment compatibility.

## 7. WebGL + Linked Slice Interaction

Design goals:
1. WebGL is the primary evidence viewport.
2. Linked tri-planar slices must never be visually truncated.
3. Linked slices must render in the same readable style as standard render images.

Implementation notes:
1. Double-left-click picks a 3D point and computes `(i, j, k)`.
2. Frontend requests `/api/v1/cases/{case_id}/webgl/pick_slices`.
3. Fetch uses multiple candidate API bases (direct, same-origin, proxy path fallback).
4. Embedded frame height is updated via `streamlit:setFrameHeight` message to avoid clipping.

## 8. Configuration

Primary environment variables:
1. `GEMMALUNG_PROJECT_ROOT`
2. `GEMMALUNG_CASES_ROOT`
3. `GEMMALUNG_BACKEND_URL`
4. `GEMMALUNG_CLIENT_TIMEOUT`
5. `GEMMALUNG_LLM_BASE_URL`
6. `GEMMALUNG_LLM_MODEL`
7. `GEMMALUNG_LLM_TIMEOUT_SEC`
8. `GEMMALUNG_AGENT_MAX_STEPS`
9. `GEMMALUNG_CORS_ALLOW_ORIGIN_REGEX`

## 9. Testing Baseline

Existing tests:
1. `tests/test_step4_integration.py`
2. `tests/test_step6_unit.py`

Minimum regression checks before merge:
1. Case list/select/status.
2. Metrics + render + artifact read.
3. WebGL mesh generation.
4. Linked pick slices API response validity.
5. Chat turn API does not break non-chat features.

## 10. Diagnosis Chat Rebuild Plan (Current Engineering Direction)

Reset policy:
1. Keep chat endpoint and tool APIs stable.
2. Treat current LLM orchestration as baseline, not final design.
3. Rebuild planner/executor/grader/reporter as separable modules.

Recommended next refactor split:
1. `planner`: choose tools from question intent.
2. `executor`: execute tools with strict schemas.
3. `grader`: compute evidence grade by explicit policy.
4. `responder`: final narrative generation and formatting.

## 11. Operational Rules

1. Keep GemmaLung self-contained under `GemmaLung/`.
2. Never hardcode external dataset paths.
3. Do not couple architecture to a single model name/provider.
4. Preserve non-chat features while rebuilding chat stack.

## 12. Handover Checklist

A new AI engineer can start safely if all items are true:
1. Understand case directory contract in Section 4.
2. Run backend + frontend with Section 8 configs.
3. Validate APIs in Section 5.4.
4. Confirm WebGL and linked slice behavior from Section 7.
5. Continue chat rebuild from Section 10 without touching preprocessing stability.
