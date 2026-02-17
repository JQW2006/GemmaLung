"""Thin HTTP client for talking to the GemmaLung FastAPI backend."""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import httpx

def _normalize_backend_url(raw: str | None) -> str:
    fallback = "http://127.0.0.1:8100"
    token = str(raw or "").strip()
    if token.lower() in {"", "none", "null", "undefined"}:
        return fallback
    if not token.startswith(("http://", "https://")):
        return fallback
    return token.rstrip("/")


BACKEND_URL = _normalize_backend_url(os.environ.get("GEMMALUNG_BACKEND_URL"))
TIMEOUT = float(os.environ.get("GEMMALUNG_CLIENT_TIMEOUT", "300"))


def _url(path: str) -> str:
    return f"{BACKEND_URL}{path}"


def _get(path: str, **kwargs: Any) -> Dict[str, Any]:
    with httpx.Client(timeout=TIMEOUT) as c:
        r = c.get(_url(path), **kwargs)
        r.raise_for_status()
        return r.json()


def _post(path: str, json: Any = None, **kwargs: Any) -> Dict[str, Any]:
    with httpx.Client(timeout=TIMEOUT) as c:
        r = c.post(_url(path), json=json, **kwargs)
        r.raise_for_status()
        return r.json()


def _get_bytes(path: str) -> bytes:
    with httpx.Client(timeout=TIMEOUT) as c:
        r = c.get(_url(path))
        r.raise_for_status()
        return r.content


# ---- Health ----

def healthz() -> Dict[str, Any]:
    return _get("/healthz")


# ---- Cases ----

def list_cases() -> Dict[str, Any]:
    return _get("/api/v1/cases")


def select_case(case_id: str) -> Dict[str, Any]:
    return _post("/api/v1/cases/select", json={"case_id": case_id})


def case_status(case_id: str) -> Dict[str, Any]:
    return _get(f"/api/v1/cases/{case_id}/status")


def prepare_case(case_id: str) -> Dict[str, Any]:
    return _post(f"/api/v1/cases/{case_id}/prepare")


def case_metrics(case_id: str) -> Dict[str, Any]:
    return _get(f"/api/v1/cases/{case_id}/metrics")


def case_render(case_id: str, combo_id: str, views: Optional[List[str]] = None) -> Dict[str, Any]:
    payload: Dict[str, Any] = {"combo_id": combo_id}
    if views:
        payload["views"] = views
    return _post(f"/api/v1/cases/{case_id}/render", json=payload)


# ---- Artifacts ----

def artifact_url(case_id: str, rel_path: str) -> str:
    return _url(f"/api/v1/artifacts/{case_id}/{rel_path}")


def artifact_bytes(case_id: str, rel_path: str) -> bytes:
    return _get_bytes(f"/api/v1/artifacts/{case_id}/{rel_path}")


# ---- Chat ----

def chat_turn(
    case_id: str,
    question: str,
    history: Optional[List[Dict[str, str]]] = None,
    debug: bool = False,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "question": question,
        "history": history or [],
        "debug": debug,
    }
    return _post(f"/api/v1/cases/{case_id}/chat/turn", json=payload)


# ---- Tools (direct) ----

def tool_get_quant_table(case_id: str, targets: Optional[List[str]] = None) -> Dict[str, Any]:
    return _post(
        f"/api/v1/cases/{case_id}/tools/get_quant_table",
        json={"targets": targets, "use_cached": True, "force_recompute": False},
    )


def tool_render_3d_combo(case_id: str, combo_id: str) -> Dict[str, Any]:
    return _post(
        f"/api/v1/cases/{case_id}/tools/render_3d_combo",
        json={"combo_id": combo_id, "need_rotation_series": False},
    )


# ---- WebGL / VTK.js demo ----

def webgl_mesh(
    case_id: str,
    targets: Optional[List[str]] = None,
    max_faces: int = 120000,
    smooth_iters: int = 12,
    force_rebuild: bool = False,
) -> Dict[str, Any]:
    params: Dict[str, Any] = {
        "max_faces": int(max_faces),
        "smooth_iters": int(smooth_iters),
        "force_rebuild": bool(force_rebuild),
    }
    if targets:
        params["targets"] = targets
    return _get(f"/api/v1/cases/{case_id}/webgl/mesh", params=params)
