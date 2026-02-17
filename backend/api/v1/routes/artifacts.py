from __future__ import annotations

import mimetypes
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from backend.core.config import get_config

router = APIRouter(prefix="/artifacts", tags=["artifacts"])

ALLOWED_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg",
    ".html", ".json", ".md", ".txt", ".csv",
}


def _safe_resolve(cases_root: Path, case_id: str, rel_path: str) -> Path:
    """Resolve artifact path and guard against path traversal."""
    if ".." in case_id or "/" in case_id or "\\" in case_id:
        raise HTTPException(status_code=400, detail="invalid case_id")

    case_dir = (cases_root / case_id).resolve()
    if not case_dir.is_dir():
        raise HTTPException(status_code=404, detail=f"case not found: {case_id}")

    target = (case_dir / rel_path).resolve()

    if not str(target).startswith(str(case_dir)):
        raise HTTPException(status_code=403, detail="path traversal denied")

    if not target.exists():
        raise HTTPException(status_code=404, detail="artifact not found")

    if not target.is_file():
        raise HTTPException(status_code=400, detail="artifact is not a file")

    suffix = target.suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=403,
            detail=f"file type not allowed: {suffix}",
        )

    return target


@router.get("/{case_id}/{artifact_path:path}")
def get_artifact(case_id: str, artifact_path: str) -> FileResponse:
    config = get_config()
    target = _safe_resolve(config.cases_root, case_id, artifact_path)
    media_type = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
    return FileResponse(path=target, media_type=media_type)
