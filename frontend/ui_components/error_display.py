"""Error display and notification components."""
from __future__ import annotations

from typing import Any, Dict, Optional

import streamlit as st


def render_api_error(error: Exception, context: str = "") -> None:
    """Display a user-friendly API error message."""
    import httpx

    prefix = f"[{context}] " if context else ""
    if isinstance(error, httpx.HTTPStatusError):
        status = error.response.status_code
        try:
            detail = error.response.json().get("detail", str(error))
        except Exception:
            detail = error.response.text[:300]
        st.error(f"{prefix}Server error ({status}): {detail}")
    elif isinstance(error, httpx.ConnectError):
        st.error(
            f"{prefix}Cannot connect to backend. "
            "Please ensure the FastAPI server is running on the configured port."
        )
    else:
        st.error(f"{prefix}{type(error).__name__}: {error}")


def render_gate_warning(status: str, missing: list) -> None:
    """Show gating warning when case is not ready."""
    st.warning(
        f"⚠️ Case status is **{status}**. Chat access is gated.\n\n"
        + (f"Missing artifacts: {', '.join(missing)}" if missing else "")
    )
