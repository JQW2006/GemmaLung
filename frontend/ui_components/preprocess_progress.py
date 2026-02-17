"""UI helpers for placeholder preprocess progress and task states."""
from __future__ import annotations

from typing import Any, Dict, List

import streamlit as st


STATUS_ICON = {
    "pending": "⬜",
    "running": "🟡",
    "completed": "✅",
    "failed": "❌",
}


def render_progress_header(progress: float, current_step: str) -> None:
    pct = int(round(float(progress) * 100.0))
    st.caption(f"Pipeline Progress: {pct}% · Current: {current_step}")


def render_task_list(tasks: List[Dict[str, Any]]) -> None:
    for task in tasks:
        title = str(task.get("title") or task.get("task") or "unknown")
        status = str(task.get("status", "pending"))
        detail = str(task.get("detail", ""))
        icon = STATUS_ICON.get(status, "❓")
        if detail:
            st.markdown(f"{icon} **{title}** — _{detail}_")
        else:
            st.markdown(f"{icon} **{title}**")

