"""Evidence card and metrics display components."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import streamlit as st


TARGET_LABELS = {
    "lung": "Lung",
    "cyst": "Cyst",
    "lung_nodules": "Nodules",
    "airway": "Airway",
    "lung_vessels": "Vessels",
    "pleural_effusion": "Pleural Effusion",
}

TARGET_COLORS_HEX = {
    "lung": "#34A853",
    "cyst": "#D93025",
    "lung_nodules": "#FBBC04",
    "airway": "#00ACC1",
    "lung_vessels": "#7E57C2",
    "pleural_effusion": "#26A69A",
}


def render_metrics_card(target: str, stats: Dict[str, Any]) -> None:
    """Render a compact metrics card for a single target."""
    label = TARGET_LABELS.get(target, target)
    color = TARGET_COLORS_HEX.get(target, "#888888")
    voxels = int(stats.get("voxels", 0))
    volume = float(stats.get("volume_mm3", 0.0))
    cc = int(stats.get("connected_components", 0))

    st.markdown(
        f"""<div style="border-left: 4px solid {color}; padding: 8px 12px; margin-bottom: 8px;
        background: rgba(0,0,0,0.02); border-radius: 4px;">
        <strong style="color:{color}">{label}</strong><br/>
        <span style="font-size:0.85em">
        Volume: <b>{volume:,.1f}</b> mm³ &nbsp;|&nbsp;
        Components: <b>{cc}</b> &nbsp;|&nbsp;
        Voxels: <b>{voxels:,}</b>
        </span>
        </div>""",
        unsafe_allow_html=True,
    )


def render_metrics_panel(targets: Dict[str, Any]) -> None:
    """Render a panel of metrics cards for all targets."""
    display_order = ["cyst", "lung_nodules", "pleural_effusion", "lung_vessels", "airway", "lung"]
    for target in display_order:
        stats = targets.get(target)
        if stats and int(stats.get("voxels", 0)) > 0:
            render_metrics_card(target, stats)


def render_case_info(case_id: str, status: str, shape: Any, spacing: Any) -> None:
    """Render case header info."""
    status_color = {"READY": "green", "RUNNING": "orange", "PENDING": "gray", "FAILED": "red"}.get(status, "gray")
    st.markdown(
        f"**Case:** `{case_id}` &nbsp; "
        f"**Status:** <span style='color:{status_color};font-weight:bold'>{status}</span>",
        unsafe_allow_html=True,
    )
    if shape and spacing:
        st.caption(f"Shape: {shape} | Spacing: {[round(s, 3) for s in spacing]} mm")
