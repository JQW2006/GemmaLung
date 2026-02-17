"""Standalone WebGL debug page (shared component)."""
from __future__ import annotations

import streamlit as st

from frontend import api_client
from frontend.ui_components.error_display import render_api_error
from frontend.ui_components.webgl_viewer import render_webgl_viewer


def show() -> None:
    st.subheader("🧪 VTK.js / WebGL Quality Demo")
    st.caption("This page is for standalone WebGL parameter debugging; the same viewer is embedded in Diagnosis Chat.")

    try:
        cases = api_client.list_cases().get("cases", [])
    except Exception as exc:
        render_api_error(exc, "load cases")
        return
    if not cases:
        st.warning("No cases found.")
        return

    default_case = st.session_state.get("chat_case_id") or "case0001"
    if default_case not in cases:
        default_case = cases[0]

    case_id = st.selectbox(
        "Case",
        options=cases,
        index=cases.index(default_case),
        key="webgl_demo_case_id",
    )

    render_webgl_viewer(
        case_id=case_id,
        combo_id=st.session_state.get("chat_combo_selector", "combo_lung_overview"),
        key_prefix="webgl_demo",
        height_px=820,
        show_controls=True,
    )
