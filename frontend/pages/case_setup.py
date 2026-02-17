"""Preprocess page — case selection, status, task log, gating button."""
from __future__ import annotations

import streamlit as st

from frontend import api_client
from frontend.navigation import set_page
from frontend.ui_components.error_display import render_api_error, render_gate_warning
from frontend.ui_components.evidence_card import render_metrics_panel


COMBO_OPTIONS = {
    "combo_lung_only": "Lung Only",
    "combo_lung_cyst": "Lung + Cyst",
    "combo_lung_nodule": "Lung + Nodule",
    "combo_lung_airway": "Lung + Airway",
    "combo_lung_vessels": "Lung + Vessels",
    "combo_lung_pleural_effusion": "Lung + Pleural Effusion",
    "combo_lung_overview": "Lung + Overview (All)",
}


def show() -> None:
    st.header("📋 Case Setup & Preprocessing")
    st.caption("Select a case, review its preprocessing status, and enter the diagnosis chat.")

    # ---- Case List ----
    try:
        cases_data = api_client.list_cases()
    except Exception as exc:
        render_api_error(exc, "list cases")
        return

    case_ids = cases_data.get("cases", [])
    if not case_ids:
        st.warning("No cases found in the case library.")
        return

    col_select, col_count = st.columns([3, 1])
    with col_count:
        st.metric("Total Cases", cases_data.get("total", len(case_ids)))

    with col_select:
        default_idx = 0
        if "selected_case_id" in st.session_state and st.session_state["selected_case_id"] in case_ids:
            default_idx = case_ids.index(st.session_state["selected_case_id"])
        selected = st.selectbox(
            "Select Case",
            case_ids,
            index=default_idx,
            key="case_selector",
        )

    if not selected:
        return

    # ---- Select & Prepare ----
    try:
        prepare = api_client.prepare_case(selected)
    except Exception as exc:
        render_api_error(exc, "prepare case")
        return

    st.session_state["selected_case_id"] = selected
    status = prepare.get("status", "UNKNOWN")
    can_enter = prepare.get("can_enter_chat", False)
    tasks = prepare.get("tasks", [])
    missing = prepare.get("missing_artifacts", [])

    # ---- Case Info ----
    st.divider()
    st.subheader(f"Case: {selected}")

    status_color = {"READY": "🟢", "RUNNING": "🟡", "PENDING": "⚪", "FAILED": "🔴"}.get(status, "⚫")
    st.markdown(f"**Status:** {status_color} {status} &nbsp;&nbsp; **Chat Access:** {'✅ Allowed' if can_enter else '🚫 Gated'}")

    # ---- Task Checklist ----
    st.subheader("Preprocessing Tasks")
    for task_info in tasks:
        task_name = task_info.get("task", "?")
        task_status = task_info.get("status", "missing")
        icons = {"completed": "✅", "failed": "❌", "missing": "⬜"}
        icon = icons.get(task_status, "❓")
        detail = task_info.get("detail", "")
        line = f"{icon} **{task_name}**"
        if detail:
            line += f" — _{detail}_"
        st.markdown(line)

    # ---- Missing Artifacts ----
    if missing:
        with st.expander(f"⚠️ Missing Artifacts ({len(missing)})", expanded=False):
            for item in missing:
                st.code(item)

    # ---- Metrics Preview ----
    st.divider()
    st.subheader("Quantitative Metrics Preview")
    try:
        metrics = api_client.case_metrics(selected)
        targets = metrics.get("targets", {})
        if targets:
            render_metrics_panel(targets)
        else:
            st.info("No metrics data available yet.")
    except Exception:
        st.info("Metrics not available for this case.")

    # ---- 3D Render Preview ----
    st.divider()
    st.subheader("3D Render Preview")
    combo_id = st.selectbox(
        "Render Combo",
        list(COMBO_OPTIONS.keys()),
        format_func=lambda x: COMBO_OPTIONS[x],
        key="preprocess_combo",
    )
    if combo_id:
        try:
            render_data = api_client.case_render(selected, combo_id)
            image_urls = render_data.get("image_urls", {})
            cols = st.columns(3)
            for i, view in enumerate(["axial", "coronal", "sagittal"]):
                url = image_urls.get(view)
                if url:
                    with cols[i]:
                        img_bytes = api_client.artifact_bytes(
                            selected,
                            f"renders/{combo_id}/{view}.png",
                        )
                        st.image(img_bytes, caption=view.capitalize(), width="stretch")
        except Exception as exc:
            st.info(f"Render preview not available: {exc}")

    # ---- Gate Button ----
    st.divider()
    if can_enter:
        if st.button("✅ Enter Diagnosis Chat →", type="primary", use_container_width=True):  # noqa
            set_page("chat")
            st.session_state["chat_case_id"] = selected
            st.rerun()
    else:
        render_gate_warning(status, missing)
        st.button("🚫 Chat Unavailable", disabled=True, use_container_width=True)  # noqa
