"""Upload page with placeholder end-to-end preprocess experience."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import streamlit as st

from frontend import api_client
from frontend.navigation import set_page
from frontend.services.upload_preprocess_placeholder import run_placeholder_pipeline
from frontend.ui_components.error_display import render_api_error
from frontend.ui_components.evidence_card import render_metrics_panel
from frontend.ui_components.preprocess_progress import render_progress_header, render_task_list


COMBO_OPTIONS = {
    "combo_lung_only": "Lung Only",
    "combo_lung_cyst": "Lung + Cyst",
    "combo_lung_nodule": "Lung + Nodule",
    "combo_lung_airway": "Lung + Airway",
    "combo_lung_vessels": "Lung + Vessels",
    "combo_lung_pleural_effusion": "Lung + Pleural Effusion",
    "combo_lung_overview": "Lung + Overview (All)",
}

UPLOAD_ROOT = Path(__file__).resolve().parents[2] / "data" / "tmp" / "upload_sessions"
STATE_KEY_RESULT = "upload_placeholder_result"


def show() -> None:
    st.header("📤 Upload 3D CT & Preprocess (Placeholder)")
    st.caption(
        "Upload full 3D CT volume. This page simulates the full preprocessing pipeline and "
        "will be connected to real segmentation services later."
    )
    st.info(
        "This is a placeholder flow: no real segmentation service is invoked. "
        "After completion, preview and chat will be mapped to your selected existing case."
    )

    preview_cases = _load_preview_cases()
    if not preview_cases:
        st.error("No existing cases available for placeholder preview mapping.")
        return

    left, right = st.columns([2, 1])
    with left:
        uploaded_file = st.file_uploader(
            "Upload CT Volume (.nii / .nii.gz)",
            type=["nii", "gz"],
            key="upload_ct_file",
        )
    with right:
        default_preview = st.session_state.get("selected_case_id", preview_cases[0])
        if default_preview not in preview_cases:
            default_preview = preview_cases[0]
        preview_case_id = st.selectbox(
            "Preview Mapping Case",
            options=preview_cases,
            index=preview_cases.index(default_preview),
            key="upload_preview_case",
            help="Placeholder mode reuses this existing case for previews and chat.",
        )

    if uploaded_file is not None:
        size_mb = uploaded_file.size / (1024.0 * 1024.0)
        st.caption(f"Uploaded file: `{uploaded_file.name}` ({size_mb:.2f} MB)")

    col_run, col_reset = st.columns([3, 1])
    with col_run:
        run_clicked = st.button(
            "🚀 Start Full Preprocess (Placeholder)",
            type="primary",
            use_container_width=True,
            disabled=uploaded_file is None,
        )
    with col_reset:
        if st.button("Reset", use_container_width=True):
            st.session_state.pop(STATE_KEY_RESULT, None)
            st.rerun()

    if run_clicked and uploaded_file is not None:
        result = _run_placeholder(uploaded_file=uploaded_file, preview_case_id=preview_case_id)
        st.session_state[STATE_KEY_RESULT] = result

    result = st.session_state.get(STATE_KEY_RESULT)
    if not result:
        return

    st.divider()
    st.subheader("Preprocess Result")
    st.success(result.get("message", "Placeholder preprocess completed."))
    st.markdown(
        f"**Virtual Case ID:** `{result.get('virtual_case_id')}`  \n"
        f"**Mapped Preview Case:** `{result.get('preview_case_id')}`  \n"
        f"**Manifest:** `{result.get('manifest_path')}`"
    )

    with st.expander("Task Checklist", expanded=True):
        render_task_list(result.get("tasks", []))

    st.divider()
    st.subheader("Preview Artifacts")
    _render_preview(case_id=str(result.get("preview_case_id", "")))

    st.divider()
    if st.button("✅ Enter Diagnosis Chat with This Preprocess Result →", type="primary", use_container_width=True):
        mapped_case = str(result.get("preview_case_id", ""))
        if mapped_case:
            st.session_state["selected_case_id"] = mapped_case
            st.session_state["chat_case_id"] = mapped_case
            set_page("chat")
            st.rerun()


def _load_preview_cases() -> List[str]:
    try:
        body = api_client.list_cases()
    except Exception as exc:
        render_api_error(exc, "list cases")
        return []
    return list(body.get("cases", []))


def _run_placeholder(uploaded_file: Any, preview_case_id: str) -> Dict[str, Any]:
    progress_bar = st.progress(0.0)
    progress_text = st.empty()
    task_box = st.empty()

    def on_progress(event: Dict[str, Any]) -> None:
        progress = float(event.get("progress", 0.0))
        current_step = str(event.get("current_step", "running"))
        tasks = list(event.get("steps", []))
        progress_bar.progress(progress)
        with progress_text.container():
            render_progress_header(progress=progress, current_step=current_step)
        with task_box.container():
            render_task_list(tasks)

    uploaded_bytes = uploaded_file.getvalue()
    return run_placeholder_pipeline(
        uploaded_bytes=uploaded_bytes,
        original_filename=str(uploaded_file.name),
        preview_case_id=preview_case_id,
        upload_root=UPLOAD_ROOT,
        callback=on_progress,
    )


def _render_preview(case_id: str) -> None:
    if not case_id:
        st.warning("Missing mapped preview case.")
        return

    try:
        metrics = api_client.case_metrics(case_id)
    except Exception as exc:
        render_api_error(exc, "load preview metrics")
        return

    targets = metrics.get("targets", {})
    if targets:
        render_metrics_panel(targets)
    else:
        st.caption("No metrics available in mapped case.")

    combo_id = st.selectbox(
        "Preview Render Combo",
        list(COMBO_OPTIONS.keys()),
        format_func=lambda x: COMBO_OPTIONS[x],
        key="upload_preview_combo",
    )

    try:
        render_data = api_client.case_render(case_id, combo_id)
        image_urls = render_data.get("image_urls", {})
        cols = st.columns(3)
        for idx, view in enumerate(["axial", "coronal", "sagittal"]):
            if view in image_urls:
                with cols[idx]:
                    img = api_client.artifact_bytes(case_id, f"renders/{combo_id}/{view}.png")
                    st.image(img, caption=view.capitalize(), width="stretch")
    except Exception as exc:
        st.info(f"Preview render unavailable: {exc}")
