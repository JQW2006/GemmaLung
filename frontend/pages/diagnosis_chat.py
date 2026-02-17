"""Diagnosis Chat page — left evidence panel, right chat panel, combo switching."""
from __future__ import annotations

import streamlit as st

from frontend import api_client
from frontend.navigation import set_page
from frontend.ui_components.error_display import render_api_error
from frontend.ui_components.evidence_card import render_case_info, render_metrics_panel
from frontend.ui_components.webgl_viewer import render_webgl_viewer


COMBO_OPTIONS = {
    "combo_lung_only": "Lung Only",
    "combo_lung_cyst": "Lung + Cyst",
    "combo_lung_nodule": "Lung + Nodule",
    "combo_lung_airway": "Lung + Airway",
    "combo_lung_vessels": "Lung + Vessels",
    "combo_lung_pleural_effusion": "Lung + Pleural Effusion",
    "combo_lung_overview": "Overview (All)",
}


def _resolve_back_page() -> str:
    """Return the preferred setup page based on current workflow context."""
    if st.session_state.get("upload_placeholder_result"):
        return "upload"
    return "preprocess"


def _init_chat_state(case_id: str) -> None:
    """Initialize session state for chat page."""
    if "chat_history" not in st.session_state or st.session_state.get("_chat_case") != case_id:
        st.session_state["chat_history"] = []
        st.session_state["chat_messages"] = []
        st.session_state["_chat_case"] = case_id


def _load_render_images(case_id: str, combo_id: str) -> dict:
    """Load render image bytes for the selected combo."""
    images = {}
    try:
        render_data = api_client.case_render(case_id, combo_id)
        for view in ["axial", "coronal", "sagittal"]:
            if view in render_data.get("image_urls", {}):
                img_bytes = api_client.artifact_bytes(
                    case_id,
                    f"renders/{combo_id}/{view}.png",
                )
                images[view] = img_bytes
    except Exception:
        pass
    return images


def show() -> None:
    case_id = st.session_state.get("chat_case_id")
    if not case_id:
        st.warning("No case selected. Please go to Upload/Setup first.")
        if st.button("← Go to Upload/Setup"):
            set_page(_resolve_back_page())
            st.rerun()
        return

    _init_chat_state(case_id)

    # ---- Load case data ----
    try:
        metrics_data = api_client.case_metrics(case_id)
    except Exception as exc:
        render_api_error(exc, "load metrics")
        metrics_data = {}

    # ========== Layout: left 1/3 evidence, right 2/3 chat ==========
    left_col, right_col = st.columns([1, 2], gap="large")

    # ==================== LEFT: Evidence Panel ====================
    with left_col:
        st.markdown(
            "<div style='font-size:1.85rem;font-weight:700;line-height:1.2;margin:0 0 0.35rem 0;'>"
            "Evidence Panel</div>",
            unsafe_allow_html=True,
        )
        # Case info (top priority)
        render_case_info(
            case_id=case_id,
            status="READY",
            shape=metrics_data.get("shape"),
            spacing=metrics_data.get("spacing"),
        )

        if st.button("← Back to Upload/Setup", key="back_btn"):
            set_page(_resolve_back_page())
            st.rerun()

        st.divider()
        # ---- Combo Selector ----
        combo_id = st.selectbox(
            "Render Combo",
            list(COMBO_OPTIONS.keys()),
            format_func=lambda x: COMBO_OPTIONS[x],
            index=list(COMBO_OPTIONS.keys()).index("combo_lung_overview"),
            key="chat_combo_selector",
        )
        render_webgl_viewer(
            case_id=case_id,
            combo_id=combo_id,
            key_prefix=f"chat_webgl_{case_id}",
            height_px=560,
            show_controls=True,
        )
        st.divider()

        # ---- 3D Renders ----
        images = _load_render_images(case_id, combo_id)
        if images:
            for view in ["axial", "coronal", "sagittal"]:
                if view in images:
                    st.image(images[view], caption=view.capitalize(), width="stretch")
        else:
            st.info("No render images available for this combo.")

        st.divider()

        # ---- Quantitative Metrics ----
        st.markdown("**Quantitative Metrics**")
        targets = metrics_data.get("targets", {})
        if targets:
            render_metrics_panel(targets)
        else:
            st.info("No metrics data.")

        # ---- Key Slices ----
        st.divider()
        st.markdown("**Key Slices**")
        try:
            index_bytes = api_client.artifact_bytes(case_id, "slices/key/slice_index.json")
            import json
            slice_index = json.loads(index_bytes)

            target_sel = st.selectbox(
                "Target",
                [t for t in ["cyst", "lung_nodules", "lung_vessels", "airway", "pleural_effusion"] if t in slice_index],
                key="key_slice_target",
            )
            if target_sel and target_sel in slice_index:
                planes = slice_index[target_sel]
                for plane, idx in planes.items():
                    try:
                        overlay_bytes = api_client.artifact_bytes(
                            case_id,
                            f"slices/key/{target_sel}_{plane}_{idx}_overlay.png",
                        )
                        st.image(overlay_bytes, caption=f"{target_sel} — {plane} slice {idx}", width="stretch")
                    except Exception:
                        pass
        except Exception:
            st.caption("Key slice index not available.")

    # ==================== RIGHT: Chat Panel ====================
    with right_col:
        st.markdown(
            f"<div style='font-size:1.85rem;font-weight:700;line-height:1.2;margin:0 0 0.35rem 0;'>"
            f"Diagnosis Chat — {case_id}</div>",
            unsafe_allow_html=True,
        )

        # ---- Chat Messages Display ----
        chat_container = st.container(height=600)
        with chat_container:
            if not st.session_state["chat_messages"]:
                st.markdown(
                    "_Welcome to clinical co-pilot chat. Ask about slice retrieval, lesion analysis, "
                    "quantification, and left-right comparison._"
                )

            for msg in st.session_state["chat_messages"]:
                role = msg["role"]
                with st.chat_message(role):
                    st.markdown(msg["content"])

                    if role == "assistant":
                        images = msg.get("images", [])
                        if isinstance(images, list) and images:
                            img_cols = st.columns(min(len(images), 3))
                            for i, item in enumerate(images[:9]):
                                if not isinstance(item, dict):
                                    continue
                                artifact_id = _normalize_artifact_id(case_id, item.get("artifact_id"))
                                if not artifact_id or not artifact_id.endswith(".png"):
                                    continue
                                try:
                                    image_bytes = api_client.artifact_bytes(case_id, artifact_id)
                                    caption = str(item.get("caption") or "").strip() or None
                                    with img_cols[i % len(img_cols)]:
                                        st.image(image_bytes, width="stretch", caption=caption)
                                except Exception:
                                    pass

        # ---- Chat Input ----
        st.divider()

        # Free-form input
        user_input = st.chat_input("Ask about this case...", key="chat_input")
        if user_input:
            _send_message(case_id, user_input)


def _send_message(case_id: str, question: str) -> None:
    """Send a message to the agent and update chat state."""
    # Add user message
    st.session_state["chat_messages"].append({"role": "user", "content": question})

    # Build history for API
    history = []
    for msg in st.session_state["chat_history"]:
        history.append({"role": msg["role"], "content": msg["content"]})

    # Call agent
    try:
        with st.spinner("Analyzing..."):
            response = api_client.chat_turn(
                case_id=case_id,
                question=question,
                history=history,
                debug=False,
            )

        answer = response.get("answer", "No response.")
        images = response.get("images", [])

        # Add assistant message with metadata
        st.session_state["chat_messages"].append({
            "role": "assistant",
            "content": answer,
            "images": images if isinstance(images, list) else [],
        })

        # Update history for future turns
        st.session_state["chat_history"].append({"role": "user", "content": question})
        st.session_state["chat_history"].append({"role": "assistant", "content": answer})

    except Exception as exc:
        st.session_state["chat_messages"].append({
            "role": "assistant",
            "content": f"⚠️ Error: {exc}",
        })

    st.rerun()


def _normalize_artifact_id(case_id: str, token: object) -> str | None:
    value = str(token or "").strip()
    if not value:
        return None
    marker = f"data/cases/{case_id}/"
    idx = value.find(marker)
    if idx >= 0:
        return value[idx + len(marker):]
    if value.startswith("/"):
        return None
    return value
