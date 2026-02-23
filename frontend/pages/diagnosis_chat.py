"""Diagnosis Chat page — left evidence panel, right chat panel, combo switching."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List
from uuid import uuid4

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

QUICK_QUESTIONS: List[Dict[str, str]] = [
    {"label": "Slice Analysis", "icon": "1", "text": "Retrieve axial slice 100 and analyze cyst findings on this slice."},
    {"label": "Patient Overview", "icon": "2", "text": "Give me a comprehensive overview of this patient's lung condition."},
    {"label": "Multi-view Analysis", "icon": "3", "text": "Perform a comprehensive analysis of cyst findings across all views."},
    {"label": "Risk Assessment", "icon": "4", "text": "What are the most concerning findings for this patient? Please provide follow-up recommendations."},
    {"label": "L/R Laterality", "icon": "5", "text": "Compare cyst distribution between left and right lungs. Is there laterality?"},
    {"label": "Lesion Details", "icon": "6", "text": "List the top 5 largest cysts with their volume and location."},
    {"label": "Multi-target Overlay", "icon": "7", "text": "Show axial slice 150 with all lesion types overlaid and analyze the findings."},
]

ASSISTANT_AVATAR = "assistant"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _new_session_title(existing_count: int) -> str:
    return f"Conversation {existing_count + 1}"


def _create_session_payload(title: str) -> Dict[str, Any]:
    now = _utc_now_iso()
    return {
        "title": title,
        "messages": [],
        "history": [],
        "created_at": now,
        "updated_at": now,
    }


def _create_chat_session() -> str:
    sessions: Dict[str, Dict[str, Any]] = st.session_state["chat_sessions"]
    title = _new_session_title(len(sessions))
    session_id = f"sess_{uuid4().hex[:8]}"
    sessions[session_id] = _create_session_payload(title=title)
    return session_id


def _active_session_id() -> str:
    return str(st.session_state.get("chat_active_session_id", ""))


def _active_session() -> Dict[str, Any]:
    sessions: Dict[str, Dict[str, Any]] = st.session_state["chat_sessions"]
    active_id = _active_session_id()
    if active_id not in sessions:
        active_id = next(iter(sessions))
        st.session_state["chat_active_session_id"] = active_id
    return sessions[active_id]


def _sorted_session_ids() -> List[str]:
    sessions: Dict[str, Dict[str, Any]] = st.session_state["chat_sessions"]
    return sorted(
        sessions.keys(),
        key=lambda sid: str(sessions[sid].get("updated_at", "")),
        reverse=True,
    )


def _session_label(session_id: str) -> str:
    session = st.session_state["chat_sessions"].get(session_id, {})
    title = str(session.get("title", session_id))
    updated_at = str(session.get("updated_at", ""))
    if "T" in updated_at:
        short_ts = updated_at.split("T", 1)[0]
        return f"{title} · {short_ts}"
    return title


def _touch_active_session() -> None:
    session = _active_session()
    session["updated_at"] = _utc_now_iso()


def _pending_request() -> Dict[str, Any] | None:
    pending = st.session_state.get("chat_pending_request")
    if not isinstance(pending, dict):
        return None
    return pending


def _resolve_back_page() -> str:
    """Return the preferred setup page based on current workflow context."""
    if st.session_state.get("upload_placeholder_result"):
        return "upload"
    return "preprocess"


def _init_chat_state(case_id: str) -> None:
    """Initialize session state for chat page."""
    if "chat_sessions" not in st.session_state or st.session_state.get("_chat_case") != case_id:
        st.session_state["chat_sessions"] = {}
        default_session_id = _create_chat_session()
        st.session_state["chat_active_session_id"] = default_session_id
        st.session_state["chat_pending_request"] = None
        st.session_state["_chat_case"] = case_id
        return

    sessions = st.session_state.get("chat_sessions")
    if not isinstance(sessions, dict) or not sessions:
        st.session_state["chat_sessions"] = {}
        default_session_id = _create_chat_session()
        st.session_state["chat_active_session_id"] = default_session_id

    if _active_session_id() not in st.session_state["chat_sessions"]:
        st.session_state["chat_active_session_id"] = next(iter(st.session_state["chat_sessions"]))

    pending = _pending_request()
    if pending and str(pending.get("case_id")) != case_id:
        st.session_state["chat_pending_request"] = None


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
            "<div style='font-size:1.5rem;font-weight:700;line-height:1.2;margin:0.3rem 0 0.35rem 0;color:#1a1a2e;'>"
            "Case Viewer</div>",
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
            f"<div style='font-size:1.6rem;font-weight:700;line-height:1.2;margin:0 0 0.25rem 0;color:#1a1a2e;'>"
            f"Diagnosis Chat &mdash; <span style='color:#4285f4'>{case_id}</span></div>",
            unsafe_allow_html=True,
        )

        _render_session_controls()

        # ---- Chat Messages Display ----
        chat_container = st.container(height=560)
        session = _active_session()
        pending = _pending_request()
        pending_for_active = bool(pending and pending.get("session_id") == _active_session_id())
        with chat_container:
            messages = session.get("messages", [])
            if not messages:
                st.markdown(
                    "<div style='text-align:center;padding:2rem 1rem;color:#888;font-size:0.95rem;'>"
                    "Select a quick question below or type your own to begin analysis."
                    "</div>",
                    unsafe_allow_html=True,
                )

            for msg in messages:
                role = msg["role"]
                avatar = ASSISTANT_AVATAR if role == "assistant" else None
                with st.chat_message(role, avatar=avatar):
                    st.markdown(msg["content"])

                    if role == "assistant":
                        _render_message_images(case_id, msg.get("images", []))

            if pending_for_active:
                with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
                    st.markdown("Analyzing...")

        # ---- Quick Questions ----
        _render_quick_questions(case_id=case_id, disabled=pending_for_active)

        # Free-form input
        user_input = st.chat_input("Ask about this case...", key="chat_input", disabled=pending_for_active)
        if user_input:
            _queue_message(case_id, user_input)

        pending = _pending_request()
        if pending:
            _process_pending_message(case_id, pending)


def _render_session_controls() -> None:
    controls_col, new_col = st.columns([3, 1], gap="small")
    with controls_col:
        session_ids = _sorted_session_ids()
        active_id = _active_session_id()
        if active_id not in session_ids and session_ids:
            active_id = session_ids[0]
            st.session_state["chat_active_session_id"] = active_id
        selected_id = st.selectbox(
            "Conversation History",
            options=session_ids,
            index=session_ids.index(active_id) if active_id in session_ids else 0,
            format_func=_session_label,
        )
        if selected_id != _active_session_id():
            st.session_state["chat_active_session_id"] = selected_id
            st.rerun()

    with new_col:
        st.markdown("<div style='height:1.9rem'></div>", unsafe_allow_html=True)
        if st.button("New Chat", use_container_width=True, type="secondary"):
            new_id = _create_chat_session()
            st.session_state["chat_active_session_id"] = new_id
            st.session_state["chat_pending_request"] = None
            st.rerun()


def _render_message_images(case_id: str, images: list) -> None:
    """Render images attached to an assistant message."""
    if not isinstance(images, list) or not images:
        return
    # Filter to only overlay images for display, fall back to all if no overlays
    overlay_imgs = [i for i in images if isinstance(i, dict) and i.get("variant") == "overlay"]
    raw_imgs = [i for i in images if isinstance(i, dict) and i.get("variant") == "raw"]
    display_imgs = overlay_imgs if overlay_imgs else raw_imgs if raw_imgs else images
    num = min(len(display_imgs), 6)
    if num == 0:
        return
    cols_per_row = min(num, 3)
    for row_start in range(0, num, cols_per_row):
        row_items = display_imgs[row_start:row_start + cols_per_row]
        img_cols = st.columns(len(row_items))
        for j, item in enumerate(row_items):
            if not isinstance(item, dict):
                continue
            artifact_id = _normalize_artifact_id(case_id, item.get("artifact_id"))
            if not artifact_id or not artifact_id.endswith(".png"):
                continue
            try:
                image_bytes = api_client.artifact_bytes(case_id, artifact_id)
                caption = str(item.get("caption") or "").strip() or None
                with img_cols[j]:
                    st.image(image_bytes, use_container_width=True, caption=caption)
            except Exception:
                pass


def _render_quick_questions(case_id: str, disabled: bool) -> None:
    st.markdown(
        "<div style='font-size:0.85rem;font-weight:600;color:#555;margin:0.5rem 0 0.3rem 0;'>"
        "Quick Questions</div>",
        unsafe_allow_html=True,
    )
    cols_per_row = 4
    for i in range(0, len(QUICK_QUESTIONS), cols_per_row):
        row = QUICK_QUESTIONS[i:i + cols_per_row]
        cols = st.columns(len(row))
        for j, q in enumerate(row):
            label = q["label"]
            if cols[j].button(
                label,
                key=f"quick_q_{i}_{j}",
                use_container_width=True,
                disabled=disabled,
                help=q["text"],
            ):
                _queue_message(case_id, q["text"])


def _queue_message(case_id: str, question: str) -> None:
    text = str(question or "").strip()
    if not text:
        return
    session = _active_session()
    session_messages = session.setdefault("messages", [])
    session_messages.append({"role": "user", "content": text})
    _touch_active_session()
    st.session_state["chat_pending_request"] = {
        "case_id": case_id,
        "session_id": _active_session_id(),
        "question": text,
    }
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


def _process_pending_message(case_id: str, pending: Dict[str, Any]) -> None:
    pending_case_id = str(pending.get("case_id", ""))
    pending_session_id = str(pending.get("session_id", ""))
    question = str(pending.get("question", "")).strip()
    if pending_case_id != case_id or not question:
        st.session_state["chat_pending_request"] = None
        return

    sessions: Dict[str, Dict[str, Any]] = st.session_state["chat_sessions"]
    session = sessions.get(pending_session_id)
    if not session:
        st.session_state["chat_pending_request"] = None
        return

    history = []
    for msg in session.get("history", []):
        history.append({"role": msg["role"], "content": msg["content"]})

    try:
        response = api_client.chat_turn(
            case_id=case_id,
            question=question,
            history=history,
            debug=False,
        )

        answer = str(response.get("answer", "No response."))
        images = response.get("images", [])
        session.setdefault("messages", []).append(
            {
                "role": "assistant",
                "content": answer,
                "images": images if isinstance(images, list) else [],
            }
        )
        session.setdefault("history", []).append({"role": "user", "content": question})
        session.setdefault("history", []).append({"role": "assistant", "content": answer})
        session["updated_at"] = _utc_now_iso()

    except Exception as exc:
        session.setdefault("messages", []).append(
            {
                "role": "assistant",
                "content": f"Request failed: {exc}",
            }
        )
        session.setdefault("history", []).append({"role": "user", "content": question})
        session["updated_at"] = _utc_now_iso()
    finally:
        st.session_state["chat_pending_request"] = None

    st.rerun()
