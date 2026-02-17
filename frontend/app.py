"""GemmaLung V1 — Streamlit Frontend Entry Point.

Usage:
    cd /staff/jiaqiwei/DCLD/GemmaLung
    streamlit run frontend/app.py --server.port 8501
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# Ensure `frontend.*` absolute imports work when launching via:
# streamlit run frontend/app.py
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from frontend.navigation import current_page, nav_items, set_page

st.set_page_config(
    page_title="GemmaLung — Lung Diagnosis Assistant",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---- Custom CSS ----
st.markdown(
    """
    <style>
    /* Keep enough top spacing to avoid heading clipping */
    .block-container { padding-top: 2.4rem; padding-bottom: 1rem; }
    /* Sidebar styling */
    [data-testid="stSidebar"] > div:first-child { padding-top: 1rem; }
    /* Hide Streamlit auto-multipage nav; we use custom sidebar nav below */
    [data-testid="stSidebarNav"] { display: none; }
    /* Chat container scrollable */
    [data-testid="stVerticalBlock"] > div { max-height: none; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---- Sidebar Navigation ----
current = current_page()
with st.sidebar:
    st.title("GemmaLung")
    st.caption("V1 — Lung Diagnosis Assistant")
    st.divider()

    st.caption("Navigation")
    for page_id, label in nav_items():
        btn_type = "primary" if current == page_id else "secondary"
        if st.button(label, key=f"nav_btn_{page_id}", type=btn_type, use_container_width=True):
            set_page(page_id)
            st.rerun()

    st.divider()

    # Show current case in sidebar
    current_case = st.session_state.get("chat_case_id") or st.session_state.get("selected_case_id")
    if current_case:
        st.markdown(f"**Active Case:** `{current_case}`")
    else:
        st.caption("No case selected")

    st.divider()
    st.caption("Powered by LLM Agent · FastAPI · Streamlit")
    st.caption("Research use only — not for clinical diagnosis")

# ---- Page Routing ----
if current == "chat":
    from frontend.pages.diagnosis_chat import show as show_chat
    show_chat()
elif current == "upload":
    from frontend.pages.upload_preprocess import show as show_upload
    show_upload()
else:
    from frontend.pages.case_setup import show as show_setup
    show_setup()
