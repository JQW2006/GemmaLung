"""GemmaLung — Streamlit Frontend Entry Point.

Usage:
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
    page_icon="GL",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---- Custom CSS ----
st.markdown(
    """
    <style>
    /* Layout */
    .block-container { padding-top: 3.2rem; padding-bottom: 1rem; }
    [data-testid="stSidebar"] > div:first-child { padding-top: 1rem; }
    [data-testid="stSidebarNav"] { display: none; }
    [data-testid="stVerticalBlock"] > div { max-height: none; }

    /* Chat message styling */
    [data-testid="stChatMessage"] {
        border-radius: 8px;
        padding: 0.6rem 0.8rem;
        margin-bottom: 0.3rem;
    }
    [data-testid="stChatMessage"] p {
        font-size: 0.92rem;
        line-height: 1.55;
    }
    [data-testid="stChatMessage"] li {
        font-size: 0.92rem;
        line-height: 1.55;
    }
    [data-testid="stChatMessage"] h2 {
        font-size: 1.1rem;
        margin-top: 0.6rem;
        margin-bottom: 0.3rem;
    }
    [data-testid="stChatMessage"] h3 {
        font-size: 1.0rem;
        margin-top: 0.5rem;
        margin-bottom: 0.2rem;
    }

    /* Quick question buttons */
    div[data-testid="stHorizontalBlock"] button[kind="secondary"] {
        font-size: 0.8rem;
        padding: 0.35rem 0.5rem;
        border-radius: 6px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---- Sidebar Navigation ----
current = current_page()
with st.sidebar:
    st.title("GemmaLung")
    st.caption("AI-Powered Lung CT Analysis")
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
