"""Centralized navigation helpers for Streamlit frontend."""
from __future__ import annotations

import streamlit as st

PAGE_LABEL_MAP = {
    "upload": "Upload & Preprocess",
    "preprocess": "Case Setup",
    "chat": "Diagnosis Chat",
}
LABEL_PAGE_MAP = {v: k for k, v in PAGE_LABEL_MAP.items()}
DEFAULT_PAGE = "upload"


def nav_items() -> list[tuple[str, str]]:
    return [
        ("upload", PAGE_LABEL_MAP["upload"]),
        ("preprocess", PAGE_LABEL_MAP["preprocess"]),
        ("chat", PAGE_LABEL_MAP["chat"]),
    ]


def normalize_page(page: str | None) -> str:
    value = str(page or DEFAULT_PAGE)
    return value if value in PAGE_LABEL_MAP else DEFAULT_PAGE


def current_page() -> str:
    page = normalize_page(st.session_state.get("page"))
    st.session_state["page"] = page
    return page


def set_page(page: str) -> None:
    st.session_state["page"] = normalize_page(page)


def page_to_label(page: str) -> str:
    return PAGE_LABEL_MAP.get(normalize_page(page), PAGE_LABEL_MAP[DEFAULT_PAGE])


def label_to_page(label: str) -> str:
    return LABEL_PAGE_MAP.get(str(label), DEFAULT_PAGE)
