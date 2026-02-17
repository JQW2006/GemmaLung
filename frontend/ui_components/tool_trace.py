"""Tool trace collapsible display component."""
from __future__ import annotations

import json
from typing import Any, Dict, List

import streamlit as st


def render_tool_traces(traces: List[Dict[str, Any]], default_expanded: bool = False) -> None:
    """Render tool call traces in a collapsible expander."""
    if not traces:
        return

    with st.expander(f"🔧 Tool Traces ({len(traces)} calls)", expanded=default_expanded):
        for trace in traces:
            step = trace.get("step", "?")
            tool_name = trace.get("tool_name", "unknown")
            success = trace.get("success", False)
            icon = "✅" if success else "❌"
            text = trace.get("text", "")
            args = trace.get("arguments", {})
            artifacts = trace.get("artifacts", [])
            error = trace.get("error")

            st.markdown(f"**{icon} Step {step}: `{tool_name}`**")
            if args:
                st.code(json.dumps(args, indent=2, ensure_ascii=False), language="json")
            if text:
                st.caption(text)
            if artifacts:
                st.caption(f"Artifacts: {len(artifacts)} file(s)")
            if error:
                st.error(f"Error: {error.get('message', str(error))}")
            st.divider()
