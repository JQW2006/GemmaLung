from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Any

from vllm.entrypoints.openai.protocol import (
    ChatCompletionRequest,
    DeltaMessage,
    ExtractedToolCallInformation,
    FunctionCall,
    ToolCall,
)
from vllm.tool_parsers import ToolParser, ToolParserManager


def _try_json_loads(text: str) -> Any | None:
    try:
        return json.loads(text)
    except Exception:  # noqa: BLE001
        return None


def _strip_fences(text: str) -> list[str]:
    raw = str(text or "").strip()
    if not raw:
        return []
    candidates = [raw]
    blocks = re.findall(r"```(?:json)?\s*(.*?)```", raw, flags=re.IGNORECASE | re.DOTALL)
    candidates.extend(blocks)
    out: list[str] = []
    for item in candidates:
        token = str(item or "").strip()
        if not token:
            continue
        if token.lower().startswith("json"):
            token = token[4:].strip()
        out.append(token)
    return out


def _normalize_calls(payload: Any) -> list[ToolCall]:
    if isinstance(payload, dict) and isinstance(payload.get("tool_calls"), list):
        source = payload.get("tool_calls", [])
    elif isinstance(payload, list):
        source = payload
    elif isinstance(payload, dict) and (payload.get("name") or payload.get("tool")):
        source = [payload]
    else:
        return []

    calls: list[ToolCall] = []
    for item in source:
        if not isinstance(item, dict):
            continue
        fn_obj = item.get("function")
        if isinstance(fn_obj, dict):
            name = fn_obj.get("name")
            arguments = fn_obj.get("arguments", {})
        else:
            name = item.get("name") or item.get("tool")
            arguments = item.get("arguments", {})
        if not isinstance(name, str) or not name.strip():
            continue
        if isinstance(arguments, str):
            try:
                json.loads(arguments)
                arguments_json = arguments
            except Exception:  # noqa: BLE001
                arguments_json = json.dumps({"value": arguments}, ensure_ascii=False)
        else:
            arguments_json = json.dumps(arguments if isinstance(arguments, dict) else {}, ensure_ascii=False)
        calls.append(
            ToolCall(
                type="function",
                function=FunctionCall(name=name.strip(), arguments=arguments_json),
            )
        )
    return calls


@ToolParserManager.register_module(["medgemma_json"], force=True)
class MedGemmaJsonToolParser(ToolParser):
    """
    Robust parser for MedGemma outputs that encode tool calls as JSON text.

    Supported forms:
    1) {"tool_calls":[{"name":"get_slice","arguments":{"plane":"axial","index":100}}]}
    2) [{"name":"get_slice","arguments":{"plane":"axial","index":100}}]
    3) {"name":"get_slice","arguments":{...}}
    """

    def adjust_request(self, request: ChatCompletionRequest) -> ChatCompletionRequest:
        request = super().adjust_request(request)
        if request.tools and request.tool_choice != "none":
            request.skip_special_tokens = False
        return request

    def extract_tool_calls(
        self,
        model_output: str,
        request: ChatCompletionRequest,
    ) -> ExtractedToolCallInformation:
        _ = request
        for candidate in _strip_fences(model_output):
            payload = _try_json_loads(candidate)
            if payload is None:
                start_obj = candidate.find("{")
                end_obj = candidate.rfind("}")
                if 0 <= start_obj < end_obj:
                    payload = _try_json_loads(candidate[start_obj : end_obj + 1])
                if payload is None:
                    start_arr = candidate.find("[")
                    end_arr = candidate.rfind("]")
                    if 0 <= start_arr < end_arr:
                        payload = _try_json_loads(candidate[start_arr : end_arr + 1])
            if payload is None:
                continue
            tool_calls = _normalize_calls(payload)
            if tool_calls:
                return ExtractedToolCallInformation(
                    tools_called=True,
                    tool_calls=tool_calls,
                    content=None,
                )
        return ExtractedToolCallInformation(
            tools_called=False,
            tool_calls=[],
            content=model_output,
        )

    def extract_tool_calls_streaming(
        self,
        previous_text: str,
        current_text: str,
        delta_text: str,
        previous_token_ids: Sequence[int],
        current_token_ids: Sequence[int],
        delta_token_ids: Sequence[int],
        request: ChatCompletionRequest,
    ) -> DeltaMessage | None:
        _ = previous_text, current_text, previous_token_ids, current_token_ids, delta_token_ids, request
        if delta_text:
            return DeltaMessage(content=delta_text)
        return None
