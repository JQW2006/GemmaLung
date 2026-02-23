from __future__ import annotations

from typing import Any, Dict, List

import httpx


class LLMClient:
    def __init__(self, base_url: str, model: str, timeout_sec: float = 120.0) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._timeout_sec = timeout_sec

    def chat_completion(
        self,
        messages: List[Dict[str, Any]],
        temperature: float = 0.1,
        max_tokens: int = 1024,
        strict_json: bool = True,
    ) -> str:
        response = self.chat_completion_response(
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            strict_json=strict_json,
            tools=None,
        )
        return str(response.get("content") or "")

    def chat_completion_response(
        self,
        messages: List[Dict[str, Any]],
        temperature: float = 0.1,
        max_tokens: int = 1024,
        strict_json: bool = False,
        tools: List[Dict[str, Any]] | None = None,
        tool_choice: str = "auto",
        allow_no_tools_retry: bool = False,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if strict_json:
            payload["response_format"] = {"type": "json_object"}
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = tool_choice

        data = self._post_chat(payload=payload, allow_retry_without_tools=bool(tools) and bool(allow_no_tools_retry))
        choices = data.get("choices", [])
        if not choices:
            raise RuntimeError("llm api returned empty choices")
        message = choices[0].get("message", {}) or {}
        content = self._content_to_text(message.get("content"))
        tool_calls = self._parse_tool_calls(message.get("tool_calls"))
        return {
            "role": str(message.get("role") or "assistant"),
            "content": content,
            "tool_calls": tool_calls,
            "raw": data,
        }

    def _looks_like_unknown_model(self, body: str) -> bool:
        text = str(body or "").lower()
        return ("does not exist" in text) or ("not found" in text and "model" in text)

    def _discover_model_id(self, client: httpx.Client) -> str | None:
        try:
            resp = client.get(f"{self._base_url}/v1/models")
        except Exception:  # noqa: BLE001
            return None
        if resp.status_code >= 300:
            return None
        data = resp.json()
        models = data.get("data", [])
        if not isinstance(models, list) or not models:
            return None
        first = models[0]
        if not isinstance(first, dict):
            return None
        model_id = first.get("id")
        if isinstance(model_id, str) and model_id.strip():
            return model_id.strip()
        return None

    def _content_to_text(self, content: Any) -> str:
        if isinstance(content, str):
            return content
        if content is None:
            return ""
        if isinstance(content, list):
            chunks: List[str] = []
            for part in content:
                if isinstance(part, dict):
                    text = part.get("text")
                    if isinstance(text, str) and text.strip():
                        chunks.append(text.strip())
            if chunks:
                return "\n".join(chunks)
            return ""
        return ""

    def _parse_tool_calls(self, tool_calls: Any) -> List[Dict[str, Any]]:
        if not isinstance(tool_calls, list):
            return []
        parsed: List[Dict[str, Any]] = []
        for item in tool_calls:
            if not isinstance(item, dict):
                continue
            fn = item.get("function")
            if not isinstance(fn, dict):
                continue
            name = fn.get("name")
            args = fn.get("arguments")
            if not isinstance(name, str) or not name.strip():
                continue
            parsed.append(
                {
                    "id": str(item.get("id") or ""),
                    "name": name.strip(),
                    "arguments": str(args or "{}"),
                }
            )
        return parsed

    def _post_chat(self, payload: Dict[str, Any], allow_retry_without_tools: bool) -> Dict[str, Any]:
        url = f"{self._base_url}/v1/chat/completions"
        with httpx.Client(timeout=self._timeout_sec) as client:
            resp = client.post(url, json=payload)
            if resp.status_code >= 300 and payload.get("response_format"):
                payload_no_json = dict(payload)
                payload_no_json.pop("response_format", None)
                resp = client.post(url, json=payload_no_json)
                if resp.status_code < 300:
                    payload = payload_no_json
            if resp.status_code >= 300 and allow_retry_without_tools and payload.get("tools"):
                payload_no_tools = dict(payload)
                payload_no_tools.pop("tools", None)
                payload_no_tools.pop("tool_choice", None)
                resp = client.post(url, json=payload_no_tools)
                if resp.status_code < 300:
                    payload = payload_no_tools
            if resp.status_code == 404 and self._looks_like_unknown_model(resp.text):
                discovered = self._discover_model_id(client)
                if discovered and discovered != payload["model"]:
                    payload["model"] = discovered
                    resp = client.post(url, json=payload)
                    if resp.status_code < 300:
                        self._model = discovered
        if resp.status_code >= 300:
            raise RuntimeError(f"llm api failed: status={resp.status_code}, body={resp.text[:500]}")
        return resp.json()
