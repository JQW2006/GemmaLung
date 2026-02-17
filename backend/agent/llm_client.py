from __future__ import annotations

from typing import Dict, List

import httpx


class LLMClient:
    def __init__(self, base_url: str, model: str, timeout_sec: float = 120.0) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._timeout_sec = timeout_sec

    def chat_completion(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.1,
        max_tokens: int = 1024,
        strict_json: bool = True,
    ) -> str:
        url = f"{self._base_url}/v1/chat/completions"
        payload = {
            "model": self._model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if strict_json:
            payload["response_format"] = {"type": "json_object"}
        with httpx.Client(timeout=self._timeout_sec) as client:
            resp = client.post(url, json=payload)
            if resp.status_code >= 300 and strict_json:
                payload.pop("response_format", None)
                resp = client.post(url, json=payload)
        if resp.status_code >= 300:
            raise RuntimeError(f"llm api failed: status={resp.status_code}, body={resp.text[:500]}")

        data = resp.json()
        choices = data.get("choices", [])
        if not choices:
            raise RuntimeError("llm api returned empty choices")
        content = choices[0].get("message", {}).get("content")
        if not isinstance(content, str):
            raise RuntimeError("llm api returned invalid message content")
        return content
