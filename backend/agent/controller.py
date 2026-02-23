from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple

from backend.agent.llm_client import LLMClient
from backend.agent.response_postprocessor import ResponsePostprocessor
from backend.agent.tool_executor import ToolExecutor
from backend.agent.tool_registry import ToolRegistry
from backend.schemas.agent import ChatImage, ChatMessage, ChatTurnResponse, ToolTrace
from backend.services.evidence_tool_service import EvidenceToolService

SYSTEM_PROMPT = """\
You are GemmaLung, an AI-powered lung CT analysis assistant built on Google MedGemma. \
You help radiologists and clinicians rapidly explore, visualize, and interpret \
pulmonary CT scans — like an intelligent, conversational ITK-SNAP.

## Available Tools
You have tools to retrieve CT data, quantitative metrics, and lesion analysis. \
The patient's CT has pre-computed segmentation masks for these structures:
- **lung**: overall lung parenchyma
- **cyst**: cystic lesions
- **lung_nodules**: solid/sub-solid pulmonary nodules
- **airway**: tracheobronchial tree
- **lung_vessels**: pulmonary vasculature
- **pleural_effusion**: pleural fluid collections

## Overlay Color Legend (CRITICAL — memorize this)
In overlay images, colored regions represent segmented structures:
- **RED** = cyst
- **YELLOW** = lung_nodules
- **CYAN** = airway
- **PURPLE** = lung_vessels
- **TEAL** = pleural_effusion
- **GREEN** = lung
When analyzing overlay images, ONLY describe what the colored regions show. \
Match the color to the correct structure name above. \
These are chest CT images — all visible structures are thoracic.

## Workflow Guidelines
1. **Specific slice + lesion analysis**: Call get_slice(view_mode='overlay', \
overlay_targets=[target], plane=..., index=...), then describe the colored regions.
2. **Patient overview**: Call get_case_overview(), then synthesize a clinical summary \
with preliminary impressions and alerts based on the quantitative data.
3. **Comprehensive lesion analysis**: Call get_max_burden_slices(target=...) to find \
the most affected slice for each plane. The system will automatically retrieve \
overlay images for each plane. Then analyze all views together.
4. **Risk assessment**: Call get_case_overview() first, then optionally retrieve \
key images for the most concerning findings, then provide recommendations.
5. **Left-right comparison / laterality**: Call get_laterality(target=..., metric='burden') \
to get quantitative left-right comparison.
6. **Individual lesion characterization**: Call get_lesion_instances(target=..., top_k=N) \
to get volume, centroid, and bounding box of the N largest lesions.
7. **Multi-target overlay**: Call get_slice(view_mode='overlay', \
overlay_targets=['cyst','lung_nodules','pleural_effusion'], ...) to show multiple \
lesion types on one slice simultaneously.

## Tool Call Format
Use function-calling if available. Otherwise return JSON:
{"tool_calls":[{"name":"tool_name","arguments":{...}}]}

## Response Rules
- Provide clinically relevant observations, not definitive diagnoses.
- Be structured: use markdown headers (##) and bullet points.
- If evidence is insufficient, say what is missing.
- Match the user's language (English or Chinese).
- Do NOT output planning steps or chain-of-thought — only the final clinical answer.
"""


class AgentController:
    def __init__(
        self,
        llm_client: LLMClient,
        tool_registry: ToolRegistry,
        evidence_service: EvidenceToolService,
        default_max_steps: int = 8,
    ) -> None:
        self._client = llm_client
        self._registry = tool_registry
        self._evidence = evidence_service
        self._tool_executor = ToolExecutor(tool_registry=tool_registry)
        self._postprocessor = ResponsePostprocessor()
        self._default_max_steps = max(1, int(default_max_steps))

    def run_turn(
        self,
        case_id: str,
        question: str,
        history: List[ChatMessage] | None = None,
        max_steps: int | None = None,
        debug: bool = False,
    ) -> ChatTurnResponse:
        step_limit = min(max(1, int(max_steps or self._default_max_steps)), 12)
        tool_traces: List[ToolTrace] = []
        output_images: List[ChatImage] = []
        safety_flags: List[str] = []
        raw_model_response: Optional[str] = None
        final_answer = ""

        messages = self._build_messages(question=question, history=history or [], case_id=case_id)
        tools = self._registry.tool_definitions()

        images_ready = False
        for step in range(1, step_limit + 1):
            use_tools = tools if not images_ready else None
            model_response = self._client.chat_completion_response(
                messages=messages,
                temperature=0.3,
                max_tokens=1024,
                strict_json=False,
                tools=use_tools,
                tool_choice="auto" if use_tools else "none",
                allow_no_tools_retry=False,
            )
            raw_model_response = json.dumps(model_response.get("raw", {}), ensure_ascii=False)
            raw_content = str(model_response.get("content") or "")
            tool_calls = list(model_response.get("tool_calls") or [])
            if not tool_calls and not images_ready:
                tool_calls = self._parse_tool_calls_from_text(raw_content)
            assistant_text = self._clean_answer_text(raw_content)

            if tool_calls and not images_ready:
                safety_flags.append("tool_call_used")
                messages.append(self._assistant_tool_call_message(tool_calls=tool_calls))
                new_images, tool_failed = self._execute_tool_calls(
                    case_id=case_id,
                    step=step,
                    tool_calls=tool_calls,
                    messages=messages,
                    traces=tool_traces,
                )
                if tool_failed:
                    safety_flags.append("tool_error_seen")
                output_images.extend(new_images)

                # Auto-chain: get_max_burden_slices → get_slice for each plane
                chained = self._auto_chain_slice_calls(
                    case_id=case_id, step=step, tool_calls=tool_calls,
                    traces=tool_traces, messages=messages,
                )
                if chained:
                    output_images.extend(chained)

                # If we collected overlay images, mark ready so next step forces analysis
                if output_images and any(img.variant == "overlay" for img in output_images):
                    if not images_ready:
                        images_ready = True
                        self._amend_last_msg_with_analysis_request(messages)
                continue

            # If model generated text without using tools on step 1, nudge it to use tools
            if not tool_calls and not images_ready and step == 1 and not tool_traces:
                messages.append({"role": "assistant", "content": assistant_text or "I will gather evidence first."})
                nudge = "You MUST use tools to gather evidence before answering. Call the appropriate tool now."
                q_lower = question.lower()
                if any(kw in q_lower for kw in ["comprehensive", "across all", "multi-view", "all views"]):
                    nudge += " For comprehensive multi-view analysis, start with get_max_burden_slices."
                messages.append({"role": "user", "content": nudge})
                continue

            if assistant_text:
                final_answer = assistant_text
                safety_flags.append("llm_answer_used")
                break

        if not final_answer:
            if output_images:
                final_answer = "Evidence images have been retrieved and are displayed above."
            else:
                final_answer = (
                    "I was unable to produce a complete analysis in this turn. "
                    "Please try a more specific question, such as specifying a lesion type, plane, and slice index."
                )
            safety_flags.append("fallback_answer_used")
            if len(tool_traces) >= step_limit:
                safety_flags.append("max_steps_reached")

        final_answer = self._postprocessor.finalize(
            question=question,
            answer=final_answer,
            tool_traces=tool_traces,
        )

        return ChatTurnResponse(
            case_id=case_id,
            answer=final_answer,
            images=self._dedup_images(output_images),
            response_mode="free_chat",
            grounding_status=self._grounding_status(tool_traces=tool_traces),
            safety_flags=self._dedup_flags(safety_flags),
            tool_traces=tool_traces if debug else [],
            raw_model_response=raw_model_response if debug else None,
        )

    # ---- Message construction ----

    def _build_messages(self, question: str, history: List[ChatMessage], case_id: str = "") -> List[Dict[str, Any]]:
        system = SYSTEM_PROMPT
        if case_id:
            system += (
                f"\n\n## Current Session\n"
                f"A patient case ({case_id}) is already loaded and ready. "
                f"You can call any tool immediately — no additional data upload is needed. "
                f"Always use tools to gather evidence before answering."
            )
        messages: List[Dict[str, Any]] = [{"role": "system", "content": system}]
        for item in history:
            role = str(item.role)
            content = str(item.content or "").strip()
            if role not in {"user", "assistant"} or not content:
                continue
            messages.append({"role": role, "content": content})
        messages.append({"role": "user", "content": str(question or "")})
        return messages

    def _assistant_tool_call_message(self, tool_calls: List[Dict[str, Any]]) -> Dict[str, Any]:
        normalized_calls: List[Dict[str, Any]] = []
        for idx, item in enumerate(tool_calls):
            if not isinstance(item, dict):
                continue
            name = str(item.get("name") or "").strip()
            if not name:
                continue
            arguments = str(item.get("arguments") or "{}")
            call_id = str(item.get("id") or f"call_{idx+1}")
            normalized_calls.append(
                {
                    "id": call_id,
                    "name": name,
                    "arguments": self._safe_json_loads(arguments),
                }
            )
        return {
            "role": "assistant",
            "content": json.dumps({"action": "tool_calls", "tool_calls": normalized_calls}, ensure_ascii=False),
        }

    # ---- Auto-chain helpers ----

    def _auto_chain_slice_calls(
        self,
        case_id: str,
        step: int,
        tool_calls: List[Dict[str, Any]],
        traces: List[ToolTrace],
        messages: List[Dict[str, Any]],
    ) -> List[ChatImage]:
        """After get_max_burden_slices, automatically call get_slice for each plane."""
        chained_images: List[ChatImage] = []
        for tc in tool_calls:
            if str(tc.get("name", "")).strip() != "get_max_burden_slices":
                continue
            matching_traces = [t for t in traces if t.tool_name == "get_max_burden_slices" and t.success and t.data]
            if not matching_traces:
                continue
            data = matching_traces[-1].data
            max_by_plane = data.get("max_slice_by_plane", {})
            effective = data.get("effective_targets", [])
            if not max_by_plane or not effective:
                continue
            slice_calls = []
            for plane, idx in max_by_plane.items():
                slice_calls.append({
                    "name": "get_slice",
                    "arguments": json.dumps({
                        "plane": plane,
                        "index": idx,
                        "view_mode": "overlay",
                        "overlay_targets": effective,
                    }),
                })
            if not slice_calls:
                continue
            messages.append(self._assistant_tool_call_message(tool_calls=slice_calls))
            new_imgs, _ = self._execute_tool_calls(
                case_id=case_id,
                step=step + 100,
                tool_calls=slice_calls,
                messages=messages,
                traces=traces,
            )
            chained_images.extend(new_imgs)
        return chained_images

    def _amend_last_msg_with_analysis_request(self, messages: List[Dict[str, Any]]) -> None:
        """Append analysis instruction to the last tool-result message."""
        if not messages or messages[-1].get("role") != "user":
            return
        suffix = (
            "\n\nAll evidence images have been collected. "
            "Now provide your clinical analysis. "
            "Use structured markdown with headers (##) and bullet points."
        )
        last_content = messages[-1]["content"]
        if isinstance(last_content, str):
            messages[-1]["content"] = last_content + suffix
        elif isinstance(last_content, list):
            for part in last_content:
                if isinstance(part, dict) and part.get("type") == "text":
                    part["text"] = part["text"] + suffix
                    break

    # ---- Tool execution ----

    def _execute_tool_calls(
        self,
        case_id: str,
        step: int,
        tool_calls: List[Dict[str, Any]],
        messages: List[Dict[str, Any]],
        traces: List[ToolTrace],
    ) -> Tuple[List[ChatImage], bool]:
        new_images: List[ChatImage] = []
        any_failure = False
        payloads: List[Dict[str, Any]] = []
        for idx, item in enumerate(tool_calls, start=1):
            name = str(item.get("name") or "").strip()
            if not name:
                continue
            args = self._safe_json_loads(item.get("arguments"))
            trace, payload = self._tool_executor.run_tool(
                case_id=case_id,
                step=step * 10 + idx,
                tool_name=name,
                arguments=args,
            )
            traces.append(trace)
            if not trace.success:
                any_failure = True
            payloads.append(payload)
            new_images.extend(self._images_from_trace(trace=trace))
        self._append_tool_result_message(case_id=case_id, messages=messages, payloads=payloads, images=new_images)
        return self._dedup_images(new_images), any_failure

    def _append_tool_result_message(
        self,
        case_id: str,
        messages: List[Dict[str, Any]],
        payloads: List[Dict[str, Any]],
        images: List[ChatImage],
        request_analysis: bool = False,
    ) -> None:
        if not payloads:
            messages.append({"role": "user", "content": "TOOL_RESULT_JSON:\n[]"})
            return
        text_blob = "TOOL_RESULT_JSON:\n" + json.dumps(payloads, ensure_ascii=False)
        analysis_suffix = ""
        if request_analysis:
            overlay_captions = [img.caption for img in images if img.variant == "overlay"]
            analysis_suffix = (
                "\n\nAll evidence has been collected. "
                "Now provide your clinical analysis based on the images and data above. "
                "Use structured markdown with headers (##) and bullet points."
            )
        payload_images = self._vision_payload_images(case_id=case_id, images=images, max_images=6)
        if not payload_images:
            messages.append({"role": "user", "content": text_blob + analysis_suffix})
            return
        color_hint = self._overlay_color_hint(images)
        content: List[Dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    text_blob
                    + "\n\nTool image evidence is attached below. Review these images directly."
                    + (f"\n{color_hint}" if color_hint else "")
                    + analysis_suffix
                ),
            }
        ]
        content.extend(payload_images)
        messages.append({"role": "user", "content": content})

    # ---- Image extraction from tool traces ----

    def _images_from_trace(self, trace: ToolTrace) -> List[ChatImage]:
        if not trace.success:
            return []
        data = trace.data or {}
        images: List[ChatImage] = []
        if trace.tool_name == "get_slice":
            plane = self._to_str(data.get("plane"))
            index = self._to_int(data.get("index"))
            view_mode = self._to_str(data.get("view_mode")) or "raw"
            target = None
            overlay_targets = data.get("overlay_targets")
            if isinstance(overlay_targets, list) and overlay_targets:
                target = self._to_str(overlay_targets[0])
            artifact_id = self._artifact_from_data(data, "artifact_id")
            raw_artifact_id = self._artifact_from_data(data, "raw_artifact_id")
            if view_mode == "overlay":
                if raw_artifact_id:
                    images.append(ChatImage(
                        artifact_id=raw_artifact_id, plane=plane, index=index,
                        target=target, variant="raw",
                        caption=self._caption(plane, index, target, "raw"),
                    ))
                if artifact_id:
                    images.append(ChatImage(
                        artifact_id=artifact_id, plane=plane, index=index,
                        target=target, variant="overlay",
                        caption=self._caption(plane, index, target, "overlay"),
                    ))
            elif artifact_id:
                images.append(ChatImage(
                    artifact_id=artifact_id, plane=plane, index=index,
                    target=target, variant="raw",
                    caption=self._caption(plane, index, target, "raw"),
                ))
        else:
            for artifact_path in (trace.artifacts or []):
                token = self._to_str(artifact_path)
                if token and token.endswith(".png") and token != "[redacted_path]":
                    images.append(ChatImage(
                        artifact_id=token, variant="overlay",
                        caption=f"{trace.tool_name} evidence",
                    ))
        return images

    def _overlay_color_hint(self, images: List[ChatImage]) -> str:
        overlay_targets = set()
        for img in images:
            if img.variant == "overlay" and img.target:
                overlay_targets.add(img.target)
        if not overlay_targets:
            return ""
        color_map = {
            "cyst": "RED",
            "lung_nodules": "YELLOW",
            "airway": "CYAN",
            "lung_vessels": "PURPLE",
            "pleural_effusion": "TEAL",
            "lung": "GREEN",
        }
        parts = []
        for target in sorted(overlay_targets):
            color = color_map.get(target, "COLORED")
            parts.append(f"{color} regions = {target}")
        return "In the overlay images: " + ", ".join(parts) + "."

    # ---- Vision payload ----

    def _vision_payload_images(self, case_id: str, images: List[ChatImage], max_images: int = 6) -> List[Dict[str, Any]]:
        # Prefer overlay images for model analysis; send each with a text caption
        overlay_imgs = [img for img in images if img.variant == "overlay"]
        if not overlay_imgs:
            overlay_imgs = images
        payload_images: List[Dict[str, Any]] = []
        for item in overlay_imgs[: max(1, int(max_images))]:
            try:
                data_url = self._evidence.artifact_data_url(case_id=case_id, artifact_id=item.artifact_id)
            except Exception:  # noqa: BLE001
                data_url = None
            if not data_url:
                continue
            # Add caption text before each image so model knows what it's looking at
            caption = item.caption or "evidence image"
            payload_images.append({"type": "text", "text": f"[Image: {caption}]"})
            payload_images.append({"type": "image_url", "image_url": {"url": data_url}})
        return payload_images

    # ---- Helpers ----

    def _artifact_from_data(self, data: Dict[str, Any], key: str) -> Optional[str]:
        raw = data.get(key)
        token = self._to_str(raw)
        if not token or token == "[redacted_path]":
            return None
        return token

    def _caption(self, plane: Optional[str], index: Optional[int], target: Optional[str], variant: str) -> str:
        p = plane or "unknown-plane"
        i = str(index) if isinstance(index, int) else "unknown-index"
        if target:
            return f"{target} | {p} {i} | {variant}"
        return f"{p} {i} | {variant}"

    def _to_str(self, value: Any) -> Optional[str]:
        if isinstance(value, str):
            token = value.strip()
            return token or None
        return None

    def _to_int(self, value: Any) -> Optional[int]:
        if isinstance(value, int):
            return value
        if isinstance(value, str) and value.strip().isdigit():
            return int(value.strip())
        return None

    def _grounding_status(self, tool_traces: List[ToolTrace]) -> str:
        if not tool_traces:
            return "grounded"
        success_count = sum(1 for trace in tool_traces if trace.success)
        if success_count == 0:
            return "insufficient"
        if success_count == len(tool_traces):
            return "grounded"
        return "partial"

    def _safe_json_loads(self, raw: Any) -> Dict[str, Any]:
        if isinstance(raw, dict):
            return raw
        text = str(raw or "").strip()
        if not text:
            return {}
        try:
            parsed = json.loads(text)
        except Exception:  # noqa: BLE001
            return {}
        if isinstance(parsed, dict):
            return parsed
        return {}

    def _dedup_images(self, items: List[ChatImage]) -> List[ChatImage]:
        out: List[ChatImage] = []
        seen = set()
        for item in items:
            key = (item.artifact_id, item.variant)
            if key in seen:
                continue
            seen.add(key)
            out.append(item)
        return out

    def _dedup_flags(self, flags: List[str]) -> List[str]:
        out: List[str] = []
        seen = set()
        for item in flags:
            token = str(item or "").strip()
            if not token or token in seen:
                continue
            seen.add(token)
            out.append(token)
        return out

    def _clean_answer_text(self, raw_text: str) -> str:
        text = str(raw_text or "").replace("\r", "\n").strip()
        if not text:
            return ""
        # Strip <unusedNN>thought...<unusedNN> thinking blocks
        text = re.sub(r"<unused\d+>\s*thought\b.*?<unused\d+>", "\n", text, flags=re.DOTALL | re.IGNORECASE)
        text = re.sub(r"<unused\d+>\s*thought\b.*", "", text, flags=re.DOTALL | re.IGNORECASE)
        # Strip remaining unused tokens
        text = re.sub(r"<unused\d+>", " ", text)
        # Strip ```tool_code...``` blocks
        text = re.sub(r"```tool_code.*?```", "", text, flags=re.DOTALL)
        if "```" in text:
            blocks = re.findall(r"```(?:json)?\s*(.*?)```", text, flags=re.IGNORECASE | re.DOTALL)
            prefix = text.split("```", 1)[0].strip()
            if prefix:
                text = prefix
            elif blocks:
                text = blocks[0].strip()
            else:
                text = re.sub(r"```+", "", text)
        # Collapse only horizontal whitespace (spaces/tabs), preserve newlines
        text = re.sub(r"[^\S\n]+", " ", text)
        # Collapse 3+ consecutive newlines to 2
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = text.strip()
        if "TOOL_RESULT_JSON" in text:
            return ""
        if text.startswith("{") or text.startswith("["):
            if (
                "\"tool_calls\"" in text
                or ("\"tool\"" in text and "\"success\"" in text and "\"data\"" in text)
            ):
                return ""
        # Strip lines that look like reasoning/planning
        if text.lower().startswith("thought"):
            text = ""
        if not text:
            return ""
        # Detect and truncate repetitive output
        text = self._truncate_repetition(text)
        return text

    def _truncate_repetition(self, text: str) -> str:
        """Detect model degeneration (repeated paragraphs/lines) and truncate."""
        lines = text.split("\n")
        if len(lines) < 4:
            return text
        # Pass 1: cut at first repeated ## header
        seen_headers: dict[str, int] = {}
        cut_at = -1
        for i, line in enumerate(lines):
            stripped = line.strip()
            if stripped.startswith("## "):
                if stripped in seen_headers:
                    cut_at = i
                    break
                seen_headers[stripped] = i
        if cut_at > 0:
            lines = lines[:cut_at]
        # Pass 2: detect ANY repeated non-trivial line (>15 chars)
        final_lines: list[str] = []
        seen_lines: dict[str, int] = {}
        consecutive_repeats = 0
        for line in lines:
            stripped = line.strip()
            if len(stripped) > 15:
                count = seen_lines.get(stripped, 0)
                if count >= 1:
                    consecutive_repeats += 1
                    if consecutive_repeats >= 2:
                        break
                    continue
                seen_lines[stripped] = count + 1
                consecutive_repeats = 0
            final_lines.append(line)
        return "\n".join(final_lines).strip()

    def _parse_tool_calls_from_text(self, text: str) -> List[Dict[str, Any]]:
        raw = str(text or "").strip()
        if not raw:
            return []

        # 1) Try MedGemma tool_code blocks: ```tool_code\nprint(func(args))\n```
        tool_code_blocks = re.findall(r"```tool_code\s*(.*?)```", raw, flags=re.DOTALL)
        for block in tool_code_blocks:
            calls = self._parse_tool_code_block(block)
            if calls:
                return calls

        # 2) Try JSON-based tool calls (including inside thinking blocks)
        candidates: List[str] = [raw]
        # Extract all ``` blocks (json, tool_code, etc.)
        all_blocks = re.findall(r"```(?:json|tool_code)?\s*(.*?)```", raw, flags=re.IGNORECASE | re.DOTALL)
        candidates.extend(all_blocks)

        for candidate in candidates:
            payload = self._safe_json_loads_any(candidate)
            if payload is None:
                continue
            calls = self._extract_tool_calls(payload)
            if calls:
                return calls

        # 3) Last resort: find any JSON object with tool_calls in the entire text
        tc_match = re.search(r'\{[^{}]*"tool_calls"\s*:\s*\[.*?\]\s*\}', raw, flags=re.DOTALL)
        if tc_match:
            payload = self._safe_json_loads_any(tc_match.group(0))
            if payload is not None:
                calls = self._extract_tool_calls(payload)
                if calls:
                    return calls

        return []

    def _parse_tool_code_block(self, block: str) -> List[Dict[str, Any]]:
        """Parse MedGemma tool_code format: print(func_name(key='val', ...))"""
        calls: List[Dict[str, Any]] = []
        lines = [line.strip() for line in block.strip().split("\n") if line.strip()]
        for line in lines:
            # Strip print(...) wrapper
            match = re.match(r"^(?:print\s*\(\s*)?(\w+)\s*\((.*)\)\s*\)?$", line, re.DOTALL)
            if not match:
                continue
            func_name = match.group(1).strip()
            args_str = match.group(2).strip()
            arguments = self._parse_python_kwargs(args_str)
            calls.append({
                "id": f"tc_{func_name}_{len(calls)+1}",
                "name": func_name,
                "arguments": json.dumps(arguments, ensure_ascii=False),
            })
        return calls

    def _parse_python_kwargs(self, args_str: str) -> Dict[str, Any]:
        """Parse Python keyword arguments like: key1='val1', key2=['a','b'], key3=100"""
        if not args_str.strip():
            return {}
        # Clean up trailing parentheses from print() wrapper
        cleaned = args_str.rstrip(")")
        # Split on commas that precede keyword arguments
        result: Dict[str, Any] = {}
        for part in re.split(r",\s*(?=\w+\s*=)", cleaned):
            kv = part.strip().split("=", 1)
            if len(kv) != 2:
                continue
            key = kv[0].strip()
            val_str = kv[1].strip()
            # Try parsing the value as a Python literal via JSON conversion
            json_val = val_str.replace("'", '"')
            try:
                result[key] = json.loads(json_val)
                continue
            except Exception:  # noqa: BLE001
                pass
            # Strip quotes
            result[key] = val_str.strip("'\"")
        return result

    def _extract_tool_calls(self, payload: Any) -> List[Dict[str, Any]]:
        calls: List[Dict[str, Any]] = []
        if isinstance(payload, dict) and isinstance(payload.get("tool_calls"), list):
            source = payload.get("tool_calls", [])
        elif isinstance(payload, dict) and payload.get("action") == "tool":
            source = [payload]
        elif isinstance(payload, list):
            source = payload
        else:
            return []

        for idx, item in enumerate(source, start=1):
            if not isinstance(item, dict):
                continue
            if "success" in item and "data" in item and ("tool" in item or "tool_name" in item):
                continue
            name = item.get("name") or item.get("tool")
            if not isinstance(name, str) or not name.strip():
                continue
            arguments = item.get("arguments", {})
            if not isinstance(arguments, dict):
                parsed = self._safe_json_loads(arguments)
                arguments = parsed if isinstance(parsed, dict) else {}
            calls.append(
                {
                    "id": str(item.get("id") or f"text_call_{idx}"),
                    "name": name.strip(),
                    "arguments": json.dumps(arguments, ensure_ascii=False),
                }
            )
        return calls

    def _safe_json_loads_any(self, raw: Any) -> Any:
        if isinstance(raw, (dict, list)):
            return raw
        text = str(raw or "").strip()
        if not text:
            return None
        if text.lower().startswith("json"):
            text = text[4:].strip()
        try:
            return json.loads(text)
        except Exception:  # noqa: BLE001
            pass
        obj_start = text.find("{")
        obj_end = text.rfind("}")
        if 0 <= obj_start < obj_end:
            try:
                return json.loads(text[obj_start : obj_end + 1])
            except Exception:  # noqa: BLE001
                pass
        arr_start = text.find("[")
        arr_end = text.rfind("]")
        if 0 <= arr_start < arr_end:
            try:
                return json.loads(text[arr_start : arr_end + 1])
            except Exception:  # noqa: BLE001
                pass
        return None
