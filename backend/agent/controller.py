from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Tuple

from backend.agent.intent_router import IntentDecision, IntentRouter
from backend.agent.llm_client import LLMClient
from backend.agent.tool_executor import ToolExecutor
from backend.agent.tool_registry import ToolRegistry
from backend.schemas.agent import ChatImage, ChatMessage, ChatTurnResponse, ToolTrace
from backend.services.evidence_tool_service import EvidenceToolService


class AgentController:
    def __init__(
        self,
        llm_client: LLMClient,
        tool_registry: ToolRegistry,
        evidence_service: EvidenceToolService,
        default_max_steps: int = 4,  # noqa: ARG002
    ) -> None:
        self._client = llm_client
        self._registry = tool_registry
        self._evidence = evidence_service
        self._intent_router = IntentRouter()
        self._tool_executor = ToolExecutor(tool_registry=tool_registry)

    def run_turn(
        self,
        case_id: str,
        question: str,
        history: List[ChatMessage] | None = None,  # noqa: ARG002
        max_steps: int | None = None,  # noqa: ARG002
        debug: bool = False,
    ) -> ChatTurnResponse:
        tool_traces: List[ToolTrace] = []
        raw_model_response: Optional[str] = None

        bootstrap_trace, _ = self._tool_executor.run_tool(
            case_id=case_id,
            step=0,
            tool_name="load_case_context",
            arguments={},
        )
        tool_traces.append(bootstrap_trace)

        decision = self._intent_router.route(question)
        for step, (tool_name, arguments) in enumerate(decision.tool_calls, start=1):
            trace, _ = self._tool_executor.run_tool(
                case_id=case_id,
                step=step,
                tool_name=tool_name,
                arguments=arguments,
            )
            tool_traces.append(trace)

        images = self._collect_images(decision, tool_traces)
        answer, raw_model_response = self._build_answer(
            question=question,
            decision=decision,
            traces=tool_traces,
        )

        return ChatTurnResponse(
            case_id=case_id,
            answer=answer,
            images=images,
            tool_traces=tool_traces if debug else [],
            raw_model_response=raw_model_response if debug else None,
        )

    def _build_answer(
        self,
        question: str,
        decision: IntentDecision,
        traces: List[ToolTrace],
    ) -> Tuple[str, Optional[str]]:
        evidence = self._build_evidence_summary(traces)
        language = self._detect_language(question)
        system_prompt = (
            "You are GemmaLung, a clinical efficiency assistant for lung imaging. "
            "Do not provide definitive diagnosis. "
            "Use practical, doctor-facing wording. "
            "Respond in English unless the user explicitly requested another language. "
            "Write one concise paragraph only."
        )
        user_prompt = (
            f"Question:\n{question}\n\n"
            f"Intent: {decision.intent}\n"
            f"Primary target: {decision.target}\n"
            f"Expected language: {language}\n\n"
            "Tool evidence JSON:\n"
            f"{json.dumps(evidence, ensure_ascii=False)}\n\n"
            "If the user asked for specific slice index, explicitly mention plane and index in your answer. "
            "If evidence is limited, explicitly say so and keep the statement cautious."
        )
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        try:
            raw = self._client.chat_completion(
                messages=messages,
                temperature=0.1,
                max_tokens=320,
                strict_json=False,
            )
            text = self._clean_answer_text(str(raw or ""))
            if text and not self._is_unacceptable_answer(text):
                return text, raw
        except Exception:  # noqa: BLE001
            pass
        return self._fallback_answer(decision=decision, traces=traces), None

    def _build_evidence_summary(self, traces: List[ToolTrace]) -> Dict[str, Any]:
        tool_results: List[Dict[str, Any]] = []
        for trace in traces:
            tool_results.append(
                {
                    "tool": trace.tool_name,
                    "success": trace.success,
                    "text": trace.text,
                    "arguments": trace.arguments,
                    "data": trace.data,
                }
            )
        return {"tool_results": tool_results}

    def _collect_images(self, decision: IntentDecision, traces: List[ToolTrace]) -> List[ChatImage]:
        items: List[ChatImage] = []
        if decision.intent not in {"slice_only", "slice_target_analysis", "target_global_analysis"}:
            return items

        for trace in traces:
            if not trace.success:
                continue
            data = trace.data or {}
            if trace.tool_name == "extract_slice":
                artifact_id = self._artifact_from_data(data, "slice_path")
                if artifact_id:
                    plane = self._to_str(data.get("plane"))
                    index = self._to_int(data.get("index"))
                    items.append(
                        ChatImage(
                            artifact_id=artifact_id,
                            plane=plane,
                            index=index,
                            variant="raw",
                            caption=self._caption(plane, index, None, "raw"),
                        )
                    )
            elif trace.tool_name == "extract_slice_overlay":
                raw_id = self._artifact_from_data(data, "raw_slice_path")
                overlay_id = self._artifact_from_data(data, "overlay_slice_path")
                plane = self._to_str(data.get("plane"))
                index = self._to_int(data.get("index"))
                target = decision.target if decision.target != "lung_lesions" else None
                if raw_id and decision.intent != "slice_target_analysis":
                    items.append(
                        ChatImage(
                            artifact_id=raw_id,
                            plane=plane,
                            index=index,
                            target=target,
                            variant="raw",
                            caption=self._caption(plane, index, target, "raw"),
                        )
                    )
                if overlay_id:
                    items.append(
                        ChatImage(
                            artifact_id=overlay_id,
                            plane=plane,
                            index=index,
                            target=target,
                            variant="overlay",
                            caption=self._caption(plane, index, target, "overlay"),
                        )
                    )
            elif trace.tool_name == "get_target_burden_triplet":
                triplet = data.get("triplet", [])
                if not isinstance(triplet, list):
                    continue
                for item in triplet:
                    if not isinstance(item, dict):
                        continue
                    plane = self._to_str(item.get("plane"))
                    index = self._to_int(item.get("index"))
                    target = self._to_str(item.get("target"))
                    raw_id = self._to_str(item.get("raw_artifact_id"))
                    overlay_id = self._to_str(item.get("overlay_artifact_id"))
                    if raw_id:
                        items.append(
                            ChatImage(
                                artifact_id=raw_id,
                                plane=plane,
                                index=index,
                                target=target,
                                variant="raw",
                                caption=self._caption(plane, index, target, "raw"),
                            )
                        )
                    if overlay_id:
                        items.append(
                            ChatImage(
                                artifact_id=overlay_id,
                                plane=plane,
                                index=index,
                                target=target,
                                variant="overlay",
                                caption=self._caption(plane, index, target, "overlay"),
                            )
                        )
        return self._dedup_images(items)

    def _fallback_answer(self, decision: IntentDecision, traces: List[ToolTrace]) -> str:
        if decision.intent == "slice_only" and decision.plane is not None and decision.index is not None:
            return (
                f"I retrieved the {decision.plane} slice at index {decision.index}. "
                "Please review the attached raw image for direct visual confirmation."
            )

        if (
            decision.intent == "slice_target_analysis"
            and decision.plane is not None
            and decision.index is not None
            and decision.target != "lung_lesions"
        ):
            return (
                f"I retrieved the {decision.plane} slice at index {decision.index} and generated an overlay for "
                f"{decision.target}. Please correlate the highlighted region with the raw image and clinical context."
            )

        if decision.intent == "laterality":
            data = self._first_success_data(traces, "compare_left_right")
            if data:
                left = data.get("left_value")
                right = data.get("right_value")
                ratio = data.get("left_right_ratio")
                dominant = data.get("dominant_side")
                if isinstance(left, (int, float)) and isinstance(right, (int, float)):
                    ratio_text = f"{float(ratio):.2f}" if isinstance(ratio, (int, float)) else "N/A"
                    return (
                        f"Laterality comparison shows left={float(left):.3f}, right={float(right):.3f}, "
                        f"ratio={ratio_text}, dominant side={dominant}. "
                        "Use this as imaging support and combine with full clinical review."
                    )
            return "I could not produce a stable laterality estimate from current evidence."

        if decision.intent == "target_global_analysis":
            target = decision.target
            quant = self._first_success_data(traces, "get_quant_table")
            triplet = self._first_success_data(traces, "get_target_burden_triplet")
            metrics = {}
            if isinstance(quant, dict):
                metrics = (quant.get("metrics_by_target") or {}).get(target, {})
            volume = metrics.get("volume_mm3") if isinstance(metrics, dict) else None
            comps = metrics.get("connected_components") if isinstance(metrics, dict) else None
            planes = []
            if isinstance(triplet, dict):
                for item in triplet.get("triplet", []):
                    if isinstance(item, dict):
                        plane = item.get("plane")
                        idx = item.get("index")
                        if isinstance(plane, str) and isinstance(idx, int):
                            planes.append(f"{plane} {idx}")
            summary_bits = [f"{target} analysis completed"]
            if isinstance(volume, (int, float)):
                summary_bits.append(f"volume {float(volume):.2f} mm3")
            if isinstance(comps, int):
                summary_bits.append(f"components {comps}")
            if planes:
                summary_bits.append(f"key burden slices: {', '.join(planes)}")
            return ". ".join(summary_bits) + ". Please review attached slices for visual confirmation."

        if decision.intent == "quantification":
            quant = self._first_success_data(traces, "get_quant_table")
            if isinstance(quant, dict):
                metrics = quant.get("metrics_by_target", {})
                if isinstance(metrics, dict) and metrics:
                    parts = []
                    for target, stat in metrics.items():
                        if not isinstance(stat, dict):
                            continue
                        volume = stat.get("volume_mm3")
                        comp = stat.get("connected_components")
                        if isinstance(volume, (int, float)):
                            piece = f"{target}: volume {float(volume):.2f} mm3"
                            if isinstance(comp, int):
                                piece += f", components {comp}"
                            parts.append(piece)
                    if parts:
                        return "Quantitative summary: " + "; ".join(parts) + "."
            return "I could not derive a stable quantitative summary from current evidence."

        return (
            "I can help with slice retrieval, lesion quantification, and laterality comparison. "
            "Please specify a target finding (for example cyst, nodules, or pleural effusion) and a focused question."
        )

    def _first_success_data(self, traces: List[ToolTrace], tool_name: str) -> Dict[str, Any] | None:
        for trace in traces:
            if trace.success and trace.tool_name == tool_name:
                return trace.data
        return None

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

    def _detect_language(self, question: str) -> str:
        q = question.lower()
        if "in chinese" in q or "中文" in question:
            return "Chinese"
        return "English"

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

    def _clean_answer_text(self, raw_text: str) -> str:
        text = str(raw_text or "").replace("\r", "\n")
        lines = [line.strip() for line in text.split("\n") if line.strip()]
        lines = [line for line in lines if not line.startswith("<unused")]
        compact = " ".join(lines)
        return " ".join(compact.split())

    def _is_unacceptable_answer(self, text: str) -> bool:
        lower = text.lower()
        bad_markers = (
            "identify the core task",
            "i need to",
            "internal reasoning",
            "chain-of-thought",
            "<unused",
        )
        return any(marker in lower for marker in bad_markers)
