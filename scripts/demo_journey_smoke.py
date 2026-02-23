#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

import httpx


RE_CJK = re.compile(r"[\u4e00-\u9fff]")
RE_ABS_PATH = re.compile(r"(/staff/|/home/|/root/|/data/cases/)")
RE_REASONING = re.compile(
    r"(identify the core question|process the tool output|formulate the api call|tool_result_json|<unused\d+>)",
    flags=re.IGNORECASE,
)


@dataclass
class JourneySpec:
    name: str
    prompt: str
    require_overlay: bool = False
    require_raw: bool = False
    require_any_image: bool = True
    require_tools: List[str] | None = None


def _chat_turn(
    base_url: str,
    case_id: str,
    prompt: str,
    timeout: float,
) -> Dict[str, Any]:
    url = f"{base_url.rstrip('/')}/api/v1/cases/{case_id}/chat/turn"
    payload = {
        "question": prompt,
        "history": [],
        "debug": True,
    }
    with httpx.Client(timeout=timeout) as client:
        resp = client.post(url, json=payload)
        resp.raise_for_status()
        return resp.json()


def _has_variant(images: List[Dict[str, Any]], variant: str) -> bool:
    for item in images:
        if str(item.get("variant", "")).strip().lower() == variant:
            return True
    return False


def _tool_names(tool_traces: List[Dict[str, Any]]) -> List[str]:
    names: List[str] = []
    for trace in tool_traces:
        name = str(trace.get("tool_name", "")).strip()
        if name:
            names.append(name)
    return names


def _validate_answer(answer: str, strict_english: bool) -> List[str]:
    failures: List[str] = []
    if not answer.strip():
        failures.append("empty answer")
    if RE_REASONING.search(answer):
        failures.append("reasoning leakage detected")
    if RE_ABS_PATH.search(answer):
        failures.append("absolute path leakage detected")
    if strict_english and RE_CJK.search(answer):
        failures.append("non-English content detected for English prompt")
    return failures


def _validate_journey(
    spec: JourneySpec,
    response: Dict[str, Any],
    strict_english: bool,
) -> Dict[str, Any]:
    answer = str(response.get("answer", ""))
    images = response.get("images", [])
    tool_traces = response.get("tool_traces", [])
    if not isinstance(images, list):
        images = []
    if not isinstance(tool_traces, list):
        tool_traces = []

    failures = _validate_answer(answer=answer, strict_english=strict_english)
    names = _tool_names(tool_traces=tool_traces)

    if spec.require_any_image and len(images) == 0:
        failures.append("no images returned")
    if spec.require_overlay and not _has_variant(images, "overlay"):
        failures.append("overlay image missing")
    if spec.require_raw and not _has_variant(images, "raw"):
        failures.append("raw image missing")
    if spec.require_tools:
        if not any(name in names for name in spec.require_tools):
            failures.append(f"required tools not observed: {spec.require_tools}")

    snapshot = {k: v for k, v in response.items() if k != "raw_model_response"}
    raw_model = str(response.get("raw_model_response") or "")
    if raw_model:
        snapshot["raw_model_response_chars"] = len(raw_model)

    return {
        "name": spec.name,
        "prompt": spec.prompt,
        "passed": len(failures) == 0,
        "failures": failures,
        "answer": answer,
        "image_count": len(images),
        "image_variants": [str(item.get("variant", "")) for item in images if isinstance(item, dict)],
        "tool_names": names,
        "response_snapshot": snapshot,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Smoke check for Kaggle demo journeys.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8100")
    parser.add_argument("--case-id", default="case0001")
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--out", default="logs/demo_journey_smoke.json")
    parser.add_argument("--strict-english", action="store_true", default=True)
    args = parser.parse_args()

    journeys = [
        JourneySpec(
            name="J1_raw_slice",
            prompt="Show axial slice 100.",
            require_any_image=True,
            require_raw=True,
            require_tools=["get_slice"],
        ),
        JourneySpec(
            name="J2_slice_plus_cyst_analysis",
            prompt="Show axial slice 100 and analyze cyst findings on this slice.",
            require_any_image=True,
            require_raw=True,
            require_overlay=True,
            require_tools=["get_slice"],
        ),
        JourneySpec(
            name="J3_overall_cyst_burden",
            prompt="Analyze overall cyst burden for this patient.",
            require_any_image=False,
            require_tools=["get_quant_metrics", "get_lesion_index", "get_slice", "get_lesion_instances"],
        ),
    ]

    results: List[Dict[str, Any]] = []
    for spec in journeys:
        try:
            response = _chat_turn(
                base_url=args.base_url,
                case_id=args.case_id,
                prompt=spec.prompt,
                timeout=args.timeout,
            )
            results.append(_validate_journey(spec=spec, response=response, strict_english=bool(args.strict_english)))
        except Exception as exc:  # noqa: BLE001
            results.append(
                {
                    "name": spec.name,
                    "prompt": spec.prompt,
                    "passed": False,
                    "failures": [f"request_failed: {exc}"],
                }
            )

    overall_passed = all(bool(item.get("passed")) for item in results)
    summary = {
        "base_url": args.base_url,
        "case_id": args.case_id,
        "overall_passed": overall_passed,
        "results": results,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({"overall_passed": overall_passed, "out": str(out_path)}, ensure_ascii=False))
    return 0 if overall_passed else 1


if __name__ == "__main__":
    sys.exit(main())
