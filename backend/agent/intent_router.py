from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


LESION_TARGETS = {"cyst", "lung_nodules", "pleural_effusion"}


@dataclass(frozen=True)
class IntentDecision:
    intent: str
    target: str
    plane: Optional[str]
    index: Optional[int]
    requires_analysis: bool
    tool_calls: List[Tuple[str, Dict[str, object]]]


class IntentRouter:
    """Rule-first routing for high-frequency diagnostic chat tasks."""

    _TARGET_KEYWORDS = (
        ("cyst", "cyst"),
        ("cysts", "cyst"),
        ("囊肿", "cyst"),
        ("lung nodule", "lung_nodules"),
        ("lung nodules", "lung_nodules"),
        ("nodule", "lung_nodules"),
        ("nodules", "lung_nodules"),
        ("结节", "lung_nodules"),
        ("pleural effusion", "pleural_effusion"),
        ("effusion", "pleural_effusion"),
        ("积液", "pleural_effusion"),
        ("lung vessels", "lung_vessels"),
        ("vessels", "lung_vessels"),
        ("血管", "lung_vessels"),
        ("airway", "airway"),
        ("bronch", "airway"),
        ("气道", "airway"),
    )

    _ANALYSIS_KEYWORDS = (
        "analy",
        "assess",
        "evaluate",
        "review",
        "interpret",
        "findings",
        "情况",
        "分析",
        "评估",
    )

    _LATERALITY_KEYWORDS = (
        "left-right",
        "left right",
        "laterality",
        "asym",
        "左右",
        "偏侧",
    )

    _QUANT_KEYWORDS = (
        "quant",
        "volume",
        "count",
        "components",
        "burden",
        "体积",
        "数量",
        "负担",
        "指标",
    )

    _PLANE_ALIASES = {
        "axial": "axial",
        "coronal": "coronal",
        "sagittal": "sagittal",
        "轴向": "axial",
        "冠状": "coronal",
        "矢状": "sagittal",
    }

    def route(self, question: str) -> IntentDecision:
        q = str(question or "").strip()
        q_lower = q.lower()
        target = self._infer_target(q_lower)
        plane, index = self._extract_plane_index(q, q_lower)
        requires_analysis = self._contains_any(q_lower, self._ANALYSIS_KEYWORDS)

        if self._contains_any(q_lower, self._LATERALITY_KEYWORDS):
            return IntentDecision(
                intent="laterality",
                target=target,
                plane=None,
                index=None,
                requires_analysis=True,
                tool_calls=[("compare_left_right", {"target": target, "metric": "burden"})],
            )

        if plane is not None and index is not None:
            if requires_analysis and target in LESION_TARGETS:
                return IntentDecision(
                    intent="slice_target_analysis",
                    target=target,
                    plane=plane,
                    index=index,
                    requires_analysis=True,
                    tool_calls=[
                        (
                            "extract_slice",
                            {
                                "plane": plane,
                                "index": index,
                                "window_center": -600.0,
                                "window_width": 1500.0,
                            },
                        ),
                        (
                            "extract_slice_overlay",
                            {
                                "plane": plane,
                                "index": index,
                                "overlay_targets": [target],
                                "alpha": 0.4,
                                "window_center": -600.0,
                                "window_width": 1500.0,
                            },
                        ),
                    ],
                )
            return IntentDecision(
                intent="slice_only",
                target=target,
                plane=plane,
                index=index,
                requires_analysis=False,
                tool_calls=[
                    (
                        "extract_slice",
                        {
                            "plane": plane,
                            "index": index,
                            "window_center": -600.0,
                            "window_width": 1500.0,
                        },
                    ),
                ],
            )

        if target in LESION_TARGETS and requires_analysis:
            return IntentDecision(
                intent="target_global_analysis",
                target=target,
                plane=None,
                index=None,
                requires_analysis=True,
                tool_calls=[
                    (
                        "get_quant_table",
                        {"targets": [target], "use_cached": True, "force_recompute": False},
                    ),
                    (
                        "get_target_burden_triplet",
                        {
                            "target": target,
                            "include_raw": False,
                            "include_overlay": True,
                            "alpha": 0.4,
                            "window_center": -600.0,
                            "window_width": 1500.0,
                        },
                    ),
                ],
            )

        if self._contains_any(q_lower, self._QUANT_KEYWORDS):
            calls: List[Tuple[str, Dict[str, object]]] = [
                ("get_quant_table", {"targets": [target], "use_cached": True, "force_recompute": False})
            ]
            if target in LESION_TARGETS:
                calls.append(("measure_lesion", {"target": target, "top_k": 5, "sort_by": "volume_mm3"}))
            return IntentDecision(
                intent="quantification",
                target=target,
                plane=None,
                index=None,
                requires_analysis=True,
                tool_calls=calls,
            )

        return IntentDecision(
            intent="general",
            target=target,
            plane=None,
            index=None,
            requires_analysis=False,
            tool_calls=[],
        )

    def _infer_target(self, q_lower: str) -> str:
        for keyword, target in self._TARGET_KEYWORDS:
            if keyword in q_lower:
                return target
        return "lung_lesions"

    def _extract_plane_index(self, q: str, q_lower: str) -> Tuple[Optional[str], Optional[int]]:
        for alias, plane in self._PLANE_ALIASES.items():
            pattern = re.compile(rf"{re.escape(alias)}\s*(?:slice|index|号切片|切片)?\s*#?\s*(\d+)", re.IGNORECASE)
            match = pattern.search(q)
            if match:
                return plane, int(match.group(1))

        pattern = re.compile(
            r"(?:slice|index|切片)\s*#?\s*(\d+)\s*(?:on|in|at|于)?\s*(axial|coronal|sagittal|轴向|冠状|矢状)",
            re.IGNORECASE,
        )
        match = pattern.search(q)
        if match:
            plane = self._PLANE_ALIASES.get(match.group(2).lower())
            if plane is not None:
                return plane, int(match.group(1))

        if "slice" in q_lower or "切片" in q:
            idx_match = re.search(r"\b(\d{1,4})\b", q)
            if idx_match:
                idx = int(idx_match.group(1))
                if "coronal" in q_lower or "冠状" in q:
                    return "coronal", idx
                if "sagittal" in q_lower or "矢状" in q:
                    return "sagittal", idx
                if "axial" in q_lower or "轴向" in q:
                    return "axial", idx
        return None, None

    def _contains_any(self, q_lower: str, keywords: Tuple[str, ...]) -> bool:
        return any(k in q_lower for k in keywords)

