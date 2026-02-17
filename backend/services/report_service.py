from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Sequence

from backend.core.config import AppConfig
from backend.repositories.case_repository import CaseRepository

DEFAULT_REPORT_SECTIONS = (
    "case_summary",
    "key_findings",
    "quantitative_summary",
    "evidence_chain",
    "imaging_impression",
    "limitations_and_disclaimer",
)


class ReportService:
    def __init__(self, repo: CaseRepository, config: AppConfig) -> None:
        self._repo = repo
        self._config = config

    def build_structured_report(
        self,
        case_id: str,
        question_context: str | None = None,
        include_sections: Sequence[str] | None = None,
        tool_traces: List[Dict[str, Any]] | None = None,
        assistant_answer: str | None = None,
    ) -> Dict[str, Any]:
        case_dir = self._repo.case_dir(case_id)
        if not case_dir.is_dir():
            raise FileNotFoundError(f"case not found: {case_id}")

        metrics_path = case_dir / "metrics" / "metrics.json"
        if not metrics_path.exists():
            raise FileNotFoundError(f"metrics missing: {metrics_path}")

        manifest_path = case_dir / "manifest.json"
        manifest = self._read_json(manifest_path) if manifest_path.exists() else {}
        metrics = self._read_json(metrics_path)
        targets = metrics.get("targets", {})

        finding_targets = ["cyst", "lung_nodules", "pleural_effusion", "lung_vessels", "airway"]
        key_findings: List[Dict[str, Any]] = []
        evidence_chain: List[Dict[str, Any]] = []

        for target in finding_targets:
            stats = targets.get(target)
            if not isinstance(stats, dict):
                continue
            voxels = int(stats.get("voxels", 0))
            if voxels <= 0:
                continue
            support = self._estimate_evidence_support(case_dir=case_dir, target=target, stats=stats)
            summary = (
                f"{target}: volume {float(stats.get('volume_mm3', 0.0)):.2f} mm3, "
                f"connected components {int(stats.get('connected_components', 0))}."
            )
            artifacts = self._collect_target_artifacts(case_dir=case_dir, target=target, stats=stats)
            finding = {
                "target": target,
                "summary": summary,
                "evidence_support": support,
                "volume_mm3": float(stats.get("volume_mm3", 0.0)),
                "connected_components": int(stats.get("connected_components", 0)),
                "max_component_volume_mm3": float(stats.get("max_component_volume_mm3", 0.0)),
            }
            key_findings.append(finding)
            evidence_chain.append(
                {
                    "target": target,
                    "evidence_support": support,
                    "artifacts": artifacts,
                    "metrics_ref": str(metrics_path),
                }
            )

        key_findings.sort(key=lambda item: float(item["volume_mm3"]), reverse=True)
        evidence_refs = self._collect_evidence_refs(evidence_chain)

        case_summary = {
            "case_id": case_id,
            "status": manifest.get("status", "UNKNOWN"),
            "shape": metrics.get("shape"),
            "spacing": metrics.get("spacing"),
            "question_context": question_context,
            "generated_at": datetime.utcnow().isoformat(),
        }
        quantitative_summary = {
            "targets": targets,
            "global": {
                "total_positive_targets": len(key_findings),
                "available_targets": sorted(targets.keys()),
            },
        }
        imaging_impression = self._build_impression(key_findings, assistant_answer=assistant_answer)
        limitations = (
            "This system is an imaging decision-support tool and does not replace "
            "the final diagnosis by a radiologist. Some segmentation outputs can be "
            "unstable and should be reviewed against source images."
        )

        report_json: Dict[str, Any] = {
            "case_summary": case_summary,
            "key_findings": key_findings,
            "quantitative_summary": quantitative_summary,
            "evidence_chain": evidence_chain,
            "imaging_impression": imaging_impression,
            "limitations_and_disclaimer": limitations,
        }
        if tool_traces is not None:
            report_json["tool_traces"] = tool_traces

        if include_sections:
            filtered = {section: report_json[section] for section in include_sections if section in report_json}
            report_json = filtered

        report_dir = case_dir / "reports"
        report_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        json_path = report_dir / f"report_{ts}.json"
        md_path = report_dir / f"report_{ts}.md"

        json_path.write_text(json.dumps(report_json, ensure_ascii=False, indent=2), encoding="utf-8")
        md_path.write_text(
            self._to_markdown(case_id=case_id, report=report_json, evidence_refs=evidence_refs),
            encoding="utf-8",
        )

        return {
            "report_json": report_json,
            "report_markdown_path": str(md_path),
            "report_json_path": str(json_path),
            "evidence_refs": evidence_refs,
            "default_sections": list(DEFAULT_REPORT_SECTIONS),
        }

    def _estimate_evidence_support(self, case_dir: Path, target: str, stats: Dict[str, Any]) -> str:
        has_metrics = float(stats.get("volume_mm3", 0.0)) > 0.0
        combo_path = case_dir / "renders" / self._target_combo(target) / "axial.png"
        has_render = combo_path.exists()
        burden = stats.get("burden_slices", {})
        has_burden = isinstance(burden, dict) and any(int(v) >= 0 for v in burden.values())
        if has_metrics and has_render and has_burden:
            return "multi_source"
        if has_metrics and (has_render or has_burden):
            return "partial"
        return "limited"

    def _target_combo(self, target: str) -> str:
        mapping = {
            "cyst": "combo_lung_cyst",
            "lung_nodules": "combo_lung_nodule",
            "airway": "combo_lung_airway",
            "lung_vessels": "combo_lung_vessels",
            "pleural_effusion": "combo_lung_pleural_effusion",
        }
        return mapping.get(target, "combo_lung_overview")

    def _collect_target_artifacts(self, case_dir: Path, target: str, stats: Dict[str, Any]) -> List[str]:
        artifacts: List[str] = []
        combo = self._target_combo(target)
        for view in ("axial", "coronal", "sagittal"):
            p = case_dir / "renders" / combo / f"{view}.png"
            if p.exists():
                artifacts.append(str(p))
        burden = stats.get("burden_slices", {})
        if isinstance(burden, dict):
            for plane, idx in burden.items():
                if int(idx) < 0:
                    continue
                overlay = case_dir / "slices" / "key" / f"{target}_{plane}_{int(idx)}_overlay.png"
                raw = case_dir / "slices" / "key" / f"{target}_{plane}_{int(idx)}_raw.png"
                if overlay.exists():
                    artifacts.append(str(overlay))
                if raw.exists():
                    artifacts.append(str(raw))
        return artifacts

    def _collect_evidence_refs(self, evidence_chain: List[Dict[str, Any]]) -> List[str]:
        refs: List[str] = []
        seen = set()
        for item in evidence_chain:
            for path in item.get("artifacts", []):
                if path not in seen:
                    refs.append(path)
                    seen.add(path)
        return refs

    def _build_impression(self, key_findings: List[Dict[str, Any]], assistant_answer: str | None = None) -> str:
        if (
            assistant_answer
            and not self._contains_cjk(assistant_answer)
            and not self._contains_reasoning_leak(assistant_answer)
            and "no stable conclusion was produced" not in assistant_answer.lower()
        ):
            return assistant_answer
        if not key_findings:
            return "No high-burden abnormal structure is clearly identified; correlate with clinical context and source images."
        top = key_findings[0]
        return (
            f"The dominant abnormal burden is {top['target']} "
            f"(volume {float(top['volume_mm3']):.2f} mm3, evidence support: {top['evidence_support']}). "
            "Review multi-planar slices and correlate with clinical findings."
        )

    def _to_markdown(self, case_id: str, report: Dict[str, Any], evidence_refs: List[str]) -> str:
        lines: List[str] = [f"# Structured Report - {case_id}", ""]
        if "case_summary" in report:
            lines.append("## case_summary")
            lines.append("```json")
            lines.append(json.dumps(report["case_summary"], ensure_ascii=False, indent=2))
            lines.append("```")
            lines.append("")
        if "key_findings" in report:
            lines.append("## key_findings")
            for item in report["key_findings"]:
                lines.append(
                    f"- {item['target']}: {item['summary']} (support={item['evidence_support']})"
                )
            lines.append("")
        if "imaging_impression" in report:
            lines.append("## imaging_impression")
            lines.append(str(report["imaging_impression"]))
            lines.append("")
        if evidence_refs:
            lines.append("## evidence_refs")
            for path in evidence_refs:
                lines.append(f"- {path}")
            lines.append("")
        if "limitations_and_disclaimer" in report:
            lines.append("## limitations_and_disclaimer")
            lines.append(str(report["limitations_and_disclaimer"]))
            lines.append("")
        return "\n".join(lines)

    def _read_json(self, path: Path) -> Dict[str, Any]:
        return json.loads(path.read_text(encoding="utf-8"))

    def _contains_cjk(self, text: str) -> bool:
        return bool(re.search(r"[\u4e00-\u9fff]", text))

    def _contains_reasoning_leak(self, text: str) -> bool:
        lowered = text.lower()
        markers = (
            "<unused",
            "simulated tool calls",
            "internal thought process",
            "pre-computation",
            "step-by-step",
        )
        return any(marker in lowered for marker in markers)
