from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, Tuple


@dataclass(frozen=True)
class AppConfig:
    project_root: Path
    cases_root: Path
    required_chat_artifacts: Tuple[str, ...]
    render_combos: Dict[str, Tuple[str, ...]]
    target_colors: Dict[str, str]
    llm_base_url: str
    llm_model: str
    llm_timeout_sec: float
    agent_max_steps: int


def _default_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


@lru_cache(maxsize=1)
def get_config() -> AppConfig:
    project_root = Path(os.environ.get("GEMMALUNG_PROJECT_ROOT", _default_project_root()))
    cases_root = Path(os.environ.get("GEMMALUNG_CASES_ROOT", project_root / "data" / "cases"))
    required_chat_artifacts = (
        "manifest.json",
        "metrics/metrics.json",
        "renders/combo_lung_only/axial.png",
        "renders/combo_lung_only/coronal.png",
        "renders/combo_lung_only/sagittal.png",
    )
    render_combos = {
        "combo_lung_only": ("lung",),
        "combo_lung_cyst": ("lung", "cyst"),
        "combo_lung_nodule": ("lung", "lung_nodules"),
        "combo_lung_airway": ("lung", "airway"),
        "combo_lung_vessels": ("lung", "lung_vessels"),
        "combo_lung_pleural_effusion": ("lung", "pleural_effusion"),
        "combo_lung_overview": (
            "lung",
            "cyst",
            "lung_nodules",
            "airway",
            "lung_vessels",
            "pleural_effusion",
        ),
    }
    target_colors = {
        "lung": "#34A853",
        "cyst": "#D93025",
        "lung_nodules": "#FBBC04",
        "airway": "#00ACC1",
        "lung_vessels": "#7E57C2",
        "pleural_effusion": "#26A69A",
    }
    llm_base_url = os.environ.get("GEMMALUNG_LLM_BASE_URL", "http://127.0.0.1:8000")
    llm_model = os.environ.get("GEMMALUNG_LLM_MODEL", "google/medgemma-1.5-4b-it")
    llm_timeout_sec = float(os.environ.get("GEMMALUNG_LLM_TIMEOUT_SEC", "180"))
    agent_max_steps = int(os.environ.get("GEMMALUNG_AGENT_MAX_STEPS", "8"))
    return AppConfig(
        project_root=project_root,
        cases_root=cases_root,
        required_chat_artifacts=required_chat_artifacts,
        render_combos=render_combos,
        target_colors=target_colors,
        llm_base_url=llm_base_url,
        llm_model=llm_model,
        llm_timeout_sec=llm_timeout_sec,
        agent_max_steps=agent_max_steps,
    )
