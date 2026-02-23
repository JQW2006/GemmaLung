from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List


def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


@dataclass
class PipelineConfig:
    # Override these via environment variables or constructor arguments
    root: Path = field(default_factory=lambda: Path(os.environ.get("GEMMALUNG_DATA_ROOT", str(_project_root().parent))))
    project_root: Path = field(default_factory=_project_root)
    cases_csv: Path = field(default_factory=lambda: Path(os.environ.get("GEMMALUNG_CASES_CSV", str(_project_root().parent / "final_dataset" / "case_labels.csv"))))
    ct_dir: Path = field(default_factory=lambda: Path(os.environ.get("GEMMALUNG_CT_DIR", str(_project_root().parent / "final_dataset"))))
    cyst_dir: Path = field(default_factory=lambda: Path(os.environ.get("GEMMALUNG_CYST_DIR", str(_project_root().parent / "final_dataset_cyst"))))
    labelmask_dir: Path = field(default_factory=lambda: Path(os.environ.get("GEMMALUNG_LABELMASK_DIR", str(_project_root().parent / "final_dataset_labelmask"))))
    out_cases_dir: Path = field(default_factory=lambda: _project_root() / "data" / "cases")
    tmp_dir: Path = field(default_factory=lambda: _project_root() / "data" / "tmp")
    logs_dir: Path = field(default_factory=lambda: _project_root() / "logs")
    workers: int = 6
    skip_gpu_ids: List[int] = field(default_factory=lambda: [6])
    max_retries_per_task: int = 1
    segment_timeout_sec: int = 3600
    render_window_size: int = 1024
    force: bool = False
    only_missing: bool = True
    dry_run: bool = False
    skip_segmentation: bool = False

    # total task roi subset: lobe + trachea
    total_roi_subset: List[str] = field(
        default_factory=lambda: [
            "lung_upper_lobe_left",
            "lung_lower_lobe_left",
            "lung_upper_lobe_right",
            "lung_middle_lobe_right",
            "lung_lower_lobe_right",
            "trachea",
        ]
    )

    # V1 combos
    combos: Dict[str, List[str]] = field(
        default_factory=lambda: {
            "combo_lung_only": ["lung"],
            "combo_lung_cyst": ["lung", "cyst"],
            "combo_lung_nodule": ["lung", "lung_nodules"],
            "combo_lung_airway": ["lung", "airway"],
            "combo_lung_vessels": ["lung", "lung_vessels"],
            "combo_lung_pleural_effusion": ["lung", "pleural_effusion"],
            "combo_lung_overview": [
                "lung",
                "cyst",
                "lung_nodules",
                "airway",
                "lung_vessels",
                "pleural_effusion",
            ],
        }
    )

    colors: Dict[str, str] = field(
        default_factory=lambda: {
            "lung": "#34A853",
            "cyst": "#D93025",
            "lung_nodules": "#FBBC04",
            "airway": "#00ACC1",
            "lung_vessels": "#7E57C2",
            "pleural_effusion": "#26A69A",
        }
    )

    def ensure_dirs(self) -> None:
        self.out_cases_dir.mkdir(parents=True, exist_ok=True)
        self.tmp_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
