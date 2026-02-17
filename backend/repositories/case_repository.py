from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List


class CaseRepository:
    def __init__(self, cases_root: Path) -> None:
        self._cases_root = cases_root

    @property
    def cases_root(self) -> Path:
        return self._cases_root

    def list_case_ids(self) -> List[str]:
        if not self._cases_root.exists():
            return []
        case_dirs = [
            path.name
            for path in self._cases_root.iterdir()
            if path.is_dir() and path.name.startswith("case")
        ]
        return sorted(case_dirs)

    def case_exists(self, case_id: str) -> bool:
        return self.case_dir(case_id).is_dir()

    def case_dir(self, case_id: str) -> Path:
        return self._cases_root / case_id

    def manifest_path(self, case_id: str) -> Path:
        return self.case_dir(case_id) / "manifest.json"

    def load_manifest(self, case_id: str) -> Dict:
        path = self.manifest_path(case_id)
        if not path.exists():
            return {}
        return json.loads(path.read_text(encoding="utf-8"))

    def find_missing_artifacts(self, case_id: str, relative_paths: List[str]) -> List[str]:
        base = self.case_dir(case_id)
        missing: List[str] = []
        for rel in relative_paths:
            if not (base / rel).exists():
                missing.append(rel)
        return missing

