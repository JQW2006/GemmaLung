from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from backend.repositories.case_repository import CaseRepository
from backend.schemas.case import CaseStateResponse

VALID_STATUSES = {"PENDING", "RUNNING", "READY", "FAILED"}


class CaseNotFoundError(ValueError):
    """Raised when case_id does not exist in case repository."""


@dataclass
class CaseStateService:
    repo: CaseRepository
    required_chat_artifacts: List[str]

    def list_cases(self) -> List[str]:
        return self.repo.list_case_ids()

    def select_case(self, case_id: str) -> CaseStateResponse:
        return self.get_case_state(case_id)

    def get_case_state(self, case_id: str) -> CaseStateResponse:
        if not self.repo.case_exists(case_id):
            raise CaseNotFoundError(f"case not found: {case_id}")

        manifest = self.repo.load_manifest(case_id)
        status = self._normalize_status(manifest)
        missing_artifacts = self.repo.find_missing_artifacts(case_id, self.required_chat_artifacts)
        can_enter_chat = status == "READY" and not missing_artifacts
        message = self._build_message(status=status, missing_artifacts=missing_artifacts)

        return CaseStateResponse(
            case_id=case_id,
            status=status,
            can_enter_chat=can_enter_chat,
            missing_artifacts=missing_artifacts,
            tasks_completed=self._to_str_list(manifest.get("tasks_completed", [])),
            tasks_failed=self._to_str_list(manifest.get("tasks_failed", [])),
            message=message,
        )

    def _normalize_status(self, manifest: Dict) -> str:
        status = str(manifest.get("status", "UNKNOWN")).upper()
        if status in VALID_STATUSES:
            return status
        return "UNKNOWN"

    def _build_message(self, status: str, missing_artifacts: List[str]) -> str:
        if status == "READY" and not missing_artifacts:
            return "case is ready for chat"
        if status != "READY":
            return f"case status is {status}, chat access is gated"
        return "case status is READY, but required artifacts are missing"

    def _to_str_list(self, values: object) -> List[str]:
        if not isinstance(values, list):
            return []
        return [str(item) for item in values]

