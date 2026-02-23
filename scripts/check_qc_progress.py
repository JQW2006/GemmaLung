#!/usr/bin/env python
from __future__ import annotations

import json
import os
from pathlib import Path


def main() -> None:
    default_root = Path(__file__).resolve().parents[1] / "data" / "cases"
    root = Path(os.environ.get("GEMMALUNG_CASES_ROOT", str(default_root)))
    manifests = sorted(root.glob("case*/manifest.json"))
    total = len(manifests)
    status = {"READY": 0, "FAILED": 0, "RUNNING": 0, "PENDING": 0, "OTHER": 0}
    failed_cases = []
    for mp in manifests:
        try:
            data = json.loads(mp.read_text(encoding="utf-8"))
            st = data.get("status", "OTHER")
            if st in status:
                status[st] += 1
            else:
                status["OTHER"] += 1
            if st == "FAILED":
                failed_cases.append(mp.parent.name)
        except Exception:
            status["OTHER"] += 1
    print(f"total={total} status={status}")
    if failed_cases:
        print("failed_cases:", ",".join(failed_cases[:50]))


if __name__ == "__main__":
    main()
