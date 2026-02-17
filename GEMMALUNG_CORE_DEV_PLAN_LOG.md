# GemmaLung Core Plan Log (Concise)

Version: v2.0  
Last Updated: 2026-02-17

## 1. What Is Stabilized

1. Case-centered backend APIs are available and working.
2. Evidence toolchain is integrated (`metrics`, `slice`, `overlay`, `lesion`, `laterality`, report export).
3. Diagnosis page layout is stable: left evidence panel + right chat panel.
4. WebGL viewer is integrated in the main diagnosis workflow.

## 2. Latest Cleanup (This Round)

1. Enforced UI English-only output for core workflow pages.
2. Removed clipped heading icon issue in `Diagnosis Chat` panel headers.
3. Fixed linked-slice loading robustness with multi-candidate fetch fallback.
4. Fixed linked-slice rendering truncation by adding adaptive frame-height synchronization.
5. Removed model-specific naming from backend agent runtime (now generic `LLM`).
6. Updated config contract to `GEMMALUNG_LLM_*` variables.
7. Reduced and rebuilt system docs for clean handover.

## 3. Current Priority

1. Rebuild `Diagnosis Chat` agent internals from a clean, modular architecture.
2. Keep non-chat features unchanged during chat refactor.

## 4. Guardrails for Next Development

1. Do not change case artifact contract under `data/cases/{case_id}`.
2. Do not break APIs used by `Case Setup` and `WebGL` pages.
3. Keep model provider details outside core business logic.
4. Add/extend tests whenever tool behavior or chat orchestration changes.

## 5. Immediate Next Milestones

1. Split chat runtime into planner/executor/grader/reporter modules.
2. Replace heuristic intent logic with explicit strategy layer.
3. Add deterministic regression suite for representative chat prompts.
