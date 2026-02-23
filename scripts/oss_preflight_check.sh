#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

FAILED=0
WARNED=0

pass() {
  printf '[PASS] %s\n' "$1"
}

warn() {
  WARNED=$((WARNED + 1))
  printf '[WARN] %s\n' "$1"
}

fail() {
  FAILED=$((FAILED + 1))
  printf '[FAIL] %s\n' "$1"
}

header() {
  printf '\n=== %s ===\n' "$1"
}

check_required_files() {
  header "Required files"
  local files=(
    "README.md"
    "LICENSE"
    "requirements.txt"
    "docs/KAGGLE_WRITEUP.md"
    "docs/VIDEO_GUIDE.md"
    "docs/OPEN_SOURCE_RELEASE_GUIDE_ZH.md"
  )
  local missing=0
  for f in "${files[@]}"; do
    if [[ -f "${f}" ]]; then
      pass "exists: ${f}"
    else
      fail "missing: ${f}"
      missing=1
    fi
  done
  if [[ "${missing}" -eq 0 ]]; then
    pass "required documentation baseline looks complete"
  fi
}

check_tracked_private_paths() {
  header "Tracked private paths"
  local tracked
  tracked="$(git ls-files)"

  local blocked_regex=(
    '^data/'
    '^logs/'
    '^AGENTS\.md$'
    '^GEMMALUNG_CORE_DEV_PLAN_LOG\.md$'
    '^GEMMALUNG_SYSTEM_DESIGN\.md$'
    '^image\.png$'
    '^image1\.png$'
  )

  local hit=0
  for re in "${blocked_regex[@]}"; do
    local out
    out="$(printf '%s\n' "${tracked}" | rg "${re}" || true)"
    if [[ -n "${out}" ]]; then
      fail "tracked sensitive path matches /${re}/"
      printf '%s\n' "${out}" | sed 's/^/  - /'
      hit=1
    fi
  done

  if [[ "${hit}" -eq 0 ]]; then
    pass "no blocked private paths are tracked by git"
  fi
}

check_tracked_medical_files() {
  header "Tracked medical image files"
  local hits
  hits="$(git ls-files | rg -i '\.(nii(\.gz)?|dcm|dicom|nrrd|mha|mhd)$' || true)"
  if [[ -n "${hits}" ]]; then
    fail "medical image files are tracked"
    printf '%s\n' "${hits}" | sed 's/^/  - /'
  else
    pass "no tracked medical image files detected"
  fi
}

check_secret_leak() {
  header "Secret leak scan"
  local raw
  raw="$(
    rg -n --hidden --glob '!.git' -i \
      '(hf_[a-z0-9]{20,}|ghp_[a-z0-9]{20,}|sk-[a-z0-9]{20,}|api[_-]?key\s*[:=]|authorization\s*:\s*bearer|secret\s*[:=])' \
      . || true
  )"

  local filtered
  filtered="$(printf '%s\n' "${raw}" | rg -v 'your_huggingface_token|YOUR_|placeholder|example|OpenAI-compatible API' || true)"

  if [[ -n "${filtered}" ]]; then
    fail "possible secrets found"
    printf '%s\n' "${filtered}" | sed 's/^/  - /'
  else
    pass "no obvious secrets found"
  fi
}

check_absolute_paths() {
  header "Absolute path scan"
  local raw
  raw="$(
    rg -n \
      --glob '!scripts/oss_preflight_check.sh' \
      --glob '!scripts/demo_journey_smoke.py' \
      --glob '!docs/OPEN_SOURCE_RELEASE_GUIDE_ZH.md' \
      '/staff/|/home/[^/]+/|/root/|[A-Za-z]:\\\\' \
      README.md docs scripts backend frontend preprocess_pipeline tests 2>/dev/null || true
  )"
  if [[ -n "${raw}" ]]; then
    warn "absolute paths still exist (portable OSS should remove or parameterize them)"
    printf '%s\n' "${raw}" | sed 's/^/  - /'
  else
    pass "no obvious absolute paths in source/docs/scripts/tests"
  fi
}

check_kaggle_placeholders() {
  header "Kaggle writeup placeholder scan"
  local hits
  hits="$(
    rg -n '\[GitHub Repository URL\]|\[YouTube/Drive URL|YOUR_USERNAME|TODO|TBD' \
      docs/KAGGLE_WRITEUP.md README.md || true
  )"
  if [[ -n "${hits}" ]]; then
    fail "placeholder text still exists in public-facing docs"
    printf '%s\n' "${hits}" | sed 's/^/  - /'
  else
    pass "no obvious placeholders in README/writeup"
  fi
}

check_gitignore_guardrails() {
  header "gitignore guardrails"
  local paths=("data/" "logs/" "AGENTS.md" "GEMMALUNG_CORE_DEV_PLAN_LOG.md" "GEMMALUNG_SYSTEM_DESIGN.md")
  local missing=0
  for p in "${paths[@]}"; do
    if git check-ignore -q "${p}"; then
      pass "ignored: ${p}"
    else
      warn "not ignored: ${p}"
      missing=1
    fi
  done
  if [[ "${missing}" -eq 0 ]]; then
    pass "privacy-related ignore rules are present"
  fi
}

main() {
  check_required_files
  check_tracked_private_paths
  check_tracked_medical_files
  check_secret_leak
  check_absolute_paths
  check_kaggle_placeholders
  check_gitignore_guardrails

  printf '\n=== Summary ===\n'
  printf 'failures: %d\n' "${FAILED}"
  printf 'warnings: %d\n' "${WARNED}"

  if [[ "${FAILED}" -gt 0 ]]; then
    printf 'result: NOT READY for public release\n'
    exit 1
  fi
  printf 'result: READY (with %d warning(s) to review)\n' "${WARNED}"
}

main "$@"
