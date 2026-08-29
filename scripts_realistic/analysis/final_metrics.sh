#!/usr/bin/env bash
# Merge every condition's combined (300-row) evaluation file into
# results/ALL_metrics_per_example_zip_excluded.csv  (ZIP excluded: INCLUDE_EXCESS_ZIP=False).
set -euo pipefail
# Stabilise torch<->juliacall: CorrectMatch runs Julia via juliacall, which can
# segfault if torch is imported first. Matches scripts/setup_correctmatch_fresh.py.
export PYTHON_JULIACALL_HANDLE_SIGNALS=yes
export PYTHON_JULIACALL_THREADS=1
REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO_ROOT"
python3 experiments/analysis/final_metrics.py
