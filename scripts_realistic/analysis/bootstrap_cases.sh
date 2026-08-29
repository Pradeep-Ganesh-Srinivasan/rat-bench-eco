#!/usr/bin/env bash
# End-to-end ZIP-excluded analysis, per-case-fragment aware:
#   0) merge_case_fragments.py -> rebuild combined 300-row per-condition files from
#      results/<condition>/case{1,2,3}/ fragments (no-op if you did a full run)
#   1) final_metrics.py        -> results/ALL_metrics_per_example_zip_excluded.csv (ZIP excluded)
#   2) bootstrap_intervals.py  -> 95% CIs per condition x case x attacker
set -euo pipefail
# Stabilise torch<->juliacall: CorrectMatch runs Julia via juliacall, which can
# segfault if torch is imported first. Matches scripts/setup_correctmatch_fresh.py.
export PYTHON_JULIACALL_HANDLE_SIGNALS=yes
export PYTHON_JULIACALL_THREADS=1
REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
PARENT="$(cd "$REPO_ROOT/.." && pwd)"

cd "$REPO_ROOT"
python3 experiments/analysis/merge_case_fragments.py
python3 experiments/analysis/final_metrics.py

cd "$PARENT"
python3 rat-bench-main/experiments/analysis/bootstrap_intervals.py
