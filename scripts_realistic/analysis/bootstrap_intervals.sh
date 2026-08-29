#!/usr/bin/env bash
# Bootstrap 95% CIs (10,000 resamples) from results/ALL_metrics_per_example_zip_excluded.csv.
# Grouped by condition x case_number x attacker; ZIP already excluded upstream.
set -euo pipefail
# Stabilise torch<->juliacall: CorrectMatch runs Julia via juliacall, which can
# segfault if torch is imported first. Matches scripts/setup_correctmatch_fresh.py.
export PYTHON_JULIACALL_HANDLE_SIGNALS=yes
export PYTHON_JULIACALL_THREADS=1
REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
PARENT="$(cd "$REPO_ROOT/.." && pwd)"
cd "$PARENT"
python3 rat-bench-main/experiments/analysis/bootstrap_intervals.py
