#!/usr/bin/env bash
# Stitch per-case evaluation fragments (results/<condition>/case{1,2,3}/...jsonl)
# into the combined 300-row per-condition file that final_metrics.py expects.
# Pure concatenation - no re-scoring. Idempotent. Skips conditions without a full set.
set -euo pipefail
# Stabilise torch<->juliacall: CorrectMatch runs Julia via juliacall, which can
# segfault if torch is imported first. Matches scripts/setup_correctmatch_fresh.py.
export PYTHON_JULIACALL_HANDLE_SIGNALS=yes
export PYTHON_JULIACALL_THREADS=1
REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO_ROOT"
python3 experiments/analysis/merge_case_fragments.py
