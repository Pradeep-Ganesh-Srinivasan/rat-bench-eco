#!/usr/bin/env bash
# Attack + score ONLY for Case 1. Reads the anonymised checkpoints from results/<condition>/case1/ (run the matching anonymise/case_1.sh first).
set -euo pipefail
# Stabilise torch<->juliacall: CorrectMatch runs Julia via juliacall, which can
# segfault if torch is imported first. Matches scripts/setup_correctmatch_fresh.py.
export PYTHON_JULIACALL_HANDLE_SIGNALS=yes
export PYTHON_JULIACALL_THREADS=1
REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO_ROOT"
export RATBENCH_CASE=1
export RATBENCH_STAGE=attack
FAILED=()
for s in no_anonymization presidio scrubadub tem anthropic_gpt41 anthropic_gemini25pro rescriber_gpt41 rescriber_gemini25pro; do
    echo ">>> [attack case 1] $s"
    if ! python3 experiments/phase3_evaluation/phase3_$s.py; then
        echo "!!! [attack case 1] $s FAILED - continuing with remaining conditions" >&2
        FAILED+=("$s")
    fi
done
if [ ${#FAILED[@]} -gt 0 ]; then
    echo ""
    echo "=== attack case 1: completed with failures in: ${FAILED[*]} ==="
    echo "(anthropic_gpt41 is EXPECTED to fail here unless its stored anonymised file already exists - see phase3_anthropic_gpt41.py)"
fi
