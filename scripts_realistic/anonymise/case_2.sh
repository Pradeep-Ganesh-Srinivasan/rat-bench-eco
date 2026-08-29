#!/usr/bin/env bash
# Anonymise ONLY (all anonymisers) for Case 2. Writes anonymised checkpoints under results/<condition>/case2/.
set -euo pipefail
# Stabilise torch<->juliacall: CorrectMatch runs Julia via juliacall, which can
# segfault if torch is imported first. Matches scripts/setup_correctmatch_fresh.py.
export PYTHON_JULIACALL_HANDLE_SIGNALS=yes
export PYTHON_JULIACALL_THREADS=1
REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO_ROOT"
export RATBENCH_CASE=2
export RATBENCH_STAGE=anonymize
FAILED=()
for s in no_anonymization presidio scrubadub tem anthropic_gpt41 anthropic_gemini25pro rescriber_gpt41 rescriber_gemini25pro; do
    echo ">>> [anonymise case 2] $s"
    if [ "$s" = "anthropic_gpt41" ]; then
        # This condition has no anonymiser stage of its own (phase3_anthropic_gpt41.py
        # only attacks+scores a pre-existing checkpoint). phase3_anthropic_gpt41_anonymize.py
        # produces that checkpoint. It always processes the full dataset (not case-filtered),
        # so it is a one-off job: the first case_N.sh invocation that reaches it does the real
        # work; later invocations from other cases just confirm the checkpoint is complete.
        SCRIPT="experiments/phase3_evaluation/phase3_anthropic_gpt41_anonymize.py"
    else
        SCRIPT="experiments/phase3_evaluation/phase3_$s.py"
    fi
    if ! python3 "$SCRIPT"; then
        echo "!!! [anonymise case 2] $s FAILED - continuing with remaining conditions" >&2
        FAILED+=("$s")
    fi
done
if [ ${#FAILED[@]} -gt 0 ]; then
    echo ""
    echo "=== anonymise case 2: completed with failures in: ${FAILED[*]} ==="
    echo "(anthropic_gpt41 anonymises via phase3_anthropic_gpt41_anonymize.py; other failures need investigating)"
fi
