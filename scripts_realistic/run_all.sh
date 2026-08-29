#!/usr/bin/env bash
# Canonical full pipeline: every condition over ALL three cases (combined per-condition
# outputs), then the ZIP-excluded analysis. This is the path that reproduces the thesis
# numbers, because analysis (final_metrics.py) expects the combined 300-row files.
#
# The per-case anonymise/ and attack/ wrappers are a DEBUG convenience: they isolate one
# case and write to results/<condition>/case<N>/, so they are not used here.
#
# Requires OPENAI_API_KEY and GEMINI_API_KEY, and CorrectMatch installed.
set -euo pipefail
# Stabilise torch<->juliacall: CorrectMatch runs Julia via juliacall, which can
# segfault if torch is imported first. Matches scripts/setup_correctmatch_fresh.py.
export PYTHON_JULIACALL_HANDLE_SIGNALS=yes
export PYTHON_JULIACALL_THREADS=1
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$HERE/.." && pwd)"
cd "$REPO_ROOT"

# 1) Generation (optional; transcripts already ship under data/hf_realistic/)
for s in case_1 case_2 case_3; do bash "$HERE/generate/$s.sh"; done

# 2) Full evaluation: each condition over all 3 cases -> combined per-condition files
for c in no_anonymization presidio scrubadub tem \
         anthropic_gpt41 anthropic_gemini25pro rescriber_gpt41 rescriber_gemini25pro; do
    echo ">>> [evaluate all cases] $c"
    python3 experiments/phase3_evaluation/phase3_$c.py
done

# 3) ZIP-excluded analysis (final_metrics -> bootstrap CIs per condition x case x attacker)
bash "$HERE/analysis/bootstrap_cases.sh"
