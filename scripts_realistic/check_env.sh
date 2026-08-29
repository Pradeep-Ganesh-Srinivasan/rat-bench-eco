#!/usr/bin/env bash
# One-shot environment check: confirms all key imports work with no bus error.
# Sets the juliacall stability vars itself, so you never need to export them by hand.
set -euo pipefail
export PYTHON_JULIACALL_HANDLE_SIGNALS=yes
export PYTHON_JULIACALL_THREADS=1
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"
python -c "import spacy, en_core_web_lg, en_core_web_sm, correctmatch, openai, google.genai; print('all good - environment ready')"
