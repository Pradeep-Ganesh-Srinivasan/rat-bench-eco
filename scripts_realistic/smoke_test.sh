#!/usr/bin/env bash
# Smoke test: exercise the whole per-case pipeline (all anonymisers, both attackers)
# on a tiny subset, WITHOUT touching your real data, checkpoints, or results.
#
# It copies the repo to a temp dir (excluding results/), truncates each case file to
# N rows, then runs anonymise + attack for all three cases. Your working repo is untouched.
#
# Usage:   bash scripts_realistic/smoke_test.sh [N]      (N = rows per case, default 2)
# Needs:   OPENAI_API_KEY and GEMINI_API_KEY exported, and CorrectMatch installed.
set -euo pipefail
# Stabilise torch<->juliacall: CorrectMatch runs Julia via juliacall, which can
# segfault if torch is imported first. Matches scripts/setup_correctmatch_fresh.py.
export PYTHON_JULIACALL_HANDLE_SIGNALS=yes
export PYTHON_JULIACALL_THREADS=1

N="${1:-2}"
SRC="$(cd "$(dirname "$0")/.." && pwd)"
TMP="$(mktemp -d)/rat-bench-main"

echo "[smoke] copying repo -> $TMP (excluding results/) ..."
mkdir -p "$TMP"
cp -r "$SRC"/. "$TMP"/
rm -rf "$TMP/results"          # start clean; never reads or writes your real results

cd "$TMP"
for c in 1 2 3; do
    f="data/hf_realistic/level_4_case${c}.jsonl"
    head -n "$N" "$f" > "$f.tmp" && mv "$f.tmp" "$f"
    echo "[smoke] case $c truncated to $(wc -l < "$f") rows"
done

echo "[smoke] === ANONYMISE (all conditions) for each case ==="
for c in 1 2 3; do bash scripts_realistic/anonymise/case_${c}.sh; done

echo "[smoke] === ATTACK (all conditions, both attackers) for each case ==="
for c in 1 2 3; do bash scripts_realistic/attack/case_${c}.sh; done

echo ""
echo "[smoke] === RESULT: evaluation fragments produced (expect $N rows each) ==="
find results -path "*/case*/*_evaluation_rows_*.jsonl" | sort | while read -r f; do
    echo "  $f -> $(wc -l < "$f") rows"
done

echo ""
echo "[smoke] PASS if every condition x case produced a fragment with $N rows."
echo "[smoke] Isolated test copy left at: $TMP"
echo "[smoke] Delete it when done:  rm -rf $(dirname "$TMP")"
