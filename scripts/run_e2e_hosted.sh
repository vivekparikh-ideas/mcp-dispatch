#!/usr/bin/env bash
# Hosted Claude models on the end-to-end (BM25 shortlist) files, then scoring.
# Same coverage as the main comparison: Haiku on every set, Sonnet on the public set.
# Needs `pip install anthropic` and ANTHROPIC_API_KEY. Estimated total ~$0.60 (batch pricing).
# Add Sonnet on test_unseen with: SONNET_ALL=1 (~$4.30 more).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
jobs=("claude-haiku-5-5 test_unseen" "claude-haiku-5-5 public_test" "claude-haiku-5-5 test_unsupported"
      "claude-sonnet-5-5 public_test")
[[ "${SONNET_ALL:-}" == 1 ]] && jobs+=("claude-sonnet-5-5 test_unseen")
for j in "${jobs[@]}"; do
  read -r model test <<<"$j"
  in="data/eval/e2e/$test.bm25.jsonl"; out="data/eval/runs/$model/$test.bm25.jsonl"
  "$PY" -m src.evals.hosted --model "$model" --test "$in" --out "$out" --max-spend 5
  "$PY" -m src.evals.score --test "$in" --outputs "$out"
  "$PY" -m src.evals.score --test "$in" --outputs "$out" --guard
done
