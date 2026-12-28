#!/usr/bin/env bash
# eval_run.sh SEED: validation loss + four benchmarks for runs/candidate_seed<SEED>. Safe to re-run.
set -euo pipefail
source "$(dirname "$0")/lib.sh"
SEED="${1:?seed}"
activate_venv
cd "$REPO_DIR"
OUT="runs/candidate_seed${SEED}"; CKPT="$OUT/final_l3_mix.pt"
[[ -f "$CKPT" ]] || { echo "No $CKPT" >&2; exit 1; }
echo "== Final validation loss (full vocabulary, batch 20)"
python scripts/evaluate_loss.py --checkpoint "$CKPT" --data-dir baselines/validation --batch-size 20 --out "$OUT/validation.json"
echo "== Four benchmarks (full suite)"
python scripts/evaluate.py --checkpoint "$CKPT" --data-dir baselines/validation --batch-size 8 --out "$OUT/evaluation.json"
echo "== eval done for $OUT"
