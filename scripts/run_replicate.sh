#!/usr/bin/env bash
# run_replicate.sh SEED: one Track D training run plus its evaluation. Run inside tmux.
#   code: ~/miniple-challenge (patched)   data: data/candidate_3b   output: runs/candidate_seed<SEED>
# Checks run before the output folder is created, so a failed check never blocks a retry.
set -euo pipefail
source "$(dirname "$0")/lib.sh"

SEED="${1:-}"
[[ "$SEED" =~ ^[0-9]+$ ]] || { echo "Usage: run_replicate.sh SEED" >&2; exit 2; }
DATA="data/candidate_3b"
OUT="runs/candidate_seed${SEED}"
cd "$REPO_DIR"
activate_venv

[[ ! -e "$OUT" ]] || { echo "$OUT already exists. Never reuse an output folder." >&2; exit 1; }
[[ -f "$DATA/metadata.json" ]] || { echo "Missing $DATA/metadata.json" >&2; exit 1; }
[[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]] || { echo "GPU busy." >&2; exit 1; }
check_sha "$DATA" baselines/3b/data.sha256 "${SHARED_FILES[@]}" || { echo "Checksum failure. Stop." >&2; exit 1; }
grep -q '"l2", "l2", "l2", "l2", "qa", "style"' train.py || { echo "Track D patch not applied. Stop." >&2; exit 1; }

mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1
echo "== $(date -Is) SEED=$SEED DATA=$DATA OUT=$OUT"
git rev-parse HEAD 2>/dev/null || true
cp "$HOME"/machine_info/* "$OUT/" 2>/dev/null || true

echo "== Validate data (CPU)"
CUDA_VISIBLE_DEVICES="" python -u train.py --data-dir "$DATA" --validate-data-only

echo "== Train (GPU)"
CUDA_VISIBLE_DEVICES=0 python -u train.py --data-dir "$DATA" --out-dir "$OUT" \
  --stage1-tokens 2100000000 --decay-tokens 900000000 --mix-start-tokens 1500000000 \
  --micro-batch 20 --grad-accum 4 --seq-len 2048 \
  --lr 6e-4 --muon-lr 8e-4 --warmup-tokens 10000000 \
  --attn flash --loss-backend liger --dtype bf16 \
  --sampled-softmax pr360 --full-softmax-at-decay \
  --compile --compile-mode max-autotune-no-cudagraphs \
  --log-interval 10 --eval-interval 250 --eval-sequences 128 --save-interval 1000 \
  --seed "$SEED"

[[ -f "$OUT/final_l3_mix.pt" ]] || { echo "Training produced no final_l3_mix.pt. Stop." >&2; exit 1; }

echo "== Evaluation (if it fails, the checkpoint is kept; re-run: bash scripts/eval_run.sh $SEED)"
if ! bash "$(dirname "$0")/eval_run.sh" "$SEED"; then
  echo "!! EVAL FAILED for $OUT. Checkpoint is intact."
fi
echo "== $(date -Is) DONE $OUT"
