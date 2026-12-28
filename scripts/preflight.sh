#!/usr/bin/env bash
# preflight.sh: cheap checks before using GPU hours. Exits non-zero if something is wrong.
source "$(dirname "$0")/lib.sh"
fail=0
bad() { echo "  FAIL: $*"; fail=1; }

echo "== GPU"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
[[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]] || bad "GPU is busy"

echo "== Disk (need >= 40 GB free)"
free_gb=$(df --output=avail -BG /root | tail -1 | tr -dc '0-9'); echo "  free: ${free_gb} GB"
(( free_gb >= 40 )) || bad "not enough free disk"

echo "== Track D patch"
if git -C "$REPO_DIR" diff --quiet -- train.py prepare_data.py; then
  bad "train.py / prepare_data.py are unchanged: apply patch/track_d_cooldown.patch"
elif grep -q '"l2", "l2", "l2", "l2", "qa", "style"' "$REPO_DIR/train.py"; then
  echo "  cooldown pattern 2/3 - 1/6 - 1/6: OK"
else
  bad "train.py is modified but does not contain the Track D cooldown pattern"
fi
[[ -f "$REPO_DIR/baselines/3b/data.sha256" ]] || bad "missing baselines/3b/data.sha256"

echo "== Data (shared files must match the course manifest)"
if [[ -d "$REPO_DIR/data/candidate_3b" ]]; then
  check_sha "$REPO_DIR/data/candidate_3b" "$REPO_DIR/baselines/3b/data.sha256" "${SHARED_FILES[@]}" || bad "shared data files"
  [[ -f "$REPO_DIR/data/candidate_3b/metadata.json" ]] || bad "data/candidate_3b/metadata.json missing"
else bad "data/candidate_3b missing"; fi

echo "== Evaluation scripts and flags used by eval_run.sh"
activate_venv
for s in evaluate_loss evaluate; do
  if [[ -f "$REPO_DIR/scripts/$s.py" ]]; then
    h=$(python "$REPO_DIR/scripts/$s.py" --help 2>&1 || true)
    for flag in --checkpoint --data-dir --batch-size --out; do
      grep -q -- "$flag" <<<"$h" && echo "  $s.py $flag: OK" || bad "$s.py has no $flag"
    done
  else bad "scripts/$s.py missing"; fi
done

echo "== Training flags used by run_replicate.sh"
h=$(cd "$REPO_DIR" && python train.py --help 2>&1 || true)
for flag in --data-dir --out-dir --stage1-tokens --decay-tokens --mix-start-tokens --micro-batch --grad-accum --seq-len --lr --muon-lr --warmup-tokens --attn --loss-backend --dtype --sampled-softmax --full-softmax-at-decay --compile --compile-mode --log-interval --eval-interval --eval-sequences --save-interval --seed; do
  grep -q -- "$flag" <<<"$h" || bad "train.py has no $flag"
done

(( fail == 0 )) && echo "PREFLIGHT OK" || { echo "PREFLIGHT FAILED"; exit 1; }
