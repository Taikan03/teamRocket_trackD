#!/usr/bin/env bash
# run_queue.sh [SEED ...]   e.g.  bash scripts/run_queue.sh 1338 1339
# Runs the seeds back to back. Stop cleanly after the current run: touch ~/STOP_QUEUE
# A failed run stops the queue.
D="$(dirname "$0")"
SEEDS=("$@"); [[ ${#SEEDS[@]} -gt 0 ]] || SEEDS=(1338 1339)
for s in "${SEEDS[@]}"; do
  if [[ -e "$HOME/STOP_QUEUE" ]]; then echo "STOP_QUEUE found: stopping before seed $s"; break; fi
  echo "######## $(date -Is) START seed $s"
  bash "$D/run_replicate.sh" "$s" || { echo "######## seed $s FAILED: queue stopped"; exit 1; }
done
echo "######## $(date -Is) QUEUE FINISHED"
