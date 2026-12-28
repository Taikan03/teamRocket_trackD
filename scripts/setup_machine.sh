#!/usr/bin/env bash
# setup_machine.sh: run once per machine, after rebuild_candidate.sh and scripts/install.sh.
# Installs the evaluation requirements and records the hardware/software of this machine.
set -euo pipefail
source "$(dirname "$0")/lib.sh"

[[ -d "$REPO_DIR/.venv" ]] || { echo "Missing $REPO_DIR/.venv: run scripts/install.sh first." >&2; exit 1; }
mkdir -p "$REPO_DIR/runs"

activate_venv
cd "$REPO_DIR"
echo "== Installing evaluation requirements"
pip install -r requirements-eval.txt

echo "== Recording hardware and software"
mkdir -p "$HOME/machine_info"
nvidia-smi > "$HOME/machine_info/hardware.txt"
nvidia-smi -q > "$HOME/machine_info/hardware_full.txt"
python -c "import torch; print(torch.__version__, torch.version.cuda)" > "$HOME/machine_info/torch.txt"
python -m pip freeze > "$HOME/machine_info/packages.txt"
df -h /root > "$HOME/machine_info/disk.txt"
grep -m1 "Product Name" "$HOME/machine_info/hardware_full.txt" || true
echo "Setup done. Next: bash scripts/preflight.sh"
