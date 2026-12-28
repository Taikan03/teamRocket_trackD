# lib.sh: shared helpers, sourced by the other scripts.
REPO_DIR="$HOME/miniple-challenge"   # patched v1.1.0 code; holds .venv, data/, runs/, baselines/

activate_venv() {
  if [[ -z "${VIRTUAL_ENV:-}" ]]; then
    # shellcheck disable=SC1091
    source "$REPO_DIR/.venv/bin/activate"
  fi
}

# check_sha DATA_DIR SHA_FILE name1 name2 ...
# Compares the sha256 of each named file in DATA_DIR with its entry in SHA_FILE (matched by basename).
check_sha() {
  local dir="$1" manifest="$2"; shift 2
  local ok=0 name expected actual
  for name in "$@"; do
    expected=$(awk -v f="$name" '{n=$2; sub(/^\*/,"",n); sub(/.*\//,"",n); if (n==f) {print $1; exit}}' "$manifest")
    if [[ -z "$expected" ]]; then echo "  $name: NOT IN MANIFEST $manifest"; ok=1; continue; fi
    if [[ ! -f "$dir/$name" ]]; then echo "  $name: MISSING in $dir"; ok=1; continue; fi
    actual=$(sha256sum "$dir/$name" | awk '{print $1}')
    if [[ "$actual" == "$expected" ]]; then echo "  $name: OK"; else echo "  $name: MISMATCH"; ok=1; fi
  done
  return $ok
}

# Files shared with the reference run (must match baselines/3b/data.sha256).
SHARED_FILES=(val_l2.bin stage1_l2.bin tokenizer.json)
