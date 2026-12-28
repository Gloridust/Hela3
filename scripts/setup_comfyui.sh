#!/usr/bin/env bash
# Install ComfyUI with everything the bundled workflows need: ComfyUI and two node packs at the tested commits, the
# h3_tools nodes, the workflows themselves, and optionally the models.
# Existing files are never overwritten; workflows you already have under the same name are left alone.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
COMFYUI_DIR="${COMFYUI_DIR:-$HOME/Documents/Github/ComfyUI}"
TELA_MODELS="${TELA_MODELS:-$HOME/.tela/models}"
PYTHON="${PYTHON:-python3}"
GROUPS_WANTED=(); YES=(); DRY=()
usage() {
  cat <<EOF
Usage: bash scripts/setup_comfyui.sh [--models comfyui] [--models scail2] [--models qwen-image] [--yes] [--dry-run]
  --models GROUP   also download this group (repeatable): comfyui = H3 workflows, scail2 = workflows 7 and 8, qwen-image = pictures
  --yes            do not ask before downloading models
  --dry-run        only show what would be done
Env: COMFYUI_DIR (default ~/Documents/Github/ComfyUI), TELA_MODELS, PYTHON (3.10-3.13, for a new environment)
EOF
}
while [ $# -gt 0 ]; do
  case "$1" in
    --models) GROUPS_WANTED+=("${2:?--models needs a group}"); shift ;;
    --yes | -y) YES=(--yes) ;;
    --dry-run) DRY=(--dry-run) ;;
    -h | --help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
  esac
  shift
done

run() { if [ ${#DRY[@]} -gt 0 ]; then echo "  [dry-run] $*"; else "$@"; fi; }
clone() { # repo commit directory
  set -- "$1" "$2" "${3%/}"
  if [ -d "$3" ]; then echo "  already there: $3"; return; fi
  run git clone --filter=blob:none "$1" "$3"
  run git -C "$3" checkout -q "$2"
}

echo "[1/5] ComfyUI in $COMFYUI_DIR"
while IFS=$'\t' read -r where repo commit; do
  clone "$repo" "$commit" "$COMFYUI_DIR/${where#.}"
done < <("$PYTHON" - "$REPO/manifest.json" <<'PY'
import json, sys
c = json.load(open(sys.argv[1]))["comfyui"]
print(".", c["repo"], c["commit"], sep="\t")
for n in c["nodes"]:
    print("custom_nodes/" + n["name"], n["repo"], n["commit"], sep="\t")
PY
)

echo "[2/5] Python environment"
if [ -x "$COMFYUI_DIR/.venv/bin/python" ]; then echo "  already there: $COMFYUI_DIR/.venv"
else
  run "$PYTHON" -m venv "$COMFYUI_DIR/.venv"
  run "$COMFYUI_DIR/.venv/bin/python" -m pip install -r "$COMFYUI_DIR/requirements.txt" \
    -r "$COMFYUI_DIR/custom_nodes/ComfyUI-VideoHelperSuite/requirements.txt" -r "$COMFYUI_DIR/custom_nodes/ComfyUI-GGUF/requirements.txt"
fi

echo "[3/5] h3_tools nodes and workflows"
for pair in "h3_tools:custom_nodes/h3_tools" "user_h3:user/h3"; do
  target="$COMFYUI_DIR/${pair#*:}"
  if [ -e "$target" ]; then echo "  already there: $target"; else run mkdir -p "$(dirname "$target")"; run cp -a "$REPO/comfyui/${pair%%:*}" "$target"; fi
done
run mkdir -p "$COMFYUI_DIR/user/default/workflows"
for f in "$REPO"/comfyui/workflows/*.json; do
  target="$COMFYUI_DIR/user/default/workflows/$(basename "$f")"
  if [ -e "$target" ]; then echo "  already there: $(basename "$f")"; else run cp "$f" "$target"; fi
done

echo "[4/5] Shared models (ComfyUI also reads $TELA_MODELS)"
if [ -e "$COMFYUI_DIR/extra_model_paths.yaml" ]; then
  if grep -q "$TELA_MODELS" "$COMFYUI_DIR/extra_model_paths.yaml"; then echo "  already set up"
  else echo "  extra_model_paths.yaml exists; add the block from comfyui/extra_model_paths.yaml.in yourself"; fi
elif [ ${#DRY[@]} -gt 0 ]; then echo "  [dry-run] write $COMFYUI_DIR/extra_model_paths.yaml"
else sed "s|@TELA_MODELS@|$TELA_MODELS|" "$REPO/comfyui/extra_model_paths.yaml.in" >"$COMFYUI_DIR/extra_model_paths.yaml"; echo "  written"; fi

echo "[5/5] Models"
if [ ${#GROUPS_WANTED[@]} -eq 0 ]; then
  echo "  skipped; later: python3 download_models.py comfyui --dest-comfyui $COMFYUI_DIR/models --yes"
else
  "$PYTHON" "$REPO/download_models.py" "${GROUPS_WANTED[@]}" --dest-comfyui "$COMFYUI_DIR/models" --dest-tela "$TELA_MODELS" "${YES[@]}" "${DRY[@]}"
fi
echo "Done. Start it with: bash scripts/comfyui_ctl.sh open"
