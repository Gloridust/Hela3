#!/usr/bin/env bash
# Only for the older skeleton route of motion transfer; for the bundled workflows use scripts/setup_comfyui.sh.
# Prepare an existing ComfyUI for it:
#   - bundle h3_tools (H3LoadVideo) and user/h3/build.py if missing
#   - clone ComfyUI-VideoHelperSuite if missing (VHS_VideoCombine)
#   - download the pose model group (SDPose + RT-DETR into ComfyUI/models, INT8 DiT + ControlNet into ~/.tela/models)
# It does NOT download ComfyUI itself or its Python/torch environment.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
COMFYUI_DIR="${COMFYUI_DIR:-$HOME/Documents/Github/ComfyUI}"
YES=0
SKIP_VHS=0
DRY_RUN=0
for a in "$@"; do
  case "$a" in
    --yes|-y) YES=1 ;;
    --skip-vhs) SKIP_VHS=1 ;;
    --dry-run) DRY_RUN=1 ;;
    -h|--help)
      echo "Usage: bash scripts/setup_comfyui_motion.sh [--yes] [--skip-vhs] [--dry-run]"
      echo "Env: COMFYUI_DIR (default ~/Documents/Github/ComfyUI)"
      exit 0 ;;
    *) echo "setup_comfyui_motion.sh: unknown option '$a'" >&2; exit 2 ;;
  esac
done

if [ ! -d "$COMFYUI_DIR" ]; then
  cat >&2 <<EOF
ComfyUI directory not found: $COMFYUI_DIR
Hela3 does not redistribute ComfyUI + PyTorch. Install it first, for example:
  git clone https://github.com/comfyanonymous/ComfyUI.git "$COMFYUI_DIR"
  cd "$COMFYUI_DIR" && python3 -m venv .venv
  .venv/bin/pip install -r requirements.txt   # GPU PyTorch per your CUDA version
Then re-run: COMFYUI_DIR="$COMFYUI_DIR" bash "$0" --yes
EOF
  exit 1
fi

say() { printf '%b\n' "$*"; }
run() { if [ "$DRY_RUN" -eq 1 ]; then echo "[dry-run] $*"; else "$@"; fi; }

say "[pose] ComfyUI: $COMFYUI_DIR"

# 1) h3_tools
if [ -d "$COMFYUI_DIR/custom_nodes/h3_tools" ]; then
  say "  h3_tools already present (left untouched)"
else
  run mkdir -p "$COMFYUI_DIR/custom_nodes"
  run cp -a "$REPO/comfyui/h3_tools" "$COMFYUI_DIR/custom_nodes/h3_tools"
  say "  installed h3_tools -> $COMFYUI_DIR/custom_nodes/h3_tools"
fi

# 2) user/h3 helpers
if [ -f "$COMFYUI_DIR/user/h3/build.py" ]; then
  say "  user/h3/build.py already present (left untouched)"
else
  run mkdir -p "$COMFYUI_DIR/user"
  run cp -a "$REPO/comfyui/user_h3" "$COMFYUI_DIR/user/h3"
  say "  installed user/h3 -> $COMFYUI_DIR/user/h3"
fi

# 3) VideoHelperSuite
if [ "$SKIP_VHS" -eq 0 ]; then
  if [ -d "$COMFYUI_DIR/custom_nodes/ComfyUI-VideoHelperSuite" ]; then
    say "  ComfyUI-VideoHelperSuite already present"
  else
    run git clone --depth 1 https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite.git \
      "$COMFYUI_DIR/custom_nodes/ComfyUI-VideoHelperSuite"
    say "  cloned ComfyUI-VideoHelperSuite"
    say "  note: install its requirements into ComfyUI's venv if missing:"
    say "        $COMFYUI_DIR/.venv/bin/pip install -r $COMFYUI_DIR/custom_nodes/ComfyUI-VideoHelperSuite/requirements.txt"
  fi
fi

# 4) models
say "[pose] downloading motion models (ComfyUI SDPose/RT-DETR + Tela INT8 DiT/ControlNet)..."
if [ "$DRY_RUN" -eq 1 ]; then
  run python3 "$REPO/download_models.py" motion --dest-comfyui "$COMFYUI_DIR/models" --dry-run
else
  args=(motion --dest-comfyui "$COMFYUI_DIR/models")
  [ "$YES" -eq 1 ] && args+=(--yes)
  python3 "$REPO/download_models.py" "${args[@]}"
fi

say "\nMotion setup done. Start ComfyUI (~/bin/comfyui-h3.sh start or your own ComfyUI on 127.0.0.1:8188), then:"
say "  tela-motion --mode motion --photo image.png --video motion.mp4 --out out.mp4"
say "  (the WebUI starts/stops ~/bin/comfyui-h3.sh automatically for motion jobs)"
