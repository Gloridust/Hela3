# shellcheck shell=bash
# Environment for everything Hela3 runs on the server. Sourced, never executed.
# Order: paths -> machine profile -> $HELA3_BASE/config/local.env (server-side overrides).
HELA3_RELEASE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
HELA3_BASE="${HELA3_BASE:-$(cd "$HELA3_RELEASE/../.." && pwd -P)}"
export HELA3_BASE HELA3_RELEASE HELA3_HOME="$HELA3_RELEASE"

export TELA_BIN="$HELA3_BASE/engine/bin/tela"
export TELA_MODELS="$HELA3_BASE/models"
export TELA_MODULE_DIR="$HELA3_BASE/models/loras/sentinel7"
export TELA_OUTPUT_DIR="$HELA3_BASE/outputs"
export TELA_WEBUI_STATE="$HELA3_BASE/state/webui"
export TELA_CACHE="$HELA3_BASE/cache/tela"
export TELA_RECIPES="$HELA3_RELEASE/presets/recipes.json"
export TELA_MASK_PYTHON="$HELA3_BASE/venv-mask/bin/python"
export TELA_MOTION="$HELA3_BASE/bin/tela-motion"
export TELA_IMAGE="$HELA3_BASE/bin/tela-image"
export TELA_VIDEO="$HELA3_BASE/bin/tela-video"
export TELA_WEBUI_HOST=127.0.0.1
export TELA_WEBUI_PORT="${TELA_WEBUI_PORT:-8771}"
export COMFYUI_DIR="$HELA3_BASE/ComfyUI"
export COMFYUI_MODELS="$COMFYUI_DIR/models"
export COMFYUI_CTL="$HELA3_RELEASE/autodl/remote/comfyui-ctl.sh"
export COMFYUI_URL=http://127.0.0.1:8188
export PYTHONUNBUFFERED=1
# The system disk is only 30 GB: keep temp files and caches on the data disk.
export TMPDIR="$HELA3_BASE/tmp"
export XDG_CACHE_HOME="$HELA3_BASE/cache"
export no_proxy=127.0.0.1,localhost NO_PROXY=127.0.0.1,localhost

HELA3_PROFILE="${HELA3_PROFILE:-$(cat "$HELA3_BASE/config/profile" 2>/dev/null || echo rtx5090)}"
if [ ! -f "$HELA3_RELEASE/autodl/profiles/$HELA3_PROFILE.env" ]; then
  echo "unknown Hela3 profile: $HELA3_PROFILE" >&2
  return 1 2>/dev/null || exit 1
fi
# shellcheck disable=SC1090
. "$HELA3_RELEASE/autodl/profiles/$HELA3_PROFILE.env"
# shellcheck disable=SC1091
[ ! -f "$HELA3_BASE/config/local.env" ] || . "$HELA3_BASE/config/local.env"

# Non-interactive ssh does not read .bashrc, so AutoDL's miniconda is not on PATH.
if [ -z "${HELA3_PYTHON:-}" ]; then
  if [ -x /root/miniconda3/bin/python ]; then HELA3_PYTHON=/root/miniconda3/bin/python
  else HELA3_PYTHON="$(command -v python3)"; fi
fi
export HELA3_PYTHON
export PATH="$HELA3_BASE/bin:$HELA3_BASE/engine/bin:$HELA3_BASE/tools/bin:$PATH"
export LD_LIBRARY_PATH="$HELA3_BASE/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" # libEGL / libGLESv2 for mediapipe
