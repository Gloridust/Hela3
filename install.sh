#!/usr/bin/env bash
# Hela3 installer: wires the repo's scripts, presets, wrappers, systemd services,
# desktop entry and mask Python environment into the current user's HOME.
# It does NOT download large model weights (use download_models.py for that).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WITH_TELA=0
FRESH_VENV=0
NO_VENV=0
NO_SERVICES=0
NO_DESKTOP=0
DO_RESTART=0
DO_START=0
DO_DRY_RUN=0
COMFYUI_HELPERS=0

usage() {
  cat <<'EOF'
Usage: bash install.sh [options]
  --with-tela           install pinned Tela v0.5.26 engine if missing (official release)
  --fresh-venv          create ~/.local/share/hela3/venv instead of reusing legacy venv
  --no-venv             skip mask venv setup (set TELA_MASK_PYTHON yourself for outfit/background)
  --no-services         do not install/enable systemd user services
  --no-desktop          do not install the desktop entry
  --start               start services after install (default: only start if inactive)
  --restart             restart services after install (only when no GPU job is running)
  --comfyui-helpers     copy bundled h3_tools + user_h3 helpers into COMFYUI_DIR if missing
  --dry-run             print what would change without writing anything
  -h, --help

Env overrides:
  TELA_MODELS (default ~/.tela/models), TELA_OUTPUT_DIR (default ~/tela-output),
  COMFYUI_DIR (default ~/Documents/Github/ComfyUI), COMFYUI_MODELS,
  TELA_BIN, TELA_MASK_PYTHON, PYTHON_BIN
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --with-tela) WITH_TELA=1; shift ;;
    --fresh-venv) FRESH_VENV=1; shift ;;
    --no-venv) NO_VENV=1; shift ;;
    --no-services) NO_SERVICES=1; shift ;;
    --no-desktop) NO_DESKTOP=1; shift ;;
    --start) DO_START=1; shift ;;
    --restart) DO_RESTART=1; shift ;;
    --comfyui-helpers) COMFYUI_HELPERS=1; shift ;;
    --dry-run) DO_DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "install.sh: unknown option '$1'" >&2; usage >&2; exit 2 ;;
  esac
done

HOME_DIR="$HOME"
PYTHON_BIN="${PYTHON_BIN:-$(command -v python3 || true)}"
[ -n "$PYTHON_BIN" ] || { echo "python3 not found" >&2; exit 1; }
BIN_DIR="$HOME_DIR/.local/bin"
HELA3_STATE="$HOME_DIR/.local/share/hela3"
VENV_DIR="$HELA3_STATE/venv"
PRESET_DIR="$HOME_DIR/.local/presets"
CONFIG_DIR="${XDG_CONFIG_HOME:-$HOME_DIR/.config}"
SYSTEMD_DIR="$CONFIG_DIR/systemd/user"
ENV_DIR="$CONFIG_DIR/environment.d"
APPS_DIR="$HOME_DIR/.local/share/applications"

TELA_MODELS="${TELA_MODELS:-$HOME_DIR/.tela/models}"
TELA_OUTPUT_DIR="${TELA_OUTPUT_DIR:-$HOME_DIR/tela-output}"
COMFYUI_DIR="${COMFYUI_DIR:-$HOME_DIR/Documents/Github/ComfyUI}"
COMFYUI_MODELS="${COMFYUI_MODELS:-$COMFYUI_DIR/models}"
TELA_BIN="${TELA_BIN:-$HOME_DIR/.local/bin/tela}"
TELA_RECIPES="$PRESET_DIR/recipes.json"
MASK_PYTHON="${TELA_MASK_PYTHON:-$VENV_DIR/bin/python}"

TMPD="$(mktemp -d)"
cleanup() { find "$TMPD" -mindepth 1 -depth -delete 2>/dev/null || true; rmdir "$TMPD" 2>/dev/null || true; }
trap cleanup EXIT

say() { printf '%b\n' "$*"; }

run_step() {
  if [ "$DO_DRY_RUN" -eq 1 ]; then echo "[dry-run] $*"; else "$@"; fi
}

install_file() { # src dst mode
  local src="$1" dst="$2" mode="$3"
  if [ "$DO_DRY_RUN" -eq 1 ]; then
    echo "[dry-run] install $dst"
    return 0
  fi
  mkdir -p "$(dirname "$dst")"
  if [ -e "$dst" ] || [ -L "$dst" ]; then
    if [ -f "$dst" ] && cmp -s "$src" "$dst"; then
      chmod "$mode" "$dst" 2>/dev/null || true
      return 0
    fi
    local bak="$dst.bak-$(date +%Y%m%d-%H%M%S)"
    cp -a "$dst" "$bak"
    echo "  backup $bak"
  fi
  cp "$src" "$dst.tmp.$$"
  chmod "$mode" "$dst.tmp.$$"
  mv "$dst.tmp.$$" "$dst"
  echo "  installed $dst"
}

render_template() { # template out
  local src="$1" out="$2"
  "$PYTHON_BIN" - "$src" "$out" "$HOME_DIR" "$REPO" "$PYTHON_BIN" "$MASK_PYTHON" "$TELA_MODELS" "$COMFYUI_MODELS" "$TELA_OUTPUT_DIR" "$TELA_RECIPES" "$TELA_BIN" <<'PY'
import sys
src, dst, home, repo, py, mask, tmodels, cmodels, outdir, recipes, telabin = sys.argv[1:12]
text = open(src, encoding="utf-8").read()
for key, val in {
    "HOME": home, "REPO": repo, "PYTHON": py, "MASK_PYTHON": mask,
    "TELA_MODELS": tmodels, "COMFYUI_MODELS": cmodels,
    "TELA_OUTPUT_DIR": outdir, "TELA_RECIPES": recipes, "TELA_BIN": telabin,
}.items():
    text = text.replace("@" + key + "@", val)
open(dst, "w", encoding="utf-8").write(text)
PY
}

write_wrapper() { # name target-script-or-repo-dispatcher
  local name="$1" script="$2"
  local tmp="$TMPD/wrap-$name"
  cat > "$tmp" <<EOF
#!/usr/bin/env bash
export HELA3_HOME="$REPO"
exec "$PYTHON_BIN" "$REPO/$script" "\$@"
EOF
  install_file "$tmp" "$BIN_DIR/$name" 755
}

say "Hela3 installer"
say "  repo:           $REPO"
say "  Tela models:    $TELA_MODELS"
say "  ComfyUI models: $COMFYUI_MODELS"
say "  outputs:        $TELA_OUTPUT_DIR"
[ "$DO_DRY_RUN" -eq 1 ] && say "  (dry-run mode: no changes will be written)"

# 1. Tela engine
if [ "$WITH_TELA" -eq 1 ]; then
  say "\n[1/6] Tela engine"
  if [ "$DO_DRY_RUN" -eq 1 ]; then
    run_step bash "$REPO/scripts/install_tela.sh" --dry-run
  else
    bash "$REPO/scripts/install_tela.sh" || echo "warning: Tela engine install failed; run scripts/install_tela.sh manually" >&2
  fi
else
  if [ -x "$TELA_BIN" ]; then
    say "\n[1/6] Tela engine: $("$TELA_BIN" --version 2>/dev/null | head -1 || echo present)"
  else
    say "\n[1/6] Tela engine: missing (re-run with --with-tela or run scripts/install_tela.sh)"
  fi
fi

# 2. Mask python venv
say "\n[2/6] Mask Python environment"
if [ "$NO_VENV" -eq 1 ]; then
  say "  skipped (--no-venv); TELA_MASK_PYTHON=$MASK_PYTHON"
elif [ -x "$VENV_DIR/bin/python" ]; then
  say "  using existing venv: $VENV_DIR"
elif [ "$FRESH_VENV" -eq 0 ] && [ -x "$HOME_DIR/tools/replica-eval/.venv/bin/python" ]; then
  say "  reusing legacy venv via symlink: $VENV_DIR -> $HOME_DIR/tools/replica-eval/.venv"
  if [ "$DO_DRY_RUN" -eq 0 ]; then
    mkdir -p "$HELA3_STATE"
    ln -s "$HOME_DIR/tools/replica-eval/.venv" "$VENV_DIR"
  fi
elif [ "$DO_DRY_RUN" -eq 1 ]; then
  say "  [dry-run] python3 -m venv $VENV_DIR && pip install -r requirements-mask.txt"
else
  say "  creating venv at $VENV_DIR ..."
  "$PYTHON_BIN" -m venv "$VENV_DIR"
  if "$VENV_DIR/bin/pip" install --disable-pip-version-check -q -r "$REPO/requirements-mask.txt" -i https://pypi.org/simple; then
    say "  mask venv ready"
  else
    say "  warning: pip install failed; outfit/background masks need mediapipe+opencv (set TELA_MASK_PYTHON)" >&2
  fi
fi
if [ -x "$MASK_PYTHON" ]; then
  say "  TELA_MASK_PYTHON=$MASK_PYTHON"
fi

# 3. Presets & wrappers
say "\n[3/6] Presets and CLI wrappers"
mkdir -p "$TMPD/presets"
for f in "$REPO"/presets/*; do
  [ -f "$f" ] || continue
  install_file "$f" "$PRESET_DIR/$(basename "$f")" 644
done
write_wrapper tela-image scripts/tela_image.py
write_wrapper tela-module scripts/tela_modules.py
write_wrapper tela-motion scripts/tela_motion.py
write_wrapper tela-pose scripts/extract_pose.py
write_wrapper hela3 hela3.py
install_file "$REPO/scripts/open_webui.sh" "$BIN_DIR/tela-open-webui" 755
# ensure scripts themselves are executable (for symlink/direct invocation)
if [ "$DO_DRY_RUN" -eq 0 ]; then
  chmod +x "$REPO"/scripts/*.py "$REPO"/scripts/*.sh "$REPO"/download_models.py "$REPO"/hela3.py 2>/dev/null || true
fi

# 4. Environment + desktop entry
say "\n[4/6] Environment config and desktop entry"
render_template "$REPO/config/90-tela.conf.in" "$TMPD/90-tela.conf"
install_file "$TMPD/90-tela.conf" "$ENV_DIR/90-tela.conf" 644
if [ "$NO_DESKTOP" -eq 0 ]; then
  render_template "$REPO/desktop/tela-webui.desktop.in" "$TMPD/tela-webui.desktop"
  install_file "$TMPD/tela-webui.desktop" "$APPS_DIR/tela-webui.desktop" 644
  if [ "$DO_DRY_RUN" -eq 0 ] && command -v update-desktop-database >/dev/null 2>&1; then
    update-desktop-database "$APPS_DIR" >/dev/null 2>&1 || true
  fi
else
  say "  skipped desktop entry (--no-desktop)"
fi
say "  note: ~/.config/environment.d applies after next graphical login"

# 5. systemd user services
say "\n[5/6] systemd user services"
if [ "$NO_SERVICES" -eq 1 ]; then
  say "  skipped (--no-services)"
else
  render_template "$REPO/systemd/tela-serve.service.in" "$TMPD/tela-serve.service"
  render_template "$REPO/systemd/tela-webui.service.in" "$TMPD/tela-webui.service"
  install_file "$TMPD/tela-serve.service" "$SYSTEMD_DIR/tela-serve.service" 644
  install_file "$TMPD/tela-webui.service" "$SYSTEMD_DIR/tela-webui.service" 644
  if [ "$DO_DRY_RUN" -eq 0 ]; then
    export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
    export DBUS_SESSION_BUS_ADDRESS="${DBUS_SESSION_BUS_ADDRESS:-unix:path=$XDG_RUNTIME_DIR/bus}"
    if systemctl --user show-environment >/dev/null 2>&1; then
      systemctl --user daemon-reload || true
      systemctl --user enable tela-serve.service tela-webui.service || true
      if [ "$DO_RESTART" -eq 1 ]; then
        systemctl --user restart tela-serve.service tela-webui.service
        say "  restarted tela-serve.service + tela-webui.service"
      elif [ "$DO_START" -eq 1 ]; then
        systemctl --user start tela-serve.service tela-webui.service
        say "  started tela-serve.service + tela-webui.service"
      else
        for svc in tela-serve.service tela-webui.service; do
          if systemctl --user is-active --quiet "$svc"; then
            say "  $svc already active (not restarted; use --restart when idle)"
          else
            systemctl --user start "$svc" || say "  warning: could not start $svc"
            say "  started $svc"
          fi
        done
      fi
    else
      say "  systemd user session not available; units written but not enabled"
    fi
  fi
fi

# 6. Optional ComfyUI helpers for pose mode
say "\n[6/6] ComfyUI pose helpers"
if [ "$COMFYUI_HELPERS" -eq 1 ]; then
  if [ ! -d "$COMFYUI_DIR" ]; then
    say "  COMFYUI_DIR does not exist: $COMFYUI_DIR (clone ComfyUI first)"
  else
    if [ ! -d "$COMFYUI_DIR/custom_nodes/h3_tools" ]; then
      run_step cp -a "$REPO/comfyui/h3_tools" "$COMFYUI_DIR/custom_nodes/h3_tools"
      say "  installed h3_tools -> $COMFYUI_DIR/custom_nodes/h3_tools"
    else
      say "  h3_tools already exists (left untouched)"
    fi
    if [ ! -f "$COMFYUI_DIR/user/h3/build.py" ]; then
      run_step mkdir -p "$COMFYUI_DIR/user"
      run_step cp -a "$REPO/comfyui/user_h3" "$COMFYUI_DIR/user/h3"
      say "  installed user/h3 helpers -> $COMFYUI_DIR/user/h3"
    else
      say "  user/h3/build.py already exists (left untouched)"
    fi
    say "  note: pose mode also needs VideoHelperSuite (VHS_VideoCombine) and the 'pose' model group"
  fi
else
  say "  skipped (use --comfyui-helpers to copy bundled h3_tools/user_h3 into an existing ComfyUI)"
fi

say "\nInstalled. Next steps:"
if [ ! -x "$TELA_BIN" ]; then
  say "  - Install Tela: bash \"$REPO/scripts/install_tela.sh\""
fi
say "  - Download models: python3 \"$REPO/download_models.py\" core styles   (or: hela3 download all)"
say "  - Check status:    hela3 doctor   /   hela3 download --check core styles"
say "  - Open WebUI:      hela3 webui    (http://127.0.0.1:8771/)"
say "  - Re-login or restart session to apply environment.d changes."
