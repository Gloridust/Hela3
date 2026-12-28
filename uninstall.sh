#!/usr/bin/env bash
# Uninstall Hela3 user integration (services, wrappers, desktop entry, env config).
# Model weights, outputs and presets are left untouched unless --purge is given for Hela3's own state dir.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PURGE=0
NO_SERVICES=0
for a in "$@"; do
  case "$a" in
    --purge) PURGE=1 ;;
    --no-services) NO_SERVICES=1 ;;
    -h|--help)
      echo "Usage: bash uninstall.sh [--purge] [--no-services]"
      echo "  --purge       also remove ~/.local/share/hela3 (only Hela3 venv/state, never legacy venv)"
      echo "  --no-services leave systemd user units untouched"
      exit 0 ;;
    *) echo "uninstall.sh: unknown option '$a'" >&2; exit 2 ;;
  esac
done

HOME_DIR="$HOME"
BIN_DIR="$HOME_DIR/.local/bin"
CONFIG_DIR="${XDG_CONFIG_HOME:-$HOME_DIR/.config}"
SYSTEMD_DIR="$CONFIG_DIR/systemd/user"
ENV_DIR="$CONFIG_DIR/environment.d"
APPS_DIR="$HOME_DIR/.local/share/applications"

echo "Uninstalling Hela3 integration for repo: $REPO"
if [ "$NO_SERVICES" -eq 0 ]; then
  export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
  export DBUS_SESSION_BUS_ADDRESS="${DBUS_SESSION_BUS_ADDRESS:-unix:path=$XDG_RUNTIME_DIR/bus}"
  if systemctl --user show-environment >/dev/null 2>&1; then
    systemctl --user disable --now tela-serve.service tela-webui.service 2>/dev/null || true
  fi
  for u in "$SYSTEMD_DIR/tela-serve.service" "$SYSTEMD_DIR/tela-webui.service"; do
    if [ -f "$u" ] && grep -q "$REPO" "$u"; then
      rm -f "$u"
      echo "  removed $u"
    fi
  done
  if systemctl --user show-environment >/dev/null 2>&1; then
    systemctl --user daemon-reload || true
  fi
fi

# Remove wrappers only if they point at this repo
for name in tela-image tela-video tela-module tela-motion hela3; do
  f="$BIN_DIR/$name"
  if [ -f "$f" ] && grep -q "HELA3_HOME=\"$REPO\"" "$f" 2>/dev/null; then
    rm -f "$f"
    echo "  removed $f"
  elif [ -L "$f" ] && readlink "$f" | grep -q "$REPO"; then
    rm -f "$f"
    echo "  removed $f"
  fi
done
f="$BIN_DIR/tela-open-webui"
if [ -f "$f" ] && cmp -s "$f" "$REPO/scripts/open_webui.sh"; then
  rm -f "$f"; echo "  removed $f"
fi

f="$ENV_DIR/90-tela.conf"
if [ -f "$f" ] && grep -q "$REPO" "$f"; then
  rm -f "$f"; echo "  removed $f"
fi
f="$APPS_DIR/tela-webui.desktop"
if [ -f "$f" ] && grep -q "$REPO" "$f"; then
  rm -f "$f"; echo "  removed $f"
  command -v update-desktop-database >/dev/null 2>&1 && update-desktop-database "$APPS_DIR" >/dev/null 2>&1 || true
fi

if [ "$PURGE" -eq 1 ]; then
  state="$HOME_DIR/.local/share/hela3"
  if [ -L "$state/venv" ]; then
    rm -f "$state/venv"; echo "  removed symlink $state/venv"
  fi
  if [ -d "$state" ]; then
    # remove only Hela3's own state directory contents (venv etc.); legacy venv outside is untouched
    find "$state" -mindepth 1 -depth -delete 2>/dev/null || true
    rmdir "$state" 2>/dev/null || true
    echo "  removed $state"
  fi
fi

echo "Done. Presets ($HOME_DIR/.local/presets), models (~/.tela/models), outputs (~/tela-output) and the repo are kept."
