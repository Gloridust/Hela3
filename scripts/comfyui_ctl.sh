#!/usr/bin/env bash
# Start / stop a local ComfyUI as the systemd user unit "comfyui-h3", with a memory limit so that a runaway
# job ends ComfyUI and not the whole desktop.
#   comfyui_ctl.sh start|open|stop|restart|status|log
# Env: COMFYUI_DIR (default ~/Documents/Github/ComfyUI), COMFYUI_MEMORY (default 20G)
set -euo pipefail

UNIT=comfyui-h3
DIR="${COMFYUI_DIR:-$HOME/Documents/Github/ComfyUI}"
URL=http://127.0.0.1:8188
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
export DBUS_SESSION_BUS_ADDRESS="${DBUS_SESSION_BUS_ADDRESS:-unix:path=$XDG_RUNTIME_DIR/bus}"

# Measured on a 12 GB card with 30 GB of memory; larger cards can set COMFYUI_ARGS="" to use ComfyUI's own choices.
#   --disable-dynamic-vram --lowvram: otherwise the 32B text encoder is loaded into 12 GB and runs out of memory
#   --cache-none: releases each result once it is used; the default keeps 11 GB of encoder while the DiT loads
ARGS="${COMFYUI_ARGS---disable-dynamic-vram --lowvram --reserve-vram 2.0 --fast-disk --cache-none}"

up() { curl -sf -m 2 "$URL/system_stats" >/dev/null; }

start() {
  if up; then echo "already running: $URL"; return; fi
  [ -x "$DIR/.venv/bin/python" ] || { echo "ComfyUI not installed in $DIR; run scripts/setup_comfyui.sh" >&2; exit 1; }
  systemctl --user reset-failed "$UNIT" 2>/dev/null || true
  # shellcheck disable=SC2086
  systemd-run --user --unit="$UNIT" --collect -p MemoryMax="${COMFYUI_MEMORY:-20G}" -p MemorySwapMax=4G \
    --working-directory="$DIR" "$DIR/.venv/bin/python" main.py --listen 127.0.0.1 --port 8188 $ARGS
  for _ in $(seq 1 90); do
    if up; then echo "ready: $URL"; return; fi
    sleep 1
  done
  echo "not ready after 90 s; see: $0 log" >&2; exit 1
}

case "${1:-status}" in
  start) start ;;
  open) start && xdg-open "$URL" >/dev/null 2>&1 ;;
  stop) systemctl --user stop "$UNIT" 2>/dev/null || true; echo stopped ;;
  restart) systemctl --user stop "$UNIT" 2>/dev/null || true; start ;;
  status) if up; then echo running; else echo stopped; fi ;;
  log) journalctl --user -u "$UNIT" -n 200 --no-pager ;;
  *) echo "usage: $0 start|open|stop|restart|status|log" >&2; exit 2 ;;
esac
