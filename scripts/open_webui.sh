#!/usr/bin/env bash
# Open the local Tela H3 WebUI in the default browser (starts user services if needed).
set -e
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
export DBUS_SESSION_BUS_ADDRESS="${DBUS_SESSION_BUS_ADDRESS:-unix:path=$XDG_RUNTIME_DIR/bus}"
systemctl --user start tela-serve.service tela-webui.service 2>/dev/null || true
xdg-open http://127.0.0.1:8771/ >/dev/null 2>&1 &
