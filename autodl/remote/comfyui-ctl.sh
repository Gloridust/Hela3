#!/usr/bin/env bash
# ComfyUI start/stop for containers without systemd (pose extraction for motion transfer).
# Same contract as COMFYUI_CTL in scripts/webui.py: `start` returns once the API answers.
set -euo pipefail
# shellcheck source=env.sh
. "$(dirname "${BASH_SOURCE[0]}")/env.sh"
PIDFILE="$HELA3_BASE/run/comfyui.pid"
LOG="$HELA3_BASE/logs/comfyui.log"

up() { curl -sf -m 2 "$COMFYUI_URL/system_stats" >/dev/null; }
alive() { [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; }

case "${1:-status}" in
  start)
    if up; then echo "already running"; exit 0; fi
    [ -x "$COMFYUI_DIR/.venv/bin/python" ] || { echo "ComfyUI not installed: run setup --with-motion" >&2; exit 1; }
    mkdir -p "$HELA3_BASE/run" "$HELA3_BASE/logs"
    cd "$COMFYUI_DIR"
    # 9>&- : do not inherit the deploy lock of the calling shell
    setsid nohup .venv/bin/python main.py --listen 127.0.0.1 --port 8188 >"$LOG" 2>&1 </dev/null 9>&- &
    echo $! > "$PIDFILE"
    for _ in $(seq 1 80); do
      if up; then echo ready; exit 0; fi
      alive || { echo "ComfyUI exited; last log lines:" >&2; tail -20 "$LOG" >&2; exit 1; }
      sleep 1
    done
    echo "ComfyUI not ready after 80 s, see $LOG" >&2; exit 1 ;;
  stop)
    if alive; then
      pid="$(cat "$PIDFILE")"
      kill -TERM -- "-$pid" 2>/dev/null || true
      for _ in $(seq 1 15); do alive || break; sleep 1; done
      if alive; then kill -KILL -- "-$pid" 2>/dev/null || true; fi
    fi
    rm -f "$PIDFILE"; echo stopped ;;
  status) if up; then echo running; else echo stopped; fi ;;
  *) echo "usage: $0 start|stop|status" >&2; exit 2 ;;
esac
