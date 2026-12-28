#!/usr/bin/env python3
"""Is anything running that a restart or shutdown would destroy?

`busy.py` prints one reason per line and exits 1 when busy, 0 when idle. idle_shutdown.py imports it.
"""
import fcntl
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

BASE = Path(os.environ["HELA3_BASE"])
WEBUI = f"http://127.0.0.1:{os.environ.get('TELA_WEBUI_PORT', '8771')}"
COMFYUI = os.environ.get("COMFYUI_URL", "http://127.0.0.1:8188")
OPS_LOCK = BASE / "run/ops.lock"
KEEP_FILE = BASE / "run/keep-until"

PROCESS_PATTERNS = [
    (re.compile(r"(^|/)tela render( |$)"), "tela render"),
    (re.compile(r"tela_(motion|image|video)\.py( |$)"), "tela-motion / tela-image / tela-video"),
    (re.compile(r"ab_compare\.py( |$)"), "对照测试"),
    (re.compile(r"extract_pose\.py( |$)"), "骨架提取"),
    (re.compile(r"download_models\.py( |$)"), "模型下载"),
    (re.compile(r"(^|/)ffmpeg "), "ffmpeg"),
    (re.compile(r"^(\S*/)?(rsync|tar|scp) "), "正在传输文件"),  # hela3-autodl pull
]


def get_json(url, timeout=3):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.load(r)


def webui_status():
    try:
        return get_json(WEBUI + "/api/status")
    except Exception:  # noqa: BLE001  not running / not answering
        return None


def process_reasons(proc=Path("/proc")):
    found = set()
    for d in proc.iterdir():
        if not d.name.isdigit() or int(d.name) == os.getpid():
            continue
        try:
            raw = (d / "cmdline").read_bytes()
        except OSError:
            continue
        cmd = raw.replace(b"\0", b" ").decode("utf-8", "replace")
        for pattern, label in PROCESS_PATTERNS:
            if pattern.search(cmd):
                found.add(label)
    return sorted(found)


def ops_locked():
    """A deploy / setup / download holds this lock."""
    try:
        with open(OPS_LOCK) as f:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except FileNotFoundError:
        return False
    except OSError:
        return True
    return False


def keep_until():
    try:
        return float(KEEP_FILE.read_text())
    except (OSError, ValueError):
        return 0.0


def gpu_utilization():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10)
        return max(int(x) for x in out.stdout.split())
    except (OSError, ValueError, subprocess.SubprocessError):
        return 0  # no-GPU boot


def reasons(status=None, own_lock=False):
    """Work that must not be interrupted. ``own_lock``: the caller holds the ops lock itself."""
    status = webui_status() if status is None else status
    out = []
    if status:
        jobs = status.get("jobs") or {}
        n = int(jobs.get("running", 0)) + int(jobs.get("queued", 0))
        if n:
            out.append(f"WebUI 有 {n} 个任务在跑或排队")
        elif status.get("active_requests"):
            out.append("WebUI 正在传输文件")
        if status.get("module_downloads"):
            out.append("WebUI 正在下载模块")
    try:
        q = get_json(COMFYUI + "/queue")
        if q.get("queue_running") or q.get("queue_pending"):
            out.append("ComfyUI 有任务")
    except Exception:  # noqa: BLE001
        pass
    out += process_reasons()
    if not own_lock and ops_locked():
        out.append("正在部署 / 安装 / 下载模型")
    return out


def main():
    found = reasons(own_lock="--own-lock" in sys.argv)
    for r in found:
        print(r)
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
