#!/usr/bin/env python3
"""Shut the AutoDL instance down after N idle minutes (pay-as-you-go billing stops at power-off).

Off unless HELA3_IDLE_SHUTDOWN_MINUTES > 0. "Idle" means: no WebUI job / upload / download, no tela,
ffmpeg, model download or deploy, GPU utilization low, and no `keep` period. Before powering off it
puts the WebUI into drain mode, checks everything again and verifies finished outputs are on disk.
"""
import argparse
import json
import os
import subprocess
import time
from datetime import datetime
from pathlib import Path

import busy

STATE_DIR = Path(os.environ.get("TELA_WEBUI_STATE", busy.BASE / "state/webui"))
OUT_ROOT = Path(os.environ.get("TELA_OUTPUT_DIR", busy.BASE / "outputs")) / "webui"
DRAIN_FILE = STATE_DIR / "drain"
SHUTDOWN = os.environ.get("HELA3_SHUTDOWN_CMD", "/usr/bin/shutdown")


def log(msg):
    print(time.strftime("%Y-%m-%d %H:%M:%S ") + msg, flush=True)


def finished_recently(job, seconds=3600):
    try:
        return time.time() - datetime.fromisoformat(job["finished_at"]).timestamp() < seconds
    except (KeyError, TypeError, ValueError):
        return False


def outputs_problem():
    """Files of jobs finished in the last hour must be on disk at the recorded size.

    Returns a reason or ''. Older jobs are not checked: a file damaged long ago must not keep the
    instance (and the bill) running forever.
    """
    jobs_file = STATE_DIR / "jobs.json"
    try:
        jobs = json.loads(jobs_file.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return ""
    except (OSError, ValueError) as e:
        return f"读不了 jobs.json：{e}"
    for j in jobs:
        if j.get("status") != "done" or not finished_recently(j):
            continue
        for o in j.get("outputs") or []:
            p = OUT_ROOT / str(j.get("id")) / str(o.get("name"))
            # A file the user deleted is fine; one that is there but short is not.
            if p.exists() and p.stat().st_size != o.get("size"):
                return f"输出文件大小不对：{p}"
    return ""


def activity(gpu_busy_percent):
    """(reasons it is busy now, timestamp of the last user activity the WebUI saw)"""
    status = busy.webui_status()
    why = busy.reasons(status or {})
    util = busy.gpu_utilization()
    if util >= gpu_busy_percent:
        why.append(f"GPU 利用率 {util}%")
    if busy.keep_until() > time.time():
        why.append("设置了保持开机")
    return why, float((status or {}).get("last_activity") or 0)


def power_off(gpu_busy_percent, dry_run, settle=3.0):
    """Returns True once the shutdown command was issued."""
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    DRAIN_FILE.write_text("idle-shutdown\n")
    try:
        time.sleep(settle)  # let a request that passed the drain check finish
        why, _ = activity(gpu_busy_percent)
        if not why:
            problem = outputs_problem()
            why = [problem] if problem else []
        if why:
            log("取消关机：" + "；".join(why))
            return False
        os.sync()
        if dry_run:
            log(f"[dry-run] 这里会执行 {SHUTDOWN}")
            return True
        log(f"执行 {SHUTDOWN}")
        subprocess.run([SHUTDOWN], check=True)
        time.sleep(120)
        log("关机命令执行后 2 分钟仍在运行，请到 AutoDL 控制台确认实例状态")
        return False
    except (OSError, subprocess.SubprocessError) as e:
        log(f"关机失败：{e}")
        return False
    finally:
        DRAIN_FILE.unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--minutes", type=float, default=float(os.environ.get("HELA3_IDLE_SHUTDOWN_MINUTES") or 0))
    ap.add_argument("--interval", type=float, default=20)
    ap.add_argument("--gpu-busy-percent", type=int, default=10)
    ap.add_argument("--dry-run", action="store_true", help="log instead of powering off, then exit")
    args = ap.parse_args()
    if args.minutes <= 0:
        log("空闲自动关机未开启")
        return 0
    log(f"空闲 {args.minutes:g} 分钟后自动关机")
    idle_since = time.time()
    last_reason = None
    while True:
        why, last_activity = activity(args.gpu_busy_percent)
        now = time.time()
        idle_since = now if why else max(idle_since, min(last_activity, now))
        reason = "；".join(why)
        if reason != last_reason:
            log(f"忙：{reason}" if reason else "空闲，开始计时")
            last_reason = reason
        if now - idle_since >= args.minutes * 60:
            if power_off(args.gpu_busy_percent, args.dry_run) and args.dry_run:
                return 0
            idle_since = time.time()
        time.sleep(args.interval)


if __name__ == "__main__":
    raise SystemExit(main())
