#!/usr/bin/env python3
"""Extract a MiniMax-H3 / Fun-ControlNet pose skeleton video from a motion clip.

Runs on a local ComfyUI (SDPose wholebody + RT-DETR person detector). The WebUI starts
and stops ComfyUI automatically for motion jobs; for CLI use start your own ComfyUI on
127.0.0.1:8188 first (for example: ~/bin/comfyui-h3.sh start), or pass COMFYUI_URL.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

COMFYUI = Path(os.environ.get("COMFYUI_DIR") or (Path.home() / "Documents/Github/ComfyUI")).expanduser()
BASE = os.environ.get("COMFYUI_URL", "http://127.0.0.1:8188")


def call(path, payload=None):
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(payload).encode() if payload is not None else None,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def probe_duration(path):
    import subprocess
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    return float(out)


def snap_down_frames(n):
    # H3 frame cadence: 17k + 5
    cands = [5 + 17 * k for k in range(0, 200) if 5 + 17 * k <= n]
    return cands[-1] if cands else 0


def main():
    ap = argparse.ArgumentParser(description="Extract pose skeleton video for MiniMax-H3 ControlNet")
    ap.add_argument("video", help="input dance / motion video")
    ap.add_argument("-o", "--out", default=None, help="output skeleton mp4 (default: <video>-pose.mp4)")
    ap.add_argument("--frames", type=int, default=None,
                    help="frames at 24fps (default: all, snapped down to H3 17k+5, max 651)")
    ap.add_argument("--start", type=float, default=0.0, help="skip seconds at the start (default 0)")
    ap.add_argument("--max-detections", type=int, default=1, help="keep N people (default 1)")
    ap.add_argument("--timeout", type=int, default=1800, help="wait timeout seconds")
    args = ap.parse_args()

    src = Path(args.video).expanduser().resolve()
    if not src.exists():
        sys.exit(f"input video not found: {src}")
    out = Path(args.out).expanduser().resolve() if args.out else src.with_name(src.stem + "-pose.mp4")

    frames = args.frames
    if frames is None:
        dur = probe_duration(src) - args.start
        frames = snap_down_frames(int(round(dur * 24)))
        if frames < 5:
            frames = 5
        if frames > 651:
            print(f"[pose] warning: clip is {dur:.1f}s; ControlNet needs single-pass, capping at 651 frames (27.1s). "
                  f"Pass --frames 243 etc. to pick a shorter window.", file=sys.stderr)
            frames = 651
    print(f"[pose] {src.name}: {frames} frames @ 24 fps, skip={args.start}s, max_det={args.max_detections}")

    # check server
    try:
        stats = call("/system_stats")
    except Exception as e:
        sys.exit(f"ComfyUI is not reachable at {BASE}: {e}\nStart ComfyUI first (see Hela3 README; scripts/setup_comfyui_motion.sh prepares models/helpers).")

    # Copy the clip into ComfyUI/input (H3LoadVideo only reads from input/)
    h = hashlib.sha1(str(src).encode()).hexdigest()[:8]
    input_name = f"tela_pose_{src.stem[:40]}_{h}{src.suffix.lower()}"
    input_path = COMFYUI / "input" / input_name
    input_path.parent.mkdir(parents=True, exist_ok=True)
    same = False
    if src.exists():
        try:
            ino1, ino2 = os.stat(src), os.stat(input_path) if input_path.exists() else None
            same = ino2 is not None and ino1.st_ino == ino2.st_ino and ino1.st_dev == ino2.st_dev
        except OSError:
            pass
    if not same:
        shutil.copy2(src, input_path)

    # Build the graph using the same helpers as user/h3/build.py
    h3_dir = COMFYUI / "user" / "h3"
    if not (h3_dir / "build.py").exists():
        h3_dir = Path(__file__).resolve().parent.parent / "comfyui" / "user_h3"
    sys.path.insert(0, str(h3_dir))
    import build  # noqa: E402
    g = build.Graph()
    raw = g.add("H3LoadVideo", "Source video", video=input_name, frames=frames, skip_seconds=args.start)
    pose = build.source_pose(g, g.out(raw))
    prefix = f"tela_pose/{src.stem[:40]}_{h}_{int(time.time())}"
    g.add("VHS_VideoCombine", "Save pose skeleton", images=g.out(pose), frame_rate=24, loop_count=0,
          filename_prefix=prefix, pingpong=False, save_output=True, save_metadata=True, trim_to_audio=False,
          format="video/h264-mp4", pix_fmt="yuv420p", crf=17)

    try:
        pid = call("/prompt", {"prompt": g.nodes, "client_id": str(uuid.uuid4())})["prompt_id"]
    except urllib.error.HTTPError as e:
        sys.exit(f"HTTP {e.code}: {e.read().decode()[:3000]}\nworkflow:\n{json.dumps(g.nodes, indent=1)}")
    print(f"[pose] queued ComfyUI prompt {pid}, waiting...", flush=True)
    t0 = time.time()
    result_file = None
    while True:
        if time.time() - t0 > args.timeout:
            sys.exit(f"[pose] timeout after {args.timeout}s")
        time.sleep(3)
        hst = call(f"/history/{pid}").get(pid)
        if not hst:
            continue
        st = hst.get("status", {})
        if not st.get("completed") and st.get("status_str") != "error":
            continue
        if st.get("status_str") == "error":
            for kind, data in st.get("messages", []):
                if kind == "execution_error":
                    print(f"[pose] ERROR node {data.get('node_id')} {data.get('node_type')}: "
                          f"{data.get('exception_message')}", file=sys.stderr)
                    print("".join(data.get("traceback", [])[-6:]), file=sys.stderr)
            sys.exit(1)
        for nid, outn in hst.get("outputs", {}).items():
            for key in ("gifs", "videos", "video", "images"):
                for f in outn.get(key, []) or []:
                    if str(f.get("filename", "")).lower().endswith((".mp4", ".webm", ".mkv", ".mov")):
                        result_file = COMFYUI / "output" / f.get("subfolder", "") / f["filename"]
                        break
                if result_file:
                    break
            if result_file:
                break
        break

    if not result_file or not result_file.exists():
        sys.exit("[pose] ComfyUI finished but no output video was found")
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(result_file), str(out))
    # Clean up the temp input copy and the empty output subfolder entry if any
    if input_path.exists() and not same:
        try:
            input_path.unlink()
        except OSError:
            pass
    print(f"[pose] wrote {out}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
