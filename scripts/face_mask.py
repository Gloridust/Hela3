#!/usr/bin/env python3
"""Build a per-frame face mask video for Tela's `--facefix` pass.

Uses OpenCV's bundled Haar cascades (already available in Hela3's mediapipe mask
venv). The first frame is left black by default because motion mode pins frame 0
to the reference photo; excluding it keeps the facefix crop small and preserves
the exact original image on the opening frame.
"""
import argparse
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np


def make_cascades():
    return (
        cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml"),
        cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_profileface.xml"),
    )


def detect_faces(gray, frontal, profile):
    found = []
    for casc, kind in ((frontal, "f"), (profile, "p")):
        for scale, min_nb in ((1.08, 4), (1.05, 3)):
            faces = casc.detectMultiScale(gray, scale, min_nb, minSize=(18, 18))
            if len(faces):
                found.extend((kind, tuple(map(int, b))) for b in faces)
                break
    # profile cascade only detects one direction; mirror the frame for the other
    h, w = gray.shape[:2]
    flipped = cv2.flip(gray, 1)
    for scale, min_nb in ((1.08, 4), (1.05, 3)):
        faces = profile.detectMultiScale(flipped, scale, min_nb, minSize=(18, 18))
        if len(faces):
            found.extend(("p", (w - int(x) - int(ww), int(y), int(ww), int(hh)))
                         for x, y, ww, hh in faces)
            break
    return found


def detect_all(frames):
    """detect_faces for every frame, one frame per core.

    A single cascade call scales poorly across cores, while frames are independent. OpenCV's own
    thread count already honours the container's CPU quota, so use it as the number of workers.
    """
    workers = max(1, cv2.getNumThreads())
    local = threading.local()  # CascadeClassifier is not thread-safe

    def detect(frame):
        if not hasattr(local, "cascades"):
            local.cascades = make_cascades()
        return detect_faces(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), *local.cascades)

    cv2.setNumThreads(1)
    try:
        with ThreadPoolExecutor(workers) as pool:
            return list(pool.map(detect, frames))
    finally:
        cv2.setNumThreads(workers)


def pick_start(found, width, height):
    if not found:
        return None

    def score(item):
        _kind, (x, y, w, h) = item
        cx, cy = x + w / 2.0, y + h / 2.0
        center_pen = ((cx - width / 2.0) / (width / 2.0)) ** 2 + ((cy - height * 0.30) / (height / 3.0)) ** 2
        size_pen = 0 if 24 <= w <= 240 else 1
        return center_pen + size_pen

    return sorted(found, key=score)[0][1]


def track_next(found, cur, width, height):
    pcx, pcy = cur[0] + cur[2] / 2.0, cur[1] + cur[3] / 2.0
    best, best_dist = None, 1e9
    for _kind, (x, y, w, h) in found:
        cx, cy = x + w / 2.0, y + h / 2.0
        if abs(cx - pcx) > width * 0.25 or abs(cy - pcy) > height * 0.20:
            continue
        if w > cur[2] * 1.8 or w < cur[2] * 0.5:
            continue
        dist = ((cx - pcx) ** 2 + (cy - pcy) ** 2) ** 0.5 + abs(w - cur[2]) * 0.6
        if dist < best_dist:
            best, best_dist = (x, y, w, h), dist
    if best is None:
        return cur
    return tuple(int(round(best[k] * 0.6 + cur[k] * 0.4)) for k in range(4))


def main():
    ap = argparse.ArgumentParser(description="Generate a face mask video for Tela --facefix")
    ap.add_argument("video")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--skip-frames", default="0",
                    help="comma-separated frame indices to leave black (default: 0 = first frame)")
    ap.add_argument("--grow", type=float, default=0.22, help="expand face box by this fraction")
    args = ap.parse_args()

    skip = {int(x) for x in args.skip_frames.split(",") if x.strip() != ""}
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        sys.exit(f"cannot open video: {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()

    boxes = []
    cur = None
    for idx, found in enumerate(detect_all(frames)):
        if cur is None:
            if idx not in skip:
                cur = pick_start(found, width, height)
            boxes.append(cur)
        else:
            cur = track_next(found, cur, width, height)
            boxes.append(None if idx in skip else cur)

    if not frames:
        sys.exit("no video frames decoded")
    if not any(boxes):
        sys.exit(2)  # no face found -> caller can skip face refinement

    first = next(b for b in boxes if b)
    boxes = [b if b else first for b in boxes]
    smoothed = []
    for i in range(len(boxes)):
        around = [boxes[j] for j in range(max(0, i - 1), min(len(boxes), i + 2))]
        smoothed.append(tuple(int(round(sum(c[k] for c in around) / len(around))) for k in range(4)))
    boxes = smoothed

    active = [b for i, b in enumerate(boxes) if i not in skip]
    ux0 = min(b[0] for b in active)
    uy0 = min(b[1] for b in active)
    ux1 = max(b[0] + b[2] for b in active)
    uy1 = max(b[1] + b[3] for b in active)
    uw, uh = ux1 - ux0, uy1 - uy0
    px0 = max(0, ux0 - uw // 2)
    py0 = max(0, uy0 - uh // 2)
    px1 = min(width, ux1 + uw // 2)
    py1 = min(height, uy1 + uh // 2)
    print(f"[face-mask] {len(frames)} frames; union=({ux0},{uy0},{ux1},{uy1}) {uw}x{uh}; "
          f"padded crop={px1 - px0}x{py1 - py0} at ({px0},{py0})", flush=True)

    cmd = [
        "ffmpeg", "-v", "error", "-hide_banner", "-y",
        "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{width}x{height}", "-r", f"{fps:.6f}",
        "-i", "-", "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "8",
        "-pix_fmt", "yuv420p", args.out,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for i, (x, y, w, h) in enumerate(boxes):
            mask = np.zeros((height, width), dtype=np.uint8)
            if i not in skip:
                gx, gy = int(round(w * args.grow)), int(round(h * args.grow))
                x0, y0 = max(0, x - gx), max(0, y - gy)
                x1, y1 = min(width, x + w + gx), min(height, y + h + gy)
                cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
                rx, ry = max(4, (x1 - x0) // 2), max(4, (y1 - y0) // 2)
                cv2.ellipse(mask, (cx, cy), (rx, ry), 0, 0, 360, 255, -1)
            proc.stdin.write(mask.tobytes())
        proc.stdin.close()
        err = proc.stderr.read().decode("utf-8", "replace")
        rc = proc.wait()
    except BrokenPipeError:
        err = proc.stderr.read().decode("utf-8", "replace")
        rc = proc.wait()
    if rc != 0:
        sys.exit(f"mask encode failed ({rc}): {err.strip()[:500]}")


if __name__ == "__main__":
    main()
