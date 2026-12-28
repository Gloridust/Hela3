#!/usr/bin/env python3
"""Motion transfer helper: crop the photo to the framing of the clip.

  match_framing.py <photo> <video> <out.png> --frames N [--start S]

A head-to-toe photo with a half-length clip makes the result open on the photo's own pose and distance, and only
then move over to the clip. The crop is never tighter than what the clip shows for a noticeable part of its length.
Exit code 2: nothing to do (nobody found, or the photo is already as close), use the photo as it is.
Runs in the mask environment, see TELA_MASK_PYTHON.
"""
import argparse
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

import face_track as ft

UPPER_BODY = (*range(13), 23, 24)  # face, shoulders, hips


def framing(finder, img):
    """(face x, face y, size) as shares of the frame; size = one metre of this person. None without a clear upper body."""
    import mediapipe as mp
    H, W = img.shape[:2]
    r = finder.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(img[:, :, ::-1])))
    if not r.pose_landmarks:
        return None
    seen, real = r.pose_landmarks[0], r.pose_world_landmarks[0]
    use = [i for i in UPPER_BODY if seen[i].visibility > 0.6 and 0 <= seen[i].x <= 1 and 0 <= seen[i].y <= 1]
    if not {11, 12} <= set(use):  # both shoulders
        return None
    a = np.array([[seen[i].x * W, seen[i].y * H] for i in use])
    b = np.array([[real[i].x, real[i].y] for i in use])
    a, b = a - a.mean(0), b - b.mean(0)
    return seen[0].x, seen[0].y, float((a * b).sum() / (b * b).sum()) / H


def samples(video, start, frames):
    """(frame number, picture): three from the first second, then one a second; only those are converted."""
    w, h = ft.probe(video)
    k = min(1, 960 / max(w, h))
    w, h = int(w * k) // 2 * 2, int(h * k) // 2 * 2
    pick = [i for i in range(0, frames, 12) if i <= 24 or i % 24 == 0]
    out = subprocess.run(["ffmpeg", "-v", "error"] + (["-ss", str(start)] if start else []) + [
        "-i", str(video), "-vf", f"fps={ft.FPS},select='{'+'.join(f'eq(n,{i})' for i in pick)}',scale={w}:{h}", "-fps_mode", "passthrough",
        "-frames:v", str(len(pick)), "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True, check=True).stdout
    return list(zip(pick, np.frombuffer(out, np.uint8)[:len(out) // (w * h * 3) * w * h * 3].reshape(-1, h, w, 3)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("photo")
    ap.add_argument("video")
    ap.add_argument("out")
    ap.add_argument("--frames", type=int, required=True)
    ap.add_argument("--start", type=float, default=0)
    ap.add_argument("--model", default=str(Path(__file__).resolve().parent / "models/pose_landmarker_full.task"))
    args = ap.parse_args()
    photo = cv2.imread(args.photo)
    if photo is None:
        sys.exit(f"cannot read {args.photo}")
    import mediapipe as mp
    vision = mp.tasks.vision
    with vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=args.model))) as finder:
        mine = framing(finder, photo)
        theirs = [(i, *box) for i, f in samples(args.video, args.start, args.frames) for box in [framing(finder, f)] if box]
    if mine is None or not theirs:
        print("match_framing: no upper body to compare", flush=True)
        return 2
    fx, fy, first = np.median([t[1:] for t in theirs if t[0] < 24] or [theirs[0][1:]], axis=0)
    share = min(first, np.percentile([t[3] for t in theirs], 20))
    H, W = photo.shape[:2]
    h = mine[2] / share  # height of the crop, as a share of the photo
    top = mine[1] - fy * h
    if top < 0:  # the photo has less room above the head: still end where the clip ends, so that no legs or feet are added
        h, top = h + top, 0
    print(f"match_framing: photo {mine[2]:.2f}, clip {first:.2f} at first, {share:.2f} used -> {h:.2f} of the photo's height", flush=True)
    if h > 0.9:
        return 2
    w, h = h * W, h * H
    x, y = int(np.clip(mine[0] * W - fx * w, 0, W - w)), int(np.clip(top * H, 0, H - h))
    cv2.imwrite(args.out, photo[y:y + int(h), x:x + int(w)])
    print(f"match_framing: {W}x{H} -> {int(w)}x{int(h)} at {x},{y}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
