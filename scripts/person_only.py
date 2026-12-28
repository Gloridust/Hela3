#!/usr/bin/env python3
"""Motion transfer helper: keep only the performer of a clip, on plain grey.

  person_only.py <video> <out.mp4> --frames N [--start S] [--height 960]

A long reference clip otherwise brings its own room into the result, because it outweighs the single photo.
Exit code 2: no person found, use the clip as it is. Runs in the mask environment, see TELA_MASK_PYTHON.
"""
import argparse
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import face_track as ft

GREY = 150


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("out")
    ap.add_argument("--frames", type=int, required=True)
    ap.add_argument("--start", type=float, default=0)
    ap.add_argument("--height", type=int, default=960, help="longer side of the result")
    ap.add_argument("--model", default=str(Path(__file__).resolve().parent / "models/selfie_multi.tflite"))
    args = ap.parse_args()
    frames = list(ft.read_frames(args.video, args.start, args.frames))
    if not frames:
        sys.exit("could not read the video")
    H, W = frames[0].shape[:2]
    k = min(1.0, args.height / max(H, W))
    w, h = int(W * k) // 2 * 2, int(H * k) // 2 * 2
    frames = [cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA) for f in frames]
    small = [cv2.resize(f, (256, 256), interpolation=cv2.INTER_AREA) for f in frames]
    with ProcessPoolExecutor(8, mp_context=multiprocessing.get_context("spawn"),
                             initializer=ft.start_worker, initargs=(args.model,)) as pool:
        people = [(c > 0).astype(np.float32) for c in pool.map(ft.run_worker, small, chunksize=4)]
    if np.mean([p.mean() for p in people]) < 0.02:
        print("person_only: no person found", flush=True)
        return 2
    out = ft.writer(args.out, w, h, 12)
    for i, f in enumerate(frames):
        near = np.maximum.reduce(people[max(0, i - 1):i + 2])  # neighbours cover fast hands
        a = cv2.dilate(cv2.resize(near, (w, h), interpolation=cv2.INTER_LINEAR), np.ones((9, 9), np.uint8))
        a = cv2.GaussianBlur(np.clip(a * 2 - 0.5, 0, 1), (0, 0), 3)[..., None]
        out.stdin.write(np.clip(f * a + GREY * (1 - a), 0, 255).astype(np.uint8).tobytes())
    out.stdin.close()
    if out.wait():
        sys.exit("writing the clip failed")
    print(f"person_only: {len(frames)} frames at {w}x{h} -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
