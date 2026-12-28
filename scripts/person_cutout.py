#!/usr/bin/env python3
"""Put the person of a reference photo on plain grey, so a character swap cannot copy the photo's room.

Usage: person_cutout.py <photo> <out.png> [--model selfie_multi.tflite]
Exit status 2 = no clear person found (caller keeps the original photo).
Requires mediapipe + opencv (see TELA_MASK_PYTHON).
"""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2  # noqa: E402
import mediapipe as mp  # noqa: E402
import numpy as np  # noqa: E402


def main():
    if hasattr(os, "sched_setaffinity"):  # see grey_figure.py
        os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:8])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("photo")
    ap.add_argument("out")
    ap.add_argument("--model", default=str(Path(__file__).resolve().parent / "models/selfie_multi.tflite"))
    ap.add_argument("--head", action="store_true", help="keep only head and shoulders (face swap reference)")
    ap.add_argument("--no-hair", action="store_true", help="with --head: cover the hair too")
    args = ap.parse_args()
    img = cv2.imread(args.photo)  # BGR, EXIF rotation applied
    if img is None:
        sys.exit(f"person_cutout: cannot read {args.photo}")
    H, W = img.shape[:2]
    vision = mp.tasks.vision
    opts = vision.ImageSegmenterOptions(base_options=mp.tasks.BaseOptions(model_asset_path=args.model),
                                        output_confidence_masks=True, output_category_mask=True)
    with vision.ImageSegmenter.create_from_options(opts) as seg:
        res = seg.segment(mp.Image(image_format=mp.ImageFormat.SRGB,
                                   data=np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))))
        classes = np.squeeze(res.category_mask.numpy_view()).astype(np.uint8).copy()
        background = np.squeeze(res.confidence_masks[0].numpy_view()).astype(np.float32)
    person = 1 - cv2.resize(background, (W, H), interpolation=cv2.INTER_CUBIC)
    n, labels, stats, _ = cv2.connectedComponentsWithStats((person > 0.5).astype(np.uint8), 8)
    if n <= 1 or stats[1:, cv2.CC_STAT_AREA].max() < 0.02 * H * W:
        print("person_cutout: no clear person; keeping the photo", flush=True)
        return 2
    keep = labels == 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())
    reach = max(3, round(0.01 * max(H, W)) | 1)
    keep = cv2.dilate(keep.astype(np.uint8), np.ones((reach, reach), np.uint8)) > 0
    # steep but soft edge: loose hair stays, the room does not
    alpha = np.where(keep, np.clip((person - 0.35) / 0.4, 0, 1), 0)[..., None]
    done = np.clip(img * alpha + 150 * (1 - alpha), 0, 255).astype(np.uint8)
    if args.no_hair:
        hair = (cv2.resize(classes, (W, H), interpolation=cv2.INTER_NEAREST) == 1).astype(np.float32)
        hair = cv2.GaussianBlur(hair, (0, 0), max(1.0, W / 600))[..., None]
        done = np.clip(done * (1 - hair) + 150 * hair, 0, 255).astype(np.uint8)
    if args.head:
        face = cv2.resize(classes, (W, H), interpolation=cv2.INTER_NEAREST) == 3
        ys, xs = np.nonzero(face)
        if not len(ys):
            print("person_cutout: no face; keeping the photo", flush=True)
            return 2
        fh = np.percentile(ys, 99) - np.percentile(ys, 1)
        cx, cy, half = np.median(xs), np.median(ys), 1.15 * fh
        x0, y0 = int(cx - half), int(cy - half)
        side = int(2 * half)
        done = cv2.copyMakeBorder(done, side, side, side, side, cv2.BORDER_CONSTANT, value=(150, 150, 150))
        done = done[y0 + side:y0 + 2 * side, x0 + side:x0 + 2 * side]
        if side < 768:
            done = cv2.resize(done, (768, 768), interpolation=cv2.INTER_LANCZOS4)
    cv2.imwrite(args.out, done)
    print(f"person_cutout: {W}x{H} person={alpha.mean():.2f} -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
