#!/usr/bin/env python3
"""Build a clothing-swap inpaint mask from a person photo.

White (regenerate) = all foreground person pixels below the face (clothes +
exposed body skin where a new garment may need to extend), excluding the face,
glasses, and detected hands. Black (keep pixel-exact) = face, hair above chin,
hands, and the entire original background.

Usage: outfit_mask.py <person_image> <out_mask.png>
Requires mediapipe + opencv (see TELA_MASK_PYTHON, default replica-eval venv).
"""
import os
import sys

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import argparse  # noqa: E402
from pathlib import Path  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import mediapipe as mp  # noqa: E402
from mediapipe.tasks import python as mpt  # noqa: E402
from mediapipe.tasks.python import vision  # noqa: E402


def detect_hand_mask(mpimg, W, H, model_path):
    hand_mask = np.zeros((H, W), np.uint8)
    if not Path(model_path).exists():
        return hand_mask, 0
    opts = vision.HandLandmarkerOptions(
        base_options=mpt.BaseOptions(model_asset_path=str(model_path)),
        num_hands=2,
    )
    with vision.HandLandmarker.create_from_options(opts) as det:
        res = det.detect(mpimg)
    hands = res.hand_landmarks or []
    for hand in hands:
        pts = np.array([[p.x * W, p.y * H] for p in hand], np.int32)
        hull = cv2.convexHull(pts)
        cv2.fillConvexPoly(hand_mask, hull, 255)
    if hands:
        ksize = max(21, int(0.06 * min(W, H)) | 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
        hand_mask = cv2.dilate(hand_mask, kernel)
    return hand_mask, len(hands)


def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser()
    ap.add_argument("person", help="input person photo")
    ap.add_argument("out", help="output white-on-black PNG mask")
    ap.add_argument("--model", default=str(here / "models" / "selfie_multi.tflite"))
    ap.add_argument("--hand-model", default=str(here / "models" / "hand_landmarker.task"))
    args = ap.parse_args()

    img = cv2.imread(args.person)
    if img is None:
        sys.exit(f"outfit_mask: cannot read image: {args.person}")
    H, W = img.shape[:2]
    mpimg = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

    if not Path(args.model).exists():
        sys.exit(f"outfit_mask: model missing: {args.model}")
    opts = mp.tasks.vision.ImageSegmenterOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=args.model),
        output_category_mask=True,
    )
    with mp.tasks.vision.ImageSegmenter.create_from_options(opts) as seg:
        cm = seg.segment(mpimg).category_mask.numpy_view()[:, :, 0]
    # selfie_multiclass classes: 0 background, 1 hair, 2 body skin, 3 face skin, 4 clothes, 5 others (glasses)
    hand_mask, n_hands = detect_hand_mask(mpimg, W, H, args.hand_model)

    face = cm == 3
    if face.any():
        ys = np.where(face)[0]
        # keep a thin margin above the lowest face pixels; everything lower on the
        # person (clothes, exposed shoulders/arms/legs) becomes the editable region.
        face_bottom = int(ys.max())
        y_grid = np.arange(H)[:, None]
        mask = ((cm >= 1) & (y_grid >= face_bottom - max(8, int(0.01 * H))) & (hand_mask == 0))
        mask = mask.astype(np.uint8) * 255
    else:
        # no detected face (product-only / extreme crop): edit clothes + body skin
        mask = (((cm == 4) | (cm == 2)) & (hand_mask == 0)).astype(np.uint8) * 255

    protect = (cm == 3) | (cm == 5) | (hand_mask > 0)
    mask[protect] = 0

    ksize = max(5, int(0.012 * min(W, H)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(args.out, mask):
        sys.exit(f"outfit_mask: cannot write mask: {args.out}")
    print(f"outfit_mask: {W}x{H} hands={n_hands} coverage={mask.mean()/255:.3f} -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
