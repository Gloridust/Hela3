#!/usr/bin/env python3
"""Per-frame clothing-swap masks for `tela-motion --mode outfit` masked inpaint.

White (regenerate) = foreground person pixels below the face (clothes + exposed
body skin), excluding face, glasses and detected hands. Black (keep exact) =
face, hair above chin, hands, and background.

Usage: outfit_mask_frames.py <frames_dir> <out_dir> <selfie_multi.tflite> <hand_landmarker.task>
Requires mediapipe + opencv (TELA_MASK_PYTHON, default replica-eval venv).
"""
import os
import sys
import time

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from pathlib import Path  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import mediapipe as mp  # noqa: E402
from mediapipe.tasks import python as mpt  # noqa: E402
from mediapipe.tasks.python import vision  # noqa: E402


def make_mask(img, mpimg, seg, hand_det):
    H, W = img.shape[:2]
    res = seg.segment(mpimg)
    cm = res.category_mask.numpy_view()
    if cm.ndim == 3:
        cm = cm[:, :, 0]
    if cm.shape != (H, W):
        cm = cv2.resize(cm.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)

    hand_mask = np.zeros((H, W), np.uint8)
    hres = hand_det.detect(mpimg)
    hands = hres.hand_landmarks or []
    for hand in hands:
        pts = np.array([[p.x * W, p.y * H] for p in hand], np.int32)
        hull = cv2.convexHull(pts)
        cv2.fillConvexPoly(hand_mask, hull, 255)
    if hands:
        ksize = max(21, int(0.06 * min(W, H)) | 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
        hand_mask = cv2.dilate(hand_mask, kernel)

    # classes: 0 background, 1 hair, 2 body skin, 3 face skin, 4 clothes, 5 others
    face = cm == 3
    if face.any():
        face_bottom = int(np.where(face)[0].max())
        y_grid = np.arange(H)[:, None]
        mask = ((cm >= 1) & (y_grid >= face_bottom - max(8, int(0.01 * H))) & (hand_mask == 0))
        mask = mask.astype(np.uint8) * 255
    else:
        mask = (((cm == 4) | (cm == 2)) & (hand_mask == 0)).astype(np.uint8) * 255
    protect = (cm == 3) | (cm == 5) | (hand_mask > 0)
    mask[protect] = 0
    ksize = max(5, int(0.012 * min(W, H)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def main():
    if len(sys.argv) < 5:
        sys.exit("usage: outfit_mask_frames.py <frames_dir> <out_dir> <model.tflite> <hand_landmarker.task>")
    frames_dir = Path(sys.argv[1])
    out_dir = Path(sys.argv[2])
    model = Path(sys.argv[3])
    hand_model = Path(sys.argv[4])
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(frames_dir.glob("frame_*.png"))
    if not files:
        sys.exit(f"no frames matching frame_*.png in {frames_dir}")
    opts = vision.ImageSegmenterOptions(
        base_options=mpt.BaseOptions(model_asset_path=str(model)),
        output_category_mask=True,
    )
    seg = vision.ImageSegmenter.create_from_options(opts)
    hopts = vision.HandLandmarkerOptions(
        base_options=mpt.BaseOptions(model_asset_path=str(hand_model)),
        num_hands=2,
    )
    hand_det = vision.HandLandmarker.create_from_options(hopts)
    t0 = time.time()
    total = 0.0
    for f in files:
        im = cv2.imread(str(f))
        if im is None:
            sys.exit(f"cannot read {f}")
        rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        mpimg = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        mask = make_mask(im, mpimg, seg, hand_det)
        total += mask.mean() / 255.0
        m3 = np.repeat(mask[..., None], 3, axis=2)
        name = f.name[len("frame_"):]
        cv2.imwrite(str(out_dir / ("mask_" + name)), m3)
    seg.close()
    hand_det.close()
    print(f"outfit_mask_frames: {len(files)} frames in {time.time() - t0:.2f}s avg_cov={total/len(files):.3f}", flush=True)


if __name__ == "__main__":
    main()
