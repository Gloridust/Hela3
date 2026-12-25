#!/usr/bin/env python3
"""Isolate the clothing from a garment reference photo.

When the reference is a photo of a person wearing the garment, passing the whole
photo to Tela makes the model copy that person's face/hand/background into the
inpainted area. This script segments the clothes (selfie_multiclass class 4),
crops them onto a neutral gray background, and writes a clothing-only reference.

Usage: garment_cutout.py <garment_image> <out.png>
Exit status 2 = no usable person/clothes split (caller should fall back to the
original image).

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


def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser()
    ap.add_argument("garment", help="input garment reference image")
    ap.add_argument("out", help="output clothing-only PNG")
    ap.add_argument("--model", default=str(here / "models" / "selfie_multi.tflite"))
    args = ap.parse_args()

    img = cv2.imread(args.garment)
    if img is None:
        sys.exit(f"garment_cutout: cannot read image: {args.garment}")
    H, W = img.shape[:2]
    if not Path(args.model).exists():
        sys.exit(f"garment_cutout: model missing: {args.model}")
    mpimg = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    opts = mp.tasks.vision.ImageSegmenterOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=args.model),
        output_category_mask=True,
    )
    with mp.tasks.vision.ImageSegmenter.create_from_options(opts) as seg:
        cm = seg.segment(mpimg).category_mask.numpy_view()
    if cm.ndim == 3:
        cm = cm[:, :, 0]
    if cm.shape != (H, W):
        cm = cv2.resize(cm.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)

    # selfie_multiclass classes: 0 background, 1 hair, 2 body skin, 3 face skin, 4 clothes, 5 others
    total = float(H * W)
    clothes = cm == 4
    person_ctx = np.isin(cm, (1, 2, 3))
    c_frac = clothes.mean()
    p_frac = person_ctx.mean()
    # Only cut out when the image actually shows a person wearing clothes.
    # Flat-lay / product-only garment photos have no skin/hair/face context -> fallback.
    if c_frac < 0.015 or p_frac < 0.01:
        print(f"garment_cutout: no person split (clothes={c_frac:.3f} person={p_frac:.3f}); fallback", flush=True)
        return 2

    m = clothes.astype(np.uint8) * 255
    # include a couple of pixels of the garment edge, never face/hand/background
    ksmall = max(3, int(0.006 * min(W, H)) | 1)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksmall, ksmall))
    m = cv2.dilate(m, ker)
    m[cm == 3] = 0  # never include face skin
    m[cm == 5] = 0  # glasses/accessories

    ys, xs = np.where(m > 0)
    if len(xs) < 100:
        print("garment_cutout: empty clothes mask; fallback", flush=True)
        return 2
    pad = max(8, int(0.015 * max(W, H)))
    x0 = max(0, int(xs.min()) - pad)
    y0 = max(0, int(ys.min()) - pad)
    x1 = min(W, int(xs.max()) + 1 + pad)
    y1 = min(H, int(ys.max()) + 1 + pad)

    out = np.full_like(img, 128)
    sel = m > 0
    out[sel] = img[sel]
    crop = out[y0:y1, x0:x1]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(args.out, crop):
        sys.exit(f"garment_cutout: cannot write: {args.out}")
    print(f"garment_cutout: {W}x{H} -> {crop.shape[1]}x{crop.shape[0]} clothes={c_frac:.3f} -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
