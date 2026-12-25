#!/usr/bin/env python3
"""Generate per-frame foreground person masks (white = person) with MediaPipe Selfie Segmenter.

Used by `tela-motion --mode background` for masked background replacement.
Requires the mediapipe venv (default: ~/tools/replica-eval/.venv/bin/python).
Usage: bg_mask.py <frames_dir> <out_dir> <model.tflite> [prefix]
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision


def main():
    if len(sys.argv) < 4:
        sys.exit("usage: bg_mask.py <frames_dir> <out_dir> <model.tflite> [prefix]")
    frames_dir = Path(sys.argv[1])
    out_dir = Path(sys.argv[2])
    model = Path(sys.argv[3])
    prefix = sys.argv[4] if len(sys.argv) > 4 else "frame_"
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(frames_dir.glob(prefix + "*.png"))
    if not files:
        sys.exit(f"no frames matching {prefix}*.png in {frames_dir}")
    opts = vision.ImageSegmenterOptions(
        base_options=mpt.BaseOptions(model_asset_path=str(model)),
        output_confidence_masks=True,
    )
    seg = vision.ImageSegmenter.create_from_options(opts)
    t0 = time.time()
    for f in files:
        im = cv2.imread(str(f))
        if im is None:
            sys.exit(f"cannot read {f}")
        rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        res = seg.segment(img)
        m = np.squeeze(res.confidence_masks[0].numpy_view())
        m = np.clip(m, 0.0, 1.0)
        out = (m * 255.0).astype(np.uint8)
        out3 = np.repeat(out[..., None], 3, axis=2)
        name = f.name[len(prefix):] if f.name.startswith(prefix) else f.name
        cv2.imwrite(str(out_dir / ("mask_" + name)), out3)
    seg.close()
    print(f"bg_mask: {len(files)} frames in {time.time() - t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
