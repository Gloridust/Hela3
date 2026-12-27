#!/usr/bin/env python3
"""Turn the person in a clip into a smooth grey figure, and write the matching edit mask.

The grey figure keeps pose, hands, mouth shapes and shading but not the original face, hair colour or
clothes, so a motion reference cannot pull the original person back into the result. Same idea as
OpenJutsu's "grey mannequin" (github.com/D3voz/openjutsu), here with the bundled MediaPipe model
instead of SAM 3.1: made for one clearly visible person, not for crowds.

Usage: grey_figure.py <clip.mp4> <selfie_multi.tflite> <figure.mp4> <mask.mp4> [--ref-size 768]
Runs in the mask environment (mediapipe + opencv), see TELA_MASK_PYTHON.
"""
import argparse
import os
import subprocess
import sys

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2  # noqa: E402
import mediapipe as mp  # noqa: E402
import numpy as np  # noqa: E402
from mediapipe.tasks import python as mpt  # noqa: E402
from mediapipe.tasks.python import vision  # noqa: E402

HAIR, FACE = 1, 3  # selfie_multi: 0 background, 1 hair, 2 body skin, 3 face skin, 4 clothes, 5 accessories
# MediaPipe starts a thread per core, which on a 200-core server is far slower than eight threads.
if hasattr(os, "sched_setaffinity"):
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:8])
cv2.setNumThreads(4)
HOLD = 2  # frames the edit mask looks ahead and behind, so quick moves stay covered


def writer(path, w, h, fps):
    return subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
                             "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "10", "-preset", "fast",
                             "-pix_fmt", "yuv420p", str(path)], stdin=subprocess.PIPE)


def largest(mask):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    if n <= 1:
        return mask
    areas = stats[1:, cv2.CC_STAT_AREA]
    # hands and hair can be cut off from the body by an occlusion: keep every sizeable piece
    keep = 1 + np.flatnonzero(areas >= max(64, 0.03 * areas.max()))
    return np.isin(labels, keep)


def height_of(mask):
    rows = np.flatnonzero(mask.any(1))
    return int(rows[-1] - rows[0] + 1) if rows.size else 0


def grey(img, person, face):
    luma = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32),
                            (0, 0), float(np.clip(height_of(person) * 0.02, 1.0, 4.0)))
    if face.any():
        # lips are darker than skin in the green channel, so open and closed mouths stay readable
        soft = cv2.GaussianBlur(face.astype(np.float32), (0, 0), 2)
        lips = cv2.GaussianBlur(img[:, :, 1].astype(np.float32), (0, 0),
                                float(np.clip(height_of(face) * 0.05, 1.0, 8.0)))
        luma = luma * (1 - soft) + lips * soft
    figure = np.repeat((0.45 * 255 + 0.45 * luma)[..., None], 3, 2)
    edge = cv2.GaussianBlur(person.astype(np.float32), (0, 0), 1.0)[..., None]
    return np.clip(img * (1 - edge) + figure * edge, 0, 255).astype(np.uint8)


def bald(img, person, hair, face):
    """Take the hair off the figure: its outline would dictate the new character's hairstyle.

    Hair over the body becomes part of the grey body, the skull stays, everything else is painted over with
    the surroundings. Returns the clip frame without that hair and the person mask to grey out.
    """
    if not (hair.any() and face.any()):
        return img, person
    H, W = person.shape
    ys, xs = np.nonzero(face)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    fw, fh = x1 - x0 + 1, y1 - y0 + 1
    skull = np.zeros((H, W), np.uint8)
    cv2.ellipse(skull, (int((x0 + x1) / 2), int(y0 + 0.38 * fh)), (max(2, int(0.60 * fw)), max(2, int(0.66 * fh))),
                0, 0, 360, 1, -1)
    body = person & ~hair
    # below the chin, hair between the body's left and right edge lies on the body
    cols = np.arange(W)
    rows = body.any(1)
    left = np.where(rows, body.argmax(1), W)[:, None]
    right = np.where(rows, W - 1 - body[:, ::-1].argmax(1), -1)[:, None]
    on_body = (cols >= left) & (cols <= right) & (np.arange(H)[:, None] > y1)
    keep = body | (hair & ((skull > 0) | on_body)) | ((skull > 0) & person)
    room = max(5, int(0.16 * fw) | 1)
    gone = (cv2.dilate((hair & ~keep).astype(np.uint8), np.ones((room, room), np.uint8)) > 0) & ~keep
    if not gone.any():
        return img, keep
    # fill with the surroundings only: wide blurs, at 1/8 size, that ignore every pixel of the person
    around = (cv2.dilate((person | gone).astype(np.uint8), np.ones((5, 5), np.uint8)) == 0).astype(np.float32)
    tiny = (max(1, W // 8), max(1, H // 8))
    part = cv2.resize(img.astype(np.float32) * around[..., None], tiny, interpolation=cv2.INTER_AREA)
    known = cv2.resize(around, tiny, interpolation=cv2.INTER_AREA)
    fill = weight = 0
    for sigma, w in ((0.15 * fw, 1.0), (0.6 * fw, 1e-2), (2.0 * fw, 1e-4)):  # near pixels win where they exist
        fill = fill + w * cv2.GaussianBlur(part, (0, 0), max(0.5, sigma / 8))
        weight = weight + w * cv2.GaussianBlur(known, (0, 0), max(0.5, sigma / 8))
    fill = cv2.resize(fill / np.maximum(weight, 1e-9)[..., None], (W, H), interpolation=cv2.INTER_LINEAR)
    soft = cv2.GaussianBlur(gone.astype(np.float32), (0, 0), 1.5)[..., None]
    return np.clip(img * (1 - soft) + fill * soft, 0, 255).astype(np.uint8), keep


def edit_mask(masks, i, grow):
    m = np.logical_or.reduce(masks[max(0, i - HOLD):i + HOLD + 1]).astype(np.uint8)
    room = round(height_of(masks[i]) * 0.10)  # headroom for other hair or a taller head
    if room and masks[i].any():
        top = np.flatnonzero(masks[i].any(1))[0]
        cols = np.flatnonzero(masks[i][top:top + room + 1].any(0))
        m[max(0, top - room):top + 1, cols[0]:cols[-1] + 1] = 1
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1))
    return cv2.morphologyEx(cv2.dilate(m, k), cv2.MORPH_CLOSE, k)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clip")
    ap.add_argument("model")
    ap.add_argument("figure")
    ap.add_argument("mask")
    ap.add_argument("--keep-hair", action="store_true", help="leave the original hair outline in the figure")
    ap.add_argument("--ref-size", type=int, default=768, help="long side of the grey figure clip")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.clip)
    fps = cap.get(cv2.CAP_PROP_FPS) or 24
    frames = []
    while True:
        ok, img = cap.read()
        if not ok:
            break
        frames.append(img)
    if not frames:
        sys.exit(f"cannot read {args.clip}")
    H, W = frames[0].shape[:2]
    scale = min(1.0, args.ref_size / max(H, W))
    rw, rh = (round(v * scale / 2) * 2 for v in (W, H))

    seg = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
        base_options=mpt.BaseOptions(model_asset_path=args.model), output_category_mask=True))
    persons, covered = [], 0
    out = writer(args.figure, rw, rh, fps)
    for img in frames:
        rgb = np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        cm = np.squeeze(seg.segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)).category_mask.numpy_view())
        cm = cv2.resize(cm.astype(np.uint8), (W // 2, H // 2), interpolation=cv2.INTER_NEAREST)
        person = largest(cm > 0)
        covered += person.mean() > 0.01
        persons.append(person)
        small = cv2.resize(img, (rw, rh), interpolation=cv2.INTER_AREA)
        near = lambda m: cv2.resize(m.astype(np.uint8), (rw, rh), interpolation=cv2.INTER_NEAREST) > 0  # noqa: E731
        shape, face = near(person), near(person & (cm == FACE))
        if not args.keep_hair:
            small, shape = bald(small, shape, near(person & (cm == HAIR)), face)
        out.stdin.write(grey(small, shape, face).tobytes())
    out.stdin.close()
    seg.close()
    if out.wait():
        sys.exit("writing the grey figure failed")
    if covered < 0.8 * len(frames):
        sys.exit(f"found a person in only {covered} of {len(frames)} frames")

    grow = max(4, round(max(H, W) * 0.015))  # masks are half size here
    out = writer(args.mask, W, H, fps)
    for i in range(len(frames)):
        mask = cv2.resize(edit_mask(persons, i, grow) * 255, (W, H), interpolation=cv2.INTER_LINEAR)
        out.stdin.write(np.repeat(mask[..., None], 3, 2).tobytes())
    out.stdin.close()
    if out.wait():
        sys.exit("writing the mask failed")
    print(f"grey_figure: {len(frames)} frames, person in {covered}, figure {rw}x{rh}, mask {W}x{H}", flush=True)


if __name__ == "__main__":
    main()
