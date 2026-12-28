#!/usr/bin/env python3
"""Face swap helper: cut a steady close-up of one face out of a clip, and paste the new face back.

  face_track.py cut   <video> <work_dir> --frames N [--start S] [--size 640] [--pick largest|left|right|center]
  face_track.py paste <video> <work_dir> <rendered.mp4> <out.mp4> [--crf 14]

`cut` writes crop.mp4 (24 fps close-up that follows the head), mask.mp4 (white = face) and track.json.
`paste` puts only the masked face back; every other pixel comes straight from the source frames.
Runs in the mask environment (mediapipe + opencv), see TELA_MASK_PYTHON.
"""
import argparse
import json
import os
import multiprocessing
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

if hasattr(os, "sched_setaffinity"):  # see grey_figure.py
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:16])
cv2.setNumThreads(4)

FPS = 24
FACE = 3       # selfie_multi class "face skin"
ACCESSORY = 5  # glasses and the like
CLOSE_UP = 2.3  # side of the close-up, in face heights


def probe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height:stream_side_data=rotation", "-of", "json", str(path)],
                         capture_output=True, text=True, check=True).stdout
    s = json.loads(out)["streams"][0]
    turned = any(abs(int(d.get("rotation", 0))) % 180 == 90 for d in s.get("side_data_list", []))
    return (s["height"], s["width"]) if turned else (s["width"], s["height"])


def read_frames(path, start, count):
    w, h = probe(path)
    cmd = ["ffmpeg", "-v", "error"] + (["-ss", str(start)] if start else []) + [
        "-i", str(path), "-vf", f"fps={FPS}", "-frames:v", str(count), "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    while True:
        raw = p.stdout.read(w * h * 3)
        if len(raw) < w * h * 3:
            break
        yield np.frombuffer(raw, np.uint8).reshape(h, w, 3)
    p.stdout.close()
    p.wait()


def writer(path, w, h, crf, audio=None, start=0):
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-"]
    if audio:
        cmd += (["-ss", str(start)] if start else []) + ["-i", str(audio), "-map", "0:v", "-map", "1:a?",
                                                         "-c:a", "aac", "-b:a", "192k", "-shortest"]
    if w % 2 or h % 2:
        cmd += ["-vf", "crop=trunc(iw/2)*2:trunc(ih/2)*2"]
    cmd += ["-c:v", "libx264", "-crf", str(crf), "-preset", "fast", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


class Segmenter:
    def __init__(self, model):
        import mediapipe as mp
        self.mp = mp
        v = mp.tasks.vision
        self.seg = v.ImageSegmenter.create_from_options(v.ImageSegmenterOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model)), output_category_mask=True))

    def __call__(self, img):
        rgb = np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        res = self.seg.segment(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb))
        return np.squeeze(res.category_mask.numpy_view()).astype(np.uint8).copy()

    def close(self):
        self.seg.close()


class Heading:
    """Which way a head points: 1 towards the camera, 0 in profile, -1 away. The skin classes cannot tell a neck from a face."""

    def __init__(self, model):
        import mediapipe as mp
        self.mp = mp
        v = mp.tasks.vision
        self.pose = v.PoseLandmarker.create_from_options(v.PoseLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(model))))

    def __call__(self, img):
        rgb = np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        found = self.pose.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)).pose_landmarks
        if not found:
            return None
        nose, left, right = (found[0][i] for i in (0, 7, 8))
        ahead, aside = (left.z + right.z) / 2 - nose.z, nose.x - (left.x + right.x) / 2
        return ahead / (np.hypot(ahead, aside) + 1e-6)


def start_worker(model):
    global WORKER
    WORKER = Segmenter(model)


def run_worker(img):
    return WORKER(img)


def start_head_worker(model):
    global HEADING
    start_worker(model)
    pose = Path(__file__).resolve().parent / "models/pose_landmarker_full.task"
    HEADING = Heading(pose) if pose.is_file() else None


def run_head_worker(pair):
    head, body = pair
    return WORKER(head), HEADING and HEADING(body)


def square(img, cx, cy, side, size):
    """Affine crop of a square around (cx, cy); returns the crop and the frame -> crop matrix."""
    k = size / side
    M = np.array([[k, 0, size / 2 - k * cx], [0, k, size / 2 - k * cy]], np.float64)
    return cv2.warpAffine(img, M, (size, size), flags=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REPLICATE), M


def blobs(mask, min_area):
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    return [tuple(int(v) for v in stats[i, :4]) + (int(stats[i, 4]),) for i in range(1, n) if stats[i, 4] >= min_area]


def smooth(values, sigma):
    r = int(3 * sigma)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    pad = np.pad(np.asarray(values, float), r, mode="edge")
    return np.convolve(pad, k / k.sum(), "valid")


def visibility(areas, headings=None):
    """0-1 per frame: how much of the new face to paste. 0 while the head is turned away, with a short fade."""
    seen = [a for a in areas if a]
    usual = np.median(seen) if seen else 1
    v = np.clip((np.asarray(areas, float) / usual - 0.02) / 0.06, 0, 1)
    v *= [1 if h is None else np.clip((h + 0.6) / 0.6, 0, 1) for h in headings or [None] * len(v)]
    return [round(float(x), 3) for x in np.convolve(np.pad(v, 1, mode="edge"), [0.25, 0.5, 0.25], "valid")]


def cut(args):
    seg = Segmenter(args.model)
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    frames = list(read_frames(args.video, args.start, args.frames))
    if len(frames) < args.frames:
        sys.exit(f"the video has only {len(frames)} frames at {FPS} fps from {args.start}s, need {args.frames}")
    H, W = frames[0].shape[:2]
    boxes, last = [], None  # (cx, cy, face height) per frame
    for i, img in enumerate(frames):
        if i % 3 and i < len(frames) - 1:  # every third frame is enough to follow a head; the rest is interpolated
            boxes.append(None)
            continue
        found = None
        if last is not None:  # look around the previous position first: small faces get full model resolution
            side = last[2] * 3.2
            crop, M = square(img, last[0], last[1], side, 256)
            hits = blobs(cv2.resize(seg(crop), (256, 256), interpolation=cv2.INTER_NEAREST) == FACE, 150)
            if hits:
                x, y, w, h, _ = min(hits, key=lambda b: (b[0] + b[2] / 2 - 128) ** 2 + (b[1] + b[3] / 2 - 128) ** 2 - b[4])
                k = side / 256
                found = (last[0] + (x + w / 2 - 128) * k, last[1] + (y + h / 2 - 128) * k, h * k)
        if found is None:
            cm = seg(img)
            ch, cw = cm.shape
            hits = [((x + w / 2) * W / cw, (y + h / 2) * H / ch, h * H / ch, a) for x, y, w, h, a in blobs(cm == FACE, 0.0003 * cw * ch)]
            if hits:
                if last is not None:
                    best = min(hits, key=lambda b: (b[0] - last[0]) ** 2 + (b[1] - last[1]) ** 2)
                else:
                    key = {"largest": lambda b: -b[3], "left": lambda b: b[0], "right": lambda b: -b[0],
                           "center": lambda b: abs(b[0] - W / 2)}[args.pick]
                    best = min(hits, key=key)
                found = best[:3]
        if found is not None and last is not None and not 0.5 < found[2] / last[2] < 2:
            found = None  # a hand or an occlusion, not the face
        boxes.append(found)
        last = found or last
    seen = [i for i, b in enumerate(boxes) if b]
    looked = sum(1 for i in range(len(frames)) if i % 3 == 0 or i == len(frames) - 1)
    if len(seen) < 0.5 * looked:
        sys.exit(2)  # no steady face
    idx = np.arange(len(frames))
    cx, cy, fh = (np.interp(idx, seen, [boxes[i][k] for i in seen]) for k in range(3))
    cx, cy, fh = smooth(cx, 2.5), smooth(cy, 2.5), smooth(fh, 8)
    size = args.size
    crop_out, mask_out = writer(work / "crop.mp4", size, size, 8), writer(work / "mask.mp4", size, size, 8)
    unit = size / CLOSE_UP  # one face height in crop pixels
    near = np.zeros((size, size), np.uint8)
    cv2.ellipse(near, (size // 2, int(size / 2 + 0.04 * unit)), (int(0.62 * unit), int(0.68 * unit)), 0, 0, 360, 1, -1)
    crops = [square(frames[i], cx[i], cy[i] - 0.04 * fh[i], CLOSE_UP * fh[i], size)[0] for i in range(len(frames))]
    small = [cv2.resize(c, (256, 256), interpolation=cv2.INTER_AREA) for c in crops]  # the model's own resolution
    with ProcessPoolExecutor(max(2, min(12, (os.cpu_count() or 4) - 4)), mp_context=multiprocessing.get_context("spawn"),
                             initializer=start_head_worker, initargs=(args.model,)) as pool:
        # Head and torso, five face heights wide: enough for the pose model, and nobody else in the frame gets in.
        bodies = (square(frames[i], cx[i], cy[i] + 1.2 * fh[i], 5 * fh[i], 384)[0] for i in range(len(frames)))
        classes, headings = zip(*pool.map(run_head_worker, zip(small, bodies), chunksize=4))
    regions, front = [], []
    for crop, cm in zip(crops, classes):
        crop_out.stdin.write(crop.tobytes())
        cm = cv2.resize(cm, (size, size), interpolation=cv2.INTER_NEAREST)
        region = np.zeros((size, size), np.uint8)
        n, parts, stats, _ = cv2.connectedComponentsWithStats(((cm == FACE) & (near > 0)).astype(np.uint8), connectivity=8)
        if n > 1:
            face = (parts == 1 + int(np.argmax(stats[1:, 4]))).astype(np.uint8)  # drops ears, earrings and stray skin
            hull = np.zeros((size, size), np.uint8)
            cv2.fillConvexPoly(hull, cv2.convexHull(cv2.findNonZero(face)), 1)
            x, y, w, h = cv2.boundingRect(face)
            glasses = (cm == ACCESSORY).astype(np.uint8)
            glasses[y + int(0.6 * h):] = 0
            glasses[:, :max(0, x - int(0.1 * w))] = 0
            glasses[:, x + int(1.1 * w):] = 0
            region = cv2.bitwise_or(hull, glasses)
            # A frontal, uncovered face: large, and its skin centred between its own left and right edge.
            sharp = cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)[y:y + h, x:x + w], cv2.CV_64F).var()
            tilt = abs(np.nonzero(face)[1].mean() - (x + w / 2)) / w
            front.append(face.sum() * min(1.0, sharp / 60) * (1 - 2 * tilt))
        else:
            front.append(0)
        regions.append(region)
    for i in range(len(frames)):
        r = np.maximum.reduce(regions[max(0, i - 1):i + 2])
        if not r.any():
            r = near  # no face in this frame: keep the head area editable
        grow = int(args.grow * size / CLOSE_UP) | 1
        r = cv2.dilate(r, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1)))
        mask_out.stdin.write(np.repeat((r * 255)[..., None], 3, 2).tobytes())
    seg.close()
    for p in (crop_out, mask_out):
        p.stdin.close()
        if p.wait():
            sys.exit("writing the close-up failed")
    (work / "track.json").write_text(json.dumps({"visible": visibility([int(r.sum()) for r in regions], headings),
        "start": args.start, "frames": len(frames), "size": size, "best": int(np.argmax(front)),
        "box": [[float(cx[i]), float(cy[i] - 0.04 * fh[i]), float(CLOSE_UP * fh[i])] for i in range(len(frames))]}))
    print(f"face_track: {len(frames)} frames, face seen in {len(seen)} of {looked} checked, face height {fh.min():.0f}-{fh.max():.0f}px of {H}, "
          f"close-up {size}x{size}", flush=True)


def paste(args):
    work = Path(args.work)
    t = json.loads((work / "track.json").read_text())
    n, size = t["frames"], t["size"]
    w, h = probe(args.video)
    out = writer(args.out, w, h, args.crf, args.video, t["start"])
    done, gain, offset, tone = 0, None, None, None
    streams = zip(read_frames(args.video, t["start"], n), read_frames(args.rendered, 0, n), read_frames(work / "mask.mp4", 0, n))
    for i, (img, new, mask) in enumerate(streams):
        if new.shape[0] != size:
            new = cv2.resize(new, (size, size), interpolation=cv2.INTER_CUBIC)
        soft = mask[:, :, 0].astype(np.float32) / 255
        # The model redraws the whole close-up, so the area around the face shows how far its colours drifted.
        x, y, side = t["box"][i]
        crop = square(img, x, y, side, size)[0]
        small = cv2.resize(crop, (160, 160), interpolation=cv2.INTER_AREA).reshape(-1, 3).astype(np.float32)
        ours = cv2.resize(new, (160, 160), interpolation=cv2.INTER_AREA).reshape(-1, 3).astype(np.float32)
        ring = cv2.resize(soft, (160, 160), interpolation=cv2.INTER_AREA).reshape(-1) < 0.02
        near = np.abs(small - ours).max(1) < 60  # skip places where the content differs (hair, collar)
        if (ring & near).sum() > 500:
            a, b = small[ring & near], ours[ring & near]
            k = np.clip((a.std(0) + 1) / (b.std(0) + 1), 0.8, 1.25)
            o = a.mean(0) - k * b.mean(0)
            gain = k if gain is None else 0.85 * gain + 0.15 * k
            offset = o if offset is None else 0.85 * offset + 0.15 * o
        if gain is not None:
            table = np.clip(np.arange(256)[:, None] * gain + offset + 0.5, 0, 255).astype(np.uint8)
            new = cv2.LUT(new, table[:, None])
        # The neck and ears stay, so the new skin has to sit in the same light: move its average colour towards the source's.
        inside = soft[::4, ::4] > 0.9
        if inside.any() and args.skin > 0:
            src = cv2.cvtColor(crop[::4, ::4].copy(), cv2.COLOR_BGR2LAB)[inside].astype(np.float32)
            lab = cv2.cvtColor(new, cv2.COLOR_BGR2LAB)
            shift = np.median(src, 0) - np.median(lab[::4, ::4][inside].astype(np.float32), 0)
            tone = shift if tone is None else 0.9 * tone + 0.1 * shift
            table = np.clip(np.arange(256)[:, None] + args.skin * tone + 0.5, 0, 255).astype(np.uint8)
            new = cv2.cvtColor(cv2.LUT(lab, table[:, None]), cv2.COLOR_LAB2BGR)
        inner = int(0.05 * size / CLOSE_UP)
        soft = t.get("visible", [1] * n)[i] * cv2.GaussianBlur(cv2.erode(soft, np.ones((inner, inner), np.uint8)), (0, 0), max(1.0, inner * 0.7))
        k = side / size
        # Only the square around the face changes; everything else is copied as it is.
        x0, y0 = max(0, int(x - side / 2) - 2), max(0, int(y - side / 2) - 2)
        x1, y1 = min(w, int(x + side / 2) + 3), min(h, int(y + side / 2) + 3)
        back = np.array([[k, 0, x - k * size / 2 - x0], [0, k, y - k * size / 2 - y0]], np.float64)
        flags = cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC
        a = cv2.warpAffine(soft, back, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR)[..., None]
        if k < 0.7:  # avoid aliasing when a large close-up goes onto a small face
            new = cv2.GaussianBlur(new, (0, 0), 0.4 / k)
        face = cv2.warpAffine(new, back, (x1 - x0, y1 - y0), flags=flags, borderMode=cv2.BORDER_REPLICATE)
        img = img.copy()
        roi = img[y0:y1, x0:x1]
        roi[:] = np.clip(roi * (1 - a) + face * a + 0.5, 0, 255).astype(np.uint8)
        out.stdin.write(img.tobytes())
        done += 1
    out.stdin.close()
    if out.wait() or done < n:
        sys.exit(f"pasting stopped after {done} of {n} frames")
    print(f"face_track: pasted {done} frames at {w}x{h} -> {args.out}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cut")
    c.add_argument("video")
    c.add_argument("work")
    c.add_argument("--frames", type=int, required=True)
    c.add_argument("--start", type=float, default=0)
    c.add_argument("--size", type=int, default=640)
    c.add_argument("--pick", choices=["largest", "left", "right", "center"], default="largest")
    c.add_argument("--grow", type=float, default=0.09, help="grow the face mask by this share of the face height")
    c.add_argument("--model", default=str(Path(__file__).resolve().parent / "models/selfie_multi.tflite"))
    p = sub.add_parser("paste")
    p.add_argument("video")
    p.add_argument("work")
    p.add_argument("rendered")
    p.add_argument("out")
    p.add_argument("--skin", type=float, default=0.75, help="0-1: how far the new skin tone moves to the original one")
    p.add_argument("--crf", type=int, default=14)
    args = ap.parse_args()
    cut(args) if args.cmd == "cut" else paste(args)


if __name__ == "__main__":
    main()
