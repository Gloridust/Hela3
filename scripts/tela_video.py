#!/usr/bin/env python3
"""Create a video from a sentence, from a picture, or from reference pictures (person, clothes, object, place).

  tela-video "清晨海边，一只柯基追着浪花跑"                                  text to video
  tela-video "她转过身对镜头笑" --image photo.jpg                            the picture is the first frame
  tela-video "她穿着图2的外套走进图3的书店" --mode r2v --image a.jpg --image b.jpg --image c.jpg

The defaults are the tuned ones: the sentence is expanded into a full H3 prompt (prompt_expand.py), rendered with
Ref2VA + Pika 6 steps + Realism, with sound, and enlarged 2x with RelayVSR.
"""
import argparse
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

import hw_profile
import prompt_expand
from tela_image import LORA_REALISM, OUT_ROOT, TELA, TELA_MODELS, dimensions, free_serve, picture_ratio

PIKA = "pika_h3_flex_ref2va_v1_bf16.safetensors"
PIKA_KNOTS = "1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0"
MAX_IMAGES = {"t2v": 0, "i2v": 2, "r2v": 6}
MAX_SECONDS = 15


def frames_for(seconds):
    """The model works on 5 + 17k frames; take the nearest count."""
    return 5 + 17 * max(1, min(21, round((seconds * 24 - 5) / 17)))


def ready():
    """Whether the models for creating videos are on disk."""
    int8 = hw_profile.settings(TELA_MODELS)["video_dit"] == "int8"
    return (TELA_MODELS / "diffusion_models" / (hw_profile.INT8 if int8 else hw_profile.INT4)).exists() and (TELA_MODELS / "loras" / PIKA).exists()


def main():
    ap = argparse.ArgumentParser(description="Text / picture / reference pictures to video")
    ap.add_argument("text", nargs="?", help="what happens in the video, in any language")
    ap.add_argument("--prompt", help="same as the positional text")
    ap.add_argument("--prompt-file")
    ap.add_argument("--mode", choices=["auto", "t2v", "i2v", "r2v"], default="auto",
                    help="auto: no picture = t2v, one = i2v (first frame), several = r2v (references)")
    ap.add_argument("--image", action="append", default=[],
                    help="repeatable. i2v: first frame, optionally last frame. r2v: up to 6 references, <Picture 1..N>")
    ap.add_argument("--seconds", type=float, default=5, help=f"2-{MAX_SECONDS}, default 5")
    ap.add_argument("--aspect", choices=["auto", *prompt_expand.RATIOS], default="auto",
                    help="auto: i2v follows the picture, otherwise chosen from the request")
    ap.add_argument("--size", default="0.90mp", help="size before the 2x enlargement: 0.90mp or WxH")
    ap.add_argument("--look", choices=["auto", "natural", "real"], default="auto", help="real adds the Realism LoRA; auto skips it for drawn styles")
    ap.add_argument("--expand", choices=["auto", "off"], default="auto", help="off: use the text exactly as written")
    ap.add_argument("--silent", action="store_true", help="no soundtrack")
    ap.add_argument("--upscale", choices=["auto", "none", "relayvsr", "seedvr2"], default="none",
                    help="enlarge the finished clip 2x (default: none); auto = relayvsr when its model is downloaded")
    ap.add_argument("--phone", action="store_true", help="also write a 1080p version with a phone-camera finish")
    ap.add_argument("--seed", type=int, default=1489)
    ap.add_argument("--vram-budget", default=hw_profile.settings(TELA_MODELS)["vram_budget"])
    ap.add_argument("--preview", default="off")
    ap.add_argument("--out", "-o")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    request = (Path(args.prompt_file).expanduser().read_text(encoding="utf-8") if args.prompt_file else args.prompt or args.text or "").strip()
    if not request:
        sys.exit("say what should happen in the video")
    images = [Path(p).expanduser().resolve() for p in args.image]
    for p in images:
        if not p.exists():
            sys.exit(f"picture not found: {p}")
    mode = args.mode if args.mode != "auto" else ("t2v", "i2v")[len(images)] if len(images) < 2 else "r2v"
    if len(images) > MAX_IMAGES[mode] or (mode != "t2v" and not images):
        sys.exit(f"--mode {mode} takes {'no pictures' if mode == 't2v' else f'1-{MAX_IMAGES[mode]} pictures'}, got {len(images)}")
    if not 2 <= args.seconds <= MAX_SECONDS:
        sys.exit(f"--seconds must be between 2 and {MAX_SECONDS}")
    frames = frames_for(args.seconds)
    int8 = hw_profile.settings(TELA_MODELS)["video_dit"] == "int8"
    ckpt = hw_profile.INT8 if int8 else hw_profile.INT4
    loras = TELA_MODELS / "loras"
    if not args.dry_run and not ready():
        sys.exit("models missing; download them with: python3 download_models.py best --yes")

    out = Path(args.out).expanduser().resolve() if args.out else OUT_ROOT / f"{mode}-{int(time.time())}.mp4"
    out = out.with_suffix(".mp4")
    out.parent.mkdir(parents=True, exist_ok=True)

    aspect = None if args.aspect == "auto" else args.aspect
    ratio = picture_ratio(images[0]) if mode == "i2v" and not aspect else None
    print("[prompt] writing the prompt", flush=True)
    done = prompt_expand.expand(mode, request, images, frames / 24, aspect, mode=args.expand)
    if "x" in args.size.lower():
        w, h = (int(v) for v in args.size.lower().split("x"))
        if w % 32 or h % 32:
            sys.exit("--size WxH needs multiples of 32")
    else:
        w, h = dimensions(ratio or aspect or done["aspect_ratio"] or (picture_ratio(images[0]) if images else "16:9"), float(args.size.lower().removesuffix("mp")) * 1024 ** 2)
    prompt_file = out.with_suffix(".prompt.txt")
    prompt_file.write_text(done["prompt"], encoding="utf-8")
    print(f"[prompt] {done['by']} · {w}x{h} · {frames} frames\n{done['prompt']}", flush=True)

    look = args.look if args.look != "auto" else "real" if prompt_expand.wants_photo_look(request) else "natural"
    how = "fold" if int8 else "branch"  # fold: merged while loading, faster steps
    cmd = [TELA, "render", "--checkpoint", ckpt, "--quant", "dit=int8" if int8 else "dit=w4a8", "--quant", "text=w4a8", "--spark", "on",
           "--vram-budget", args.vram_budget, "--preview", args.preview, "--lora", f"{PIKA}:1.0:{how}"]
    if look == "real" and (loras / LORA_REALISM).exists():
        cmd += ["--lora", f"{LORA_REALISM}:0.6:{how}"]
    if mode == "i2v":
        cmd += ["--first-frame", str(images[0])] + (["--last-frame", str(images[1])] if len(images) > 1 else [])
    for p in images if mode == "r2v" else []:
        cmd += ["--ref", f"{p}:0.92mp"]
    cmd += ["--sampler", "lcm", "--knots", PIKA_KNOTS, "--cfg", "1.0", "--size", f"{w}x{h}", "--frames", str(frames),
            "--seed", str(args.seed), "--audio", "none" if args.silent else "generate", "--prompt", f"@{prompt_file}", "-o", str(out)]
    finish = [sys.executable, str(Path(__file__).resolve().with_name("tela_motion.py")), "--mode", "upscale", "--video", str(out),
              "--upscale", args.upscale, "--vram-budget", args.vram_budget, "--out", str(out.with_name("." + out.stem + ".big.mp4"))]
    finish += ["--phone"] if args.phone else []
    print(f"[create] {shlex.join(cmd)}", flush=True)
    if args.dry_run:
        print(f"[finish] {shlex.join(finish)}")
        return 0
    free_serve()
    started = time.time()
    rc = subprocess.run(cmd, env={**os.environ, "TELA_OVERWRITE": "1"}).returncode
    print(f"[time] create {time.time() - started:.1f}s", flush=True)
    if rc:
        return rc
    if args.upscale != "none" or args.phone:
        rc = subprocess.run(finish).returncode
        big = out.with_name("." + out.stem + ".big.mp4")
        phone = big.with_name(big.stem + "-phone.mp4")
        if rc == 0 and big.exists():
            os.replace(big, out)
        for made, name in ((phone, out.with_name(out.stem + "-phone.mp4")), (big.with_suffix(".upscale.prompt.txt"), None)):
            if made.exists():
                os.replace(made, name) if name else made.unlink()
        if rc:
            return rc
    print(f"[done] {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
