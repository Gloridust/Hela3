#!/usr/bin/env python3
"""Create a video from a sentence, from a picture, or from reference pictures (person, clothes, object, place).

  tela-video "清晨海边，一只柯基追着浪花跑"                                  text to video
  tela-video "她转过身对镜头笑" --image photo.jpg                            the picture is the first frame
  tela-video "她穿着图2的外套走进图3的书店" --mode r2v --image a.jpg --image b.jpg --image c.jpg
  tela-video "把背景换成雪后的街道" --video clip.mp4                          change a video, or use it as a reference

The defaults are the tuned ones: the sentence is expanded into a full H3 prompt (prompt_expand.py), rendered with
Ref2VA + Pika 6 steps + Realism, with sound. --upscale relayvsr enlarges the result 2x.
"""
import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

import hw_profile
import prompt_expand
import tela_modules
from tela_image import LORA_REALISM, OUT_ROOT, TELA, TELA_MODELS, dimensions, free_serve, picture_ratio

PIKA = "pika_h3_flex_ref2va_v1_bf16.safetensors"
PIKA_KNOTS = "1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0"
MAX_IMAGES = {"t2v": 0, "i2v": 2, "r2v": 6, "v2v": 4}
MAX_SECONDS = 15


def frames_for(seconds):
    """The model works on 5 + 17k frames; take the nearest count."""
    return 5 + 17 * max(1, min(21, round((seconds * 24 - 5) / 17)))


def probe(video):
    """(seconds, width / height, whether it has sound) of a clip."""
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,width,height:stream_side_data=rotation:format=duration",
                        "-of", "json", str(video)], capture_output=True, text=True)
    try:
        d = json.loads(r.stdout)
        v = next(s for s in d["streams"] if s["codec_type"] == "video")
        w, h = v["width"], v["height"]
        if any(abs(int(x.get("rotation", 0))) in (90, 270) for x in v.get("side_data_list", [])):
            w, h = h, w
        return float(d["format"]["duration"]), w / h, any(s["codec_type"] == "audio" for s in d["streams"])
    except (ValueError, KeyError, StopIteration):
        sys.exit(f"cannot read the video: {video}")


def ready():
    """Whether the models for creating videos are on disk."""
    int8 = hw_profile.settings(TELA_MODELS)["video_dit"] == "int8"
    return (TELA_MODELS / "diffusion_models" / (hw_profile.INT8 if int8 else hw_profile.INT4)).exists() and (TELA_MODELS / "loras" / PIKA).exists()


def main():
    ap = argparse.ArgumentParser(description="Text / picture / reference pictures to video")
    ap.add_argument("text", nargs="?", help="what happens in the video, in any language")
    ap.add_argument("--prompt", help="same as the positional text")
    ap.add_argument("--prompt-file")
    ap.add_argument("--mode", choices=["auto", "t2v", "i2v", "r2v", "v2v"], default="auto",
                    help="auto: with --video = v2v; no picture = t2v, one = i2v (first frame), several = r2v (references)")
    ap.add_argument("--image", action="append", default=[],
                    help="repeatable. i2v: first frame, optionally last frame. r2v: up to 6 references, <Picture 1..N>. v2v: up to 4")
    ap.add_argument("--video", help="v2v: the source video, used from its start; the text says what to do with it")
    ap.add_argument("--video-use", choices=["auto", "edit", "new"], default="auto",
                    help="edit: change this video and keep the rest; new: another video that borrows its movement, camera or mood; auto: decided from the text")
    ap.add_argument("--sound", choices=["auto", "original", "generate", "none"], default="auto",
                    help="v2v: auto keeps the video's own sound when it is edited and makes new sound otherwise")
    ap.add_argument("--seconds", type=float, default=None, help=f"2-{MAX_SECONDS}, default 5; v2v: as long as the video")
    ap.add_argument("--aspect", choices=["auto", *prompt_expand.RATIOS], default="auto",
                    help="auto: i2v follows the picture and v2v the video, otherwise chosen from the request")
    ap.add_argument("--size", default="0.92mp", help="size before the 2x enlargement: 0.92mp or WxH")
    ap.add_argument("--look", choices=["auto", "natural", "real"], default="auto", help="real adds the Realism LoRA; auto skips it for drawn styles")
    ap.add_argument("--lora", action="append", default=[], metavar="FILE:WEIGHT", help="another LoRA from the loras folder (repeatable)")
    ap.add_argument("--module", action="append", default=[], metavar="ID[:WEIGHT[:SCOPE]]",
                    help="optional LoRA module from the Sentinel7/h3 catalog (see `tela-module list`; repeatable)")
    ap.add_argument("--allow-nsfw", action="store_true",
                    help="allow catalog modules marked adult (NSFW)")
    ap.add_argument("--no-module-triggers", action="store_true",
                    help="do not auto-prepend short trigger words of selected --module entries")
    ap.add_argument("--expand", choices=["auto", "off"], default="auto", help="off: use the text exactly as written")
    ap.add_argument("--silent", action="store_true", help="no soundtrack")
    ap.add_argument("--upscale", choices=["auto", "none", "relayvsr", "seedvr2"], default="none",
                    help="enlarge the finished clip 2x (default: none); auto = relayvsr when its model is downloaded")
    ap.add_argument("--phone", action="store_true", help="also write a 1080p version with a phone-camera finish")
    ap.add_argument("--seed", type=int, default=1489)
    ap.add_argument("--vram-budget", default=hw_profile.settings(TELA_MODELS)["vram_budget"])
    ap.add_argument("--ram-budget", default=hw_profile.settings(TELA_MODELS)["ram_budget"])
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
    video = Path(args.video).expanduser().resolve() if args.video else None
    if video and not video.exists():
        sys.exit(f"video not found: {video}")
    mode = args.mode if args.mode != "auto" else "v2v" if video else ("t2v", "i2v")[len(images)] if len(images) < 2 else "r2v"
    if len(images) > MAX_IMAGES[mode] or (mode in ("i2v", "r2v") and not images):
        sys.exit(f"--mode {mode} takes {'no pictures' if mode == 't2v' else f'1-{MAX_IMAGES[mode]} pictures'}, got {len(images)}")
    if bool(video) != (mode == "v2v"):
        sys.exit("--video and --mode v2v go together")
    length, shape, has_sound = probe(video) if video else (0, None, False)
    if video and length < 0.9:
        sys.exit("the video is shorter than one second")
    if args.seconds is None:
        args.seconds = min(MAX_SECONDS, max(2, length)) if video else 5
    if not 2 <= args.seconds <= MAX_SECONDS:
        sys.exit(f"--seconds must be between 2 and {MAX_SECONDS}")
    frames = frames_for(args.seconds)
    while video and args.video_use != "new" and frames > max(22, length * 24 + 1):  # an edited video cannot outlast its source
        frames -= 17
    int8 = hw_profile.settings(TELA_MODELS)["video_dit"] == "int8"
    ckpt = hw_profile.INT8 if int8 else hw_profile.INT4
    loras = TELA_MODELS / "loras"
    if not args.dry_run and not ready():
        sys.exit("models missing; download them with: python3 download_models.py best --yes")

    out = Path(args.out).expanduser().resolve() if args.out else OUT_ROOT / f"{mode}-{int(time.time())}.mp4"
    out = out.with_suffix(".mp4")
    out.parent.mkdir(parents=True, exist_ok=True)

    module_loras = []
    module_triggers = []
    for spec in args.module:
        try:
            mod, weight, scope, path = tela_modules.resolve_spec(
                spec, allow_nsfw=args.allow_nsfw, quiet=False, dry_run=args.dry_run)
        except Exception as e:  # noqa: BLE001
            sys.exit(f"module '{spec}': {e}")
        if path is None:
            path = tela_modules.local_path(mod)  # dry-run: planned location
        module_loras.append(f"{path}:{weight:g}:{scope}")
        trig = str(mod.get("trigger") or "").strip()
        if trig.lower() in ("none", "null", "n/a", "-"):
            trig = ""
        if mod.get("auto_trigger") and trig and not args.no_module_triggers:
            module_triggers.append(trig)
        print(f"[module] {mod['id']} {mod['label']} weight={weight:g} scope={scope}", flush=True)

    aspect = None if args.aspect == "auto" else args.aspect
    ratio = None if aspect else shape or (picture_ratio(images[0]) if mode == "i2v" else None)
    sound = "none" if args.silent else args.sound
    if sound == "original" and not has_sound:
        sys.exit("--sound original: this video has no sound")
    seen = min(length, frames / 24) if video else 0  # how much of the source the result covers
    print("[prompt] writing the prompt", flush=True)
    done = prompt_expand.expand(mode, request, images, frames / 24, aspect, mode=args.expand,
                                **({"video": video, "use": args.video_use, "keep_sound": has_sound and sound in ("auto", "original")} if video else {}))
    prompt_text = done["prompt"]
    lower_prompt = prompt_text.lower()
    prefix = [trig for trig in module_triggers if trig.lower() not in lower_prompt]
    if prefix:
        done["prompt"] = ", ".join(prefix) + ", " + prompt_text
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
    if args.ram_budget:
        cmd += ["--ram-budget", args.ram_budget]
    if look == "real" and (loras / LORA_REALISM).exists():
        cmd += ["--lora", f"{LORA_REALISM}:0.6:{how}"]
    for extra in args.lora:
        name, _, weight = extra.partition(":")
        cmd += ["--lora", f"{name}:{weight or 1.0}:{how}"]
    for spec in module_loras:
        if how == "fold":
            head, sep, tail = spec.rpartition(":")
            if sep and tail == "branch":
                spec = head + ":fold"
        cmd += ["--lora", spec]
    if mode == "i2v":
        cmd += ["--first-frame", str(images[0])] + (["--last-frame", str(images[1])] if len(images) > 1 else [])
    for p in images if mode in ("r2v", "v2v") else []:
        cmd += ["--ref", f"{p}:0.92mp"]
    clip = None
    if video:
        edits = args.video_use == "edit" or (args.video_use == "auto" and "[video editing" in done["prompt"])
        if sound == "auto":
            sound = "original" if edits and has_sound and "original soundtrack of <Video 1>" in done["prompt"] else "generate"
        clip = out.with_name(f".{out.stem}.source.mp4")  # only the part that is used, at the model's frame rate
        cut = ["ffmpeg", "-v", "error", "-y", "-t", f"{seen:.3f}", "-i", str(video), "-vf", "fps=24", "-c:v", "libx264", "-crf", "12", "-preset", "veryfast",
               "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", str(clip)]
        cmd += ["--ref", str(clip), "--window-frames", str(frames)]
        print(f"[source] {'edit' if edits else 'reference'} · {seen:.1f}s of {length:.1f}s · sound: {sound}", flush=True)
    cmd += ["--sampler", "lcm", "--knots", PIKA_KNOTS, "--cfg", "1.0", "--size", f"{w}x{h}", "--frames", str(frames),
            "--seed", str(args.seed), "--audio", str(clip) if sound == "original" else "none" if sound == "none" else "generate", "--prompt", f"@{prompt_file}", "-o", str(out)]
    finish = [sys.executable, str(Path(__file__).resolve().with_name("tela_motion.py")), "--mode", "upscale", "--video", str(out),
              "--upscale", args.upscale, "--vram-budget", args.vram_budget, "--out", str(out.with_name("." + out.stem + ".big.mp4"))]
    if args.ram_budget:
        finish += ["--ram-budget", args.ram_budget]
    finish += ["--phone"] if args.phone else []
    print(f"[create] {shlex.join(cmd)}", flush=True)
    if args.dry_run:
        print(f"[finish] {shlex.join(finish)}")
        return 0
    free_serve()
    started = time.time()
    if clip:
        subprocess.run(cut, check=True)
    try:
        rc = subprocess.run(cmd, env={**os.environ, "TELA_OVERWRITE": "1"}).returncode
    finally:
        if clip:
            clip.unlink(missing_ok=True)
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
