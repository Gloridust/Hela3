#!/usr/bin/env python3
"""Pictures with MiniMax-H3-Image on Tela: from a sentence, or from reference pictures plus a sentence.

  tela-image "雨夜的东京小巷，一位穿黄色雨衣的女孩"
  tela-image "她穿着图2的外套，背着图3的包，站在图4的书店里" --ref person.jpg --ref jacket.jpg --ref bag.jpg --ref shop.jpg
  tela-image --recipe outfit --ref person.jpg --ref jacket.jpg

The defaults are the tuned ones: the sentence is expanded into the long prompt the model expects (prompt_expand.py) and
the picture is rendered at about 16 megapixels, the size the model was made for.
"""
import argparse
import math
import os
import shlex
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import hw_profile
import prompt_expand

TELA = os.environ.get("TELA_BIN") or shutil.which("tela") or str(Path.home() / ".local/bin/tela")
TELA_MODELS = Path(os.environ.get("TELA_MODELS", os.path.expanduser("~/.tela/models"))).expanduser()
OUT_ROOT = Path(os.environ.get("TELA_OUTPUT_DIR", os.path.expanduser("~/tela-output"))).expanduser()
CKPT_IMAGE = "minimax-h3-image-int4.safetensors"
IMAGE_VAE = "ostris_h3_image_vae_fp16.safetensors"

LORA_REALISM = "h3-realism-people-t2v-i2v-r2v.safetensors"
LORA_FIDELITY = "H3_Image_Fidelity_E10.safetensors"  # keeps faces and products closer to the references
LORA_TIKTOK = "ig_tiktok_aesthetic_h3_lora_v2_500.safetensors"

QUALITY = {"hd": 16_000_000, "fast": 4_000_000}  # the model's range is 4-16 megapixels; faces and fabric gain most from hd
MAX_SIDE = 5120
MAX_REFS = 8
RECIPES = {
    "portrait": ((1, 1), "Take a new photograph of the person in picture 1; the face, hairstyle, glasses and body stay the same.",
                 "Relaxed candid portrait by a window in soft daylight, simple neutral clothes that fit the place."),
    "outfit": ((2, 2), "Edit picture 1: the person puts on the clothing shown in picture 2. Take only the clothing from picture 2, no person and "
                       "no place. The person, pose, framing, hands, expression, background and light of picture 1 stay identical.", ""),
    "background": ((2, 2), "Edit picture 1: put its person or object into the place shown in picture 2. Where the edge of picture 1 cuts through an arm, shoulder or object, complete that part naturally. Face, hair, clothing, pose, framing and size "
                           "in the picture stay the same; the light on the subject matches the new place.", ""),
}

REALISM_SUFFIX = (
    "Honest unretouched skin with visible pores and natural texture, real fabric weave, "
    "matte natural exposure, deep focus, 35mm documentary photograph, no plastic sheen or synthetic polish."
)
TIKTOK_SUFFIX = (
    "Casual handheld phone snapshot, natural phone-camera exposure, slight sensor noise, "
    "candid framing, everyday real-life background, not studio retouching."
)


def dimensions(ratio, area):
    """Width and height in multiples of 32 for a ratio ('3:4' or a number) and a pixel count."""
    if isinstance(ratio, str):
        a, b = ratio.split(":")
        ratio = float(a) / float(b)
    w, h = math.sqrt(area * ratio), math.sqrt(area / ratio)
    shrink = min(1.0, MAX_SIDE / max(w, h))
    return tuple(max(256, round(v * shrink / 32) * 32) for v in (w, h))


def picture_ratio(path):
    """Width / height as displayed (a phone photo may be stored on its side)."""
    out = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-frames:v", "1", "-vf", "scale=iw:ih", "-f", "image2pipe", "-c:v", "pgm", "-"],
                         capture_output=True, check=True).stdout
    w, h = out[:40].split()[1:3]
    return min(3.0, max(1 / 3, int(w) / int(h)))


def nearest_ratio(value):
    return min(prompt_expand.RATIOS, key=lambda r: abs(math.log(value * int(r.split(":")[1]) / int(r.split(":")[0]))))


def free_serve():
    """Best effort: free the graphics memory held by a local `tela serve` before rendering."""
    try:
        url = os.environ.get("TELA_SERVE_URL", "http://127.0.0.1:8770").rstrip("/") + "/free"
        urllib.request.urlopen(urllib.request.Request(url, method="POST", data=b""), timeout=5).read()
    except Exception:  # noqa: BLE001
        pass


def main():
    ap = argparse.ArgumentParser(description="Pictures from a sentence or from reference pictures (MiniMax-H3-Image)")
    ap.add_argument("text", nargs="?", help="what the picture should show, in any language")
    ap.add_argument("--prompt", help="same as the positional text")
    ap.add_argument("--prompt-file")
    ap.add_argument("--ref", action="append", default=[], help=f"reference picture, up to {MAX_REFS}; becomes <Picture 1..N>")
    ap.add_argument("--recipe", choices=["auto", "t2i", "free", *RECIPES], default="auto",
                    help="portrait: new photo of the person; outfit: [person, clothes]; background: [subject, place]; the text is then optional")
    ap.add_argument("--aspect", choices=["auto", *prompt_expand.RATIOS], default="auto",
                    help="auto: edits keep the shape of the first picture, otherwise chosen from the request")
    ap.add_argument("--quality", choices=sorted(QUALITY), default="hd", help="hd: about 16 megapixels; fast: about 4")
    ap.add_argument("--size", help="exact WxH in multiples of 32 instead of --aspect and --quality")
    ap.add_argument("--expand", choices=["auto", "off"], default="auto", help="off: use the text exactly as written")
    ap.add_argument("--look", choices=["auto", "natural", "real", "tiktok"], default="auto",
                    help="real: Realism LoRA; tiktok: phone snapshot; natural: neither; auto: real unless a drawn style is asked for")
    ap.add_argument("--realism", action="store_true", help="same as --look real")
    ap.add_argument("--ref-size", default="0.92mp", help="size at which the model sees each reference")
    ap.add_argument("--lora", action="append", default=[], metavar="SPEC", help="extra LoRA: name or path, optional :weight[:branch|fold|ref]")
    ap.add_argument("--seed", type=int, default=1489)
    ap.add_argument("--out", "-o", help="output .png/.jpg/.webp")
    ap.add_argument("--vram-budget", default=hw_profile.settings(TELA_MODELS)["vram_budget"])
    ap.add_argument("--ram-budget", default=hw_profile.settings(TELA_MODELS)["ram_budget"])
    ap.add_argument("--steps", type=int, help="default: the model's own 6 steps")
    ap.add_argument("--sampler")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    refs = [Path(r).expanduser().resolve() for r in args.ref]
    for p in refs:
        if not p.exists():
            sys.exit(f"reference picture not found: {p}")
    recipe = args.recipe if args.recipe != "auto" else "free" if refs else "t2i"
    low, high = RECIPES[recipe][0] if recipe in RECIPES else (0, 0) if recipe == "t2i" else (1, MAX_REFS)
    if not low <= len(refs) <= high:
        sys.exit(f"--recipe {recipe} takes {low if low == high else f'{low}-{high}'} --ref pictures, got {len(refs)}")
    text = (Path(args.prompt_file).expanduser().read_text(encoding="utf-8") if args.prompt_file else args.prompt or args.text or "").strip()
    request = text
    if recipe in RECIPES and not prompt_expand.is_finished(text):
        request = RECIPES[recipe][1] + " " + (text or RECIPES[recipe][2])
    if not request.strip():
        sys.exit("say what the picture should show")

    if args.out:
        out = Path(args.out).expanduser().resolve()
        if out.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp"):
            out = out.with_suffix(".png")
    else:
        out = OUT_ROOT / f"image-{recipe}-{args.seed}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    if not args.dry_run:
        for f in (TELA_MODELS / "diffusion_models" / CKPT_IMAGE, TELA_MODELS / "vae" / IMAGE_VAE):
            if not f.exists():
                sys.exit(f"model missing: {f}\ndownload: python3 download_models.py best --yes")

    aspect = None if args.aspect == "auto" else args.aspect
    ratio = picture_ratio(refs[0]) if not aspect and recipe in ("outfit", "background") else None
    print("[prompt] writing the prompt", flush=True)
    done = prompt_expand.expand("edit" if refs else "t2i", request, refs, aspect=aspect or (nearest_ratio(ratio) if ratio else None), mode=args.expand)
    if args.size:
        w, h = (int(v) for v in args.size.lower().split("x"))
        if w % 32 or h % 32 or min(w, h) < 256:
            sys.exit("--size needs multiples of 32, at least 256")
    else:
        w, h = dimensions(ratio or aspect or done["aspect_ratio"] or (picture_ratio(refs[0]) if refs else "3:4"), QUALITY[args.quality])
    look = "real" if args.realism else args.look
    if look == "auto":
        look = "real" if prompt_expand.wants_photo_look(request) else "natural"
    prompt = done["prompt"]
    if look == "tiktok":
        prompt += " " + TIKTOK_SUFFIX
    elif look == "real" and done["by"] == "user" and not prompt_expand.is_finished(prompt):
        prompt += " " + REALISM_SUFFIX
    prompt_file = out.with_suffix(".prompt.txt")
    prompt_file.write_text(prompt, encoding="utf-8")
    print(f"[prompt] {done['by']} · {w}x{h}\n{prompt}", flush=True)

    cmd = [TELA, "render", "--checkpoint", CKPT_IMAGE, "--quant", "dit=w4a8", "--quant", "text=w4a8", "--spark", "on",
           "--vram-budget", args.vram_budget, "--preview", "off"]
    for flag, value in (("--ram-budget", args.ram_budget), ("--steps", args.steps), ("--sampler", args.sampler)):
        cmd += [flag, str(value)] if value not in (None, "") else []
    # With references the fidelity LoRA does the work; the realism LoRA is trained on other faces and softens glasses.
    loras = [(LORA_FIDELITY, 1.0)] if refs else [(LORA_REALISM, 0.6)] if look == "real" else []
    if look == "tiktok":
        loras += [(LORA_REALISM, 0.5), (LORA_TIKTOK, 0.5)]
    for name, weight in loras:
        if (TELA_MODELS / "loras" / name).exists():
            cmd += ["--lora", f"{TELA_MODELS / 'loras' / name}:{weight:g}:branch"]
        else:
            print(f"[image] optional LoRA not downloaded: {name}", flush=True)
    for spec in args.lora:
        head, *tail = spec.split(":")
        p = Path(head).expanduser()
        p = p if p.exists() or "/" in head else TELA_MODELS / "loras" / head
        if not p.exists():
            sys.exit(f"LoRA not found: {p}")
        cmd += ["--lora", ":".join([str(p.resolve()), *tail])]
    for p in refs:
        cmd += ["--ref", f"{p}:{args.ref_size}"]
    cmd += ["--size", f"{w}x{h}", "--seed", str(args.seed), "--prompt", f"@{prompt_file}", "-o", str(out)]
    print(f"[image] {shlex.join(cmd)}", flush=True)
    if args.dry_run:
        return 0
    free_serve()
    started = time.time()
    rc = subprocess.run(cmd, env={**os.environ, "TELA_OVERWRITE": "1"}).returncode
    print(f"[time] image {time.time() - started:.1f}s", flush=True)
    if rc == 0:
        print(f"[done] {out}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
