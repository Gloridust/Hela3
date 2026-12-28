#!/usr/bin/env python3
"""MiniMax-H3-Image still generation / editing on Tela (RTX 3060 12 GB friendly).

Text-to-image (T2I), reference-image generation and multi-reference edits
(outfit swap, background replacement, character portrait) with the native
MiniMax-H3-Image checkpoint + Ostris 2D Image VAE.
"""
import argparse
import math
import os
import shlex
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

import hw_profile

TELA = os.environ.get("TELA_BIN") or shutil.which("tela") or str(Path.home() / ".local/bin/tela")
TELA_MODELS = Path(os.environ.get("TELA_MODELS", os.path.expanduser("~/.tela/models"))).expanduser()
OUT_ROOT = Path(os.environ.get("TELA_OUTPUT_DIR", os.path.expanduser("~/tela-output"))).expanduser()
CKPT_IMAGE = "minimax-h3-image-int4.safetensors"
IMAGE_VAE = "ostris_h3_image_vae_fp16.safetensors"

LORA_REALISM = "h3-realism-people-t2v-i2v-r2v.safetensors"
LORA_TIKTOK = "ig_tiktok_aesthetic_h3_lora_v2_500.safetensors"

SIZE_PRESETS = {
    "square": "1024x1024",
    "portrait": "1024x1536",
    "story": "864x1536",
    "landscape": "1536x864",
    "hd": "1536x1536",
    "2k": "1536x2048",
    "4mp": "1792x2240",
    "16mp": "3552x4736",
}

REALISM_SUFFIX = (
    "Honest unretouched skin with visible pores and natural texture, real fabric weave, "
    "matte natural exposure, deep focus, 35mm documentary photograph, no plastic sheen or synthetic polish."
)
TIKTOK_SUFFIX = (
    "Casual handheld phone snapshot, natural phone-camera exposure, slight sensor noise, "
    "candid framing, everyday real-life background, not studio retouching."
)


def default_prompt(recipe):
    if recipe == "portrait":
        return (
            "Candid 35mm documentary portrait of the person from <Picture 1>, keeping their exact facial structure, "
            "eyes, eyebrows, nose, lips, skin pores, skin tone, hairstyle, hair color, glasses or accessories if worn, "
            "and body proportions, wearing a simple understated neutral outfit that fits the scene. Do not remove or "
            "change glasses, piercings, or distinguishing accessories. Relaxed natural expression, seated by a window "
            "in soft overcast daylight, muted lived-in interior, 35mm lens, deep focus, honest unretouched skin and "
            "fabric texture, natural film grain, matte low-contrast color."
        )
    if recipe == "outfit":
        return (
            "Candid 35mm photograph. Replace only the clothing inside the masked region with the outfit from "
            "<Picture 1>: reproduce its exact garment type, color, fabric, pattern, cut, neckline, sleeves, and "
            "accessories from <Picture 1>. <Picture 1> is a clothing reference ONLY: do not copy the face, hair, "
            "body, room, or background from <Picture 1>. Keep the person's exact face, glasses, bangs, hair, hand, "
            "body pose, and the original background completely unchanged. Match the original "
            "window light, realistic fabric folds, clean natural edges around shoulders and arms, real fabric weave, "
            "honest unretouched photo texture, 35mm documentary photograph, no plastic sheen."
        )
    if recipe == "background":
        return (
            "A candid 35mm documentary photograph of the subject from <Picture 1> inside the environment from "
            "<Picture 2>: keep the subject's exact face, hair, body shape, clothing, and pose from <Picture 1>, "
            "now standing inside the location shown in <Picture 2>, with the full environment from <Picture 2> "
            "filling the entire frame around them. Match the perspective, lighting direction, shadows, and color "
            "of <Picture 2>, with clean natural edges around hair and body, honest skin and fabric texture, "
            "deep focus, 35mm documentary photograph."
        )
    return ""


def default_mask_python():
    """Python interpreter that has mediapipe + opencv (Hela3 venv or legacy venv)."""
    for p in (
        Path.home() / ".local/share/hela3/venv/bin/python",
        Path.home() / "tools/replica-eval/.venv/bin/python",
        Path.home() / ".venvs/hela3/bin/python",
    ):
        if p.exists():
            return str(p)
    return str(Path.home() / ".local/share/hela3/venv/bin/python")

def normalize_size(size):
    s = str(size).strip().lower()
    s = SIZE_PRESETS.get(s, s)
    if not s:
        s = SIZE_PRESETS["square"]
    if "x" not in s:
        raise ValueError(f"invalid size '{size}' (use WxH or one of {', '.join(SIZE_PRESETS)})")
    w, h = s.split("x", 1)
    w, h = int(w), int(h)
    if w <= 0 or h <= 0 or w % 32 or h % 32:
        raise ValueError(f"size {w}x{h} must be positive multiples of 32")
    return f"{w}x{h}"


def fit_size_to_aspect(size, pw, ph):
    """Keep the requested pixel budget but match the person image's aspect ratio."""
    rw, rh = map(int, size.split("x"))
    area = rw * rh
    ratio = pw / float(ph)
    w = max(256, min(4736, int(round(math.sqrt(area * ratio) / 32.0)) * 32))
    h = max(256, min(4736, int(round(math.sqrt(area / ratio) / 32.0)) * 32))
    if w * h > 17_000_000:
        scale = math.sqrt(17_000_000.0 / (w * h)) * 0.98
        w = max(256, int(w * scale) // 32 * 32)
        h = max(256, int(h * scale) // 32 * 32)
    return f"{w}x{h}"


def main():
    ap = argparse.ArgumentParser(description="Tela MiniMax-H3-Image still generation / editing")
    ap.add_argument("--recipe", choices=["t2i", "portrait", "outfit", "background", "free"], default="free",
                    help="prompt/refs preset for common tasks (outfit / background / portrait / t2i / free)")
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--prompt-file", default=None)
    ap.add_argument("--ref", action="append", default=[], help="reference image (repeatable; becomes <Picture 1..N>)")
    ap.add_argument("--ref-size", default="0.92mp", help="pixel cap appended to plain --ref paths (default 0.92mp)")
    ap.add_argument("--size", default=None, help="WxH (multiples of 32) or preset: " + ", ".join(SIZE_PRESETS))
    ap.add_argument("--seed", type=int, default=1489)
    ap.add_argument("--out", "-o", default=None, help="output .png/.jpg/.webp")
    ap.add_argument("--look", choices=["natural", "real", "tiktok"], default="natural",
                    help="photographic look: natural / real (Realism People LoRA 0.6 + prompt) / tiktok (Realism 0.5 + IG-TikTok 0.5 + prompt)")
    ap.add_argument("--realism", action="store_true",
                    help="backward-compatible alias for --look real (Realism People LoRA + prompt suffix)")
    ap.add_argument("--lora", action="append", default=[], metavar="SPEC",
                    help="extra LoRA (name or path, optional :weight[:branch|fold|ref])")
    ap.add_argument("--vram-budget", default=hw_profile.settings(TELA_MODELS)["vram_budget"])
    ap.add_argument("--ram-budget", default=None)
    ap.add_argument("--steps", type=int, default=None, help="override default 6-step H3-Image schedule")
    ap.add_argument("--sampler", default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    refs = []
    ref_items = []
    for r in args.ref:
        rp = str(r)
        # split only when the suffix looks like a Tela size spec (640x768, 0.92mp, max, match)
        path_part, spec = rp, None
        if ":" in rp:
            head, tail = rp.rsplit(":", 1)
            if tail in ("max", "match") or tail.endswith("mp") or (
                "x" in tail and all(c.isdigit() or c == "x" for c in tail)
            ):
                path_part, spec = head, tail
        p = Path(path_part).expanduser().resolve()
        if not p.exists():
            sys.exit(f"reference image not found: {p}")
        ref_items.append((p, spec or args.ref_size))
        refs.append(f"{p}:{spec or args.ref_size}")

    if args.recipe == "outfit" and len(refs) != 2:
        sys.exit("outfit recipe needs exactly two --ref images: [person, garment] (masked inpaint keeps person/pose/background)")
    if args.recipe == "background" and len(refs) < 2:
        sys.exit("background recipe needs two --ref images: [subject/base, background]")
    if args.recipe in ("t2i", "free") and not (args.prompt or args.prompt_file):
        sys.exit(f"--prompt or --prompt-file is required for recipe {args.recipe}")
    if args.prompt_file:
        prompt = Path(args.prompt_file).expanduser().read_text(encoding="utf-8").strip()
    elif args.prompt:
        prompt = args.prompt.strip()
    else:
        prompt = default_prompt(args.recipe)
    look = args.look
    if args.realism and look == "natural":
        look = "real"
    if look in ("real", "tiktok") and "no plastic sheen" not in prompt.lower():
        prompt = prompt.rstrip() + " " + REALISM_SUFFIX
    if look == "tiktok" and "handheld phone" not in prompt.lower():
        prompt = prompt.rstrip() + " " + TIKTOK_SUFFIX
    if not prompt:
        sys.exit("empty prompt")

    try:
        size = normalize_size(args.size or SIZE_PRESETS["square"])
    except ValueError as e:
        sys.exit(str(e))
    if args.recipe == "outfit":
        # canvas inpaint works in the person photo's aspect ratio; keep the requested area.
        try:
            from PIL import Image as _PILImage
            with _PILImage.open(ref_items[0][0]) as _im:
                pw, ph = _im.size
            size = fit_size_to_aspect(size, pw, ph)
        except Exception as e:
            sys.exit(f"cannot read person image size: {e}")

    if args.out:
        out = Path(args.out).expanduser().resolve()
        if out.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp"):
            out = out.with_suffix(".png")
    else:
        out = (OUT_ROOT / f"image-{args.recipe}-{args.seed}").with_suffix(".png")
    out.parent.mkdir(parents=True, exist_ok=True)

    ckpt = TELA_MODELS / "diffusion_models" / CKPT_IMAGE
    image_vae = TELA_MODELS / "vae" / IMAGE_VAE
    if not args.dry_run:
        if not ckpt.exists():
            sys.exit(f"miniMax H3-Image checkpoint not found: {ckpt}\n"
                     "download: https://huggingface.co/sfumato-ai/MiniMax-H3-INT4/resolve/main/dit/minimax-h3-image-int4.safetensors")
        if not image_vae.exists():
            sys.exit(f"2D Image VAE not found: {image_vae}\n"
                     "download: https://huggingface.co/ostris/ostris_h3_image_vae/resolve/main/ostris_h3_image_vae_fp16.safetensors")

    prompt_file = out.with_suffix(".prompt.txt")
    prompt_file.write_text(prompt, encoding="utf-8")

    outfit_mask_path = None
    outfit_mask_cmd = None
    garment_cutout_path = None
    garment_cutout_cmd = None
    if args.recipe == "outfit":
        person_path = ref_items[0][0]
        garment_path = ref_items[1][0]
        outfit_mask_path = out.with_name("." + out.stem + ".outfit-mask.png")
        garment_cutout_path = out.with_name("." + out.stem + ".garment-only.png")
        mask_py = os.environ.get("TELA_MASK_PYTHON") or default_mask_python()
        script_dir = Path(__file__).resolve().parent
        outfit_mask_cmd = [mask_py, str(script_dir / "outfit_mask.py"), str(person_path), str(outfit_mask_path)]
        garment_cutout_cmd = [mask_py, str(script_dir / "garment_cutout.py"), str(garment_path), str(garment_cutout_path)]
        if args.dry_run:
            print("[outfit-mask] " + shlex.join(outfit_mask_cmd), flush=True)
            print("[garment-cutout] " + shlex.join(garment_cutout_cmd), flush=True)
        else:
            if not Path(mask_py).exists():
                sys.exit(f"outfit recipe needs mediapipe python at {mask_py} "
                         "(set TELA_MASK_PYTHON to a python with mediapipe+opencv)")
            if subprocess.run(outfit_mask_cmd).returncode != 0 or not outfit_mask_path.exists():
                sys.exit("outfit mask generation failed")
            gc = subprocess.run(garment_cutout_cmd)
            if gc.returncode == 2 or not garment_cutout_path.exists():
                # flat-lay/product photo or no clear person context: use original garment image
                garment_cutout_path = None
                print("[garment-cutout] fallback to original garment reference", flush=True)
            elif gc.returncode != 0:
                sys.exit("garment cutout failed")

    cmd = [
        TELA, "render",
        "--checkpoint", CKPT_IMAGE,
        "--quant", "dit=w4a8", "--quant", "text=w4a8",
        "--spark", "on",
        "--vram-budget", args.vram_budget,
        "--preview", "off",
    ]
    if args.ram_budget:
        cmd += ["--ram-budget", args.ram_budget]
    if args.steps is not None:
        cmd += ["--steps", str(args.steps)]
    if args.sampler:
        cmd += ["--sampler", args.sampler]
    # look LoRAs (H3-Image shares the DiT block layout with H3 video LoRAs; smoke-tested with Realism People)
    lora_dir = TELA_MODELS / "loras"
    look_loras = []
    if look == "real":
        look_loras.append((LORA_REALISM, 0.6, "branch"))
    elif look == "tiktok":
        look_loras.append((LORA_REALISM, 0.5, "branch"))
        look_loras.append((LORA_TIKTOK, 0.5, "branch"))
    for name, weight, scope in look_loras:
        lp = lora_dir / name
        if lp.exists():
            cmd += ["--lora", f"{lp}:{weight:g}:{scope}"]
        else:
            print(f"[image] WARNING: look LoRA missing: {lp}", flush=True)

    def resolve_lora(spec):
        # Bare filename resolves in ~/.tela/models/loras; keep trailing :weight[:scope].
        head, *tail = str(spec).split(":")
        p = Path(head).expanduser()
        if not p.exists() and "/" not in head:
            p = lora_dir / head
        p = p.resolve()
        if not p.exists():
            sys.exit(f"LoRA not found: {p}")
        return ":".join([str(p)] + tail)

    for spec in args.lora:
        cmd += ["--lora", resolve_lora(spec)]
    if args.recipe == "outfit":
        # IMPORTANT: pass ONLY the garment reference. The person is the canvas/mask;
        # adding the person as a second reference makes the model ignore the garment
        # and keep/recolor the original top. And when the garment reference is a
        # photo of a person, pass the clothing-only cutout so that person's face,
        # hands and background cannot leak into the reference conditioning.
        garment_ref = (f"{garment_cutout_path}:{ref_items[1][1]}" if garment_cutout_path else refs[1])
        cmd += ["--ref", garment_ref,
                "--canvas", str(ref_items[0][0]),
                "--mask", f"{outfit_mask_path}:feather=8",
                "--denoise", "1.0"]
    else:
        for r in refs:
            cmd += ["--ref", r]
    cmd += ["--size", size, "--seed", str(args.seed), "--prompt", "@" + str(prompt_file), "-o", str(out)]

    print(f"[image] {shlex.join(cmd)}", flush=True)
    if args.dry_run:
        return 0
    # best-effort: free VRAM held by local tela serve before rendering
    try:
        url = os.environ.get("TELA_SERVE_URL", "http://127.0.0.1:8770").rstrip("/") + "/free"
        urllib.request.urlopen(urllib.request.Request(url, method="POST", data=b""), timeout=5).read()
    except Exception:
        pass
    rc = subprocess.run(cmd).returncode
    for tmp in (outfit_mask_path, garment_cutout_path):
        if tmp and Path(tmp).exists():
            Path(tmp).unlink()
    if rc != 0:
        return rc
    if out.exists():
        print(f"[done] {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
