#!/usr/bin/env python3
"""One-command MiniMax-H3 motion transfer / character swap on Tela (RTX 3060 12 GB friendly).

  - swap:  Ref2VA character swap: person photo(s) (<Picture 1..N>) + dance/motion video (<Video 1>)
           Repeat --photo multiple times for multi-person replacement; use --hint for each photo
           to say which performer it replaces (e.g. "the man on the left in black").
  - pose:  skeleton-guided animation: photo + OpenPose-style pose video via Fun ControlNet (needs INT8 DiT)
  - outfit: 人物换装（只换衣服）: per-frame clothing masks + canvas inpaint keeps the source performer's face/pose/background/audio and repaints only clothes from --outfit-photo (<Picture 1>)
  - background: 背景替换（遮罩重绘）: keeps the original performer from --video (MediaPipe selfie mask) and repaints only the background from --background-photo (<Picture 1>) via --canvas/--mask
  - --two-pass: X/Twitter "two-stage lock-face" workflow mapped to Tela
                pass 1 swap @ 0.70 MP (lcm 8 steps + Pika ref2va + character_swap 0.65)
                pass 2 refine @ 1.5 MP (euler 4 steps denoise 0.28 + Pika 8-step HD 0.6, reference image only)
"""
import argparse
import atexit
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tela_modules  # noqa: E402  optional Sentinel7/h3 LoRA catalog

TELA = os.environ.get("TELA_BIN") or shutil.which("tela") or str(Path.home() / ".local/bin/tela")
MODELS = Path(os.environ.get("TELA_MODELS", os.path.expanduser("~/.tela/models"))).expanduser()
OUT_ROOT = Path(os.environ.get("TELA_OUTPUT_DIR", os.path.expanduser("~/tela-output"))).expanduser()

CKPT_INT4 = "minimax-h3-ref2va-int4.safetensors"
CKPT_INT8 = "minimax_h3_ref2va_pruned_int8_convrot.safetensors"
LORA_PIKA6 = "pika_h3_flex_ref2va_v1_bf16.safetensors"
LORA_PIKA8_HD = "pika_h3_flex_turbo_8step_hd_ref2va.safetensors"
LORA_ANYFLOW = "anyflow2_h3_ref2va_33b_4step_bf16.safetensors"
LORA_CHAR_SWAP = "h3_character_swap_v1.5.safetensors"
LORA_REALISM = "h3-realism-people-t2v-i2v-r2v.safetensors"
LORA_TIKTOK = "ig_tiktok_aesthetic_h3_lora_v2_500.safetensors"
LORA_HANDHELD = "handheld_h3_100.safetensors"
LATENT_UPSCALER = "minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors"
CONTROLNET = "minimax_h3_fun_controlnet_union_2.0_pruned_int8_convrot.safetensors"

PIKA_KNOTS = "1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0"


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


def probe(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout
    d = json.loads(out)
    v = next((s for s in d.get("streams", []) if s.get("codec_type") == "video"), None)
    if not v:
        sys.exit(f"no video stream in {path}")
    has_audio = any(s.get("codec_type") == "audio" for s in d.get("streams", []))
    dur = float(d.get("format", {}).get("duration", 0) or 0)
    return {
        "w": int(v["width"]), "h": int(v["height"]),
        "fps": v.get("avg_frame_rate", "0/1"), "duration": dur,
        "has_audio": has_audio,
    }


def pixels_for(mp, w, h):
    """WxH multiples of 32 with aspect of w:h and area close to mp megapixels."""
    r = w / h
    H = int(round((mp * 1e6 / r) ** 0.5 / 32.0)) * 32
    W = int(round(H * r / 32.0)) * 32
    return max(32, W), max(32, H)


def snap_down_frames(n):
    cands = [5 + 17 * k for k in range(0, 200) if 5 + 17 * k <= n]
    return cands[-1] if cands else 0


def default_hints(n):
    if n <= 1:
        return [""]
    if n == 2:
        return ["the performer on the left side of the frame",
                "the performer on the right side of the frame"]
    if n == 3:
        return ["the performer on the left side of the frame",
                "the performer in the center of the frame",
                "the performer on the right side of the frame"]
    return [f"performer #{i + 1} in the frame" for i in range(n)]


def multi_subject_lines(hints):
    return "\n".join(
        f"<Subject {i}>: The person from <Picture {i}>, {hint}. Keep their exact face, eyes, eyebrows, "
        f"nose, lips, skin tone, hair, build, and outfit."
        for i, hint in enumerate(hints, 1)
    )


def default_swap_prompt(has_audio, hints=None):
    if hints and len(hints) > 1:
        n = len(hints)
        subs = multi_subject_lines(hints)
        pairs = "; ".join(f"<Subject {i}> replaces {hint}" for i, hint in enumerate(hints, 1))
        summary_tags = "[video editing + reference generation" + (" + audio reuse" if has_audio else "") + "]"
        audio_ret = ("\n<Audio 1> (throughout [Shot 1]): original voice, music and ambient audio fully_copy from <Audio 1>."
                     if has_audio else "")
        audio_desc = (" while keeping the original soundtrack from <Audio 1>" if has_audio
                      else " with quiet natural ambient sound, no music")
        audio_section = "Matches <Audio 1> verbatim with synchronized movement." if has_audio else "Quiet natural ambient sound matching the scene, no music."
        return f"""subject_definitions:
{subs}

summary:
{summary_tags} Replace each corresponding performer in <Video 1> with the matching subject: {pairs}. Preserve the exact body choreography, facial timing, camera trajectory, environment, and lighting from <Video 1>{audio_desc}.

retention_analysis:
{chr(10).join(f'<Subject {i}> (throughout [Shot 1]): face, identity, natural skin texture, hair, and clothing fully_preserved from <Picture {i}>.' for i in range(1, n + 1))}
<Video 1> (throughout [Shot 1]): scene layout, lighting direction, camera movement, posture shifts, hand gestures, and facial timing attribute_transfer from <Video 1>.{audio_ret}

detailed_description:
[Shot 1] Live-action handheld smartphone shot matching the exact lens perspective, framing, and camera movement of <Video 1>. Each subject in <Picture 1..{n}> replaces only their matched performer in <Video 1>: {pairs}. Keep every subject's face, hair, build, and outfit distinct from the other subjects, with no identity blending. They perform the exact head turns, eye gaze shifts, body moves, arm gestures, and hand movements of their corresponding performers in <Video 1>. Hair and clothing react naturally to each motion while each face stays clearly visible and consistent with its own <Picture K>. Background surfaces, shadows, and depth remain consistent with <Video 1> throughout the shot.

overall_soundscape: {audio_section}

non_diegetic_music: N/A"""
    if has_audio:
        return """subject_definitions:
<Subject 1>: The person from <Picture 1>, keeping their exact face, eyes, eyebrows, nose, lips, skin tone, hair, build, and outfit.

summary:
[video editing + reference generation + audio reuse] Replace the performer in <Video 1> with <Subject 1>, preserving the exact body choreography, facial timing, camera trajectory, environment, and lighting from <Video 1> while keeping the original soundtrack from <Audio 1>.

retention_analysis:
<Subject 1> (throughout [Shot 1]): face, identity, natural skin texture, hair, and clothing fully_preserved from <Picture 1>.
<Video 1> (throughout [Shot 1]): scene layout, lighting direction, camera movement, posture shifts, hand gestures, and lip-sync timing attribute_transfer from <Video 1>.
<Audio 1> (throughout [Shot 1]): original voice, music and ambient audio fully_copy from <Audio 1>.

detailed_description:
[Shot 1] Live-action handheld smartphone shot matching the exact lens perspective, framing, and camera movement of <Video 1>. <Subject 1> stands in the same environment under the same natural lighting, performing the exact head turns, eye gaze shifts, body moves, arm gestures, and hand movements of the performer in <Video 1>. Their hair and clothing react naturally to each motion while their face stays clearly visible and consistent with <Picture 1>. Background surfaces, shadows, and depth remain consistent with <Video 1> throughout the shot.

overall_soundscape: Matches <Audio 1> verbatim with synchronized movement.

non_diegetic_music: N/A"""
    return """subject_definitions:
<Subject 1>: The person from <Picture 1>, keeping their exact face, eyes, eyebrows, nose, lips, skin tone, hair, build, and outfit.

summary:
[video editing + reference generation] Replace the performer in <Video 1> with <Subject 1>, preserving the exact body choreography, facial timing, camera trajectory, environment, and lighting from <Video 1>.

retention_analysis:
<Subject 1> (throughout [Shot 1]): face, identity, natural skin texture, hair, and clothing fully_preserved from <Picture 1>.
<Video 1> (throughout [Shot 1]): scene layout, lighting direction, camera movement, posture shifts, hand gestures, and facial timing attribute_transfer from <Video 1>.

detailed_description:
[Shot 1] Live-action handheld smartphone shot matching the exact lens perspective, framing, and camera movement of <Video 1>. <Subject 1> stands in the same environment under the same natural lighting, performing the exact head turns, eye gaze shifts, body moves, arm gestures, and hand movements of the performer in <Video 1>. Their hair and clothing react naturally to each motion while their face stays clearly visible and consistent with <Picture 1>. Background surfaces, shadows, and depth remain consistent with <Video 1> throughout the shot.

overall_soundscape: Quiet natural ambient sound matching the scene, no music.

non_diegetic_music: N/A"""


def default_pose_prompt(has_audio):
    audio_line = ("The original soundtrack from the source clip plays unchanged with all motion synchronized to its beat."
                  if has_audio else "Quiet natural ambient sound matching the scene, no music.")
    return f"""subject_definitions:
<Subject 1>: The person from <Picture 1>, keeping their exact face, eyes, eyebrows, nose, lips, skin tone, hair, build, and outfit.

summary:
[video editing + reference generation] Animate <Subject 1> with the exact full-body dance choreography, timing, and camera framing shown by the pose control video, preserving the identity and look of <Picture 1>.

retention_analysis:
<Subject 1> (throughout [Shot 1]): face, identity, natural skin texture, hair, and clothing fully_preserved from <Picture 1>.
The pose control video (throughout [Shot 1]): full-body pose, arm and hand gestures, torso and hip motion, leg and footwork, and timing attribute_transfer from the pose skeleton.

detailed_description:
[Shot 1] Live-action handheld smartphone shot matching the framing, lens perspective and camera movement of the dance video. <Subject 1> performs the exact full-body dance choreography shown by the pose control video, moving their arms, hands, hips, legs and head in sync with every beat, with crisp hand and finger detail and a face that stays clearly visible and consistent with <Picture 1>. Their hair and clothing react naturally to each motion. The background is a clean, believable real-world setting matching the lighting of the pose reference, with natural shadows and depth.

overall_soundscape: {audio_line}

non_diegetic_music: N/A"""


def default_outfit_prompt(has_audio):
    audio_ret = ("\n<Audio 1> (throughout [Shot 1]): original voice, music and ambient audio fully_copy from <Audio 1>."
                 if has_audio else "")
    audio_section = "Matches <Audio 1> verbatim with synchronized movement." if has_audio else "Quiet natural ambient sound matching the scene, no music."
    audio_desc = (" while keeping the original soundtrack from <Audio 1>" if has_audio
                  else " with quiet natural ambient sound, no music")
    return f"""subject_definitions:
<Subject 1>: The person from <Picture 1>, keeping their exact face, eyes, eyebrows, nose, lips, skin tone, hair, build, and body shape.
<Subject 2>: The garment/outfit from <Picture 2>, keeping its exact clothing type, color, fabric, pattern, cut, neckline, sleeves, and accessories.

summary:
[video editing + reference generation{" + audio reuse" if has_audio else ""}] Replace the performer in <Video 1> with <Subject 1> from <Picture 1>, preserving the exact choreography, camera framing, lighting, and environment of <Video 1>, and dress <Subject 1> in the outfit <Subject 2> from <Picture 2>{audio_desc}.

retention_analysis:
<Subject 1> (throughout [Shot 1]): face, identity, natural skin texture, hair, body shape, and body proportions fully_preserved from <Picture 1>.
<Picture 2> (throughout [Shot 1]): clothing design, color, fabric, pattern, and fit attribute_transfer from <Picture 2>.
<Video 1> (throughout [Shot 1]): scene layout, camera movement, posture shifts, hand gestures, and timing attribute_transfer from <Video 1>.{audio_ret}

detailed_description:
[Shot 1] Live-action handheld smartphone shot matching the exact lens perspective, framing, and camera movement of <Video 1>. <Subject 1> takes the exact place of the performer in <Video 1> and performs the exact head turns, eye gaze shifts, body moves, arm gestures, and hand movements of that performer, wearing the outfit from <Picture 2>: the same garment type, color, fabric, pattern, cut, neckline, sleeves, and accessories. The clothing fits naturally on <Subject 1> body and its fabric folds, drape, and motion follow each movement without changing outfit or flickering. <Subject 1> face, hair, skin tone, and body proportions remain identical to <Picture 1> throughout; the performer in every frame is <Subject 1> from <Picture 1>. Background surfaces, shadows, and depth remain consistent with <Video 1>.

overall_soundscape: {audio_section}

non_diegetic_music: N/A"""


def default_outfit_masked_prompt(has_audio):
    audio_line = ("The original soundtrack from the source clip plays unchanged with all motion synchronized to its beat."
                  if has_audio else "Quiet natural ambient sound matching the scene, no music.")
    return f"""[Shot 1] Live-action handheld smartphone shot. Replace only the clothing on the performer inside the masked region with the outfit from <Picture 1>: reproduce its exact garment type, color, fabric, pattern, cut, neckline, sleeves, and accessories from <Picture 1>. <Picture 1> is a clothing reference ONLY: do not copy the face, hair, body, room, or background from <Picture 1>. Keep the performer's exact face, glasses or accessories if worn, hair, hands, body shape, pose, body motion, timing, camera framing, original background, and lighting from the canvas video completely unchanged. The new clothing fits naturally and its fabric folds, drape, and motion follow each movement without changing outfit or flickering. Clean natural edges around shoulders, arms and neck. 35mm documentary, deep focus, honest fabric texture.

overall_soundscape: {audio_line}

non_diegetic_music: N/A"""


def default_background_prompt(has_audio, desc=""):
    desc = (desc or "").strip()
    if desc:
        scene = (f"The entire setting is the environment from <Picture 1>: {desc}. "
                 f"Reproduce the location layout, colors, surfaces, depth, and lighting direction of <Picture 1> around the performer.")
    else:
        scene = ("The entire setting is the environment from <Picture 1>: the same location layout, architecture, "
                 "surfaces, colors, depth, and soft ambient light fill the frame behind and around the performer, "
                 "matching the lighting direction and atmosphere of <Picture 1>.")
    return (f"[Shot 1] Live-action handheld smartphone shot. {scene} "
            "The performer dances in this setting with natural face, hair, clothing, body motion, timing, and framing. "
            "Light falls naturally across the performer with matching shadows and reflections, clean realistic edges "
            "around hair and body, no flicker. 35mm documentary, deep focus.")


def default_refine_prompt(hints=None):
    if hints and len(hints) > 1:
        n = len(hints)
        subs = multi_subject_lines(hints)
        pairs = "; ".join(f"<Subject {i}> replaces {hint}" for i, hint in enumerate(hints, 1))
        ids = " and ".join(f"<Subject {i}> from <Picture {i}>" for i in range(1, n + 1))
        return f"""subject_definitions:
{subs}

summary:
[video editing + reference generation] Refine the existing clip for photorealistic natural skin, hair and fabric detail while keeping the identity of each subject ({ids}) and the motion, framing, lighting and audio unchanged.

detailed_description:
[Shot 1] Live-action handheld smartphone footage with natural skin texture, visible pores and subtle skin unevenness, individual hair strands, honest fabric weave, matte natural phone exposure and deep focus. Keep each subject clearly distinct and matched to their own reference ({pairs}). Remove any plastic sheen, over-smoothed skin or synthetic polish while preserving the exact performance, timing, camera movement and background continuity of the source clip and the exact likeness of {ids}."""
    return """subject_definitions:
<Subject 1>: The person from <Picture 1>, keeping their exact face, eyes, eyebrows, nose, lips, skin tone, hair, build, and outfit.

summary:
[video editing + reference generation] Refine the existing clip for photorealistic natural skin, hair and fabric detail while keeping <Subject 1> identity, motion, framing, lighting and audio unchanged.

detailed_description:
[Shot 1] Live-action handheld smartphone footage with natural skin texture, visible pores and subtle skin unevenness, individual hair strands, honest fabric weave, matte natural phone exposure and deep focus. Remove any plastic sheen, over-smoothed skin or synthetic polish while preserving the exact performance, timing, camera movement and background continuity of the source clip and the exact likeness of <Subject 1> from <Picture 1>."""



def normalize_schedule(cmd, args):
    """Ensure --steps and --knots are never both present (explicit --knots wins over --steps)."""
    def drop(flag):
        while flag in cmd:
            i = cmd.index(flag)
            del cmd[i:i+2]
    if args.sampler:
        if "--sampler" in cmd:
            cmd[cmd.index("--sampler") + 1] = args.sampler
        else:
            cmd += ["--sampler", args.sampler]
    if args.knots:
        drop("--steps")
        drop("--knots")
        cmd += ["--knots", args.knots]
    elif args.steps is not None:
        drop("--knots")
        drop("--steps")
        cmd += ["--steps", str(args.steps)]
    if args.shift:
        if "--shift" in cmd:
            cmd[cmd.index("--shift") + 1] = args.shift
        else:
            cmd += ["--shift", args.shift]
    return cmd


def free_serve_vram():
    """Best-effort: ask local tela serve to unload VRAM before a CLI render."""
    url = os.environ.get("TELA_SERVE_URL", "http://127.0.0.1:8770").rstrip("/") + "/free"
    try:
        urllib.request.urlopen(urllib.request.Request(url, method="POST", data=b""), timeout=5).read()
        return True
    except Exception:
        return False


def add_lora(cmd, spec):
    cmd += ["--lora", spec]


def write_white_png(path):
    """1x1 white PNG (used as a static all-edit mask for latent-upscaler refine with --canvas)."""
    import struct, zlib
    sig = b"\x89PNG\r\n\x1a\n"
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)  # 8-bit RGB
    raw = b"\x00\xff\xff\xff"
    path.write_bytes(sig + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def main():
    ap = argparse.ArgumentParser(description="Tela MiniMax-H3 motion transfer (swap / pose / two-pass refine)")
    ap.add_argument("--photo", "-p", action="append", default=[],
                    help="person reference photo (repeat for multi-person: becomes <Picture 1>, <Picture 2>, ...). "
                         "Required for swap/pose; not used for outfit/background (they keep the original performer from --video)")
    ap.add_argument("--hint", action="append", default=[], metavar="TEXT",
                    help="location/appearance hint for the corresponding --photo, e.g. 'the man on the left in black' (repeatable)")
    ap.add_argument("--video", "-v", help="dance / motion reference video (becomes <Video 1>)")
    ap.add_argument("--out", "-o", default=None, help="output mp4")
    ap.add_argument("--mode", choices=["swap", "pose", "outfit", "background"], default="swap",
                    help="swap = Ref2VA character swap (default); pose = pose-skeleton ControlNet (needs INT8 DiT); "
                         "outfit = 人物换装（只换衣服：--outfit-photo garment + --video，保留原人物）；"
                         "background = 背景替换（--background-photo scene + --video，保留原人物）")
    ap.add_argument("--outfit-photo", default=None, help="garment/outfit reference image for --mode outfit (clothing-only reference; preserves source performer)")
    ap.add_argument("--background-photo", default=None, help="background/scene reference image for --mode background (<Picture 1>)")
    ap.add_argument("--background-desc", default=None, help="optional textual description of the target background scene (--mode background)")
    ap.add_argument("--two-pass", action="store_true",
                    help="two-stage lock-face: 0.70MP swap then 1.5MP low-denoise refine with HD LoRA")
    ap.add_argument("--preset", choices=["pika", "pika8", "anyflow"], default=None,
                    help="base LoRA/sampler preset (default: pika 6-step; two-pass stage1: pika8)")
    ap.add_argument("--sampler", default=None)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--knots", default=None)
    ap.add_argument("--shift", default=None)
    ap.add_argument("--size", default=None, help="e.g. 0.92mp or 720x1280 (default swap 0.92mp; two-pass 0.70mp)")
    ap.add_argument("--frames", type=int, default=None)
    ap.add_argument("--seed", type=int, default=1489)
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--prompt-file", default=None)
    ap.add_argument("--audio", choices=["auto", "forced", "generate", "none", "path"], default="auto")
    ap.add_argument("--audio-file", default=None, help="external audio path when --audio path")
    # style / extra LoRAs
    ap.add_argument("--look", choices=["natural", "real", "tiktok"], default=None,
                    help="convenience: real = Realism People 0.6; tiktok = Realism 0.5 + TikTok 0.6 + Handheld 1.2")
    ap.add_argument("--realism", type=float, default=None, help="Realism People LoRA strength (0 disables)")
    ap.add_argument("--tiktok", type=float, default=None, help="IG/TikTok aesthetic LoRA strength")
    ap.add_argument("--handheld", type=float, default=None, help="handheld camera shake LoRA strength")
    ap.add_argument("--character-swap", type=float, default=None,
                    help="h3_character_swap_v1.5 strength (default 0 single-pass, 0.65 with --two-pass)")
    ap.add_argument("--extra-lora", action="append", default=[], metavar="SPEC",
                    help="raw Tela --lora spec, e.g. my.safetensors:0.7:branch (repeatable)")
    ap.add_argument("--module", action="append", default=[], metavar="ID[:WEIGHT[:SCOPE]]",
                    help="optional LoRA module from the Sentinel7/h3 catalog (see `tela-module list`; "
                         "downloaded on demand; repeatable)")
    ap.add_argument("--allow-nsfw", action="store_true",
                    help="allow catalog modules marked adult (NSFW)")
    ap.add_argument("--no-module-triggers", action="store_true",
                    help="do not auto-prepend short trigger words of selected --module entries")
    # pose mode
    ap.add_argument("--pose-video", default=None, help="pre-extracted pose skeleton video (skips extract-pose.py)")
    ap.add_argument("--pose-script", default=None, help="path to extract_pose.py")
    ap.add_argument("--controlnet-strength", default="1.0:0.0:1.0")
    ap.add_argument("--vram-budget", default="6gb", help="Tela --vram-budget (default 6gb for shared 12GB card)")
    ap.add_argument("--ram-budget", default=None)
    ap.add_argument("--ref-cache", choices=["auto", "off", "dna"], default=None)
    ap.add_argument("--preview", default="off", help="Tela --preview (default off for scripts; auto/on for live HUD)")
    ap.add_argument("--phone", action="store_true", help="also write a phone/TikTok-finished 1080p version")
    ap.add_argument("--crf", type=int, default=None)
    # two-pass refine options
    ap.add_argument("--refine-mode", choices=["canvas", "latent"], default="canvas",
                    help="canvas (default/recommended): --canvas stage1 + --size + --denoise 0.28 + HD LoRA; "
                         "latent: --latent-upscaler conv3d refine with --canvas + white --mask (also reruns stage1 DiT)")
    ap.add_argument("--refine-size", default="1.5mp", help="refine target: e.g. 1.5mp or 1080x1920")
    ap.add_argument("--refine-denoise", type=float, default=0.28)
    ap.add_argument("--refine-steps", type=int, default=4)
    ap.add_argument("--refine-sampler", default="euler")
    ap.add_argument("--refine-hd-lora", default="0.6", help="Pika 8-step HD LoRA strength in pass 2 (default 0.6)")
    ap.add_argument("--prompt-refine", default=None)
    ap.add_argument("--prompt-refine-file", default=None)
    ap.add_argument("--keep-stage1", action="store_true", help="keep intermediate pass1 mp4")
    ap.add_argument("--dry-run", action="store_true", help="print planned commands without running")
    args = ap.parse_args()

    photos = []
    for p in args.photo:
        photo_path = Path(p).expanduser().resolve()
        if not photo_path.exists():
            sys.exit(f"photo not found: {photo_path}")
        photos.append(photo_path)
    n_photos = len(photos)
    edit_ref = None
    if args.mode == "outfit":
        if args.two_pass:
            sys.exit("--two-pass only supports --mode swap")
        if n_photos:
            sys.exit("outfit mode keeps the original performer from --video and only changes clothes; "
                     "do not pass --photo (use --mode swap to change the person)")
        if not args.outfit_photo:
            sys.exit("--outfit-photo is required in outfit mode")
        edit_ref = Path(args.outfit_photo).expanduser().resolve()
        if not edit_ref.exists():
            sys.exit(f"outfit photo not found: {edit_ref}")
    elif args.mode == "background":
        if args.two_pass:
            sys.exit("--two-pass only supports --mode swap")
        if n_photos:
            sys.exit("background mode keeps the original performer from --video; do not pass --photo "
                     "(use --mode swap or --mode outfit to change the person)")
        if not args.background_photo:
            sys.exit("--background-photo is required in background mode")
        edit_ref = Path(args.background_photo).expanduser().resolve()
        if not edit_ref.exists():
            sys.exit(f"background photo not found: {edit_ref}")
    if args.mode == "pose" and n_photos > 1:
        sys.exit("pose mode supports one --photo; use swap or --two-pass for multiple people")
    if args.mode in ("swap", "pose") and n_photos < 1:
        sys.exit(f"--photo is required in {args.mode} mode")
    if args.hint and len(args.hint) > max(1, n_photos):
        sys.exit(f"got {len(args.hint)} --hint values but only {n_photos} --photo files")
    hints = list(args.hint) + default_hints(n_photos or 1)[len(args.hint):]
    if n_photos > 1:
        defaults = default_hints(n_photos)
        hints = [str(h).strip() or defaults[i] for i, h in enumerate(hints)]
    if args.mode in ("outfit", "background"):
        hints = [""]
    masked_outfit = (args.mode == "outfit")
    photo = photos[0] if photos else None
    if args.mode in ("swap", "outfit", "background") and not args.video:
        sys.exit(f"--video is required in {args.mode} mode")
    video = Path(args.video).expanduser().resolve() if args.video else None
    if video and not video.exists():
        sys.exit(f"video not found: {video}")

    vinfo = probe(video) if video else None
    has_audio = bool(vinfo and vinfo["has_audio"])

    # Resolve look / style strengths
    realism, tiktok, handheld = args.realism, args.tiktok, args.handheld
    if args.look == "real":
        realism = 0.6 if realism is None else realism
    elif args.look == "tiktok":
        realism = 0.5 if realism is None else realism
        tiktok = 0.6 if tiktok is None else tiktok
        handheld = 1.2 if handheld is None else handheld
    realism = 0.0 if realism is None else realism
    tiktok = 0.0 if tiktok is None else tiktok
    handheld = 0.0 if handheld is None else handheld

    # Output path
    if args.out:
        out = Path(args.out).expanduser().resolve()
    else:
        if photo is None:
            photo_tag = "source" if video else "edit"
        else:
            photo_tag = photo.stem if n_photos == 1 else f"multi{n_photos}-{photo.stem}"
        stem = f"{video.stem if video else 'photo'}-{photo_tag}-{args.mode}"
        if args.two_pass:
            stem += "-2p"
        out = (OUT_ROOT / stem).with_suffix(".mp4")
    out.parent.mkdir(parents=True, exist_ok=True)

    # outfit: masked inpaint keeps the source performer as canvas and updates only clothes.
    # background: background image alone is <Picture 1> via canvas/mask inpaint.
    ref_photos = list(photos)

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
        if mod.get("auto_trigger") and mod.get("trigger") and not args.no_module_triggers:
            module_triggers.append(mod["trigger"].strip())
        print(f"[module] {mod['id']} {mod['label']} weight={weight:g} scope={scope}", flush=True)

    def write_prompt(text, suffix):
        f = out.with_suffix(suffix if suffix.startswith(".") else "." + suffix)
        f.write_text(text, encoding="utf-8")
        return f

    def style_loras():
        specs = []
        if realism > 0:
            specs.append(f"{LORA_REALISM}:{realism}:branch")
        if tiktok > 0:
            specs.append(f"{LORA_TIKTOK}:{tiktok}:branch")
        if handheld > 0:
            specs.append(f"{LORA_HANDHELD}:{handheld}:branch")
        specs += list(args.extra_lora)
        specs += list(module_loras)
        return specs

    def with_trigger(text):
        prefix = []
        lower = text.lower()
        for trig in module_triggers:
            if trig.lower() not in lower:
                prefix.append(trig)
        if realism > 0 and not text.lstrip().lower().startswith("r34l1sm"):
            prefix.append("r34l1sm")
        if prefix:
            return ", ".join(prefix) + ", " + text
        return text

    def get_prompt(custom, custom_file, default_text, suffix):
        if custom_file:
            text = Path(custom_file).expanduser().read_text(encoding="utf-8")
        elif custom:
            text = custom
        else:
            text = default_text
        text = with_trigger(text)
        return write_prompt(text, suffix)

    def base_env():
        env = os.environ.copy()
        env.setdefault("PATH", str(Path.home() / ".local/bin") + os.pathsep + env.get("PATH", "/usr/bin:/bin"))
        return env

    def run(cmd, env=None, stage=None):
        if args.dry_run:
            print((f"[{stage}] " if stage else "") + shlex.join(cmd))
            return 0
        print((f"[{stage}] " if stage else "") + shlex.join(cmd), flush=True)
        return subprocess.run(cmd, env=env).returncode

    def prepare_garment_ref():
        """Clothing-only cutout for outfit mode (fallback to original on flat-lay/product photos)."""
        if args.mode != "outfit":
            return edit_ref
        mask_py = os.environ.get("TELA_MASK_PYTHON") or default_mask_python()
        script = Path(__file__).resolve().with_name("garment_cutout.py")
        cut = out.with_name("." + out.stem + ".garment-only.png")
        cmd = [mask_py, str(script), str(edit_ref), str(cut)]
        if args.dry_run:
            print("[outfit-garment] " + shlex.join(cmd), flush=True)
            return edit_ref
        if not Path(mask_py).exists():
            print(f"[outfit-garment] WARNING: mediapipe python missing ({mask_py}); using original garment image", flush=True)
            return edit_ref
        rc = subprocess.run(cmd).returncode
        if rc == 0 and cut.exists():
            atexit.register(lambda p=cut: Path(p).unlink(missing_ok=True))
            print(f"[outfit-garment] using clothing cutout: {cut}", flush=True)
            return cut
        if rc == 2:
            print("[outfit-garment] fallback to original garment reference", flush=True)
            return edit_ref
        sys.exit("garment cutout failed")

    if args.two_pass and args.mode != "swap":
        sys.exit("--two-pass only supports --mode swap")

    if not args.dry_run:
        free_serve_vram()

    # ---------------- pose mode ----------------
    if args.mode == "pose":
        if not video:
            sys.exit("--video is required in pose mode")
        # 1) pose skeleton
        if args.pose_video:
            pose_video = Path(args.pose_video).expanduser().resolve()
            if not pose_video.exists():
                sys.exit(f"pose video not found: {pose_video}")
        else:
            pose_script = Path(args.pose_script) if args.pose_script else Path(__file__).with_name("extract_pose.py")
            pose_video = out.with_name(out.stem + ".pose.mp4")
            if args.frames:
                frames = args.frames
            else:
                frames = snap_down_frames(int(round(vinfo["duration"] * 24)))
                if frames > 651:
                    sys.exit(f"video is {vinfo['duration']:.1f}s; ControlNet is single-pass (max 651 frames / 27.1s). "
                             f"Trim with ffmpeg or pass --frames 243 etc.")
            pcmd = [sys.executable, str(pose_script), str(video), "-o", str(pose_video), "--frames", str(frames)]
            if args.dry_run and not pose_video.exists():
                print("[pose] " + shlex.join(pcmd))
                pose_video_ready = False
            else:
                if not pose_video.exists():
                    rc = subprocess.run(pcmd).returncode
                    if rc != 0:
                        sys.exit(f"pose extraction failed (rc={rc}); start ComfyUI with ~/bin/comfyui-h3.sh start")
                pose_video_ready = True
        # 2) controlnet render with INT8 DiT
        cmd = [TELA, "render", "--checkpoint", CKPT_INT8, "--quant", "dit=int8", "--quant", "text=w4a8",
               "--spark", "on", "--vram-budget", args.vram_budget]
        if args.ram_budget:
            cmd += ["--ram-budget", args.ram_budget]
        cmd += ["--preview", args.preview]
        # Pika 6-step default
        cmd += ["--lora", f"{LORA_PIKA6}:1.0:branch"]
        cmd += ["--sampler", "lcm", "--knots", PIKA_KNOTS, "--cfg", "1.0"]
        normalize_schedule(cmd, args)
        for spec in style_loras():
            add_lora(cmd, spec)
        if args.character_swap:
            add_lora(cmd, f"{LORA_CHAR_SWAP}:{args.character_swap}:branch")
        # refs: photo size 0.92mp + control video (no <Video 1> video ref -> avoids pcrg/multi-video restriction)
        cmd += ["--ref", f"{photo}:0.92mp", "--ref-tokens", "full"]
        cmd += ["--controlnet", f"{CONTROLNET}:{args.controlnet_strength}", "--control", str(pose_video)]
        # size from video aspect
        if args.size:
            if args.size.endswith("mp"):
                W, H = pixels_for(float(args.size[:-2]), vinfo["w"], vinfo["h"])
                size_arg = f"{W}x{H}"
            else:
                size_arg = args.size
        else:
            W, H = pixels_for(0.92, vinfo["w"], vinfo["h"])
            size_arg = f"{W}x{H}"
        cmd += ["--size", size_arg]
        cmd += ["--frames", str(args.frames or snap_down_frames(int(round(vinfo["duration"] * 24))) or 5)]
        # audio from source video as external track (control video isn't a --ref)
        if args.audio == "auto":
            if has_audio:
                cmd += ["--audio", str(video)]
            else:
                cmd += ["--audio", "none"]
        elif args.audio == "path":
            if not args.audio_file:
                sys.exit("--audio path needs --audio-file")
            cmd += ["--audio", str(Path(args.audio_file).expanduser().resolve())]
        else:
            cmd += ["--audio", args.audio]
        prompt_file = get_prompt(args.prompt, args.prompt_file, default_pose_prompt(has_audio), ".prompt.txt")
        cmd += ["--prompt", "@" + str(prompt_file), "--seed", str(args.seed), "-o", str(out)]
        if args.crf is not None:
            cmd += ["--crf", str(args.crf)]
        rc = run(cmd, env=base_env(), stage="pose")
        if rc != 0:
            sys.exit(rc)
        final_out = out

    # ---------------- two-pass swap ----------------
    elif args.two_pass:
        preset = args.preset or "pika8"
        size1 = args.size or "0.70mp"
        stage1 = out.with_name(out.stem + ".stage1.mp4")
        env = base_env()
        env["TELA_OVERWRITE"] = "1"
        # stage 1
        cmd1 = [TELA, "render", "--checkpoint", CKPT_INT4, "--spark", "on",
                "--vram-budget", args.vram_budget, "--preview", args.preview]
        if args.ram_budget:
            cmd1 += ["--ram-budget", args.ram_budget]
        if args.ref_cache:
            cmd1 += ["--ref-cache", args.ref_cache]
        if preset == "anyflow":
            cmd1 += ["--lora", "none", "--lora", f"{LORA_ANYFLOW}:1.0:branch",
                     "--sampler", "euler", "--cfg", "1.0", "--shift", "12/3", "--steps", "4"]
        elif preset == "pika8":
            cmd1 += ["--lora", f"{LORA_PIKA6}:1.0:branch", "--sampler", "lcm",
                     "--steps", "8", "--shift", "12/3", "--cfg", "1.0"]
        else:  # pika 6
            cmd1 += ["--lora", f"{LORA_PIKA6}:1.0:branch", "--sampler", "lcm",
                     "--knots", PIKA_KNOTS, "--cfg", "1.0"]
        normalize_schedule(cmd1, args)
        for spec in style_loras():
            add_lora(cmd1, spec)
        char_swap = 0.65 if args.character_swap is None else args.character_swap
        if char_swap > 0:
            add_lora(cmd1, f"{LORA_CHAR_SWAP}:{char_swap}:branch")
        for p in photos:
            cmd1 += ["--ref", f"{p}:0.92mp"]
        cmd1 += ["--ref", str(video)]
        if args.audio == "auto":
            cmd1 += ["--audio", "forced" if has_audio else "none"]
        elif args.audio == "path":
            if not args.audio_file:
                sys.exit("--audio path needs --audio-file")
            cmd1 += ["--audio", str(Path(args.audio_file).expanduser().resolve())]
        else:
            cmd1 += ["--audio", args.audio]
        cmd1 += ["--size", size1, "--seed", str(args.seed)]
        if args.frames:
            cmd1 += ["--frames", str(args.frames)]
        p1 = get_prompt(args.prompt, args.prompt_file, default_swap_prompt(has_audio, hints), ".stage1.prompt.txt")
        cmd1 += ["--prompt", "@" + str(p1), "--crf", str(args.crf if args.crf is not None else 12), "-o", str(stage1)]
        rc = run(cmd1, env=env, stage="pass1")
        if rc != 0:
            sys.exit(rc)

        # stage 2 refine
        if args.refine_size.endswith("mp"):
            W2, H2 = pixels_for(float(args.refine_size[:-2]), vinfo["w"], vinfo["h"])
        else:
            W2, H2 = args.refine_size.lower().split("x")
            W2, H2 = int(W2), int(H2)
        refine_size = f"{W2}x{H2}"
        cmd2 = [TELA, "render", "--checkpoint", CKPT_INT4, "--spark", "on",
                "--vram-budget", args.vram_budget, "--preview", args.preview]
        if args.ram_budget:
            cmd2 += ["--ram-budget", args.ram_budget]
        hd = args.refine_hd_lora
        cmd2 += ["--lora", f"{LORA_PIKA8_HD}:{hd}:branch"]
        cmd2 += ["--sampler", args.refine_sampler, "--cfg", "1.0", "--shift", "12/3",
                 "--steps", str(args.refine_steps)]
        for spec in args.extra_lora:
            add_lora(cmd2, spec)
        for p in photos:
            cmd2 += ["--ref", f"{p}:0.92mp"]
        cmd2 += ["--canvas", str(stage1)]
        if args.refine_mode == "latent":
            white_mask = out.with_name(out.stem + ".refine-mask.png")
            if not args.dry_run:
                write_white_png(white_mask)
            cmd2 += ["--mask", str(white_mask)]
            cmd2 += ["--latent-upscaler",
                     f"{LATENT_UPSCALER}:denoise={args.refine_denoise}:steps={args.refine_steps}:sampler={args.refine_sampler}:size={refine_size}"]
        else:
            cmd2 += ["--size", refine_size, "--denoise", str(args.refine_denoise)]
        if args.frames:
            cmd2 += ["--frames", str(args.frames)]
        p2 = get_prompt(args.prompt_refine, args.prompt_refine_file, default_refine_prompt(hints), ".stage2.prompt.txt")
        cmd2 += ["--prompt", "@" + str(p2), "--seed", str(args.seed), "-o", str(out)]
        if args.crf is not None:
            cmd2 += ["--crf", str(args.crf)]
        rc = run(cmd2, env=base_env(), stage="pass2")
        if rc != 0:
            sys.exit(rc)
        if not args.keep_stage1 and not args.dry_run and stage1.exists():
            stage1.unlink()
        final_out = out

    # ---------------- single-pass swap / outfit / background ----------------
    else:
        preset = args.preset or "pika"
        bg_canvas = bg_mask = bg_work = None
        bg_frames = None
        if args.mode == "background" or masked_outfit:
            bg_work = Path(tempfile.mkdtemp(prefix=".bgwork-", dir=str(out.parent)))
            atexit.register(lambda p=bg_work: shutil.rmtree(p, ignore_errors=True))
            if args.size:
                if args.size.endswith("mp"):
                    W, H = pixels_for(float(args.size[:-2]), vinfo["w"], vinfo["h"])
                else:
                    ww, hh = args.size.lower().split("x")
                    W, H = int(ww), int(hh)
            else:
                W, H = pixels_for(0.92 if masked_outfit else 0.70, vinfo["w"], vinfo["h"])
            bg_frames = args.frames or snap_down_frames(int(round(vinfo["duration"] * 24)))
            bg_canvas = bg_work / "canvas.mp4"
            bg_mask = bg_work / "mask.mp4"
            if args.dry_run:
                label = "outfit-mask" if masked_outfit else "background"
                print(f"[{label}] ffmpeg canvas {W}x{H} {bg_frames}f -> {bg_canvas}", flush=True)
                print(f"[{label}] mediapipe masks -> {bg_mask}", flush=True)
            else:
                dur = bg_frames / 24.0
                vf = f"scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},fps=24"
                ccmd = ["ffmpeg", "-v", "error", "-y", "-i", str(video), "-t", f"{dur:.4f}",
                        "-map", "0:v:0", "-map", "0:a:0?", "-vf", vf, "-frames:v", str(bg_frames),
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "12"]
                if has_audio:
                    ccmd += ["-c:a", "aac", "-b:a", "192k"]
                ccmd += [str(bg_canvas)]
                if subprocess.run(ccmd).returncode != 0:
                    sys.exit("failed to build canvas clip for background mode")
                frames_dir = bg_work / "frames"
                mask_dir = bg_work / "masks"
                frames_dir.mkdir()
                mask_dir.mkdir()
                xcmd = ["ffmpeg", "-v", "error", "-y", "-i", str(bg_canvas), "-start_number", "1",
                        str(frames_dir / "frame_%05d.png")]
                if subprocess.run(xcmd).returncode != 0:
                    sys.exit("failed to extract canvas frames for background mask")
                mask_py = os.environ.get("TELA_MASK_PYTHON") or default_mask_python()
                if not Path(mask_py).exists():
                    sys.exit(f"masked {args.mode} mode needs mediapipe python at {mask_py} "
                             "(set TELA_MASK_PYTHON to a python with mediapipe+cv2)")
                if masked_outfit:
                    mask_script = Path(__file__).resolve().with_name("outfit_mask_frames.py")
                    mask_model = Path(__file__).resolve().with_name("models") / "selfie_multi.tflite"
                    hand_model = Path(__file__).resolve().with_name("models") / "hand_landmarker.task"
                    if not mask_model.exists():
                        sys.exit(f"selfie multiclass model missing: {mask_model}")
                    if not hand_model.exists():
                        sys.exit(f"hand landmarker model missing: {hand_model}")
                    mcmd = [mask_py, str(mask_script), str(frames_dir), str(mask_dir), str(mask_model), str(hand_model)]
                else:
                    mask_script = Path(__file__).resolve().with_name("bg_mask.py")
                    mask_model = Path(__file__).resolve().with_name("models") / "selfie_segmenter.tflite"
                    if not mask_model.exists():
                        sys.exit(f"selfie segmentation model missing: {mask_model}")
                    mcmd = [mask_py, str(mask_script), str(frames_dir), str(mask_dir), str(mask_model)]
                label = "outfit-mask" if masked_outfit else "background"
                print(f"[{label}] {shlex.join(mcmd)}", flush=True)
                if subprocess.run(mcmd).returncode != 0:
                    sys.exit(f"failed to generate masks for {args.mode} mode")
                ecmd = ["ffmpeg", "-v", "error", "-y", "-framerate", "24", "-start_number", "1",
                        "-i", str(mask_dir / "mask_%05d.png"), "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", "-crf", "10", str(bg_mask)]
                if subprocess.run(ecmd).returncode != 0:
                    sys.exit("failed to encode mask video for background mode")
        cmd = [TELA, "render", "--checkpoint", CKPT_INT4, "--spark", "on",
               "--vram-budget", args.vram_budget, "--preview", args.preview]
        if args.ram_budget:
            cmd += ["--ram-budget", args.ram_budget]
        if args.mode != "background" and not masked_outfit:
            if args.ref_cache:
                cmd += ["--ref-cache", args.ref_cache]
            elif preset != "anyflow":
                cmd += ["--ref-cache", "auto"]
        if preset == "anyflow":
            cmd += ["--lora", "none", "--lora", f"{LORA_ANYFLOW}:1.0:branch",
                    "--sampler", "euler", "--cfg", "1.0", "--shift", "12/3", "--steps", "4"]
        elif preset == "pika8":
            cmd += ["--lora", f"{LORA_PIKA6}:1.0:branch", "--sampler", "lcm",
                    "--steps", "8", "--shift", "12/3", "--cfg", "1.0"]
        else:
            cmd += ["--lora", f"{LORA_PIKA6}:1.0:branch", "--sampler", "lcm",
                    "--knots", PIKA_KNOTS, "--cfg", "1.0"]
        normalize_schedule(cmd, args)
        for spec in style_loras():
            add_lora(cmd, spec)
        if args.character_swap:
            add_lora(cmd, f"{LORA_CHAR_SWAP}:{args.character_swap}:branch")
        garment_ref = prepare_garment_ref() if args.mode == "outfit" else None
        if args.mode == "background":
            cmd += ["--ref", f"{edit_ref}:0.92mp",
                    "--canvas", str(bg_canvas),
                    "--mask", f"{bg_mask}:invert:feather=8",
                    "--denoise", "0.95"]
        elif masked_outfit:
            cmd += ["--ref", f"{garment_ref}:0.92mp",
                    "--canvas", str(bg_canvas),
                    "--mask", f"{bg_mask}:feather=8",
                    "--denoise", "1.0"]
        else:
            for p in ref_photos:
                cmd += ["--ref", f"{p}:0.92mp"]
        if args.mode != "background" and not masked_outfit:
            cmd += ["--ref", str(video)]
        if args.mode == "background" or masked_outfit:
            if args.audio == "auto":
                cmd += ["--audio", str(bg_canvas)] if has_audio else ["--audio", "none"]
            elif args.audio == "path":
                if not args.audio_file:
                    sys.exit("--audio path needs --audio-file")
                cmd += ["--audio", str(Path(args.audio_file).expanduser().resolve())]
            else:
                cmd += ["--audio", args.audio]
            cmd += ["--frames", str(bg_frames), "--seed", str(args.seed)]
        else:
            if args.audio == "auto":
                cmd += ["--audio", "forced" if has_audio else "none"]
            elif args.audio == "path":
                if not args.audio_file:
                    sys.exit("--audio path needs --audio-file")
                cmd += ["--audio", str(Path(args.audio_file).expanduser().resolve())]
            else:
                cmd += ["--audio", args.audio]
            cmd += ["--size", args.size or "0.92mp", "--seed", str(args.seed)]
            if args.frames:
                cmd += ["--frames", str(args.frames)]
        if masked_outfit:
            default_prompt = default_outfit_masked_prompt(has_audio)
        elif args.mode == "background":
            default_prompt = default_background_prompt(has_audio, args.background_desc)
        else:
            default_prompt = default_swap_prompt(has_audio, hints)
        prompt_file = get_prompt(args.prompt, args.prompt_file, default_prompt, ".prompt.txt")
        cmd += ["--prompt", "@" + str(prompt_file), "-o", str(out)]
        if args.crf is not None:
            cmd += ["--crf", str(args.crf)]
        rc = run(cmd, env=base_env(), stage=args.mode)
        if rc != 0:
            sys.exit(rc)
        final_out = out

    # ---------------- optional phone finish ----------------
    if args.phone:
        if args.dry_run:
            print(f"[phone] would run ffmpeg phone look on {final_out}")
        else:
            phone_out = final_out.with_name(final_out.stem + "-phone.mp4")
            vf = ("scale='if(lt(iw,ih),1080,-2)':'if(lt(iw,ih),-2,1080)':flags=lanczos,"
                  "crop='if(lt(iw,ih),iw,min(iw,trunc(ih*16/9/2)*2))':'if(lt(iw,ih),min(ih,trunc(iw*16/9/2)*2),ih)',"
                  "cas=0.35,noise=c0s=4:c1s=2:allf=t+u,scale=out_color_matrix=bt709")
            fcmd = ["ffmpeg", "-y", "-i", str(final_out), "-vf", vf,
                    "-c:v", "libx264", "-crf", "17", "-preset", "slow", "-profile:v", "high", "-g", "48",
                    "-aq-mode", "3", "-pix_fmt", "yuv420p", "-color_range", "tv", "-colorspace", "bt709",
                    "-color_primaries", "bt709", "-color_trc", "bt709",
                    "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(phone_out)]
            rc = run(fcmd, stage="phone")
            if rc != 0:
                sys.exit(rc)
            print(f"[done] {phone_out}")
    if not args.dry_run:
        print(f"[done] {final_out}")


if __name__ == "__main__":
    main()
