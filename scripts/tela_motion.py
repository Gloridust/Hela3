#!/usr/bin/env python3
"""One-command MiniMax-H3 video on Tela (RTX 3060 12 GB friendly).

  - swap (角色替换): Ref2VA character replacement. Photo(s) become <Picture 1..N>, the video is
    the scene/motion/audio source; replace its performer(s) with the photo person(s). The default
    on INT8 machines is C2: Singularity v1.3 INT8 + Pika 6-step + Character Swap v1.5 at 1.0,
    which keeps the person, outfit and the video's own room on both benchmark clips.
    Repeat --photo multiple times for multi-person replacement; use --hint per photo.
  - motion (动作迁移): one image + a motion video. Extracts a pose skeleton (ComfyUI
    SDPose/RT-DETR), then renders INT8 Ref2VA + Fun ControlNet with the image as --ref and
    --first-frame so the image's person/clothing/scene stay fixed while only motion transfers.
    ControlNet cannot context-window, so clips above 39 frames (HELA3_MOTION_MAX_FRAMES) are
    rendered as overlapping chunks and stitched automatically. Optional --face-fix adds a Tela --facefix
    crop-and-paste pass to restore a clear, coherent face.
  - outfit / background: legacy CLI modes (hidden from the WebUI; use the image tab instead for outfits).
  - --two-pass: legacy X/Twitter two-stage lock-face workflow (swap only).
"""
import argparse
import atexit
import json
import math
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tela_modules  # noqa: E402  optional Sentinel7/h3 LoRA catalog
import hw_profile
import prompt_expand
import tela_engines

TELA = os.environ.get("TELA_BIN") or shutil.which("tela") or str(Path.home() / ".local/bin/tela")
MODELS = Path(os.environ.get("TELA_MODELS", os.path.expanduser("~/.tela/models"))).expanduser()
OUT_ROOT = Path(os.environ.get("TELA_OUTPUT_DIR", os.path.expanduser("~/tela-output"))).expanduser()

CKPT_INT4 = "minimax-h3-ref2va-int4.safetensors"
CKPT_INT8 = "minimax_h3_ref2va_pruned_int8_convrot.safetensors"
LORA_PIKA6 = tela_engines.LORA_PIKA6
LORA_PIKA8_HD = "pika_h3_flex_turbo_8step_hd_ref2va.safetensors"
LORA_ANYFLOW = "anyflow2_h3_ref2va_33b_4step_bf16.safetensors"
LORA_CHAR_SWAP = tela_engines.LORA_CHAR_SWAP
LORA_REALISM = tela_engines.LORA_REALISM
LORA_TIKTOK = "ig_tiktok_aesthetic_h3_lora_v2_500.safetensors"
LORA_HANDHELD = "handheld_h3_100.safetensors"
NO_WRITER = "没有可用的语言模型，改用内置模板，效果会差一些，长视频可能换不掉人。装上推荐的模型：hela3 llm"
LATENT_UPSCALER = "minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors"
CONTROLNET = "minimax_h3_fun_controlnet_union_2.0_pruned_int8_convrot.safetensors"

PIKA_KNOTS = "1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0"

# Chosen from the graphics card and the models on disk; HELA3_* variables pin single values.
MACHINE = hw_profile.settings(MODELS)
DEFAULT_VRAM_BUDGET = MACHINE["vram_budget"]
DEFAULT_RAM_BUDGET = MACHINE["ram_budget"]
# DiT used by swap / two-pass / outfit / background / face-fix (motion always needs INT8 for ControlNet).
VIDEO_DIT = MACHINE["video_dit"].lower()
if VIDEO_DIT not in ("int4", "int8"):
    sys.exit(f"HELA3_VIDEO_DIT must be int4 or int8, got {VIDEO_DIT!r}")
CKPT_VIDEO = CKPT_INT8 if VIDEO_DIT == "int8" else CKPT_INT4
QUANT_VIDEO = "dit=int8" if VIDEO_DIT == "int8" else "dit=w4a8"


def motion_max_frames(raw=None):
    """Longest single ControlNet pass (5+17k frames). 39 is what fits the 6 GB budget."""
    raw = MACHINE["motion_max_frames"] if raw is None else raw
    try:
        n = int(raw)
    except ValueError:
        n = 0
    if n < 22 or n > 651 or (n - 5) % 17:
        sys.exit(f"HELA3_MOTION_MAX_FRAMES must be 5+17k between 22 and 651 (39, 73, 124, 141...), got {raw!r}")
    return n


# ControlNet cannot use context windowing; keep each single-pass chunk within this many frames
MOTION_MAX_FRAMES = motion_max_frames()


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


def motion_chunk_spans(frames, max_frames=None):
    """Return (start, length) spans for ControlNet motion rendering.

    Tela's ControlNet path is single-pass only: it rejects renders that would need context
    windowing (above 39 frames on the 6 GB VRAM budget). Longer valid frame counts (5 + 17k) are
    split into chunks of at most ``max_frames`` with 5-frame overlaps, then stitched with the
    overlapping frames dropped.
    """
    max_frames = max_frames or MOTION_MAX_FRAMES
    if frames <= max_frames or frames < 5 or (frames - 5) % 17 != 0:
        return [(0, frames)]
    n = (frames - 5) // 17
    per_chunk = (max_frames - 5) // 17
    lengths = [max_frames] * (n // per_chunk)
    if n % per_chunk:
        lengths.append(5 + 17 * (n % per_chunk))
    spans = []
    start = 0
    for length in lengths:
        spans.append((start, length))
        start += length - 5
    return spans


def default_hints(n):
    if n <= 1:
        return [""]
    if n == 2:
        return ["the character on the left side of the frame",
                "the character on the right side of the frame"]
    if n == 3:
        return ["the character on the left side of the frame",
                "the character in the center of the frame",
                "the character on the right side of the frame"]
    return [f"character #{i + 1} in the frame" for i in range(n)]


def person_ref_line(i, hint=""):
    hint = (hint or "").strip()
    match = f" Matched character: {hint}." if hint else ""
    return (
        f"<Subject {i}>: The character from <Picture {i}>.{match} "
        f"Keep this character's exact face, hair, skin tone, body shape, hands, and outfit from <Picture {i}>."
    )


def multi_subject_lines(hints):
    return "\n".join(person_ref_line(i, hint) for i, hint in enumerate(hints, 1))


PROMPT_ADJUST_HEADER = (
    "Additional user adjustments (apply these changes on top of the instructions above; "
    "where they conflict with a detail above, follow these adjustments; keep everything else unchanged):"
)


def merge_prompt(template, custom):
    """Put a user's modification on top of the built-in template instead of replacing it."""
    custom = (custom or "").strip()
    if not custom:
        return template
    block = PROMPT_ADJUST_HEADER + "\n" + custom
    marker = "\noverall_soundscape:"
    idx = template.rfind(marker)
    if idx != -1:
        return template[:idx].rstrip() + "\n\n" + block + "\n" + template[idx:]
    return template.rstrip() + "\n\n" + block


def effective_prompt(default_text, custom, merge=False):
    """User text replaces the built-in template unless merge=True (append as adjustments)."""
    user = (custom or "").strip()
    if not user:
        return default_text
    return merge_prompt(default_text, user) if merge else user


# Tela 0.6.3+ temporal attention alignment (PR #585). Off by default so existing renders stay identical.
TEMPORAL_ALIGN_LIMITS = {
    "temporal_align_mass": (0.0, 4.0, "mass"),
    "temporal_align_strength": (0.0, 1e6, "strength"),
    "temporal_align_cap": (0.0, 100.0, "cap"),
    "temporal_align_window": (0.0, 60.0, "window"),
    "temporal_align_inside_mass": (0.0, 4.0, "inside-mass"),
}
TEMPORAL_ALIGN_PARAM_ORDER = ("mass", "strength", "cap", "window", "inside_mass")
TEMPORAL_ALIGN_PARAM_ATTR = {name: f"temporal_align_{name}" for name in TEMPORAL_ALIGN_PARAM_ORDER}


def _temporal_align_mask_arg(raw):
    """Resolve path[:invert|:grow=<px>|:feather=<px>] like Tela's parse_mask_spec (modifiers follow the file name)."""
    raw = str(raw or "")
    if not raw.strip():
        return None
    sep = max(raw.rfind("/"), raw.rfind("\\"))
    base_start = sep + 1
    tail = raw[base_start:]
    parts = tail.split(":")
    if not parts[0]:
        sys.exit("--temporal-align-mask needs path[:invert|:grow=<px>|:feather=<px>]")
    path = Path(raw[:base_start + len(parts[0])]).expanduser()
    if not path.exists():
        sys.exit(f"temporal-align mask not found: {path}")
    suffix = []
    for mod in parts[1:]:
        if not mod:
            continue
        low = mod.lower()
        if low in ("invert", "inv"):
            suffix.append(mod)
        elif low.startswith(("grow=", "feather=")):
            try:
                px = int(mod.split("=", 1)[1])
            except ValueError:
                px = -1
            if px < 0:
                sys.exit(f"--temporal-align-mask modifier must be a non-negative integer: {mod}")
            suffix.append(mod)
        else:
            sys.exit(f"--temporal-align-mask unknown modifier {mod!r} (wanted invert, grow=<px> or feather=<px>)")
    return str(path.resolve()) + "".join(":" + m for m in suffix)


def temporal_align_spec(args):
    """Return (--temporal-align value or None, --temporal-align-mask value or None); validate combos early."""
    mode = str(getattr(args, "temporal_align", "off") or "off").lower()
    mask = getattr(args, "temporal_align_mask", None)
    vals = {}
    for attr, (lo, hi, label) in TEMPORAL_ALIGN_LIMITS.items():
        raw = getattr(args, attr, None)
        if raw is None or raw == "":
            vals[attr] = None
            continue
        try:
            v = float(raw)
        except (TypeError, ValueError):
            sys.exit(f"--{attr.replace('_', '-')} must be a number")
        if not math.isfinite(v) or not lo <= v <= hi:
            sys.exit(f"--{attr.replace('_', '-')} must be between {lo:g} and {hi:g} (got {raw})")
        vals[attr] = v
    if mode == "off":
        if mask or any(v is not None for v in vals.values()):
            sys.exit("--temporal-align-mask and redistribution parameters require --temporal-align redistribute")
        return None, None
    if mode == "clock":
        if mask or any(v is not None for v in vals.values()):
            sys.exit("--temporal-align clock takes no mask or redistribution parameters")
        return "clock", None
    if mode != "redistribute":
        sys.exit("--temporal-align must be off, clock or redistribute")
    mask_arg = _temporal_align_mask_arg(mask) if mask else None
    if vals["temporal_align_inside_mass"] is not None and not mask_arg:
        sys.exit("--temporal-align-inside-mass requires --temporal-align-mask")
    spec = "redistribute"
    for name in TEMPORAL_ALIGN_PARAM_ORDER:
        v = vals[TEMPORAL_ALIGN_PARAM_ATTR[name]]
        if v is not None:
            spec += f":{name.replace('_', '-')}={v:g}"
    return spec, mask_arg


def default_swap_prompt(has_audio, hints=None):
    hints = [str(h or "").strip() for h in (hints or [])]
    if not hints:
        hints = [""]
    n = len(hints)
    subs = multi_subject_lines(hints)
    summary_tags = "[video editing + reference generation" + (" + audio reuse" if has_audio else "") + "]"
    audio_ret = (
        "\n<Audio 1> (throughout [Shot 1]): original voice, music and ambient audio fully_copy from <Audio 1>."
        if has_audio else ""
    )
    audio_desc = (
        " while keeping the original soundtrack from <Audio 1>" if has_audio
        else " with quiet natural ambient sound, no music"
    )
    audio_section = (
        "Matches <Audio 1> verbatim with synchronized movement." if has_audio
        else "Quiet natural ambient sound matching the scene, no music."
    )
    if n == 1:
        hint = hints[0]
        pairs = f"<Subject 1> replaces {hint}" if hint else "<Subject 1> replaces the matched character"
        target = f" Match the subject to {hint}." if hint else ""
        summary_action = f"Replace the matched character in <Video 1> with <Subject 1>.{target}"
        detailed_action = (
            f"Replace only the matched character in <Video 1> with <Subject 1>"
            + (f" ({hint})" if hint else "")
            + "; keep all other characters in the frame unchanged."
        )
        ref_range = "<Picture 1>"
        people_clause = (
            "The characters in the source video and reference picture may be humans, animals, animated, or "
            "costumed characters. Replace the matched character completely with <Subject 1> from <Picture 1>, "
            "keeping <Subject 1>'s exact face, hair, skin tone, body shape, hands, and outfit as shown in <Picture 1>."
        )
    else:
        parts = []
        for i, hint in enumerate(hints, 1):
            parts.append(f"<Subject {i}> replaces {hint}" if hint else f"<Subject {i}> replaces character #{i}")
        pairs = "; ".join(parts)
        summary_action = (
            f"Replace every matched character in <Video 1> with the matching subject: {pairs}. "
            "All matched characters are replaced simultaneously in every frame."
        )
        detailed_action = (
            f"Replace the matched characters in <Video 1> with their corresponding subjects from "
            f"<Picture 1..{n}>: {pairs}. Keep all unmatched characters in the frame unchanged."
        )
        ref_range = f"<Picture 1..{n}>"
        people_clause = (
            "The characters in the source video and reference photos may be any mix of humans, animals, animated, "
            "or costumed characters. Replace each matched character completely with its matching subject from its "
            f"own picture in {ref_range}: keep that subject's exact face, hair, skin tone, body shape, hands, and "
            "outfit from its own matching picture, with no identity, body, or feature blending between any two "
            "subjects. Each subject stays in the place and matches the movements of its corresponding character in <Video 1>."
        )
    retention_subjects = "\n".join(
        f"<Subject {i}> (throughout [Shot 1]): face, identity, natural skin texture, hair, body shape, and clothing fully_preserved from <Picture {i}>."
        for i in range(1, n + 1)
    )
    return f"""subject_definitions:
{subs}

summary:
{summary_tags} {summary_action} Preserve the exact body choreography, facial timing, camera trajectory, environment, and lighting from <Video 1>{audio_desc}.

retention_analysis:
{retention_subjects}
<Video 1> (throughout [Shot 1]): scene layout, lighting direction, camera movement, posture shifts, hand gestures, and facial timing attribute_transfer from <Video 1>. The location, background surfaces, lighting, and camera framing come exclusively from <Video 1> and stay unchanged throughout the shot.{audio_ret}

detailed_description:
[Shot 1] Live-action handheld smartphone shot matching the exact lens perspective, framing, and camera movement of <Video 1>. {detailed_action} {people_clause} The location, background surfaces, lighting, and camera framing come exclusively from <Video 1>. Each subject performs the exact head turns, eye gaze shifts, body moves, arm gestures, and hand movements of their matched character in <Video 1>. Hair and clothing react naturally to each motion while each face stays clearly visible and consistent with its own reference image. Background surfaces, shadows, and depth remain consistent with <Video 1> throughout the shot.

overall_soundscape: {audio_section}

non_diegetic_music: N/A"""


def default_motion_prompt(has_audio):
    audio_line = ("The original soundtrack from the motion reference plays unchanged with all movement synchronized to its beat."
                  if has_audio else "Quiet natural ambient sound matching the scene, no music.")
    return f"""subject_definitions:
<Subject 1>: The person in <Picture 1> (any gender or appearance). Keep this exact person's face, eyes, eyebrows, nose, lips, skin tone, hair, facial hair if present, body build, exact clothing, accessories, and colors from <Picture 1>.

summary:
[video editing + reference generation] Animate <Subject 1> in <Picture 1> by transferring only the full-body motion, gestures, dance choreography, and timing shown by the pose control video. Keep the exact original scene, background, environment, lighting, camera framing, composition, person, clothing, and appearance of <Picture 1> completely unchanged.

retention_analysis:
<Subject 1> and the entire scene in <Picture 1> (throughout [Shot 1]): exact face, identity, natural skin texture, hair (including facial hair if present), body build, clothing, accessories, background, objects, furniture, colors, lighting, and framing fully_preserved from <Picture 1>.
The pose control video (throughout [Shot 1]): full-body pose, arm and hand gestures, torso and hip movement, leg and footwork, head turns, eye gaze shifts, and timing attribute_transfer only from the pose control video.

detailed_description:
[Shot 1] Start from the exact image in <Picture 1>: same person, same outfit, same background, same objects, same lighting, same lens perspective, same framing, and same composition. Animate this person with the body movements, arm and hand gestures, head turns, steps, and beat timing shown by the pose control video while keeping the person's own gender presentation, face, hairstyle, facial hair if present, body build, clothing, colors, and accessories consistent with <Picture 1> in every frame. The environment and camera stay fixed and identical to <Picture 1>; do not change the location, background, furniture, lighting, person's identity, or clothing. Natural hair and fabric movement follows the motion, clean realistic edges, crisp hands and face, photorealistic, no flicker.

overall_soundscape: {audio_line}

non_diegetic_music: N/A"""


def default_face_fix_prompt():
    return ("Keep the exact identity from <Picture 1>: same facial features, eyes, eyebrows, nose, "
            "lips, skin tone, hair and bangs, and keep their glasses or other accessories if worn in "
            "<Picture 1>. Preserve the canvas person's expression, open mouth and lip movement, head "
            "pose, lighting and background. Sharp natural eyes and lips with realistic skin texture, "
            "photorealistic, no flicker, consistent face across frames.")


def default_outfit_prompt(has_audio):
    audio_ret = ("\n<Audio 1> (throughout [Shot 1]): original voice, music and ambient audio fully_copy from <Audio 1>."
                 if has_audio else "")
    audio_section = "Matches <Audio 1> verbatim with synchronized movement." if has_audio else "Quiet natural ambient sound matching the scene, no music."
    audio_desc = (" while keeping the original soundtrack from <Audio 1>" if has_audio
                  else " with quiet natural ambient sound, no music")
    return f"""subject_definitions:
<Subject 1>: The person from <Picture 1> (any gender or appearance), keeping their exact face, eyes, eyebrows, nose, lips, skin tone, hair, facial hair if present, build, and body shape.
<Subject 2>: The garment/outfit from <Picture 2>, keeping its exact clothing type, color, fabric, pattern, cut, neckline, sleeves, and accessories.

summary:
[video editing + reference generation{" + audio reuse" if has_audio else ""}] Replace the matched person in <Video 1> with <Subject 1> from <Picture 1>, preserving the exact choreography, camera framing, lighting, environment, and other people of <Video 1>, and dress <Subject 1> in the outfit <Subject 2> from <Picture 2>{audio_desc}.

retention_analysis:
<Subject 1> (throughout [Shot 1]): face, identity, natural skin texture, hair, body shape, and body proportions fully_preserved from <Picture 1>.
<Picture 2> (throughout [Shot 1]): clothing design, color, fabric, pattern, and fit attribute_transfer from <Picture 2>.
<Video 1> (throughout [Shot 1]): scene layout, camera movement, posture shifts, hand gestures, and timing attribute_transfer from <Video 1>.{audio_ret}

detailed_description:
[Shot 1] Live-action handheld smartphone shot matching the exact lens perspective, framing, and camera movement of <Video 1>. <Subject 1> takes the exact place of the matched person in <Video 1> and performs the exact head turns, eye gaze shifts, body moves, arm gestures, and hand movements of that person, wearing the outfit from <Picture 2> (for any gender or appearance): the same garment type, color, fabric, pattern, cut, neckline, sleeves, and accessories, tailored to <Subject 1> body shape. The clothing fits naturally on <Subject 1> body and its fabric folds, drape, and motion follow each movement without changing outfit or flickering. <Subject 1> face, hair, skin tone, and body proportions remain identical to <Picture 1> throughout; the matched person in every frame is <Subject 1> from <Picture 1>, and all other people in the frame remain unchanged. Background surfaces, shadows, and depth remain consistent with <Video 1>.

overall_soundscape: {audio_section}

non_diegetic_music: N/A"""


def default_outfit_masked_prompt(has_audio):
    audio_line = ("The original soundtrack from the source clip plays unchanged with all motion synchronized to its beat."
                  if has_audio else "Quiet natural ambient sound matching the scene, no music.")
    return f"""[Shot 1] Live-action handheld smartphone shot. Replace only the clothing inside the masked region with the outfit from <Picture 1>: reproduce its exact garment type, color, fabric, pattern, cut, neckline, sleeves, and accessories from <Picture 1>. <Picture 1> is a clothing reference ONLY: do not copy the face, hair, body, room, or background from <Picture 1>. Keep every person's exact face, glasses or accessories if worn, hair, hands, body shape, gender presentation, skin tone, pose, body motion, timing, camera framing, original background, and lighting from the canvas video completely unchanged. Do not add, remove, or swap people. The new clothing fits naturally and its fabric folds, drape, and motion follow each movement without changing outfit or flickering. Clean natural edges around shoulders, arms and neck. 35mm documentary, deep focus, honest fabric texture.

overall_soundscape: {audio_line}

non_diegetic_music: N/A"""


def default_background_prompt(has_audio, desc=""):
    desc = (desc or "").strip()
    if desc:
        scene = (f"The entire setting is the environment from <Picture 1>: {desc}. "
                 f"Reproduce the location layout, colors, surfaces, depth, and lighting direction of <Picture 1> around the person or people.")
    else:
        scene = ("The entire setting is the environment from <Picture 1>: the same location layout, architecture, "
                 "surfaces, colors, depth, and soft ambient light fill the frame behind and around the person or people, "
                 "matching the lighting direction and atmosphere of <Picture 1>.")
    return (f"[Shot 1] Live-action handheld smartphone shot. {scene} "
            "The person or people in the video move naturally in this setting, keeping each person's own "
            "natural face, hair, clothing, body motion, timing, and framing unchanged, regardless of gender. "
            "Light falls naturally across each person with matching shadows and reflections, clean realistic edges "
            "around hair and body, no flicker. 35mm documentary, deep focus.")


def default_refine_prompt(hints=None):
    hints = [str(h or "").strip() for h in (hints or [])]
    if not hints:
        hints = [""]
    n = len(hints)
    subs = multi_subject_lines(hints)
    if n == 1:
        ids = "<Subject 1> from <Picture 1>"
        extra = ""
    else:
        ids = f"<Subject 1..{n}> from <Picture 1..{n}>"
        pairs = "; ".join(
            f"<Subject {i}> replaces {hint}" if hint else f"<Subject {i}> replaces performer #{i}"
            for i, hint in enumerate(hints, 1)
        )
        extra = f" Matching order: {pairs}; keep each person's identity and gender presentation from their own reference only."
    return f"""subject_definitions:
{subs}

summary:
[video editing + reference generation] Refine the existing clip for photorealistic natural skin, hair and fabric detail while keeping the identity of each subject ({ids}) and the motion, framing, lighting and audio unchanged.

detailed_description:
[Shot 1] Live-action handheld smartphone footage with natural skin texture, visible pores and subtle skin unevenness, individual hair strands, honest fabric weave, matte natural phone exposure and deep focus. The people may be any mix of genders; keep every subject clearly distinct and matched to their own reference picture ({ids}), preserving each person's own gender presentation, face, facial hair if present, hairstyle, body build, and likeness.{extra} Remove any plastic sheen, over-smoothed skin or synthetic polish while preserving the exact performance, timing, camera movement and background continuity of the source clip and the exact likeness of {ids}."""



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
    global CKPT_VIDEO, CKPT_INT8, QUANT_VIDEO  # --base-model
    ap = argparse.ArgumentParser(description="Tela MiniMax-H3 video (motion transfer / character replacement)")
    ap.add_argument("--photo", "-p", action="append", default=[],
                    help="person reference photo (repeat for multi-person: becomes <Picture 1>, <Picture 2>, ...). "
                         "Required for swap (1-4 photos) and motion (1 image); not used for outfit/background")
    ap.add_argument("--hint", action="append", default=[], metavar="TEXT",
                    help="location/appearance hint for the corresponding --photo, e.g. 'the man on the left in black' (repeatable)")
    ap.add_argument("--video", "-v", help="dance / motion reference video (becomes <Video 1>)")
    ap.add_argument("--out", "-o", default=None, help="output mp4")
    ap.add_argument("--mode", choices=["swap", "motion", "face", "upscale", "outfit", "background"], default="swap",
                    help="swap = 角色替换（保留视频场景/构图/动作，把人物换成照片人物）；"
                         "motion = 动作迁移（只借视频动作，保留原图人物/服装/环境）；"
                         "face = 换脸（只换面部，其余像素取自原视频）；"
                         "upscale = 只放大 --video（配合 --upscale）；"
                         "outfit/background = legacy CLI modes")
    ap.add_argument("--motion-engine", choices=["auto", "pose", "ref", "ref-v2", "lora"], default="auto",
                    help="motion: pose = skeleton + ControlNet (needs ComfyUI); "
                         "ref = photo + raw video as references, no skeleton; "
                         "ref-v2 = ref + Motion Transfer v2.0 LoRA; lora = Motion Transfer v1.0 LoRA with guide latents; "
                         "auto = ref-v2 on INT8 machines, pose elsewhere")
    ap.add_argument("--plain-motion", action=argparse.BooleanOptionalAction, default=None,
                    help="motion (ref engines): grey out the background of --video so that it cannot replace the photo's scene "
                         "(default: on for clips longer than 141 frames, and when the photo could not be described)")
    ap.add_argument("--swap-engine", choices=["auto", "ref2va", "c2", "viggle", "bfs", "mt2", "figure"], default="auto",
                    help="swap: ref2va = the clip as reference video; c2 = Singularity v1.3 INT8 + Pika 6-step + "
                         "Character Swap v1.5 (best quality, default on INT8 machines when its models are downloaded); "
                         "viggle = Viggle Remake Swap checkpoint; bfs = BFS Character Swap v1.1 LoRA with guide latents; "
                         "mt2 = Motion Transfer v2.0 LoRA; figure = grey-figure motion reference + repaint only the person; "
                         "auto = c2 when its models are there, else mt2 on INT8 machines, else ref2va")
    ap.add_argument("--face-engine", choices=["repaint", "lora", "lora-mask", "head", "head-mask", "face-guide", "head-keep", "head-keep2"], default="head",
                    help="face mode: head (default) = BFS Head Swap LoRA on a close-up, only the face is pasted back; repaint = redraw the masked face; lora / lora-mask = UntMods FaceSwap LoRA, "
                         "full close-up or masked; the other head-*/face-* values are test variants, see README")
    ap.add_argument("--face-only-photo", action="store_true", help="face mode: hide the hair of --photo from the model")
    ap.add_argument("--face-pick", choices=["largest", "left", "right", "center"], default="largest",
                    help="face mode: which face to replace when there are several")
    ap.add_argument("--face-size", type=int, default=640, help="face mode: side of the square close-up (multiple of 32)")
    ap.add_argument("--face-denoise", type=float, default=None, help="face mode: repaint 0.8, lora-mask 1.0 by default")
    ap.add_argument("--base-model", default=None,
                    help="Ref2VA checkpoint to use instead of the standard one (BF16 and NVFP4 are read from the file name, otherwise the same precision as HELA3_VIDEO_DIT), "
                         "e.g. Minimax-h3_Singularity_ref2va_v3_pruned_int8.safetensors")
    ap.add_argument("--scene-photo", default=None,
                    help="motion ref/lora engines: separate scene picture (default: the scene of --photo)")
    ap.add_argument("--match-framing", action=argparse.BooleanOptionalAction, default=True,
                    help="motion ref-v2: crop --photo to the distance of --video, otherwise the clip opens on the photo's own pose")
    ap.add_argument("--scene-details", default=None,
                    help="motion ref-v2: short description of the place in --photo (default: written by the language model, like --subject-details)")
    ap.add_argument("--subject-details", default=None,
                    help="short head-to-toe description of the person in --photo, e.g. "
                         "'young woman, slim build, long black hair, white tank top, blue jeans' "
                         "(ref/lora/viggle/bfs engines; bfs relies on it)")
    ap.add_argument("--pin-first-frame", action="store_true",
                    help="motion ref engine: also pin --photo as the first frame")
    ap.add_argument("--photo-cutout", action="store_true",
                    help="put the person of --photo on plain grey first, so the photo's room cannot replace the "
                         "video's scene (swaps)")
    ap.add_argument("--identity-copies", type=int, default=0, metavar="N",
                    help="also inject N copies (1-10) of the person as a pre-encoded RefMod to weigh identity more")
    ap.add_argument("--codec-prune", action="store_true",
                    help="CodecOPSD: drop redundant reference-video tokens for speed (needs its LoRA)")
    ap.add_argument("--outfit-photo", default=None, help="garment/outfit reference image for --mode outfit (clothing-only reference; preserves source performer)")
    ap.add_argument("--background-photo", default=None, help="background/scene reference image for --mode background (<Picture 1>)")
    ap.add_argument("--background-desc", default=None, help="optional textual description of the target background scene (--mode background)")
    ap.add_argument("--two-pass", action="store_true",
                    help="two-stage lock-face: 0.70MP swap then 1.5MP low-denoise refine with HD LoRA")
    ap.add_argument("--sequential-swap", dest="sequential_swap", action="store_true", default=None,
                    help="multi-photo swap: replace each photo in a separate pass on the previous result "
                         "(default for >1 photos; reliable character-to-photo mapping and non-human sources, slower)")
    ap.add_argument("--single-pass-swap", dest="sequential_swap", action="store_false",
                    help="multi-photo swap: put all photos into one render (faster; mapping can blur for "
                         "non-human or multi-character videos)")
    ap.add_argument("--preset", choices=["pika", "pika8", "anyflow"], default=None,
                    help="base LoRA/sampler preset (default: pika 6-step; two-pass stage1: pika8)")
    ap.add_argument("--sampler", default=None)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--knots", default=None)
    ap.add_argument("--shift", default=None)
    ap.add_argument("--size", default=None, help="e.g. 0.92mp or 720x1280 (default: $HELA3_DEFAULT_SIZE or 0.92mp)")
    ap.add_argument("--frames", type=int, default=None)
    ap.add_argument("--seed", type=int, default=1489)
    ap.add_argument("--prompt", default=None,
                    help="complete prompt replacing the built-in template (use --merge-prompt to append adjustments instead)")
    ap.add_argument("--prompt-file", default=None, help="read the full prompt from a file (replaces the built-in template)")
    prompt_mode = ap.add_mutually_exclusive_group()
    prompt_mode.add_argument("--merge-prompt", action="store_true",
                             help="apply --prompt/--prompt-file as additional adjustments on top of the built-in template "
                                  "instead of replacing it")
    prompt_mode.add_argument("--replace-prompt", action="store_true",
                             help="deprecated: --prompt/--prompt-file already replace the built-in template by default")
    ap.add_argument("--audio", choices=["auto", "forced", "generate", "none", "path"], default="auto")
    ap.add_argument("--audio-file", default=None, help="external audio path when --audio path")
    # style / extra LoRAs
    ap.add_argument("--look", choices=["natural", "real", "tiktok"], default=None,
                    help="default: real when its LoRA is downloaded and no strength is set by hand. real = Realism People 0.6; tiktok = Realism 0.5 + TikTok 0.6 + Handheld 1.2")
    ap.add_argument("--realism", type=float, default=None, help="Realism People LoRA strength (0 disables)")
    ap.add_argument("--tiktok", type=float, default=None, help="IG/TikTok aesthetic LoRA strength")
    ap.add_argument("--handheld", type=float, default=None, help="handheld camera shake LoRA strength")
    ap.add_argument("--character-swap", type=float, default=None,
                    help="h3_character_swap_v1.5 strength (default 1.0 for swap-engine c2, 0.65 for other swap and "
                         "two-pass; pass 0 to disable)")
    ap.add_argument("--extra-lora", action="append", default=[], metavar="SPEC",
                    help="raw Tela --lora spec, e.g. my.safetensors:0.7:branch (repeatable)")
    ap.add_argument("--module", action="append", default=[], metavar="ID[:WEIGHT[:SCOPE]]",
                    help="optional LoRA module from the Sentinel7/h3 catalog (see `tela-module list`; "
                         "downloaded on demand; repeatable)")
    ap.add_argument("--allow-nsfw", action="store_true",
                    help="allow catalog modules marked adult (NSFW)")
    ap.add_argument("--no-module-triggers", action="store_true",
                    help="do not auto-prepend short trigger words of selected --module entries")
    # Tela 0.6.3+ temporal attention alignment
    ap.add_argument("--temporal-align", choices=["off", "clock", "redistribute"], default="off",
                    help="temporal attention alignment for <Video 1>: redistribute = penalize off-time guide attention "
                         "(recommended for Ref2VA/LoRAs, slower); clock = shift guide RoPE (diagnostic / native-RoPE models only); "
                         "off = disabled (default)")
    ap.add_argument("--temporal-align-mask", default=None, metavar="PATH[:mods]",
                    help="optional subject mask for --temporal-align redistribute: image/video path[:invert|:grow=<px>|:feather=<px>]")
    ap.add_argument("--temporal-align-mass", type=float, default=None, metavar="F",
                    help="redistribute attention mass outside the mask (0-4, Tela default 0.8)")
    ap.add_argument("--temporal-align-strength", type=float, default=None, metavar="F",
                    help="redistribute penalty strength (0-1e6, Tela default 2)")
    ap.add_argument("--temporal-align-cap", type=float, default=None, metavar="F",
                    help="redistribute penalty cap (0-100, Tela default 10)")
    ap.add_argument("--temporal-align-window", type=float, default=None, metavar="F",
                    help="redistribute temporal window in seconds (0-60, Tela default 0.2)")
    ap.add_argument("--temporal-align-inside-mass", type=float, default=None, metavar="F",
                    help="redistribute attention mass inside the mask (0-4, Tela default 0.35; requires --temporal-align-mask)")
    # motion mode (pose skeleton + ControlNet)
    ap.add_argument("--pose-video", default=None, help="pre-extracted pose skeleton video (skips extract_pose.py)")
    ap.add_argument("--pose-script", default=None, help="path to extract_pose.py")
    ap.add_argument("--controlnet-strength", default="1.0:0.0:1.0")
    ap.add_argument("--face-fix", action="store_true",
                    help="motion: second-pass Tela --facefix on the rendered video for a clearer, more coherent face")
    ap.add_argument("--face-fix-denoise", type=float, default=0.80,
                    help="motion --face-fix denoise strength (default 0.80)")
    ap.add_argument("--vram-budget", default=DEFAULT_VRAM_BUDGET,
                    help="Tela --vram-budget (default: $HELA3_VRAM_BUDGET, else chosen from the card)")
    ap.add_argument("--ram-budget", default=DEFAULT_RAM_BUDGET,
                    help="Tela --ram-budget (default: $HELA3_RAM_BUDGET, else chosen from host RAM; empty = auto)")
    ap.add_argument("--ref-cache", choices=["auto", "off", "dna"], default=None)
    ap.add_argument("--preview", default="off", help="Tela --preview (default off for scripts; auto/on for live HUD)")
    ap.add_argument("--upscale", choices=["auto", "none", "relayvsr", "seedvr2", "refvsr"], default=None,
                    help="enlarge the finished clip 2x (default: none, except in --mode upscale): auto = relayvsr when its model is downloaded; relayvsr = fastest; seedvr2 = more skin texture; "
                         "refvsr = redraws detail from --photo (INT8 only)")
    ap.add_argument("--upscale-opts", default="", help="extra upscaler modifiers, e.g. ':detail=0.8'")
    ap.add_argument("--lora-mode", choices=["auto", "branch", "fold"], default="auto",
                    help="fold merges the LoRAs into INT8 weights while loading, so each step runs faster "
                         "(auto: fold for the newer engines and face swap on INT8)")
    ap.add_argument("--tela-arg", action="append", default=[], metavar="ARG",
                    help="pass ARG on to `tela render` (repeat; write --tela-arg=--flag), for experiments")
    ap.add_argument("--phone", action="store_true", help="also write a phone/TikTok-finished 1080p version")
    ap.add_argument("--crf", type=int, default=None)
    # two-pass refine options
    ap.add_argument("--refine-mode", choices=["canvas", "latent", "refvsr"], default="canvas",
                    help="canvas (default/recommended): --canvas stage1 + --size + --denoise 0.28 + HD LoRA; "
                         "refvsr: TaoMate-RefVSR, two steps to twice the size (needs HELA3_VIDEO_DIT=int8); "
                         "latent: --latent-upscaler conv3d refine with --canvas + white --mask (also reruns stage1 DiT)")
    ap.add_argument("--refine-size", default="1.5mp", help="refine target: e.g. 1.5mp or 1080x1920")
    ap.add_argument("--refine-denoise", type=float, default=0.28)
    ap.add_argument("--refine-steps", type=int, default=4)
    ap.add_argument("--refine-sampler", default="euler")
    ap.add_argument("--refine-hd-lora", default="0.6", help="Pika 8-step HD LoRA strength in pass 2 (default 0.6)")
    ap.add_argument("--prompt-refine", default=None)
    ap.add_argument("--prompt-refine-file", default=None)
    ap.add_argument("--look-stage", choices=["first", "refine"], default="first",
                    help="two-pass: apply the look LoRAs in pass 1 (default) or only in the refine pass "
                         "(realism then defaults to 0.35)")
    ap.add_argument("--stage1-video", default=None,
                    help="two-pass: refine this existing clip instead of rendering pass 1 (--video is then optional)")
    ap.add_argument("--keep-stage1", action="store_true", help="keep intermediate pass1 mp4")
    ap.add_argument("--dry-run", action="store_true", help="print planned commands without running")
    args = ap.parse_args()
    temporal_align_spec_value, temporal_align_mask_value = temporal_align_spec(args)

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
    if args.mode == "face":
        if n_photos != 1:
            sys.exit("--mode face takes exactly one --photo with a clear face")
        if args.face_size % 32 or not 256 <= args.face_size <= 1024:
            sys.exit("--face-size must be a multiple of 32 between 256 and 1024")
    if args.mode == "swap" and n_photos < 1:
        sys.exit("--photo is required in swap mode")
    auto_swap, auto_motion = args.swap_engine == "auto", args.motion_engine == "auto"
    plain = (args.preset != "anyflow" and not args.two_pass and not args.pose_video and not args.face_fix
             and not (args.mode == "swap" and (args.codec_prune or args.sequential_swap is False)))
    args.motion_engine, args.swap_engine = tela_engines.resolve_auto(
        args.mode, args.motion_engine, args.swap_engine, models=MODELS, int8=VIDEO_DIT == "int8", plain=plain)
    if auto_motion and args.mode == "motion" and args.motion_engine == "pose":
        print("[warning] 正在用旧的骨架方案，成片动作可能和视频完全不一样。下载新方案的模型：python3 download_models.py best --yes",
              flush=True)
    if auto_swap and args.swap_engine == "mt2" and args.character_swap is not None:
        # mt2 has no character-swap LoRA; a hand-set strength needs the ref2va engine as before
        args.swap_engine = "ref2va"
    if auto_swap and args.swap_engine == "mt2":
        args.photo_cutout = True  # otherwise the photo's room replaces the scene of the video
    if args.mode == "swap" and args.swap_engine == "c2":
        need = []
        if not args.base_model and not (MODELS / "diffusion_models" / tela_engines.CKPT_SINGULARITY).exists():
            need.append(tela_engines.CKPT_SINGULARITY)
        if args.preset != "anyflow" and not (MODELS / "loras" / LORA_PIKA6).exists():
            need.append(LORA_PIKA6)
        if (args.character_swap is None or args.character_swap > 0) and not (MODELS / "loras" / LORA_CHAR_SWAP).exists():
            need.append(LORA_CHAR_SWAP)
        if need:
            sys.exit("C2 方案需要 Singularity v1.3 底模、Pika 和 Character Swap 模型（缺："
                     + "、".join(need) + "）。运行：python3 download_models.py best --yes")
    engine = tela_engines.validate(args, n_photos)
    if temporal_align_spec_value:
        supported = False
        if args.mode == "swap" and not args.two_pass:
            if args.swap_engine in ("mt2", "c2"):
                supported = engine == args.swap_engine
            elif args.swap_engine == "ref2va" and engine is None:
                supported = True
        elif args.mode == "motion":
            supported = engine in ("ref", "ref-v2")
        if not supported:
            sys.exit("--temporal-align only supports motion with --motion-engine ref/ref-v2 and swap with "
                     "--swap-engine ref2va/mt2/c2 (it needs a guide <Video 1> and no canvas/mask/facefix)")
    if args.lora_mode == "auto":
        newer = (engine and engine != "viggle") or args.mode == "face"
        packed = "nvfp4" in (args.base_model or "").lower()  # LoRAs cannot be merged into weights that are already NVFP4
        args.lora_mode = "fold" if newer and VIDEO_DIT == "int8" and not packed else "branch"
    if args.identity_copies and (not 0 <= args.identity_copies <= 10 or n_photos != 1 or args.two_pass
                                 or args.mode not in ("motion", "swap") or (args.mode == "motion" and not engine)):
        sys.exit("--identity-copies takes 1-10 and works with one --photo, for swap or --motion-engine ref/lora")
    if args.base_model:
        if args.swap_engine == "viggle":
            sys.exit("--base-model does not apply to --swap-engine viggle, which has its own model")
        CKPT_VIDEO = args.base_model
        kind = next((k for k in ("nvfp4", "bf16") if k in Path(args.base_model).name.lower()), None)
        QUANT_VIDEO = f"dit={kind}" if kind else QUANT_VIDEO
        if args.mode == "motion" and VIDEO_DIT == "int8":
            CKPT_INT8 = args.base_model
    stage1_given = None
    if args.stage1_video:
        if not args.two_pass:
            sys.exit("--stage1-video needs --two-pass")
        stage1_given = Path(args.stage1_video).expanduser().resolve()
        if not stage1_given.exists():
            sys.exit(f"stage-1 video not found: {stage1_given}")
        args.video = str(stage1_given)
    if args.look_stage == "refine" and not args.two_pass:
        sys.exit("--look-stage refine needs --two-pass")
    scene_photo = None
    if args.scene_photo:
        scene_photo = Path(args.scene_photo).expanduser().resolve()
        if not scene_photo.exists():
            sys.exit(f"scene photo not found: {scene_photo}")
    if args.mode == "motion":
        if args.two_pass:
            sys.exit("--two-pass only supports --mode swap")
        if n_photos != 1:
            sys.exit("motion mode needs exactly one --photo/--image (it preserves that image's scene, person and outfit)")

    if args.hint and len(args.hint) > max(1, n_photos):
        sys.exit(f"got {len(args.hint)} --hint values but only {n_photos} --photo files")
    hints = list(args.hint) + default_hints(n_photos or 1)[len(args.hint):]
    if n_photos > 1:
        defaults = default_hints(n_photos)
        hints = [str(h).strip() or defaults[i] for i, h in enumerate(hints)]
    if args.mode == "upscale" and args.upscale == "none" and not args.phone:
        sys.exit("--mode upscale needs an upscaler")
    tela_engines.default_finish(args, MODELS)
    print("[machine] " + hw_profile.describe(MODELS), flush=True)
    if args.size is None and engine != "viggle":
        args.size = MACHINE["default_size"]
    if args.upscale == "refvsr" and (VIDEO_DIT != "int8" or n_photos != 1):
        sys.exit("--upscale refvsr needs exactly one --photo and HELA3_VIDEO_DIT=int8")
    if args.mode in ("outfit", "background", "motion", "face", "upscale"):
        hints = [""]
    masked_outfit = (args.mode == "outfit")
    photo = photos[0] if photos else None
    if not args.video:
        sys.exit(f"--video is required in {args.mode} mode")
    video = Path(args.video).expanduser().resolve() if args.video else None
    if video and not video.exists():
        sys.exit(f"video not found: {video}")

    vinfo = probe(video) if video else None
    has_audio = bool(vinfo and vinfo["has_audio"])

    # Resolve look / style strengths
    realism, tiktok, handheld = args.realism, args.tiktok, args.handheld
    if args.look == "real":
        realism = (0.35 if args.look_stage == "refine" else 0.6) if realism is None else realism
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

    originals = list(photos)
    if args.photo_cutout:
        if args.mode != "swap":
            sys.exit("--photo-cutout only applies to --mode swap")
        cutter = Path(__file__).resolve().with_name("person_cutout.py")
        for i, source in enumerate(photos):
            cut = out.with_name(f".{out.stem}.person{i + 1}.png")
            cmd = [os.environ.get("TELA_MASK_PYTHON") or default_mask_python(), str(cutter), str(source), str(cut)]
            print("[photo-cutout] " + shlex.join(cmd), flush=True)
            rc = 0 if args.dry_run else subprocess.run(cmd).returncode
            if rc == 2:
                continue  # no clear person: use the photo as it is
            if rc:
                sys.exit("cutting out the person failed")
            photos[i] = cut
            atexit.register(lambda path=cut: path.unlink(missing_ok=True))
        photo = photos[0]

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
        trig = str(mod.get("trigger") or "").strip()
        if trig.lower() in ("none", "null", "n/a", "-"):
            trig = ""
        if mod.get("auto_trigger") and trig and not args.no_module_triggers:
            module_triggers.append(trig)
        print(f"[module] {mod['id']} {mod['label']} weight={weight:g} scope={scope}", flush=True)

    def write_prompt(text, suffix):
        f = out.with_suffix(suffix if suffix.startswith(".") else "." + suffix)
        f.write_text(text, encoding="utf-8")
        return f

    def style_loras(look=True):
        specs = []
        if not look:
            return list(args.extra_lora) + list(module_loras)
        if realism > 0:
            specs.append(f"{LORA_REALISM}:{realism}:branch")
        if tiktok > 0:
            specs.append(f"{LORA_TIKTOK}:{tiktok}:branch")
        if handheld > 0:
            specs.append(f"{LORA_HANDHELD}:{handheld}:branch")
        specs += list(args.extra_lora)
        specs += list(module_loras)
        return specs

    def codec_prune(cmd):
        """CodecOPSD on the ref2va swap paths; the reference cache is left off so timings stay comparable."""
        if not args.codec_prune:
            return
        while "--ref-cache" in cmd:
            i = cmd.index("--ref-cache")
            del cmd[i:i + 2]
        cmd += ["--lora", f"{tela_engines.LORA_CODECOPSD}:1.0:ref", "--ref-tokens", "codec"]

    def identity_boost(cmd):
        """Bake --photo into a RefMod (VAE only, < 4 GB) and add it next to the raw reference."""
        if args.identity_copies <= 0:
            return
        ref_mod = out.with_name("." + out.stem + ".identity.safetensors")
        if run([TELA, "refmod", "--ref", f"{photo}:1mp", "--concept", "character", "--retention", "fully_preserved",
                "--dtype", "bf16", "-o", str(ref_mod)], stage="refmod") != 0:
            sys.exit("could not encode the identity RefMod")
        atexit.register(lambda: ref_mod.unlink(missing_ok=True))
        cmd += ["--refmod", f"{ref_mod}:1.0:{args.identity_copies}"]

    def with_trigger(text, look=True):
        prefix = []
        lower = text.lower()
        for trig in module_triggers:
            if trig.lower() not in lower:
                prefix.append(trig)
        if look and realism > 0 and not text.lstrip().lower().startswith("r34l1sm"):
            prefix.append("r34l1sm")
        if prefix:
            return ", ".join(prefix) + ", " + text
        return text

    def format_prompt(default_text, custom, custom_file, look=True):
        user = (Path(custom_file).expanduser().read_text(encoding="utf-8") if custom_file else custom or "").strip()
        return with_trigger(effective_prompt(default_text, user, args.merge_prompt), look)

    def get_prompt(custom, custom_file, default_text, suffix, look=True):
        return write_prompt(format_prompt(default_text, custom, custom_file, look), suffix)

    def add_temporal_align(cmd):
        if temporal_align_spec_value:
            cmd += ["--temporal-align", temporal_align_spec_value]
            if temporal_align_mask_value:
                cmd += ["--temporal-align-mask", temporal_align_mask_value]
        return cmd

    def base_env():
        env = os.environ.copy()
        env.setdefault("PATH", str(Path.home() / ".local/bin") + os.pathsep + env.get("PATH", "/usr/bin:/bin"))
        return env

    def run(cmd, env=None, stage=None):
        cmd = [str(c) for c in cmd]
        if args.tela_arg and cmd[:2] == [str(TELA), "render"] and stage != "upscale":
            cmd = cmd[:2] + args.tela_arg + cmd[2:]
        if args.lora_mode == "fold":
            cmd = [c[:-len(":branch")] + ":fold" if c.endswith(":branch") else c for c in cmd]
        if args.dry_run:
            print((f"[{stage}] " if stage else "") + shlex.join(cmd))
            return 0
        print((f"[{stage}] " if stage else "") + shlex.join(cmd), flush=True)
        started = time.time()
        rc = subprocess.run(cmd, env=env).returncode
        print(f"[time] {stage or 'step'} {time.time() - started:.1f}s", flush=True)
        return rc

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

    def turbo_args():
        base = ["--lora", f"{LORA_PIKA6}:1.0:branch", "--sampler", "lcm"]
        if args.preset == "anyflow":
            base = ["--lora", "none", "--lora", f"{LORA_ANYFLOW}:1.0:branch",
                    "--sampler", "euler", "--steps", "4", "--shift", "12/3"]
        elif args.preset == "pika8":
            base += ["--steps", "8", "--shift", "12/3"]
        else:
            base += ["--knots", PIKA_KNOTS]
        base += ["--cfg", "1.0"]
        normalize_schedule(base, args)
        return base

    # ---------------- face swap: only the face changes ----------------
    if args.mode == "face":
        frames = args.frames or snap_down_frames(int(vinfo["duration"] * 24))
        if frames < 5 or (frames - 5) % 17:
            sys.exit(f"--frames must be 5+17k (39, 73, 124, 243...), got {frames}")
        here = Path(__file__).resolve().parent
        mask_py = os.environ.get("TELA_MASK_PYTHON") or default_mask_python()
        work = Path(tempfile.mkdtemp(prefix=".face-", dir=str(out.parent)))
        try:
            head = work / "head.png"
            with ThreadPoolExecutor(2) as pool:  # both are CPU work; the GPU waits for them
                photo_job = pool.submit(run, [mask_py, str(here / "person_cutout.py"), str(photo), str(head), "--head"]
                                        + (["--no-hair"] if args.face_only_photo else []), stage="face-photo")
                track_job = pool.submit(run, [mask_py, str(here / "face_track.py"), "cut", str(video), str(work), "--frames",
                                              str(frames), "--size", str(args.face_size), "--pick", args.face_pick],
                                        stage="face-track")
            if photo_job.result() == 2:
                sys.exit("no clear face in --photo")
            if track_job.result() == 2:
                sys.exit("no steady face in the video")
            if photo_job.result() or track_job.result():
                sys.exit("preparing the face swap failed")
            keep = args.face_engine.startswith("head-keep")
            second = None
            if keep:  # draw the new face under the original hair on a few frames; that picture then leads the whole clip
                best = json.loads((work / "track.json").read_text())["best"] if not args.dry_run else 0
                best = max(0, min(best, frames - 5))
                for name in ("crop", "mask"):
                    if run(["ffmpeg", "-v", "error", "-y", "-i", str(work / f"{name}.mp4"), "-vf",
                            f"select=gte(n\\,{best}),setpts=N/24/TB", "-r", "24", "-frames:v", "5", "-c:v", "libx264", "-crf", "6",
                            str(work / f"still-{name}.mp4")], stage="face-still") != 0:
                        sys.exit("preparing the face swap failed")
                cmd, text = tela_engines.build_face(
                    "repaint", args, tela=TELA, crop=work / "still-crop.mp4", mask=work / "still-mask.mp4", head=head,
                    frames=5, size=args.face_size, base_loras=turbo_args(), style=[], ckpt=CKPT_VIDEO, ckpt_quant=QUANT_VIDEO)
                still_text = format_prompt(text, args.prompt, args.prompt_file)
                if run(cmd + ["--prompt", "@" + str(write_prompt(still_text, ".still.prompt.txt")), "--crf", "6", "-o",
                              str(work / "still.mp4")], env=base_env(), stage="face-still") != 0:
                    sys.exit("drawing the first face failed")
                if run(["ffmpeg", "-v", "error", "-y", "-i", str(work / "still.mp4"), "-vf", "select=eq(n\\,2)", "-frames:v", "1",
                        str(work / "still.png")], stage="face-still") != 0:
                    sys.exit("drawing the first face failed")
                second, head = (head if args.face_engine == "head-keep2" else None), work / "still.png"
            cmd, default_prompt = tela_engines.build_face(
                "head" if keep else args.face_engine, args, photo=second, tela=TELA, crop=work / "crop.mp4", mask=work / "mask.mp4", head=head,
                frames=frames, size=args.face_size, base_loras=turbo_args(), style=style_loras(),
                ckpt=CKPT_VIDEO, ckpt_quant=QUANT_VIDEO)
            prompt_file = get_prompt(args.prompt, args.prompt_file, default_prompt, ".prompt.txt")
            face_clip = work / "face.mp4"
            rc = run(cmd + ["--prompt", "@" + str(prompt_file), "--crf", "8", "-o", str(face_clip)],
                     env=base_env(), stage=f"face-{args.face_engine}")
            if rc:
                sys.exit(rc)
            if run([mask_py, str(here / "face_track.py"), "paste", str(video), str(work), str(face_clip), str(out),
                    "--crf", str(args.crf or 14)], stage="face-paste") != 0:
                sys.exit("pasting the face back failed")
        finally:
            shutil.rmtree(work, ignore_errors=True)
        final_out = out

    elif args.mode == "upscale":
        final_out = video

    # ---------------- alternative engines (scripts/tela_engines.py) ----------------
    elif engine:
        frames = args.frames or snap_down_frames(int(round(vinfo["duration"] * 24)))
        if frames < 5 or (frames - 5) % 17:
            sys.exit(f"--frames must be 5+17k (39, 73, 124, 243...), got {frames}")
        if frames / 24.0 > vinfo["duration"] + 0.05:
            sys.exit(f"--frames {frames} is longer than the video ({vinfo['duration']:.1f}s)")
        size_arg = args.size or ("0.57mp" if engine == "viggle" else "0.92mp")
        if size_arg.endswith("mp"):
            # ref: the photo decides the framing; the others follow the video frame by frame
            shape = probe(scene_photo or photo) if engine in ("ref", "ref-v2") else vinfo
            W, H = pixels_for(float(size_arg[:-2]), shape["w"], shape["h"])
        else:
            W, H = (int(x) for x in size_arg.lower().split("x"))
        base = turbo_args() if engine != "viggle" else []
        engine_ckpt, engine_quant = CKPT_VIDEO, QUANT_VIDEO
        if engine == "c2" and not args.base_model:
            engine_ckpt, engine_quant = tela_engines.CKPT_SINGULARITY, "dit=int8"
        auto_plain = args.plain_motion is None
        if auto_plain:
            args.plain_motion = frames > 141
        work = Path(tempfile.mkdtemp(prefix=".engine-", dir=str(out.parent)))
        try:
            guide = work / "guide.mp4"
            if engine in ("lora", "bfs", "figure"):
                if run(tela_engines.guide_clip_cmd(video, guide, W, H, frames), stage="guide") != 0:
                    sys.exit("could not prepare the guide clip")
            if engine == "figure":
                mask_py = os.environ.get("TELA_MASK_PYTHON") or default_mask_python()
                here = Path(__file__).resolve().parent
                if run([mask_py, str(here / "grey_figure.py"), str(guide), str(here / "models/selfie_multi.tflite"),
                        str(work / "figure.mp4"), str(work / "mask.mp4")], stage="figure") != 0:
                    sys.exit("could not cut out the person (this engine needs one clearly visible person)")
            source = video
            group = engine == "mt2" and n_photos > 1  # all pictures in one render
            def cut_performer():
                return run([os.environ.get("TELA_MASK_PYTHON") or default_mask_python(), str(Path(__file__).resolve().parent / "person_only.py"),
                            str(video), str(work / "performer.mp4"), "--frames", str(frames)], stage="performer")

            helper = ThreadPoolExecutor(1)  # cutting out the performer takes longest: start it before looking at the photo
            if engine == "mt2" and not (args.prompt or args.prompt_file or args.subject_details or args.dry_run):
                # Without a description, a clip of 10 seconds or more outweighs the photo and the old person stays.
                print("[describe] looking at the photo", flush=True)
                found = [prompt_expand.describe(p, release_after=p is originals[-1]) for p in originals]
                args.subject_details = [d and d[0] for d in found] if group else found[0] and found[0][0]
                print(f"[describe] {args.subject_details if any(found) else NO_WRITER}", flush=True)
            cutting = helper.submit(cut_performer) if engine in ("ref", "ref-v2") and args.plain_motion else None
            if engine == "ref-v2":
                if args.match_framing:
                    mask_py, near = os.environ.get("TELA_MASK_PYTHON") or default_mask_python(), work / "photo.png"
                    rc = run([mask_py, str(Path(__file__).resolve().parent / "match_framing.py"), str(photos[0]), str(video), str(near),
                              "--frames", str(frames)], stage="framing")
                    if rc not in (0, 2):
                        sys.exit("could not compare the photo with the clip")
                    photos = photos if rc == 2 else [near]
                if not (args.prompt or args.prompt_file or args.subject_details or args.dry_run):
                    print("[describe] looking at the photo", flush=True)
                    args.subject_details, args.scene_details = prompt_expand.describe(photos[0]) or (None, None)
                    if scene_photo:
                        args.scene_details = None
                    print(f"[describe] {args.subject_details or NO_WRITER} | {args.scene_details or '-'}", flush=True)
                    if auto_plain and not args.scene_details:
                        args.plain_motion = True  # nothing but the photo names the place: keep the clip's own out of sight
            if engine in ("ref", "ref-v2") and args.plain_motion:
                rc = cutting.result() if cutting else cut_performer()
                if rc not in (0, 2):
                    sys.exit("could not cut the performer out of the clip")
                source = video if rc == 2 else work / "performer.mp4"
            for i, person in enumerate([] if group else photos[:-1]):  # several people: one at a time, each on the previous result
                step = work / f"person{i + 1}.mp4"
                cmd, text = tela_engines.build(
                    engine, args, tela=TELA, video=source, photo=person, scene=None, frames=frames, size=(W, H),
                    guide=guide, has_audio=has_audio, hint=hints[i], base_loras=base,
                    style=style_loras(), char_swap_lora=LORA_CHAR_SWAP, ckpt=engine_ckpt, ckpt_quant=engine_quant)
                if engine == "c2":
                    text = default_swap_prompt(has_audio, [hints[i]])
                person_text = format_prompt(text, args.prompt, args.prompt_file)
                # c2 keeps the original soundtrack through every pass so the last pass can copy it
                inter_audio = "forced" if engine == "c2" and has_audio and args.audio in ("auto", "forced") else "none"
                rc = run(cmd + ["--audio", inter_audio, "--prompt", "@" + str(write_prompt(person_text, f".person{i + 1}.prompt.txt")),
                                "--crf", "8", "-o", str(step)], env=base_env(), stage=f"{args.mode}-{engine}")
                if rc != 0:
                    sys.exit(rc)
                guide = source = step
            cmd, default_prompt = tela_engines.build(
                engine, args, tela=TELA, video=source, photo=photos[0 if group else -1], more_photos=photos[1:] if group else (), scene=scene_photo, frames=frames,
                size=(W, H), guide=guide, has_audio=has_audio,
                hint=hints if group else hints[-1], base_loras=base,
                style=style_loras(), char_swap_lora=LORA_CHAR_SWAP, ckpt=engine_ckpt, ckpt_quant=engine_quant)
            if engine == "c2":
                default_prompt = default_swap_prompt(has_audio, [hints[-1]])
            identity_boost(cmd)
            add_temporal_align(cmd)
            if args.audio == "auto":
                if engine == "c2":
                    src = "forced" if has_audio else "none"
                else:
                    # "forced" copies <Video 1>'s soundtrack; guide-latent engines have no <Video 1>
                    src = str(video) if engine in ("lora", "bfs", "figure") or source != video else "forced"
                    src = src if has_audio else "none"
                cmd += ["--audio", src]
            elif args.audio == "path":
                if not args.audio_file:
                    sys.exit("--audio path needs --audio-file")
                cmd += ["--audio", str(Path(args.audio_file).expanduser().resolve())]
            else:
                cmd += ["--audio", args.audio]
            prompt_file = get_prompt(args.prompt, args.prompt_file, default_prompt, ".prompt.txt")
            cmd += ["--prompt", "@" + str(prompt_file), "-o", str(out)]
            if args.crf is not None:
                cmd += ["--crf", str(args.crf)]
            rc = run(cmd, env=base_env(), stage=f"{args.mode}-{engine}")
            if rc != 0:
                sys.exit(rc)
        finally:
            shutil.rmtree(work, ignore_errors=True)
        final_out = out

    # ---------------- motion transfer (pose skeleton + ControlNet, keep Picture 1 scene/outfit) ----------------
    elif args.mode == "motion":
        photo_info = probe(photo)
        if args.frames:
            frames = args.frames
        else:
            frames = snap_down_frames(int(round(vinfo["duration"] * 24)))
            if frames < 5:
                frames = 5
        if frames > 651:
            sys.exit(f"motion mode supports up to 651 frames (27.1s); video is {vinfo['duration']:.1f}s. "
                     f"Pass --frames 243 etc. to choose a shorter segment.")
        if args.pose_video:
            pose_video = Path(args.pose_video).expanduser().resolve()
            if not pose_video.exists():
                sys.exit(f"pose video not found: {pose_video}")
        else:
            pose_script = Path(args.pose_script) if args.pose_script else Path(__file__).with_name("extract_pose.py")
            pose_video = out.with_name(out.stem + ".pose.mp4")
            pcmd = [sys.executable, str(pose_script), str(video), "-o", str(pose_video), "--frames", str(frames)]
            if args.dry_run:
                if not pose_video.exists():
                    print("[motion-pose] " + shlex.join(pcmd), flush=True)
            else:
                print("[motion-pose] " + shlex.join(pcmd), flush=True)
                if subprocess.run(pcmd, env=base_env()).returncode != 0 or not pose_video.exists():
                    sys.exit("pose extraction failed (start ComfyUI first: ~/bin/comfyui-h3.sh start; needs SDPose/RT-DETR models)")
        preset = args.preset or "pika"
        common_cmd = [TELA, "render", "--checkpoint", CKPT_INT8, "--quant", "dit=int8", "--quant", "text=w4a8",
                      "--spark", "on", "--vram-budget", args.vram_budget]
        if args.ram_budget:
            common_cmd += ["--ram-budget", args.ram_budget]
        common_cmd += ["--preview", args.preview]
        if preset == "anyflow":
            common_cmd += ["--lora", "none", "--lora", f"{LORA_ANYFLOW}:1.0:branch",
                           "--sampler", "euler", "--cfg", "1.0", "--shift", "12/3", "--steps", "4"]
        elif preset == "pika8":
            common_cmd += ["--lora", f"{LORA_PIKA6}:1.0:branch", "--sampler", "lcm",
                           "--steps", "8", "--shift", "12/3", "--cfg", "1.0"]
        else:
            common_cmd += ["--lora", f"{LORA_PIKA6}:1.0:branch", "--sampler", "lcm",
                           "--knots", PIKA_KNOTS, "--cfg", "1.0"]
        normalize_schedule(common_cmd, args)
        for spec in style_loras():
            add_lora(common_cmd, spec)
        if args.character_swap:
            add_lora(common_cmd, f"{LORA_CHAR_SWAP}:{args.character_swap}:branch")
        common_cmd += ["--ref", f"{photo}:0.92mp", "--ref-tokens", "full"]
        mp = float(args.size[:-2]) if (args.size and args.size.endswith("mp")) else 0.92
        if args.size and not args.size.endswith("mp"):
            ww, hh = args.size.lower().split("x")
            W, H = int(ww), int(hh)
        else:
            W, H = pixels_for(mp, photo_info["w"], photo_info["h"])
        common_cmd += ["--size", f"{W}x{H}"]
        prompt_file = get_prompt(args.prompt, args.prompt_file, default_motion_prompt(has_audio), ".prompt.txt")
        common_cmd += ["--prompt", "@" + str(prompt_file), "--seed", str(args.seed)]
        if args.crf is not None:
            common_cmd += ["--crf", str(args.crf)]

        seg_audio_src = None
        if args.audio == "auto":
            seg_audio_src = Path(video) if has_audio else None
        elif args.audio == "path":
            if not args.audio_file:
                sys.exit("--audio path needs --audio-file")
            seg_audio_src = Path(args.audio_file).expanduser().resolve()

        spans = motion_chunk_spans(frames)
        tmpd = None
        try:
            if len(spans) == 1:
                cmd = common_cmd + ["--first-frame", str(photo),
                                    "--controlnet", f"{CONTROLNET}:{args.controlnet_strength}",
                                    "--control", str(pose_video), "--frames", str(frames)]
                if args.audio == "auto":
                    cmd += ["--audio", str(video)] if has_audio else ["--audio", "none"]
                elif args.audio == "path":
                    cmd += ["--audio", str(seg_audio_src)]
                else:
                    cmd += ["--audio", args.audio]
                cmd += ["-o", str(out)]
                rc = run(cmd, env=base_env(), stage="motion")
                if rc != 0:
                    sys.exit(rc)
            else:
                print(f"[motion] {frames} 帧超过单次 ControlNet 上限 {MOTION_MAX_FRAMES} 帧，"
                      f"分 {len(spans)} 段渲染并拼接（每段重叠 5 帧）", flush=True)
                if not args.dry_run:
                    tmpd = Path(tempfile.mkdtemp(prefix=".motion-split-", dir=str(out.parent)))
                chunk_files = []
                prev_out = None
                for idx, (start, length) in enumerate(spans):
                    if idx == 0:
                        control = pose_video
                        first_frame = photo
                    else:
                        control = (tmpd or out.parent / ".motion-split-dry") / f"pose-{idx:02d}.mp4"
                        first_frame = (tmpd or out.parent / ".motion-split-dry") / f"first-{idx:02d}.png"
                        prev_start, prev_len = spans[idx - 1]
                        frame_index = start - prev_start
                        if args.dry_run:
                            print(f"[motion-split] trim pose frames {start}..{start + length} -> {control}; "
                                  f"extract frame {frame_index} from {prev_out} -> {first_frame}", flush=True)
                        else:
                            ex_cmd = ["ffmpeg", "-v", "error", "-hide_banner", "-y", "-i", str(pose_video),
                                      "-vf", f"trim=start_frame={start}:end_frame={start + length},setpts=PTS-STARTPTS",
                                      "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "12",
                                      "-pix_fmt", "yuv420p", "-r", "24", str(control)]
                            if run(ex_cmd, env=base_env(), stage="motion-split") != 0:
                                sys.exit("pose chunk trim failed")
                            ff_cmd = ["ffmpeg", "-v", "error", "-hide_banner", "-y", "-i", str(prev_out),
                                      "-vf", f"select=eq(n\\,{frame_index})", "-frames:v", "1",
                                      "-fps_mode", "vfr", str(first_frame)]
                            if run(ff_cmd, env=base_env(), stage="motion-split") != 0:
                                sys.exit("motion chunk frame extract failed")
                    if seg_audio_src is not None:
                        audio_path = (tmpd or out.parent / ".motion-split-dry") / f"audio-{idx:02d}.wav"
                        if not args.dry_run:
                            af_cmd = ["ffmpeg", "-v", "error", "-hide_banner", "-y", "-i", str(seg_audio_src), "-vn",
                                      "-af", f"atrim=start={start / 24.0:.6f}:duration={length / 24.0:.6f},asetpts=PTS-STARTPTS",
                                      "-ac", "2", "-ar", "44100", "-c:a", "pcm_s16le", str(audio_path)]
                            if run(af_cmd, env=base_env(), stage="motion-split") != 0:
                                sys.exit("audio chunk trim failed")
                        audio_args = ["--audio", str(audio_path)]
                    elif args.audio == "auto":
                        audio_args = ["--audio", "none"]
                    elif args.audio == "path":
                        sys.exit("--audio path needs --audio-file")
                    else:
                        audio_args = ["--audio", args.audio]
                    chunk_out = (tmpd or out.parent / ".motion-split-dry") / f"chunk-{idx:02d}.mp4"
                    cmd = common_cmd + ["--first-frame", str(first_frame),
                                        "--controlnet", f"{CONTROLNET}:{args.controlnet_strength}",
                                        "--control", str(control), "--frames", str(length)]
                    cmd += audio_args + ["-o", str(chunk_out)]
                    rc = run(cmd, env=base_env(), stage="motion")
                    if rc != 0:
                        sys.exit(rc)
                    if not args.dry_run and not chunk_out.exists():
                        sys.exit(f"motion chunk {idx + 1} missing output: {chunk_out}")
                    chunk_files.append(chunk_out)
                    prev_out = chunk_out

                if args.dry_run:
                    print(f"[motion-stitch] would concat {len(chunk_files)} chunks -> {out}", flush=True)
                else:
                    has_audio_out = all(probe(f)["has_audio"] for f in chunk_files)
                    inputs, filters, concat_in = [], [], []
                    last_idx = len(chunk_files) - 1
                    for i, (f, (_start, length)) in enumerate(zip(chunk_files, spans)):
                        inputs += ["-i", str(f)]
                        # Keep the next chunk's overlapping head (its frame 0 is pinned to the
                        # previous chunk's overlap frame), so drop the previous chunk's tail.
                        keep = length if i == last_idx else length - 5
                        if keep < length:
                            filters.append(f"[{i}:v]trim=end_frame={keep},setpts=PTS-STARTPTS[v{i}]")
                        else:
                            filters.append(f"[{i}:v]setpts=PTS-STARTPTS[v{i}]")
                        concat_in.append(f"[v{i}]")
                        if has_audio_out:
                            filters.append(f"[{i}:a]atrim=start=0:end={keep / 24.0:.9f},"
                                           f"asetpts=PTS-STARTPTS[a{i}]")
                            concat_in.append(f"[a{i}]")
                    if has_audio_out:
                        filters.append("".join(concat_in) + f"concat=n={len(chunk_files)}:v=1:a=1[vout][aout]")
                        maps = ["-map", "[vout]", "-map", "[aout]", "-c:a", "aac", "-b:a", "192k"]
                    else:
                        filters.append("".join(concat_in) + f"concat=n={len(chunk_files)}:v=1:a=0[vout]")
                        maps = ["-map", "[vout]"]
                    scmd = (["ffmpeg", "-v", "error", "-hide_banner", "-y"] + inputs +
                            ["-filter_complex", ";".join(filters)] + maps +
                            ["-r", "24", "-c:v", "libx264", "-crf", "18", "-preset", "medium",
                             "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)])
                    if run(scmd, env=base_env(), stage="motion-stitch") != 0:
                        sys.exit("motion chunk stitch failed")
            final_out = out
        finally:
            if tmpd is not None:
                shutil.rmtree(tmpd, ignore_errors=True)

        if args.face_fix:
            # Tela only supersamples the facefix crop when --size is given in mp
            # (a WxH string sets the canvas but leaves the crop at native resolution).
            # Use the exact output pixel area so full dimensions stay WxH while the
            # crop is rendered at the same pixel budget as the full frame.
            face_size = f"{(W * H) / (1024.0 * 1024.0):.6f}mp"
            if args.dry_run:
                print(f"[motion-face] would run facefix pass: canvas={out} size={face_size} "
                      f"(full {W}x{H}) frames={frames} denoise={args.face_fix_denoise} "
                      f"(mask from scripts/face_mask.py)", flush=True)
            else:
                mask_py = os.environ.get("TELA_MASK_PYTHON") or default_mask_python()
                mask_script = Path(__file__).with_name("face_mask.py")
                if not Path(mask_py).exists() or not mask_script.exists():
                    print(f"[motion-face] skipped: mask python/script missing ({mask_py}, {mask_script})",
                          file=sys.stderr, flush=True)
                else:
                    face_tmpd = Path(tempfile.mkdtemp(prefix=".motion-face-", dir=str(out.parent)))
                    try:
                        mask_video = face_tmpd / "face_mask.mp4"
                        mcmd = [mask_py, str(mask_script), str(out), "-o", str(mask_video),
                                "--skip-frames", "0"]
                        mrc = run(mcmd, env=base_env(), stage="motion-face")
                        if mrc == 2:
                            print("[motion-face] skipped: no face detected", flush=True)
                        elif mrc != 0 or not mask_video.exists():
                            print(f"[motion-face] skipped: face mask generation failed (rc={mrc})",
                                  file=sys.stderr, flush=True)
                        else:
                            face_prompt_path = face_tmpd / "facefix.prompt.txt"
                            face_prompt_path.write_text(format_prompt(default_face_fix_prompt(), args.prompt, args.prompt_file),
                                                        encoding="utf-8")
                            face_cmd = [TELA, "render", "--checkpoint", CKPT_VIDEO,
                                        "--quant", QUANT_VIDEO, "--quant", "text=w4a8",
                                        "--spark", "on", "--vram-budget", args.vram_budget,
                                        "--preview", args.preview]
                            if args.ram_budget:
                                face_cmd += ["--ram-budget", args.ram_budget]
                            face_cmd += ["--lora", f"{LORA_PIKA6}:1.0:branch", "--sampler", "lcm",
                                         "--knots", PIKA_KNOTS, "--cfg", "1.0"]
                            for spec in style_loras():
                                add_lora(face_cmd, spec)
                            face_out = face_tmpd / "facefixed.mp4"
                            face_cmd += ["--ref", f"{photo}:0.92mp", "--ref-tokens", "full",
                                         "--canvas", str(out), "--mask", f"{mask_video}:feather=12",
                                         "--facefix", "--denoise", str(args.face_fix_denoise),
                                         "--size", face_size, "--frames", str(frames), "--seed", str(args.seed),
                                         "--prompt", "@" + str(face_prompt_path)]
                            if probe(out)["has_audio"]:
                                face_cmd += ["--audio", str(out)]
                            else:
                                face_cmd += ["--audio", "none"]
                            face_cmd += ["-o", str(face_out)]
                            if args.crf is not None:
                                face_cmd += ["--crf", str(args.crf)]
                            rc = run(face_cmd, env=base_env(), stage="motion-face")
                            if rc == 0 and face_out.exists():
                                os.replace(face_out, out)
                            else:
                                print(f"[motion-face] warning: facefix failed (rc={rc}); keeping raw motion output",
                                      file=sys.stderr, flush=True)
                    finally:
                        shutil.rmtree(face_tmpd, ignore_errors=True)

    # ---------------- two-pass swap ----------------
    elif args.two_pass:
        preset = args.preset or "pika8"
        size1 = args.size or "0.92mp"
        stage1 = stage1_given or out.with_name(out.stem + ".stage1.mp4")
        look_first = args.look_stage == "first"
        env = base_env()
        env["TELA_OVERWRITE"] = "1"
        # stage 1
        cmd1 = [TELA, "render", "--checkpoint", CKPT_VIDEO, "--spark", "on",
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
        for spec in style_loras(look_first):
            add_lora(cmd1, spec)
        char_swap = 0.65 if args.character_swap is None else args.character_swap
        if char_swap > 0:
            add_lora(cmd1, f"{LORA_CHAR_SWAP}:{char_swap}:branch")
        codec_prune(cmd1)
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
        p1 = get_prompt(args.prompt, args.prompt_file, default_swap_prompt(has_audio, hints), ".stage1.prompt.txt",
                        look=look_first)
        cmd1 += ["--prompt", "@" + str(p1), "--crf", str(args.crf if args.crf is not None else 12), "-o", str(stage1)]
        if stage1_given:
            print(f"[pass1] skipped: refining {stage1_given}", flush=True)
        else:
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
        cmd2 = [TELA, "render", "--checkpoint", CKPT_VIDEO, "--spark", "on",
                "--vram-budget", args.vram_budget, "--preview", args.preview]
        if args.ram_budget:
            cmd2 += ["--ram-budget", args.ram_budget]
        hd = args.refine_hd_lora
        if args.refine_mode == "refvsr":
            # The upscaler file sets denoise 0.5 and two Euler steps; the HD LoRA and sampler flags do not apply.
            if VIDEO_DIT != "int8":
                sys.exit("--refine-mode refvsr needs the INT8 model (HELA3_VIDEO_DIT=int8)")
            cmd2 += ["--quant", QUANT_VIDEO, "--cfg", "1.0", "--lora", f"{tela_engines.LORA_REFVSR}:1.0"]
        else:
            cmd2 += ["--lora", f"{LORA_PIKA8_HD}:{hd}:branch"]
            cmd2 += ["--sampler", args.refine_sampler, "--cfg", "1.0", "--shift", "12/3",
                     "--steps", str(args.refine_steps)]
        for spec in (list(args.extra_lora) if look_first else style_loras()):
            add_lora(cmd2, spec)
        for p in photos:
            cmd2 += ["--ref", f"{p}:0.92mp"]
        cmd2 += ["--canvas", str(stage1)]
        # Tela keeps the canvas soundtrack by itself; spelled out so --audio none also works here.
        stage1_audio = has_audio if args.audio == "auto" else args.audio != "none"
        cmd2 += ["--audio", str(stage1) if stage1_audio else "none"]
        if args.refine_mode == "latent":
            white_mask = out.with_name(out.stem + ".refine-mask.png")
            if not args.dry_run:
                write_white_png(white_mask)
            cmd2 += ["--mask", str(white_mask)]
            cmd2 += ["--latent-upscaler",
                     f"{LATENT_UPSCALER}:denoise={args.refine_denoise}:steps={args.refine_steps}:sampler={args.refine_sampler}:size={refine_size}"]
        elif args.refine_mode == "refvsr":
            cmd2 += ["--latent-upscaler", f"{tela_engines.UPSAMPLER_REFVSR}:x2"]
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
        if not stage1_given and not args.keep_stage1 and not args.dry_run and stage1.exists():
            stage1.unlink()
        final_out = out

    # ---------------- sequential multi-person swap ----------------
    elif (args.mode == "swap" and n_photos > 1 and
          (True if args.sequential_swap is None else args.sequential_swap)):
        preset = args.preset or "pika"
        if args.prompt or args.prompt_file:
            if args.merge_prompt:
                print("[swap] note: custom prompt is applied on top of each pass's built-in per-photo prompt", flush=True)
            else:
                print("[swap] note: custom prompt replaces each pass's built-in per-photo prompt", flush=True)
        guide = video
        temp_outputs = []
        try:
            for i, p in enumerate(ref_photos):
                pass_no = i + 1
                if pass_no < n_photos:
                    pass_out = out.with_name(out.stem + f".pass{pass_no}.mp4")
                    temp_outputs.append(pass_out)
                else:
                    pass_out = out
                pfile = out.with_name(out.stem + f".pass{pass_no}.prompt.txt")
                pfile.write_text(format_prompt(default_swap_prompt(has_audio, [hints[i]]), args.prompt, args.prompt_file),
                                 encoding="utf-8")
                cmd = [TELA, "render", "--checkpoint", CKPT_VIDEO, "--spark", "on",
                       "--vram-budget", args.vram_budget, "--preview", args.preview]
                if args.ram_budget:
                    cmd += ["--ram-budget", args.ram_budget]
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
                char_swap = 0.65 if args.character_swap is None else args.character_swap
                if char_swap > 0:
                    add_lora(cmd, f"{LORA_CHAR_SWAP}:{char_swap}:branch")
                codec_prune(cmd)
                cmd += ["--ref", f"{p}:0.92mp", "--ref", str(guide)]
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
                add_temporal_align(cmd)
                cmd += ["--prompt", "@" + str(pfile), "-o", str(pass_out)]
                if args.crf is not None:
                    cmd += ["--crf", str(args.crf)]
                print(f"[swap] sequential pass {pass_no}/{n_photos}: photo={p.name} hint={hints[i] or '-'}",
                      flush=True)
                rc = run(cmd, env=base_env(), stage="swap")
                if rc != 0:
                    sys.exit(rc)
                guide = pass_out
        finally:
            for tmp_out in temp_outputs:
                if not args.dry_run and tmp_out.exists():
                    try:
                        tmp_out.unlink()
                    except OSError:
                        pass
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
                W, H = pixels_for(0.92, vinfo["w"], vinfo["h"])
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
        cmd = [TELA, "render", "--checkpoint", CKPT_VIDEO, "--spark", "on",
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
        char_swap = (0.65 if args.mode == "swap" else 0.0) if args.character_swap is None else args.character_swap
        if char_swap > 0:
            add_lora(cmd, f"{LORA_CHAR_SWAP}:{char_swap}:branch")
        codec_prune(cmd)
        identity_boost(cmd)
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
        add_temporal_align(cmd)
        cmd += ["--prompt", "@" + str(prompt_file), "-o", str(out)]
        if args.crf is not None:
            cmd += ["--crf", str(args.crf)]
        rc = run(cmd, env=base_env(), stage=args.mode)
        if rc != 0:
            sys.exit(rc)
        final_out = out

    # ---------------- optional phone finish ----------------
    # ---------------- 2x upscaling ----------------
    if args.upscale != "none":
        big = out.with_name("." + out.stem + ".2x.mp4")
        cmd = [TELA, "render", "--vram-budget", args.vram_budget]
        if args.ram_budget:
            cmd += ["--ram-budget", args.ram_budget]
        if args.upscale == "refvsr":
            text = (default_refine_prompt(hints) if args.mode != "upscale" else
                    "Restore the clip in high resolution. The person is the one in <Picture 1>: keep exactly the same face, "
                    "hair, clothing, movement, framing, background and light as the clip, with crisp natural skin, "
                    "hair strands and fabric texture.")
            upscale_text = format_prompt(text, args.prompt, args.prompt_file, look=False)
            cmd += ["--checkpoint", CKPT_VIDEO, "--quant", QUANT_VIDEO, "--spark", "on", "--cfg", "1.0", "--preview", "off",
                    "--lora", f"{tela_engines.LORA_REFVSR}:1.0", "--ref", f"{photo}:0.92mp", "--canvas", str(final_out),
                    "--latent-upscaler", f"{tela_engines.UPSAMPLER_REFVSR}:x2{args.upscale_opts}", "--seed", str(args.seed),
                    "--prompt", "@" + str(write_prompt(upscale_text, ".upscale.prompt.txt"))]
        else:
            # RelayVSR works on 4k+1 frames and drops the rest, so hold the last frame a little longer and trim later.
            padded = out.with_name("." + out.stem + ".pad.mp4")
            if run(["ffmpeg", "-v", "error", "-y", "-i", str(final_out), "-vf", "tpad=stop_mode=clone:stop=4", "-an",
                    "-c:v", "libx264", "-crf", "6", "-preset", "veryfast", "-pix_fmt", "yuv420p", str(padded)],
                   stage="upscale-prepare") != 0:
                sys.exit("could not read the clip to upscale")
            atexit.register(lambda: padded.unlink(missing_ok=True))
            cmd += ["-i", str(padded), "--upscaler", f"{args.upscale}:x2{args.upscale_opts}", "--crf", "6"]
        rc = run(cmd + ["-o", str(big)], env=base_env(), stage="upscale")
        if rc:
            sys.exit(rc)
        if not args.dry_run:
            if args.upscale == "refvsr":
                os.replace(big, out)
            else:
                count = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
                                        "stream=nb_read_packets", "-of", "csv=p=0", str(final_out)],
                                       capture_output=True, text=True, check=True).stdout.strip().strip(",")
                done = out.with_name("." + out.stem + ".done.mp4")
                rc = run(["ffmpeg", "-v", "error", "-y", "-i", str(big), "-i", str(final_out), "-map", "0:v", "-map", "1:a?",
                          "-frames:v", count, "-c:v", "libx264", "-crf", str(args.crf or 16), "-preset", "fast",
                          "-pix_fmt", "yuv420p", "-c:a", "copy", "-movflags", "+faststart", str(done)], stage="upscale-finish")
                big.unlink(missing_ok=True)
                if rc != 0:
                    sys.exit("could not finish the upscaled clip")
                os.replace(done, out)
        final_out = out

    if args.phone:
        if args.dry_run:
            print(f"[phone] would run ffmpeg phone look on {final_out}")
        else:
            phone_out = final_out.with_name(final_out.stem + "-phone.mp4")
            vf = ("scale='if(lt(iw,ih),1080,-2)':'if(lt(iw,ih),-2,1080)':flags=lanczos,"
                  "crop='if(lt(iw,ih),iw,min(iw,trunc(ih*16/9/2)*2))':'if(lt(iw,ih),min(ih,trunc(iw*16/9/2)*2),ih)',"
                  "cas=0.35,noise=c0s=4:c1s=2:allf=t+u,scale=out_color_matrix=bt709")
            fcmd = ["ffmpeg", "-y", "-i", str(final_out), "-vf", vf,
                    "-c:v", "libx264", "-crf", "17", "-preset", "medium", "-profile:v", "high", "-g", "48",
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
