"""Alternative render engines for tela-motion (all opt-in; the defaults stay in tela_motion.py).

Motion transfer (--mode motion --motion-engine ...):
  ref     Ref2VA with the photo and the raw motion video as references. No skeleton, no ControlNet,
          so no 39-frame limit and no ComfyUI.
  lora    BFS Motion Transfer v1.0 LoRA. The motion video enters as guide latents on the output's
          own frame grid (Tela --extend ...:soft, the counterpart of ComfyUI's MiniMaxH3AddGuide).

Character swap (--mode swap --swap-engine ...):
  viggle  Viggle Remake Swap checkpoint + H3 Character Swap v1.5 LoRA.
  bfs     BFS Character Swap v1.1 LoRA the way its author trained it: guide latents and the
          one-line body_swap prompt.
  figure  The motion reference is the clip with the person turned into a grey figure (scripts/grey_figure.py),
          so nothing of the original look can leak; only the person's area of the clip is repainted.
          Method from OpenJutsu (github.com/D3voz/openjutsu, MIT).
"""
import os
import sys

LORA_MOTION_TRANSFER = "minimax_h3_motion_transfer_v1.0_ref2va.safetensors"
LORA_BFS_SWAP = "minimax_h3_character_swap_v1.1_ref2va_fro.safetensors"
LORA_REFVSR = "taomate_refvsr_adapter.safetensors"
UPSAMPLER_REFVSR = "taomate_refvsr_upsampler.safetensors"
LORA_CODECOPSD = "codecopsd_minimax_h3_ref2va.safetensors"

VIGGLE_CKPT = {
    "int4": ("viggle-remake-swap-int4.safetensors", ["--quant", "dit=w4a8"]),
    "int8": ("viggle_remake_swap_pruned_int8_convrot.safetensors", ["--quant", "dit=int8"]),
    "nvfp4": ("viggle-remake-swap-nvfp4.safetensors", ["--quant", "attn=fp4"]),  # Blackwell only
}
# Tela's viggle-remake preset, spelled out so it does not depend on where presets are installed.
VIGGLE_KNOTS = "1.0,0.990476,0.965243,0.923077,0.8,0.631579,0.0"

SOUNDTRACK = "The original soundtrack plays unchanged and all movement stays synchronized to it."
NO_SOUNDTRACK = "Quiet natural ambient sound matching the scene."


def _details(details, fallback):
    return (details or "").strip().rstrip(".") or fallback


def motion_ref_prompt(has_audio, has_scene, details=None):
    who = _details(details, "person")
    scene_src = "<Picture 2>" if has_scene else "<Picture 1>"
    audio_ret = ("\n<Audio 1> (throughout [Shot 1]): original voice, music and ambient audio fully_copy from <Audio 1>."
                 if has_audio else "")
    tags = "reference generation" + (" + audio reuse" if has_audio else "")
    return f"""subject_definitions:
<Subject 1>: The {who} shown in <Picture 1>, with the exact face, hair, skin tone, body build, clothing and accessories of <Picture 1>.
<Scene 1>: The location shown in {scene_src}, with its background, furniture, colors and lighting.

summary:
[{tags}] <Subject 1> performs the complete choreography of <Video 1> inside <Scene 1>, with the same timing from the first beat to the last.

retention_analysis:
<Subject 1> (throughout [Shot 1]): face, identity, natural skin texture, hair, body build, clothing and accessories fully_preserved from <Picture 1>.
<Scene 1> (throughout [Shot 1]): location, background, objects and lighting fully_preserved from {scene_src}.
<Video 1> (throughout [Shot 1]): body motion, arm and hand gestures, footwork, head turns, gaze, facial expression, timing and camera framing attribute_transfer from <Video 1>.{audio_ret}

detailed_description:
[Shot 1] Live-action smartphone shot in <Scene 1>. <Subject 1> follows every pose, step, gesture, head turn and expression change of <Video 1> in the same order and at the same moments. <Picture 1> decides who the person is and what they wear; <Video 1> decides how they move and how their expression changes. The light of <Scene 1> falls on skin, hair and clothing with matching direction, color and soft contact shadows on the floor. Hair and fabric follow each movement naturally, hands stay well formed, and the face stays clear and consistent through turns.

overall_soundscape: {"Matches <Audio 1> verbatim with synchronized movement." if has_audio else NO_SOUNDTRACK}

non_diegetic_music: N/A"""


def motion_lora_prompt(has_audio, has_scene, details=None):
    """Six-section motion_transfer format from the LoRA author's ComfyUI workflow."""
    who = _details(details, "photorealistic person")
    if has_scene:
        scene = "<Picture 2> is the target environment: the place shown in that picture."
        env = "<Picture 2>"
    else:
        scene = "<Picture 1> also gives the target environment: the place behind the person in that picture."
        env = "<Picture 1>"
    return f"""motion_transfer:
subject_definitions:
<Subject 1> is the {who} shown in <Picture 1>; it takes the place of the person in the guide video.
{scene}
summary:
[video generation + reference] <Subject 1> performs the complete motion of the guide video in the environment of {env}, preserving the action order, timing and camera of the guide.
retention_analysis:
<Subject 1>: identity, face, hair, body proportions and outfit preserved from <Picture 1> throughout the clip.
The environment comes from {env}. The guide video gives motion, timing and camera only.
detailed_description:
[Shot 1] <Subject 1> follows the guide's motion, poses, gestures, head movement and expression in order and at matching times. Identity, clothing and hair stay stable during occlusion, turns and back views. The light of the environment falls naturally on skin, hair and clothing.
overall_soundscape:
{SOUNDTRACK if has_audio else NO_SOUNDTRACK}
non_diegetic_music:
N/A"""


def bfs_swap_prompt(details=None):
    """v1.1 body_swap template, verbatim from the LoRA author; only {details} is filled in."""
    return (
        f"body_swap: subject_definitions: <Subject 1> is the {_details(details, 'person')} shown in <Picture 1>, "
        "whose identity, face, head, hair or fur, skin, body shape, proportions and clothing define the character "
        "in the target video. The guide video provides the scene and the performance: its background, environment, "
        "lighting, camera, framing, body pose, hand and arm movement, head rotation, gaze direction, lip movement "
        "and facial expression, frame by frame; only the main subject of the guide video is replaced: its face, "
        "hair, body and clothing become <Subject 1>.  summary: [video generation + reference] Replace the guide "
        "subject with <Subject 1>, keeping the scene, camera and the complete motion and performance of the guide "
        "video.  detailed_description: [Shot 1] <Subject 1> takes the exact place of the guide subject and moves "
        "with the same timing, body pose, gestures, head motion, gaze, speech and facial expressions, while keeping "
        "the complete identity from <Picture 1>: facial structure, hair or fur, skin, body shape and clothing stay "
        "stable in every frame. The background, lighting, colors and camera of the guide video are preserved. "
        "Prevent identity drift, clothing changes, texture crawling and flicker."
    )


def figure_prompt(has_audio, details=None):
    who = _details(details, "person")
    return f"""subject_definitions:
<Subject 1>: The {who} shown in <Picture 1>, with the exact face, hair, skin tone, body build, clothing and accessories of <Picture 1>.
<Video 1>: The motion guide, in which the performer is shown as a smooth grey figure. The grey figure supplies movement only; face, hair, skin and clothing come from <Picture 1>.

summary:
[video editing + reference] <Subject 1> takes the place of the grey figure and performs the same movements in the same surroundings, with the same camera and timing.

retention_analysis:
<Subject 1> (throughout [Shot 1]): facial identity, hair, skin tone, body build, complete outfit and accessories fully_preserved from <Picture 1>; the hairstyle, its length and how it falls come from <Picture 1>, not from the outline of the grey figure.
<Video 1> (throughout [Shot 1]): location, props, lighting, camera movement and framing fully_preserved; body pose, gestures, fingers, head turns, gaze, expression and mouth shapes attribute_transfer from the grey figure to <Subject 1>.

detailed_description:
[Shot 1] <Subject 1> moves exactly like the grey figure, at the same moments, through the last frame. Light falls on the face, hair and clothing the way it falls on the grey figure, with the same bright and dark sides, so the face is clearly lit wherever the figure is bright; the edges blend naturally into the background. Skin, hair and fabric look real in every frame, with no grey left anywhere.

overall_soundscape: {SOUNDTRACK if has_audio else NO_SOUNDTRACK}

non_diegetic_music: N/A"""


def viggle_prompt(has_audio, hint="", details=None):
    """Remake wants a description of the finished video, not an instruction."""
    who = _details(details, "person")
    place = f" in the position of {hint.strip()}" if (hint or "").strip() else ""
    return f"""subject_definitions:
<Subject 1>: The {who} shown in <Picture 1>, with the exact face, hair, skin tone, body build, clothing and accessories of <Picture 1>.

summary:
[video editing] <Subject 1> performs{place} in the scene of <Video 1>, with the same movements, timing and camera.

retention_analysis:
<Subject 1> (throughout [Shot 1]): face, hair, body build, clothing and accessories fully_preserved from <Picture 1>.
<Video 1> (throughout [Shot 1]): location, background, other people, lighting direction and brightness, camera movement and framing fully_preserved; body motion, gestures, gaze, facial expression and lip movement attribute_transfer to <Subject 1>.

detailed_description:
[Shot 1] In the location of <Video 1>, <Subject 1>{place} moves with the same poses, gestures, head turns and expressions as the original performance. The scene's own light shapes the face: the same shadow side, brightness and color as the surroundings. Hair and clothing react naturally to each movement.

overall_soundscape: {SOUNDTRACK if has_audio else NO_SOUNDTRACK}

non_diegetic_music: N/A"""


def validate(args, n_photos):
    """Reject combinations that would silently ignore something the user asked for."""
    alt_motion = args.mode == "motion" and args.motion_engine != "pose"
    alt_swap = args.mode == "swap" and args.swap_engine != "ref2va"
    if args.motion_engine != "pose" and args.mode != "motion":
        sys.exit("--motion-engine only applies to --mode motion")
    if args.swap_engine != "ref2va" and args.mode != "swap":
        sys.exit("--swap-engine only applies to --mode swap")
    if args.scene_photo and not alt_motion:
        sys.exit("--scene-photo needs --mode motion with --motion-engine ref or lora")
    if args.pin_first_frame and not (alt_motion and args.motion_engine == "ref"):
        sys.exit("--pin-first-frame needs --mode motion --motion-engine ref")
    if args.codec_prune and not (alt_motion and args.motion_engine == "ref"
                                 or args.mode == "swap" and args.swap_engine == "ref2va"):
        sys.exit("--codec-prune works with --mode swap (ref2va engine) and --motion-engine ref")
    if not (alt_motion or alt_swap):
        return None
    if n_photos != 1:
        sys.exit("this engine takes exactly one --photo")
    if args.two_pass:
        sys.exit("render with this engine first, then refine it with: "
                 "--mode swap --two-pass --stage1-video <that result>")
    if args.face_fix:
        sys.exit("--face-fix belongs to the pose engine; refine this engine's result with "
                 "--mode swap --two-pass --stage1-video <that result>")
    if args.preset not in (None, "pika", "pika8") and (args.swap_engine in ("viggle", "bfs") or args.motion_engine == "lora"):
        sys.exit("this engine supports --preset pika or pika8 only")
    return args.motion_engine if alt_motion else args.swap_engine


def guide_clip_cmd(video, out, w, h, frames):
    """Guide latents share the output's grid, so the clip must match it exactly (size, 24 fps, length)."""
    return ["ffmpeg", "-v", "error", "-hide_banner", "-y", "-i", str(video),
            "-vf", f"fps=24,scale={w}:{h}:force_original_aspect_ratio=increase:flags=lanczos,crop={w}:{h}",
            "-frames:v", str(frames), "-an", "-c:v", "libx264", "-crf", "10", "-preset", "fast",
            "-pix_fmt", "yuv420p", str(out)]


def build(engine, args, *, tela, video, photo, scene, frames, size, guide, has_audio, hint,
          base_loras, style, char_swap_lora, ckpt, ckpt_quant):
    """Return the tela command (without --prompt/-o) and the default prompt.

    base_loras: preset flags (turbo LoRA + sampler) from tela_motion; style: extra LoRA specs.
    """
    w, h = size
    head = [tela, "render"]
    common = ["--spark", "on", "--vram-budget", args.vram_budget, "--preview", args.preview]
    if args.ram_budget:
        common += ["--ram-budget", args.ram_budget]
    loras = []
    details = args.subject_details

    if engine == "viggle":
        fmt = (os.environ.get("HELA3_VIGGLE_DIT") or "int4").lower()
        if fmt not in VIGGLE_CKPT:
            sys.exit(f"HELA3_VIGGLE_DIT must be one of {', '.join(VIGGLE_CKPT)}, got {fmt!r}")
        name, quant = VIGGLE_CKPT[fmt]
        cmd = head + ["--checkpoint", name] + quant + common
        cmd += ["--remake", "on", "--lora", "none", "--sampler", "euler", "--cfg", "1.0",
                "--knots", VIGGLE_KNOTS, "--keyframe-until", "0.9"]
        strength = 0.6 if args.character_swap is None else args.character_swap
        if strength > 0:
            loras.append(f"{char_swap_lora}:{strength}:branch")
        refs = ["--ref", f"{video}:0.28mp", "--ref", f"{photo}:0.92mp"]
        prompt = viggle_prompt(has_audio, hint, details)
    else:
        cmd = head + ["--checkpoint", ckpt, "--quant", ckpt_quant] + common + list(base_loras)
        refs = ["--ref", f"{photo}:0.92mp"]
        if engine == "figure":
            refs += ["--ref", str(guide.with_name("figure.mp4")), "--canvas", str(guide),
                     "--mask", f"{guide.with_name('mask.mp4')}:feather=8", "--denoise", "1.0"]
            if args.character_swap:
                loras.append(f"{char_swap_lora}:{args.character_swap}:branch")
            prompt = figure_prompt(has_audio, details)
        elif engine == "ref":
            if args.character_swap:
                loras.append(f"{char_swap_lora}:{args.character_swap}:branch")
            if scene:
                refs += ["--ref", f"{scene}:0.92mp"]
            refs += ["--ref", str(video)]
            if args.pin_first_frame:
                refs += ["--first-frame", str(photo)]
            if args.codec_prune:
                loras.append(f"{LORA_CODECOPSD}:1.0:ref")
                refs += ["--ref-tokens", "codec"]
            prompt = motion_ref_prompt(has_audio, bool(scene), details)
        else:
            if scene:
                refs += ["--ref", f"{scene}:0.92mp"]
            refs += ["--extend", f"{guide}:{frames}:at=0:no-audio:soft"]
            if engine == "lora":
                loras.append(f"{LORA_MOTION_TRANSFER}:1.0:branch")
                prompt = motion_lora_prompt(has_audio, bool(scene), details)
            else:
                strength = 1.0 if args.character_swap is None else args.character_swap
                loras.append(f"{LORA_BFS_SWAP}:{strength}:branch")
                prompt = bfs_swap_prompt(details)
    for spec in loras + list(style):
        cmd += ["--lora", spec]
    cmd += refs + ["--size", f"{w}x{h}", "--frames", str(frames), "--seed", str(args.seed)]
    return cmd, prompt
