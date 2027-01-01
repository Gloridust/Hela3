"""Alternative render engines for tela-motion (all opt-in; the defaults stay in tela_motion.py).

Motion transfer (--mode motion --motion-engine ...):
  ref     Ref2VA with the photo and the raw motion video as references. No skeleton, no ControlNet,
          so no 39-frame limit and no ComfyUI.
  lora    BFS Motion Transfer v1.0 LoRA. The motion video enters as guide latents on the output's
          own frame grid (Tela --extend ...:soft, the counterpart of ComfyUI's MiniMaxH3AddGuide).

Character swap (--mode swap --swap-engine ...):
  c2      Singularity v1.3 Ref2VA INT8 + Pika 6-step + H3 Character Swap v1.5. Best swap route on
          both benchmark clips (identity, clothing and the video's room all stay put); the default
          when its checkpoint, Pika and the character-swap LoRA are on disk.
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
LORA_MOTION_V2 = "minimax_h3_motion_transfer_v2.0_ref2va_fro99.safetensors"
LORA_BFS_SWAP = "minimax_h3_character_swap_v1.1_ref2va_fro.safetensors"
LORA_FACE_SWAP = "SS_FaceSwap_MiniMax_H3_REF2VA.safetensors"
LORA_HEAD_SWAP = "minimax_h3_head_swap_v1.0_r32.safetensors"
LORA_REFVSR = "taomate_refvsr_adapter.safetensors"
UPSAMPLER_REFVSR = "taomate_refvsr_upsampler.safetensors"
LORA_CODECOPSD = "codecopsd_minimax_h3_ref2va.safetensors"
CKPT_SINGULARITY = "Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors"
LORA_PIKA6 = "pika_h3_flex_ref2va_v1_bf16.safetensors"
LORA_CHAR_SWAP = "h3_character_swap_v1.5.safetensors"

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


def group_swap_prompt(has_audio, hints, details=()):
    """Motion Transfer v2.0 with one picture per person: every subject names the character it replaces."""
    n = len(hints)
    details = [*details, *[None] * n][:n]
    who = "\n".join(f"<Subject {i}> is the {_details(d, 'person or character')}, shown in <Picture {i}>." for i, d in enumerate(details, 1))
    edit = " ".join(f"Replace {h} in <Video 1> with <Subject {i}>." for i, h in enumerate(hints, 1))
    keep = "\n".join(f"<Subject {i}>: attribute_transfer" for i in range(1, n + 1))
    acts = " ".join(f"<Subject {i}> takes the place of {h} and makes the same movements, gestures, head turns and expressions at "
                    f"the same moments, with the face, hair, body and clothing of <Picture {i}>." for i, h in enumerate(hints, 1))
    return f"""motion_transfer:
subject_definitions:
{who}
<Video 1> is the source video to edit.

summary:
[video editing] {edit} They are {n} different characters and all of them are visible. None of the replaced characters remains. The location, background, props, lighting and camera of <Video 1> stay the same.

retention_analysis:
{keep}
<Video 1>: partially_preserved - background, props, lighting, camera and timing stay

detailed_description:
[Shot 1] In the location of <Video 1>, {acts} Anything the replaced characters held is now held by the new ones.

overall_soundscape:
{"The original soundtrack of <Video 1> plays unchanged." if has_audio else "N/A"}

non_diegetic_music:
N/A"""


def motion_v2_prompt(has_audio, keep_scene, details=None, hint="", place_details=None):
    """Motion Transfer v2.0 format (docs/motion-transfer-v2.md of the LoRA). keep_scene: True = swap the person in
    the clip, False = the photo supplies the scene as well."""
    who = _details(details, "person")
    target = (hint or "").strip() or "the performer"
    if keep_scene:
        scene, opening, edit = "", "", (f"Replace {target} in <Video 1> with <Subject 1>. The location, background, props, lighting, camera "
                           "and every other person of <Video 1> stay the same.")
        keep = ("<Video 1>: partially_preserved - background, lighting, camera and timing stay, the performer is replaced; "
                "body motion, gestures, facial expressions, natural blinking and eye gaze transfer to <Subject 1>")
        place = "In the location of <Video 1>"
    else:
        scene = "\n<Subject 2> is the location behind the person in <Picture 1>, with its background, objects, colors and light"
        scene += f": {place_details.strip().rstrip('.')}." if place_details else "."
        opening = " The very first frame already shows the first pose, distance and framing of <Video 1>, not the pose of <Picture 1>."
        edit = (f"Replace {target} in <Video 1> with <Subject 1> and the location of <Video 1> with <Subject 2>. "
                "Only the motion, timing and framing of <Video 1> stay.")
        keep = ("<Subject 2>: fully_preserved\n<Video 1>: attribute_transfer - body motion, gestures, expression, "
                "natural blinking, eye gaze and timing only")
        place = "In <Subject 2>"
    return f"""motion_transfer:
subject_definitions:
<Subject 1> is the {who}, shown in <Picture 1>.{scene}
<Video 1> is the source video to edit.

summary:
[video editing] {edit}

retention_analysis:
<Subject 1>: attribute_transfer
{keep}

detailed_description:
[Shot 1] {place}, <Subject 1> performs the poses, steps, arm and hand gestures, head turns, gaze, natural eye blinks, eyelid movements and facial expressions of {target}, in the same order and at the same moments, from the first frame to the last. Match the performer's blink timing and gaze direction: the eyelids close and reopen in complete natural blinks, the eyes make small saccades and refocus naturally, and the brows and cheeks make subtle expressive micro-movements. The eyes are moist, lively and expressive throughout, blinking naturally every few seconds, never a blank or motionless stare.{opening} Face, hair, body build and clothing are those of <Picture 1> in every frame; nothing of the original performer's look remains.

overall_soundscape:
{"The original soundtrack of <Video 1> plays unchanged." if has_audio else "N/A"}

non_diegetic_music:
N/A"""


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
The environment comes from {env}. The guide video gives motion, timing, camera, facial expressions, gaze and blink timing only.
detailed_description:
[Shot 1] <Subject 1> follows the guide's motion, poses, gestures, head turns, eye movements, natural blinking, mouth shapes and facial expressions in the same order and at matching times. When the guide performer blinks, the eyelids close and reopen in a full natural blink; the gaze shifts, saccades and refocuses like the guide's, with subtle brow and cheek movements and lively eyes throughout, never a frozen stare. Identity, clothing and hair stay stable during occlusion, turns and back views. The light of the environment falls naturally on skin, hair and clothing.
overall_soundscape:
{SOUNDTRACK if has_audio else NO_SOUNDTRACK}
non_diegetic_music:
N/A"""


def bfs_swap_prompt(details=None, hint=""):
    """v1.1 body_swap template of the LoRA author; {details} is filled in, and {hint} says whom to replace in a group."""
    hint = (hint or "").strip()
    only = (f"only {hint} is replaced, every other character stays exactly as in the guide video: the face, "
            if hint else "only the main subject of the guide video is replaced: its face, ")
    return (
        f"body_swap: subject_definitions: <Subject 1> is the {_details(details, 'person')} shown in <Picture 1>, "
        "whose identity, face, head, hair or fur, skin, body shape, proportions and clothing define the character "
        "in the target video. The guide video provides the scene and the performance: its background, environment, "
        "lighting, camera, framing, body pose, hand and arm movement, head rotation, gaze direction, lip movement "
        f"and facial expression, frame by frame; {only}"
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


def c2_ready(models):
    """C2 swap needs the Singularity v1.3 INT8 checkpoint, Pika 6-step and the Character Swap v1.5 LoRA."""
    return all((models / f).exists() for f in (
        "diffusion_models/" + CKPT_SINGULARITY, "loras/" + LORA_PIKA6, "loras/" + LORA_CHAR_SWAP))


def resolve_auto(mode, motion_engine, swap_engine, *, models, int8, plain=True):
    """Turn "auto" into an engine. The newer ones were tested with the INT8 model only, so INT4 machines keep
    the older route; so does a request that uses an option the new engines lack (plain=False)."""
    new = int8 and plain
    v2 = (models / "loras" / LORA_MOTION_V2).exists()
    if motion_engine == "auto":
        motion_engine = ("ref-v2" if v2 else "ref") if new and mode == "motion" else "pose"
    if swap_engine == "auto":
        if new and mode == "swap" and c2_ready(models):
            swap_engine = "c2"
        else:
            swap_engine = "mt2" if new and mode == "swap" and v2 else "ref2va"
    return motion_engine, swap_engine


SINGLE_PASS_FRAMES = 362  # 15.1 s; tested 243, 345, 362, 481 and 651
LORA_REALISM = "h3-realism-people-t2v-i2v-r2v.safetensors"
UPSCALER_FILES = {
    "relayvsr": ("diffusion_models/relayvsr_x2_lightx2v_int8_convrot.safetensors", "vae/relayvsr_flash_vae_x2_fp32.safetensors"),
    "seedvr2": ("diffusion_models/seedvr2_3b_int8_convrot.safetensors", "vae/seedvr2_ema_vae_fp16.safetensors"),
}


def ready_upscalers(models):
    return [name for name, files in UPSCALER_FILES.items() if all((models / f).exists() for f in files)]


def default_finish(args, models):
    """Best tested finish when the user did not choose one: the realism look if its LoRA is there, and no upscaling,
    which is a choice of its own. The WebUI form starts from the same values."""
    if args.look is None:
        own = any(v is not None for v in (args.realism, args.tiktok, args.handheld))
        args.look = "natural" if own or not (models / "loras" / LORA_REALISM).exists() else "real"
    if args.upscale is None:
        args.upscale = "auto" if args.mode == "upscale" else "none"
    if args.upscale == "auto":
        if args.mode == "upscale":
            args.upscale = "relayvsr"
        elif not args.two_pass and "relayvsr" in ready_upscalers(models):  # two-pass already ends at 1.5 MP or more
            args.upscale = "relayvsr"
        else:
            args.upscale = "none"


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
    if n_photos != 1 and args.swap_engine not in ("bfs", "mt2", "c2"):
        sys.exit("this engine takes exactly one --photo")
    if args.swap_engine == "c2" and args.sequential_swap is False:
        sys.exit("--swap-engine c2 replaces several photos one at a time; remove --single-pass-swap")
    if args.two_pass:
        sys.exit("render with this engine first, then refine it with: "
                 "--mode swap --two-pass --stage1-video <that result>")
    if args.face_fix:
        sys.exit("--face-fix belongs to the pose engine; refine this engine's result with "
                 "--mode swap --two-pass --stage1-video <that result>")
    if args.preset not in (None, "pika", "pika8") and (args.swap_engine in ("viggle", "bfs", "c2") or args.motion_engine == "lora"):
        sys.exit("this engine supports --preset pika or pika8 only")
    return args.motion_engine if alt_motion else args.swap_engine


def guide_clip_cmd(video, out, w, h, frames):
    """Guide latents share the output's grid, so the clip must match it exactly (size, 24 fps, length)."""
    return ["ffmpeg", "-v", "error", "-hide_banner", "-y", "-i", str(video),
            "-vf", f"fps=24,scale={w}:{h}:force_original_aspect_ratio=increase:flags=lanczos,crop={w}:{h}",
            "-frames:v", str(frames), "-an", "-c:v", "libx264", "-crf", "10", "-preset", "fast",
            "-pix_fmt", "yuv420p", str(out)]


def build(engine, args, *, tela, video, photo, scene, frames, size, guide, has_audio, hint,
          base_loras, style, char_swap_lora, ckpt, ckpt_quant, more_photos=()):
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
        elif engine in ("ref-v2", "mt2"):
            loras.append(f"{LORA_MOTION_V2}:1.0:branch")
            for p in more_photos:
                refs += ["--ref", f"{p}:0.92mp"]
            refs += ["--ref", str(video)]
            prompt = (group_swap_prompt(has_audio, hint, details if isinstance(details, list) else ()) if more_photos
                      else motion_v2_prompt(has_audio, engine == "mt2", details, hint, args.scene_details))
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
        elif engine == "c2":
            strength = 1.0 if args.character_swap is None else args.character_swap
            if strength > 0:
                loras.append(f"{char_swap_lora}:{strength}:branch")
            refs += ["--ref", str(video)]
            if "--shift" not in cmd:
                cmd += ["--shift", "12/3"]
            prompt = ""  # filled with default_swap_prompt by the caller (it has the hint-aware template)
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
                prompt = bfs_swap_prompt(details, hint)
    for spec in loras + list(style):
        cmd += ["--lora", spec]
    cmd += refs + ["--size", f"{w}x{h}", "--frames", str(frames), "--seed", str(args.seed)]
    if engine in ("ref-v2", "mt2") and "--window-frames" not in " ".join(getattr(args, "tela_arg", None) or []):
        # On a small VRAM budget Tela splits long clips by itself and the room changes at the seam, so ask for one
        # pass. Beyond 362 frames a single pass drifts off the driving motion, so longer clips get windows,
        # each continuing from the last 22 frames of the one before.
        cmd += ["--window-frames", str(min(frames, SINGLE_PASS_FRAMES))]
        if frames > SINGLE_PASS_FRAMES:
            cmd += ["--window-blend", "pin:22"]
    return cmd, prompt


def face_prompt(details=None):
    who = _details(details, "person")
    return (f"<Subject 1> is the {who} in <Picture 1>. Close-up video of the same shot with only the face changed: "
            "the face of <Subject 1> with the exact facial features of <Picture 1>: face shape, eyes, eyelids, eyebrows, nose, "
            "lips, skin tone, facial hair, and glasses if worn in <Picture 1>. The expression, gaze, blinking, mouth shapes "
            "and head pose follow the original performance frame by frame. The light, color and focus of the shot fall "
            "on the new face, and it blends into the original hair, ears and neck. Photorealistic skin, no flicker.")


def face_guide_prompt(details=None):
    """head_swap template narrowed to the face: the hair stays with the original person."""
    text = head_prompt(details)
    for old, new in (
        ("including the complete head, facial identity, facial structure, head shape, hairstyle, hairline, skin appearance, "
         "proportions, and all distinctive visual features", "meaning the face only: facial identity, facial structure, eyes, "
         "eyebrows, nose, lips, skin appearance, glasses if worn, and all distinctive facial features"),
        ("whose body, neck, clothing,", "whose hairstyle, hairline, fringe, ears, body, neck, clothing,"),
        ("Replace only the entire head of <Subject 2>", "Replace only the face of <Subject 2>"),
        ("Preserve the source video's body,", "Preserve the source video's hairstyle, hairline, body,"),
        ("the complete head identity from <Picture 1> is", "the facial identity from <Picture 1> is"),
        ("preserved - body, neck position,", "preserved - hairstyle, body, neck position,"),
        ("only the original head is replaced", "only the original face is replaced"),
        ("only the subject's head appearance is modified", "only the subject's face is modified"),
        ("facial geometry, hairstyle, head size and skin", "facial geometry and skin"),
    ):
        assert old in text, old
        text = text.replace(old, new)
    return text


def head_prompt(details=None):
    """head_swap template of the LoRA author, shortened to its fixed parts; {details} describes the new head."""
    who = _details(details, "person")
    return f"""head_swap:

subject_definitions:
<Subject 1> is the reference head identity from <Picture 1>, including the complete head, facial identity, facial structure, head shape, hairstyle, hairline, skin appearance, proportions, and all distinctive visual features.
Facial details of <Subject 1>:
{who}
<Subject 2> is the original person in <Video 1>, whose body, neck, clothing, pose, motion, timing, and interaction with the environment must remain unchanged.
<Video 1> is the source video for the target video edit, providing the original body performance, motion, camera movement, framing, timing, lighting, environment, and temporal structure.

summary:
[video editing + reference generation]
The target video is an edited version of <Video 1>. Replace only the entire head of <Subject 2> with the reference head identity defined by <Subject 1> from <Picture 1>. Preserve the source video's body, clothing, performance, motion, camera behavior, environment, lighting, timing, and composition.

retention_analysis:
<Subject 1> (appears throughout the target video): attribute_transfer - the complete head identity from <Picture 1> is transferred consistently onto the body of <Subject 2>.
<Subject 2> (appears throughout the target video): partially_preserved - body, neck position, clothing, pose, motion and gestures are preserved, while only the original head is replaced.
<Video 1> (entire target timeline): partially_preserved - only the subject's head appearance is modified.

detailed_description:
The transferred head follows the original head motion and performance of <Subject 2> throughout <Video 1>, including head rotation, tilt, facial orientation, gaze direction, expression and mouth shapes. Preserve the lighting conditions of <Video 1> on the transferred head. The identity, facial geometry, hairstyle, head size and skin appearance of <Subject 1> remain stable. Prevent identity drift, morphing, texture crawling and flicker.

overall_soundscape:
Preserve the original audiovisual timing of <Video 1>.

non_diegetic_music:
N/A"""


def build_face(engine, args, *, tela, crop, mask, head, frames, size, base_loras, style, ckpt, ckpt_quant, photo=None):
    """Face swap on the steady close-up made by face_track.py; only the masked face is pasted back afterwards."""
    cmd = [tela, "render", "--checkpoint", ckpt, "--quant", ckpt_quant, "--spark", "on",
           "--vram-budget", args.vram_budget, "--preview", args.preview]
    if args.ram_budget:
        cmd += ["--ram-budget", args.ram_budget]
    cmd += list(base_loras)
    refs = ["--ref", f"{head}:0.6mp"]
    paint = ["--canvas", str(crop), "--mask", f"{mask}:feather=8"]
    prompt, loras = face_prompt(args.subject_details), []
    if engine == "repaint":
        refs += paint + ["--denoise", str(args.face_denoise if args.face_denoise is not None else 0.8)]
    elif engine == "lora":
        loras, prompt = [f"{LORA_FACE_SWAP}:1.0:branch"], "Faceswap"
        refs += ["--ref", str(crop)]
    elif engine == "lora-mask":
        loras, prompt = [f"{LORA_FACE_SWAP}:1.0:branch"], "Faceswap"
        refs += ["--ref", str(crop)] + paint + ["--denoise", str(args.face_denoise if args.face_denoise is not None else 1.0)]
    else:
        loras, prompt = [f"{LORA_HEAD_SWAP}:1.0:branch"], (
            face_guide_prompt if engine == "face-guide" else head_prompt)(args.subject_details)
        if photo is not None:  # head = the new face already drawn under the original hair; photo = the real face
            refs += ["--ref", f"{photo}:0.6mp"]
            prompt = prompt.replace("including the complete head,", "with the hairstyle and hairline of <Picture 1> and the facial "
                                    "features of the same person in <Picture 2>, including the complete head,", 1)
        refs += ["--extend", f"{crop}:{frames}:at=0:no-audio:soft"]
        if engine == "head-mask":  # hair, neck and background stay on the source while the face is drawn
            refs += paint + ["--denoise", str(args.face_denoise if args.face_denoise is not None else 1.0)]
    for spec in loras + list(style):
        cmd += ["--lora", spec]
    return cmd + refs + ["--size", f"{size}x{size}", "--frames", str(frames), "--seed", str(args.seed), "--audio", "none"], prompt
