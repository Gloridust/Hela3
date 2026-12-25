#!/usr/bin/env python3
"""Generate the MiniMax H3 short-video workflows (ComfyUI API format).

    python user/h3/build.py            # writes user/h3/api/*.json
    python user/h3/build.py --print motion_transfer

All four workflows share one backbone: ref2va DiT (GGUF Q4_0) + 4-step turbo
LoRA + Fun ControlNet Union 2.0. They differ in what goes into the ControlNet
(pose skeleton and/or an inpaint mask over the source video) and which
reference picture the prompt points at.
"""
import argparse
import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent

MODELS = {
    "unet": "minimax-h3-ref2va-Q4_0.gguf",
    "lora": "minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors",
    # pottokao abliterated Q4_K_M, 50 layers, vision tower inside (no mmproj needed).
    # 10-28 test: same output as the Q2 unsloth encoder on a neutral prompt, +1.8 GB RAM while encoding.
    "clip": "MiniMax-H3-TextEncoder-Qwen3VL-32B-abliterated-11.5G_vis.gguf",
    "vae": "minimax_h3_video_vae_int8_convrot.safetensors",
    "audio_vae": "minimax_h3_audio_vae_fp32.safetensors",
    "controlnet": "minimax_h3_fun_controlnet_union_2.0_pruned_int8_convrot.safetensors",
    "sdpose": "sdpose_wholebody_fp16.safetensors",
    "rtdetr": "rt_detr_v4-x-hgnet_fp16.safetensors",
    "sam3": "sam3.1_multiplex_fp16.safetensors",
    "style_social": "ig_tiktok_aesthetic_h3_lora_v2_500.safetensors",
    "style_handheld": "handheld_h3_100.safetensors",
    # akatz-ai Character Swap v1.5 (runs with the FL2V 8-step turbo LoRA, er_sde, 8 steps).
    "lora_fl2v_turbo8": "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors",
    "character_swap": "h3_character_swap_v1.5.safetensors",
    # Image variants: Qwen-Image 2.1 Turbo (2026-09, 7B, instruction editing with up to 10 references).
    "qi_unet": "qwen_image_2.1_turbo_int8_convrot.safetensors",
    # w4a8 (6.3 GB) fits next to the ~3 GB other programs keep on the GPU; the int8 one (9.4 GB) OOMs there.
    "qi_clip": "qwen3vl_8b_w4a8.safetensors",
    "qi_vae": "qwen_image_2.1_vae_bf16.safetensors",
    # ausboss outfit-swap consistency LoRA (step 1000): keeps face/background/framing in place during outfit swaps.
    "qi_outfit_lora": "qwen-image-2.1-outfit-swap.safetensors",
}
# Official Qwen-Image-2.1-Turbo 8-step schedule (from the ComfyUI turbo edit template).
QI_SIGMAS = "1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0"


# Output size follows the source's aspect ratio at ~0.4 MP (480x864 / 864x480, what 12 GB VRAM handles),
# sides snapped to 32.
VIDEO_MEGAPIXELS = 0.4


class Graph:
    def __init__(self):
        self.nodes = {}

    def add(self, class_type, title=None, **inputs):
        nid = str(len(self.nodes) + 1)
        node = {"class_type": class_type, "inputs": inputs}
        if title:
            node["_meta"] = {"title": title}
        self.nodes[nid] = node
        return nid

    @staticmethod
    def out(nid, idx=0):
        return [nid, idx]


def fit_pixels(g, image, megapixels, title):
    img = g.add("ImageScaleToTotalPixels", title, image=image, upscale_method="lanczos",
                megapixels=megapixels, resolution_steps=32)
    size = g.add("GetImageSize", image=g.out(img))
    return img, g.out(size, 0), g.out(size, 1)


def load_source_video(g, video, frames, size=None):
    """Driving/source video at 24 fps. Keeps its own aspect ratio, or is center-cropped to `size`.
    Also returns the unscaled frames, for pose extraction at a higher resolution."""
    v = g.add("H3LoadVideo", "Source video", video=video, frames=frames, skip_seconds=0.0)
    if size is None:
        img, width, height = fit_pixels(g, g.out(v), VIDEO_MEGAPIXELS, "Scale source to ~480p (keeps aspect)")
    else:
        width, height = size
        img = g.add("ImageScale", "Crop video to reference size", image=g.out(v), upscale_method="lanczos",
                    width=width, height=height, crop="center")
    return img, g.out(v, 1), width, height, g.out(v)


def load_source_segment(g, video, task):
    """The next ~5 s of a long source video (see H3SourceSegment); run the workflow again for each segment."""
    seg = g.add("H3SourceSegment", "Source video: next 5 s segment", video=video, task=task)
    img, width, height = fit_pixels(g, g.out(seg), VIDEO_MEGAPIXELS, "Scale source to ~480p (keeps aspect)")
    return img, g.out(seg, 1), width, height, g.out(seg), seg


def source_pose(g, raw):
    """Skeleton of the source at a 1024 px long side, like the official H3 Fun ControlNet template;
    the ControlNet resizes it to the output size. Extracting on the 480p frames loses hand and face points."""
    hires = g.add("ResizeImageMaskNode", "Resize for pose (long side 1024)", input=raw,
                  resize_type="scale longer dimension", **{"resize_type.longer_size": 1024}, scale_method="lanczos")
    boxes, _ = person_boxes(g, hires)
    return pose_video(g, hires, boxes)


def load_ref_image(g, image, title="Reference image"):
    return g.add("LoadImage", title, image=image)


def person_boxes(g, image, max_det=1):
    det = g.add("UNETLoader", "RT-DETR person detector", unet_name=MODELS["rtdetr"], weight_dtype="default")
    return g.add("RTDETR_detect", image=g.out(image), model=g.out(det), threshold=0.5,
                 class_name="person", max_detections=max_det), det


def pose_video(g, frames, boxes):
    ck = g.add("CheckpointLoaderSimple", "SDPose", ckpt_name=MODELS["sdpose"])
    kp = g.add("SDPoseKeypointExtractor", model=g.out(ck), vae=g.out(ck, 2), image=g.out(frames),
               batch_size=16, bboxes=g.out(boxes))
    return g.add("SDPoseDrawKeypoints", "Pose skeleton", keypoints=g.out(kp), draw_body=True, draw_hands=True,
                 draw_face=True, draw_feet=True, stick_width=4, face_point_size=2, score_threshold=0.5,
                 draw_head=True)


def sam3_mask(g, frames, text, grow, threshold=0.4, invert=False):
    ck = g.add("CheckpointLoaderSimple", "SAM3.1", ckpt_name=MODELS["sam3"])
    cond = g.add("CLIPTextEncode", f"SAM3 prompt: {text}", clip=g.out(ck, 1), text=text)
    det = g.add("SAM3_Detect", model=g.out(ck), image=g.out(frames), conditioning=g.out(cond),
                threshold=threshold, refine_iterations=2, individual_masks=False)
    m = g.out(det)
    if grow:
        m = g.out(g.add("GrowMask", f"Grow mask {grow}px", mask=m, expand=grow, tapered_corners=True))
    if invert:
        m = g.out(g.add("InvertMask", "Invert (regenerate everything except the person)", mask=m))
    return m


def h3_models(g, turbo=("Turbo 4-step LoRA", "lora"), extra_loras=(), style=(0.0, 0.0)):
    """ref2va DiT + turbo LoRA (+ task LoRAs, optional look LoRAs), text encoder, video and audio VAEs."""
    unet = g.add("UnetLoaderGGUF", "DiT ref2va Q4_0", unet_name=MODELS["unet"])
    model = g.add("LoraLoaderModelOnly", turbo[0], model=g.out(unet), lora_name=MODELS[turbo[1]], strength_model=1.0)
    for title, name in extra_loras:
        model = g.add("LoraLoaderModelOnly", title, model=g.out(model), lora_name=name, strength_model=1.0)
    # Optional look LoRAs; strength 0 skips them entirely. Author-suggested
    # ranges: vertical social-video look 0.4-0.8, handheld shake ~1.2-1.7.
    for title, name, strength in (("Style: vertical social-video look (0.4-0.8)", MODELS["style_social"], style[0]),
                                  ("Style: handheld camera shake (1.2-1.7)", MODELS["style_handheld"], style[1])):
        model = g.add("LoraLoaderModelOnly", title, model=g.out(model), lora_name=name, strength_model=strength)
    clip = g.add("CLIPLoaderGGUF", "Text encoder (50-layer Qwen3-VL)", clip_name=MODELS["clip"], type="minimax")
    vae = g.add("VAELoader", "Video VAE", vae_name=MODELS["vae"])
    avae = g.add("VAELoader", "Audio VAE", vae_name=MODELS["audio_vae"])
    return model, clip, vae, avae


def h3_sample(g, model, positive, latent, seed, steps=4, sampler="res_multistep", scheduler="simple"):
    """Free RAM/VRAM, then sample. Returns the SamplerCustomAdvanced node."""
    free = g.add("H3FreeMemory", "Free RAM/VRAM before sampling", model=g.out(model), positive=positive)
    model, positive = free, g.out(free, 1)
    sigmas = g.add("BasicScheduler", model=g.out(model), scheduler=scheduler, steps=steps, denoise=1.0)
    guider = g.add("BasicGuider", model=g.out(model), conditioning=positive)
    return g.add("SamplerCustomAdvanced", noise=g.out(g.add("RandomNoise", noise_seed=seed)), guider=g.out(guider),
                 sampler=g.out(g.add("KSamplerSelect", sampler_name=sampler)), sigmas=g.out(sigmas), latent_image=latent)


def save_video(g, images, audio, prefix, h3_encode=True):
    """h3_encode: the H3 output encode (custom_nodes/h3_tools/video_formats/h3-x264.json).
    Otherwise a clean H.264 for intermediate shots that later steps read back."""
    fmt = dict(format="video/h3-x264.json", crf=23) if h3_encode else dict(format="video/h264-mp4", pix_fmt="yuv420p", crf=17)
    return g.add("VHS_VideoCombine", "Save video (h3-x264)" if h3_encode else "Save shot (clean H.264)",
                 images=images, audio=audio, frame_rate=24, loop_count=0, filename_prefix=prefix,
                 pingpong=False, save_output=True, save_metadata=True, trim_to_audio=False, **fmt)


def segment_guide(g, segment, positive, latent, vae):
    return g.out(g.add("H3SegmentGuide", "Pin previous segment's ending", positive=positive, latent=latent,
                       vae=g.out(vae), previous_tail=g.out(segment, 6), continues=g.out(segment, 5)))


def save_segment(g, segment, images, audio):
    """Drop the overlap, save this segment (clean, read back by the next one), and write the full video so far."""
    out = g.out(g.add("ImageFromBatch", "Drop the overlap", image=images, batch_index=g.out(segment, 3), length=4096))
    audio = g.out(g.add("TrimAudioDuration", "Drop the overlap (audio)", audio=audio, start_index=g.out(segment, 4),
                        duration=60.0))
    save_video(g, out, audio, g.out(segment, 9), h3_encode=False)
    full = g.add("H3ConcatClips", "Join with earlier segments", episode=g.out(segment, 8), folder="segments",
                 images=out, audio=audio, take=g.out(segment, 7))
    save_video(g, g.out(full), g.out(full, 1), g.out(segment, 10))


def backbone(g, *, prompt, width, height, length, ref_images, control_video=None, mask=None,
             source_video=None, guide_first_frame=None, cn_strength=1.0, seed=42, steps=4,
             audio=None, prefix="video/h3", style=(0.0, 0.0), segment=None):
    lora, clip, vae, avae = h3_models(g, style=style)
    patch = g.add("ModelPatchLoader", "Fun ControlNet Union 2.0", name=MODELS["controlnet"])

    cn = dict(model=g.out(lora), model_patch=g.out(patch), vae=g.out(vae), strength=cn_strength,
              start_percent=0.0, end_percent=1.0)
    if control_video is not None:
        cn["control_video"] = g.out(control_video)
    if mask is not None:
        cn["mask"] = mask
        cn["source_video"] = g.out(source_video)
    model = g.add("MiniMaxH3FunControlNetApply", "Apply ControlNet", **cn)

    r2v = dict(clip=g.out(clip), vae=g.out(vae), audio_vae=g.out(avae), prompt=prompt, width=width,
               height=height, length=length, ref_image_size="match")
    for i, img in enumerate(ref_images):
        r2v[f"ref_images.ref_image_{i}"] = g.out(img)
    cond = g.add("MiniMaxH3ReferenceToVideo", "Reference to Video", **r2v)
    positive, latent = g.out(cond, 0), g.out(cond, 1)
    if segment:
        # Later segments start from the previous segment's last frames, so the regenerated region stays continuous.
        positive = segment_guide(g, segment, positive, latent, vae)
    if guide_first_frame is not None:
        positive = g.out(g.add("MiniMaxH3AddGuide", "Pin first frame to reference", positive=positive,
                               latent=latent, frame_idx=0, vae=g.out(vae), image=g.out(guide_first_frame)))

    sample = h3_sample(g, model, positive, latent, seed, steps)
    frames = g.add("VAEDecode", samples=g.out(sample), vae=g.out(vae))
    out = frames
    if mask is not None:
        # The ControlNet mask only guides H3: around a shirt mask it still redrew faces (10-28: a different,
        # younger-looking face in the twin-tails test). Paste the result back onto the source through a
        # softened mask so everything outside it stays the original, frame for frame.
        # Grow before blurring so the soft edge falls inside regenerated pixels; blurring the raw mask
        # mixed a strip of the old background around the person (10-28 background swap: a pale halo).
        grown = g.add("GrowMask", "Grow paste mask 8px", mask=mask, expand=8, tapered_corners=True)
        soft = g.add("ImageBlur", "Soften mask edge", image=g.out(g.add("MaskToImage", mask=g.out(grown))),
                     blur_radius=8, sigma=4.0)
        soft = g.add("ImageToMask", image=g.out(soft), channel="red")
        out = g.add("ImageCompositeMasked", "Paste onto source (outside the mask stays original)",
                    destination=g.out(source_video), source=g.out(out), x=0, y=0, resize_source=False, mask=g.out(soft))
    if segment:
        save_segment(g, segment, g.out(out), audio)
        return frames
    gen_audio = g.add("VAEDecodeAudio", samples=g.out(sample), vae=g.out(avae))
    save_video(g, g.out(out), audio if audio is not None else g.out(gen_audio), prefix)
    return frames


# ---------------------------------------------------------------- workflows

def motion_transfer(length=124, ref="example_man_in_street.png",
                    video="dancer_field_pose.mp4", anchor="feet", seed=42,
                    prompt=("The person in <Picture 1> performs the dance, following the pose sequence exactly. "
                            "Same person, same outfit, same place and lighting as <Picture 1>. "
                            "Static camera, natural motion, realistic.")):
    g = Graph()
    ref_img, width, height = fit_pixels(g, g.out(load_ref_image(g, ref)), VIDEO_MEGAPIXELS,
                                        "Scale reference to ~480p (output keeps its aspect)")
    drive, audio, _, _, _ = load_source_video(g, video, length, size=(width, height))
    drive_boxes, _ = person_boxes(g, drive)
    ref_boxes, _ = person_boxes(g, ref_img)
    pose = pose_video(g, drive, drive_boxes)
    aligned = g.add("H3PoseAlign", "Align skeleton to reference person", pose_images=g.out(pose),
                    drive_bboxes=g.out(drive_boxes), ref_bboxes=g.out(ref_boxes), anchor=anchor,
                    reference_frames=12, scale_mult=1.0)
    backbone(g, prompt=prompt, width=width, height=height, length=length, ref_images=[ref_img],
             control_video=aligned, guide_first_frame=ref_img, seed=seed, audio=audio,
             prefix="video/h3_motion")
    return g.nodes


def outfit_swap(task="outfit", video="dancer_field_pose.mp4",
                outfit="example_green_floral_dress.png", sam_text="dress", grow=12, seed=42,
                # Describe colour and pattern in words too: the reference image alone
                # only transfers "a dress" (10-28 test came out white instead of green).
                prompt=("The dancer now wears the sage-green wrap dress with small white floral print from <Picture 1>, "
                        "short puff sleeves and a waist tie. Same person, same face, same dance and same background. "
                        "Realistic cloth motion.")):
    g = Graph()
    src, audio, width, height, raw, seg = load_source_segment(g, video, task)
    pose = source_pose(g, raw)
    mask = sam3_mask(g, src, sam_text, grow)
    garment = load_ref_image(g, outfit, title="New outfit")
    backbone(g, prompt=prompt, width=width, height=height, length=g.out(seg, 2), ref_images=[garment],
             control_video=pose, mask=mask, source_video=src, seed=seed, audio=audio,
             segment=seg)
    return g.nodes


def head_swap(task="head", video="example_woman_by_tram.mp4",
              head="example_redhair_girl_portrait.png", sam_text="head, hair", box_padding=0.15, seed=42,
              prompt=("The woman has the face and hairstyle of the woman in <Picture 1>: wavy shoulder-length auburn red hair, "
                      "fair skin, light freckles. Same body, same clothes, same movement, same background and lighting. Realistic.")):
    g = Graph()
    src, audio, width, height, raw, seg = load_source_segment(g, video, task)
    pose = source_pose(g, raw)
    # A padded box instead of the hair silhouette, or H3 paints a hat into the old hair shape.
    mask = g.out(g.add("H3MaskBox", "Head mask to padded box", mask=sam3_mask(g, src, sam_text, 0), padding=box_padding))
    face = load_ref_image(g, head, title="New head")
    backbone(g, prompt=prompt, width=width, height=height, length=g.out(seg, 2), ref_images=[face],
             control_video=pose, mask=mask, source_video=src, seed=seed, audio=audio,
             segment=seg)
    return g.nodes


def background_swap(task="background", video="dancer_field_pose.mp4",
                    background="example_japanese_street_alley.png", sam_text="person", seed=42,
                    prompt=("The same dancer performs the same dance in the place shown in <Picture 1>. "
                            "Match the lighting and colors of <Picture 1> on the dancer's edges. "
                            "Static camera, realistic.")):
    g = Graph()
    src, audio, width, height, _, seg = load_source_segment(g, video, task)
    mask = sam3_mask(g, src, sam_text, grow=0, invert=True)
    bg = load_ref_image(g, background, title="New background")
    backbone(g, prompt=prompt, width=width, height=height, length=g.out(seg, 2), ref_images=[bg],
             mask=mask, source_video=src, seed=seed, audio=audio,
             segment=seg)
    return g.nodes


# Character Swap LoRA prompt, from akatz-ai's published workflow.
SWAP_PROMPT = """Replace the person in <Video 1> with the character shown in <Picture 1>.

subject_definitions:
<Subject 1> is the replacement character whose appearance comes from <Picture 1> and whose performance comes from the person being replaced in <Video 1>. Preserve the reference character's facial features, hairstyle, skin tone, body proportions, clothing, colors, and distinctive visual style. The reference image supplies appearance only, not the character's pose, expression, background, or framing.
<Subject 2> is the surrounding scene from <Video 1>, including its background, lighting, objects, and any people other than the person being replaced.
<Video 1> is the source video being edited and supplies the shot composition, camera movement, timing, and sequence of actions.

summary:
[video editing + reference generation] The target video is an edited version of <Video 1>. Replace the original person with <Subject 1>, transferring their complete visible performance to the reference character while preserving <Subject 2> and the source video's framing and timing.

retention_analysis:
<Subject 1> (throughout [Shot 1]): fully_preserved - maintain the character's referenced identity, clothing, proportions, and visual style consistently as the character performs the source person's movements.
<Subject 2> (throughout [Shot 1]): fully_preserved - retain the surrounding scene and its changes over time.
<Video 1>: partially_preserved - retain composition, camera motion, action timing, and duration; replace only the selected person's appearance.

detailed_description:
Preserve the source scene's visual treatment while retaining the replacement character's distinctive design. Adapt illumination, shading, and perspective to the source scene.

[Shot 1] Begin with the same composition and camera viewpoint as <Video 1>. <Subject 1> occupies the original person's position and follows their movement through the frame. Match the original performance moment by moment: body posture, gestures, head turns, gaze, blinking, facial expressions, and visible mouth movements.

Maintain the reference character's identity through every expression and viewing angle. Hair and clothing move naturally with the transferred performance. Preserve interactions with source-scene objects and the ordering of foreground and background occlusions.

Keep the source video's crop and shot scale. Show only the portions of the replacement character that belong within that framing; do not widen the shot to reproduce the full-body reference. Do not import the reference image's background, static pose, or handheld props. Preserve the source camera movement and action timing through the final frame.

overall_soundscape:
Retain the source clip's existing sound without adding new dialogue or sound effects.

non_diegetic_music:
Retain existing source music, if present; add no new music."""


def character_swap(task="charswap", video="example_woman_by_tram.mp4", character="example_freckled_curly_girl.png", seed=42,
                   prompt=SWAP_PROMPT):
    """Whole-person replacement with akatz-ai's Character Swap LoRA: the source clip goes in as <Video 1>
    (with its sound), the character as <Picture 1>. No mask or skeleton; the source soundtrack is kept."""
    g = Graph()
    src, audio, width, height, _, seg = load_source_segment(g, video, task)
    model, clip, vae, avae = h3_models(g, turbo=("FL2V Turbo 8-step LoRA", "lora_fl2v_turbo8"),
                                       extra_loras=[("Character Swap LoRA v1.5", MODELS["character_swap"])])
    model = g.add("MiniMaxH3SigmaShift", model=g.out(model), shift_video=12.0, shift_audio=3.0)
    cond = g.add("MiniMaxH3ReferenceToVideo", "Reference to Video", clip=g.out(clip), vae=g.out(vae),
                 audio_vae=g.out(avae), prompt=prompt, width=width, height=height, length=g.out(seg, 2), ref_image_size="match",
                 **{"ref_images.ref_image_0": g.out(load_ref_image(g, character, title="New character")),
                    "ref_videos.ref_video_0": g.out(src), "ref_video_audios.ref_video_audio_0": audio})
    positive = segment_guide(g, seg, g.out(cond, 0), g.out(cond, 1), vae)
    sample = h3_sample(g, model, positive, g.out(cond, 1), seed, steps=8, sampler="er_sde")
    frames = g.add("VAEDecode", samples=g.out(sample), vae=g.out(vae))
    save_segment(g, seg, g.out(frames), audio)
    return g.nodes


# ---------------------------------------------------------------- short drama
# Shots are 5 s clips chained by pinning the previous shot's last DRAMA_OVERLAP frames (and the matching
# audio) at the start of the next one, then cutting that overlap off again. Shots are saved as clean
# H.264 in output/drama/ because the next shot reads them back; only the assembled episode gets the
# h3-x264 output encode.
DRAMA_OVERLAP = 22  # 17k+5 clip length accepted by MiniMaxH3AddGuide

# Official Ref2VA prompt layout (MiniMax H3 prompt guide). Speech goes inline as <d>[Language] line</d> with a speaker
# ID; text in double quotes means visible text, so quoted dialogue got burned in as captions (10-28 tests, even
# with "no subtitles"). overall_soundscape is ambience only.
DRAMA_PROMPT_1 = """subject_definitions:
<Subject 1> is the heroine shown in <Picture 1>. Keep her face, hair and outfit exactly as in <Picture 1>.

summary:
[reference generation] A vertical short-drama shot in a cosy cafe at dusk, cinematic and realistic.

retention_analysis:
<Subject 1> (throughout [Shot 1]): fully_preserved - identity, hairstyle and outfit from <Picture 1>.

detailed_description:
[Shot 1] Medium shot. <Subject 1> sits at a window table looking at her phone, then looks up, surprised. The camera pushes in to a close-up of her face, warm window light, shallow depth of field. <Subject 1> (S1), in a soft, trembling voice, says: <d>[Chinese] 你怎么会在这里？</d>

overall_soundscape:
Quiet cafe ambience with soft clinking cups and distant chatter.

non_diegetic_music:
None."""
DRAMA_PROMPT_N = """subject_definitions:
<Subject 1> is the heroine shown in <Picture 1>. Keep her face, hair and outfit exactly as in <Picture 1>.
<Audio 1> is a recording of <Subject 1> from the first shot.

summary:
[video continuation + keyframe completion] Continue the shot seamlessly from its first frames: same cafe, same lighting, same framing style.

retention_analysis:
<Subject 1> (throughout [Shot 1]): fully_preserved - identity, hairstyle and outfit from <Picture 1>.
<Audio 1>: reference - the target speaker follows <Audio 1>'s voice timbre without copying the original signal.

detailed_description:
[Shot 1] <Subject 1> stands up slowly, eyes fixed on someone off-screen. <Subject 1> (S1), with restrained emotion, says: <d>[Chinese] 三年了，你终于回来了。</d>

overall_soundscape:
Quiet cafe ambience; a chair scrapes softly as she stands.

non_diegetic_music:
A soft, sad piano note enters near the end."""


def drama_shot(next_shot=False, episode="ep01", prompt=DRAMA_PROMPT_1, characters=("example_redhair_girl_portrait.png",),
               voice=None, width=480, height=864, seed=42):
    """One shot of a short drama. next_shot: continue from the episode's latest shot (found automatically),
    using the first shot's sound as the voice reference."""
    g = Graph()
    model, clip, vae, avae = h3_models(g)
    refs = {f"ref_images.ref_image_{i}": g.out(load_ref_image(g, c, title=f"Character {i + 1}"))
            for i, c in enumerate(characters)}
    if voice:
        refs["ref_audios.ref_audio_0"] = g.out(g.add("LoadAudio", "Voice reference", audio=voice))
    length, prefix = 124, f"drama/{episode}_shot"
    if next_shot:
        p = g.add("H3EpisodeShot", "Previous shot (latest of the episode)", episode=episode, which="latest")
        prefix = g.out(p, 2)
        first = g.add("H3EpisodeShot", "First shot (voice reference)", episode=episode, which="first")
        refs["ref_audios.ref_audio_0"] = g.out(first, 1)
        size = g.add("GetImageSize", image=g.out(p))
        width, height, length = g.out(size, 0), g.out(size, 1), 124 + DRAMA_OVERLAP - 5
        tail = g.add("ImageFromBatch", "Previous shot: last frames", image=g.out(p), batch_index=-DRAMA_OVERLAP,
                     length=DRAMA_OVERLAP)
        tail_audio = g.add("TrimAudioDuration", "Previous shot: last audio", audio=g.out(p, 1),
                           start_index=-DRAMA_OVERLAP / 24, duration=DRAMA_OVERLAP / 24)
    cond = g.add("MiniMaxH3ReferenceToVideo", "Reference to Video", clip=g.out(clip), vae=g.out(vae),
                 audio_vae=g.out(avae), prompt=prompt, width=width, height=height, length=length,
                 ref_image_size="match", **refs)
    positive, latent = g.out(cond, 0), g.out(cond, 1)
    if next_shot:
        positive = g.out(g.add("MiniMaxH3AddGuide", "Pin previous shot's ending", positive=positive, latent=latent,
                               frame_idx=0, vae=g.out(vae), audio_vae=g.out(avae), image=g.out(tail),
                               audio=g.out(tail_audio)))
    sample = h3_sample(g, model, positive, latent, seed)
    frames = g.out(g.add("VAEDecode", samples=g.out(sample), vae=g.out(vae)))
    audio = g.out(g.add("VAEDecodeAudio", samples=g.out(sample), vae=g.out(avae)))
    if next_shot:
        frames = g.out(g.add("H3MatchOverlap", "Cut overlap + undo color drift", images=frames, guide=g.out(tail),
                             strength=1.0))
        audio = g.out(g.add("TrimAudioDuration", "Cut overlap audio", audio=audio, start_index=DRAMA_OVERLAP / 24,
                            duration=60.0))
    save_video(g, frames, audio, prefix, h3_encode=False)
    return g.nodes


def drama_assemble(episode="ep01"):
    """Join the shots of an episode and write it with the h3-x264 output encode."""
    g = Graph()
    clips = g.add("H3ConcatClips", "All shots of the episode", episode=episode)
    save_video(g, g.out(clips), g.out(clips, 1), f"video/h3_drama_{episode}")
    return g.nodes


# Cheap previews of the preprocessing only (no H3 sampling), for checking inputs.
def debug_pose(**kw):
    g = Graph()
    ref_img, width, height = fit_pixels(g, g.out(load_ref_image(g, kw.get("ref", "h3test/ballet_dancer_photography_minimalist_architecture.png"))),
                                        VIDEO_MEGAPIXELS, "Scale reference")
    drive, _, _, _, _ = load_source_video(g, kw.get("video", "dancer_field_pose.mp4"), kw.get("length", 124), size=(width, height))
    drive_boxes, _ = person_boxes(g, drive)
    ref_boxes, _ = person_boxes(g, ref_img)
    pose = pose_video(g, drive, drive_boxes)
    aligned = g.add("H3PoseAlign", pose_images=g.out(pose), drive_bboxes=g.out(drive_boxes),
                    ref_bboxes=g.out(ref_boxes), anchor=kw.get("anchor", "feet"), reference_frames=12, scale_mult=1.0)
    blend = g.add("ImageBlend", image1=g.out(ref_img), image2=g.out(aligned), blend_factor=0.6, blend_mode="screen")
    g.add("SaveImage", filename_prefix="debug/pose_overlay", images=g.out(blend))
    return g.nodes


def debug_mask(text="dress", grow=12, invert=False, **kw):
    g = Graph()
    src, _, _, _, _ = load_source_video(g, kw.get("video", "dancer_field_pose.mp4"), kw.get("length", 124))
    m = sam3_mask(g, src, text, grow, invert=invert)
    img = g.add("MaskToImage", mask=m)
    blend = g.add("ImageBlend", image1=g.out(src), image2=g.out(img), blend_factor=0.5, blend_mode="normal")
    g.add("SaveImage", filename_prefix=f"debug/mask_{text.replace(', ', '_')}", images=g.out(blend))
    return g.nodes


def qwen_edit(prompt, images, prefix, resolution=1024, seed=42, lora=None):
    """Qwen-Image 2.1 Turbo edit. images[0] is the picture being edited (<image1>), the rest are references
    (<image2>, ...). The output keeps image 1's aspect ratio at about resolution x resolution pixels."""
    g = Graph()
    unet = g.add("UNETLoader", "Qwen-Image 2.1 Turbo (int8)", unet_name=MODELS["qi_unet"], weight_dtype="default")
    if lora:
        unet = g.add("LoraLoaderModelOnly", lora[0], model=g.out(unet), lora_name=lora[1], strength_model=1.0)
    clip = g.add("CLIPLoader", "Qwen3-VL 8B text encoder (w4a8)", clip_name=MODELS["qi_clip"], type="qwen_image",
                 device="default")
    # --lowvram (needed for H3) keeps text encoders on the CPU: 10-28 a Qwen edit took 435 s that way,
    # ~5 min of it encoding.
    clip = g.add("SelectCLIPDevice", "Text encoder on GPU", clip=g.out(clip), device="gpu:0")
    clip = g.add("H3FreeMemoryForCLIP", "Free VRAM before encoding", clip=g.out(clip))
    vae = g.add("VAELoader", "Qwen-Image 2.1 VAE", vae_name=MODELS["qi_vae"])
    enc = dict(clip=g.out(clip), prompt=prompt, negative_prompt="", vae=g.out(vae), resolution=resolution)
    for i, (title, image) in enumerate(images):
        enc[f"images.image_{i + 1}"] = g.out(g.add("LoadImage", title, image=image))
    cond = g.add("TextEncodeQwenImage21", "Edit instruction", **enc)
    guider = g.add("CFGGuider", model=g.out(unet), positive=g.out(cond, 0), negative=g.out(cond, 1), cfg=1.0)
    sample = g.add("SamplerCustomAdvanced", noise=g.out(g.add("RandomNoise", noise_seed=seed)), guider=g.out(guider),
                   sampler=g.out(g.add("KSamplerSelect", sampler_name="euler")),
                   sigmas=g.out(g.add("ManualSigmas", "Turbo 8-step schedule", sigmas=QI_SIGMAS)),
                   latent_image=g.out(cond, 2))
    out = g.add("VAEDecode", samples=g.out(sample), vae=g.out(vae))
    g.add("SaveImage", filename_prefix=prefix, images=g.out(out))
    return g.nodes


def outfit_swap_qi():
    # Prompt template from the outfit LoRA's author.
    return qwen_edit("Dress the person in image 1 in the light-blue denim button-up shirt shown in image 2. "
                     "Keep their face, hair, hands, pose and the background exactly the same.",
                     [("Source image", "example_man_in_street.png"), ("New outfit", "example_denim_shirt.png")],
                     "image/qi_outfit", lora=("Outfit swap consistency LoRA (strength 1)", MODELS["qi_outfit_lora"]))


def head_swap_qi():
    return qwen_edit("Replace the face and hairstyle of the woman in <image1> with the face and short curly chestnut-brown hair "
                     "of the girl in <image2>, with her freckles. Keep the body, clothes, pose, background, lighting and "
                     "framing of <image1> exactly the same.",
                     [("Source image", "example_redhair_girl_portrait.png"), ("New head", "example_freckled_curly_girl.png")],
                     "image/qi_head")


def background_swap_qi():
    # "Put the person into <image2>" shrank him into the middle of the alley; ask for a background replacement instead.
    return qwen_edit("Replace the background of <image1> with the street from <image2>. Keep the man exactly as he is in "
                     "<image1>: same position, same size in the frame, same pose, face, clothes and shoes. Match the light "
                     "and colors of <image2> on him. Realistic photo.",
                     [("Source image", "example_man_in_street.png"), ("New background", "example_japanese_street_alley.png")],
                     "image/qi_background")


WORKFLOWS = {
    "motion_transfer": motion_transfer,
    "outfit_swap": outfit_swap,
    "head_swap": head_swap,
    "background_swap": background_swap,
    "outfit_swap_qi": outfit_swap_qi,
    "head_swap_qi": head_swap_qi,
    "background_swap_qi": background_swap_qi,
    "character_swap": character_swap,
    "drama_first_shot": drama_shot,
    "drama_next_shot": lambda: drama_shot(next_shot=True, prompt=DRAMA_PROMPT_N),
    "drama_assemble": drama_assemble,
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--print")
    args = ap.parse_args()
    if args.print:
        print(json.dumps({**WORKFLOWS, "debug_pose": debug_pose, "debug_mask": debug_mask}[args.print](), indent=1))
    else:
        out = HERE / "api"
        out.mkdir(exist_ok=True)
        for name, fn in WORKFLOWS.items():
            (out / f"{name}.api.json").write_text(json.dumps(fn(), indent=1, ensure_ascii=False))
            print("wrote", out / f"{name}.api.json")
