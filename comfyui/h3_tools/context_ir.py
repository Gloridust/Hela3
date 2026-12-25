"""Local stand-in for MiniMax's hosted H3-Context-IR, plus composite harmonisation.

H3ContextIRLocal: a local Qwen3-VL looks at the reference images and keyframes of
the source / driving video and writes the structured prompt H3 was trained on.
The VLM is loaded inside the node and released before returning, so it never
sits next to the 13 GB H3 text encoder under the 20 GB service memory cap.
Results are cached on disk by content hash (the service runs with --cache-none),
so re-running with a new seed does not re-run the VLM.

H3HarmonizeToSource: before pasting an inpainted H3 result back over the source
clip, match its tone and grain to the source using a band just outside the mask
(where generated and source pixels should agree), so the edited region does not
look pasted on.
"""
import hashlib
import json
import logging
import os
import re

import folder_paths
import torch
import torch.nn.functional as F

from .context_ir_prompts import MULTI_ROLES, SIX_SECTIONS, TASK_KEYS, TASKS, multi_char_assets, multi_edit_assets, system_prompt

CACHE_DIR = os.path.join(folder_paths.get_output_directory(), "h3_prompts")
DEFAULT_VLM = "qwen3vl_8b_w4a8.safetensors"
IR_VERSION = 8  # bump when prompt rules / post-processing change, so cached prompts are rewritten
PERFORMANCE_TASKS = {"multi_edit", "character_swap", "multi_character_swap", "scail_people"}  # source video is attached: framing + motion must come from it
NO_VIDEO_TASKS = {"head_swap", "outfit_swap", "background_swap", "motion_transfer", "reference_generation", "image_to_video"}


def _fit(img, max_side):
    """[1,H,W,C] -> same, longest side <= max_side, sides multiple of 32 (Qwen3-VL patches)."""
    _, h, w, _ = img.shape
    s = min(1.0, max_side / max(h, w))
    nh, nw = max(32, round(h * s / 32) * 32), max(32, round(w * s / 32) * 32)
    if (nh, nw) == (h, w):
        return img
    return F.interpolate(img.movedim(-1, 1), size=(nh, nw), mode="bilinear", antialias=True,
                         align_corners=False).movedim(1, -1).clamp(0, 1)


def _keyframes(frames, count):
    n = frames.shape[0]
    if n <= count:
        idx = list(range(n))
    else:
        idx = [round(i * (n - 1) / (count - 1)) for i in range(count)]
    return idx


def _digest(*parts):
    h = hashlib.sha256()
    for p in parts:
        if isinstance(p, torch.Tensor):
            t = p[..., :3] if p.dim() == 4 else p
            h.update(str(tuple(t.shape)).encode())
            h.update((t.float() * 255).round().to(torch.uint8).cpu().numpy().tobytes())
        else:
            h.update(json.dumps(p, ensure_ascii=False, default=str).encode())
    return h.hexdigest()[:20]


def _clean(text, task):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = text.replace("<think>", "").replace("</think>", "")
    text = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", text.strip())
    # quoted text is rendered as captions by H3
    text = text.replace('"', "").replace("“", "").replace("”", "")
    lines = []
    for line in text.splitlines():
        m = re.match(r"^\s*[#*\s]*(" + "|".join(SIX_SECTIONS) + r")\s*[*]*\s*(?::\s*[*]*\s*(.*)|\s*)$", line, flags=re.I)
        if m:  # normalise "**Summary:**" / "## summary" headers
            lines.append(f"{m.group(1).lower()}:")
            if (m.group(2) or "").strip():
                lines.append(m.group(2).strip())
        else:
            lines.append(line.rstrip())
    text = "\n".join(lines).strip()
    # "[video editing] + [reference generation]" -> official "[video editing + reference generation]"
    text = re.sub(r"\[([a-z ]+)\](?:\s*\+\s*\[([a-z ]+)\])+",
                  lambda m: "[" + " + ".join(re.findall(r"\[([a-z ]+)\]", m.group(0))) + "]", text)
    text = re.sub(r"(\[Shot 1\])\s*(?:At\s+)?(?:00:00(?:\.0+)?|0(?:\.0+)?\s*s)\s*[,:]?\s*", r"\1 ", text)
    text = re.sub(r"(\[[a-z +]+\])\s*\+\s*(?=[A-Z<])", r"\1 ", text)  # "[reference generation] + The ..."
    if task in NO_VIDEO_TASKS:
        # the source video is only shown to the VLM (it reaches H3 through ControlNet), so H3 has no <Video N>
        text = re.sub(r"\s*The target video is an edited version of <Video \d+>\.?", "", text)
        text = re.sub(r"\[(?:video editing|video continuation)(?: \+ )?", "[", text)
        text = text.replace("[]", "[reference generation]").replace("[ + ", "[").replace(" + ]", "]")
        text = re.sub(r"<Video \d+>", "the source footage", text)
        text = re.sub(r"<Audio \d+>", "the original sound", text)
    text = re.sub(r"(?<![<\w])(Picture|Video|Audio|Subject) (\d+)(?!\w|>)", r"<\1 \2>", text)  # bare "Picture 1" -> <Picture 1>
    text = re.sub(r"(?im)\b(Audio|overall_soundscape):[ \t]*\n?[ \t]*(?:None|N/?A)\.?[ \t]*$",
                  r"\1: Quiet natural ambient sound of the location.", text)
    if task == "image_to_video":  # FL2VA has no label for the last frame
        text = text.replace("<Picture 2>", "the final frame")
    if task != "image_to_video":
        missing = [s for s in SIX_SECTIONS if not re.search(rf"^{s}:", text, flags=re.M)]
        if missing:
            logging.warning(f"[H3ContextIR] VLM output is missing sections {missing}; check the prompt preview.")
    return text


def _scene_from_frames(task, present):
    """Tasks whose environment must come from the shown keyframes (not from a reference picture)."""
    if task == "multi_edit":
        return "background" not in present
    return task in ("character_swap", "multi_character_swap", "scail_people", "head_swap", "outfit_swap", "reference_generation")


_DLG = re.compile(r"(?:<Subject \d+> \(S\d+\)[^<]{0,40}?says:\s*)?<d>.*?</d>", re.S)


def _restore_dialogue(text, instruction):
    """Put back any <d>...</d> dialogue line from the request that the VLM dropped or paraphrased."""
    lines = _DLG.findall(instruction or "")
    missing = [l for l in lines if re.search(r"<d>(.*?)</d>", l, re.S).group(1) not in text
               or "<d>" not in text]
    if not missing:
        return text
    tail = []
    for l in missing:
        tagged = l if l.lstrip().startswith("<Subject") else f"<Subject 1> (S1) says: {l}"
        core = re.sub(r"^\s*\[[^\]]*\]\s*", "", re.search(r"<d>(.*?)</d>", l, re.S).group(1)).strip().rstrip("。.!！?？")
        pat = r"[\"“”']?" + re.escape(core) + r"[。.!！?？]?[\"“”']?" if core else None
        if pat and re.search(pat, text):  # replace the bare line in place (keeps its timing), drop other copies
            text = re.sub(pat, lambda _m, _t=[tagged]: _t.pop() if _t else "", text)
        else:
            tail.append(tagged)
    if not tail:
        return text
    add = " ".join(tail)
    m = re.search(r"^overall_soundscape:", text, flags=re.M)
    if m:
        return text[:m.start()].rstrip() + " " + add + "\n\n" + text[m.start():]
    return text.rstrip() + " " + add


class H3ContextIRLocal:
    """Write the structured H3 prompt from the actual references, like the hosted Context-IR."""

    @classmethod
    def INPUT_TYPES(cls):
        vlms = [f for f in folder_paths.get_filename_list("text_encoders") if "qwen3vl" in f.lower() and "32b" not in f.lower()]
        return {
            "required": {
                "task": (TASK_KEYS, {"tooltip": "\n".join(f"{k}: {v['label']}" for k, v in TASKS.items())}),
                "instruction": ("STRING", {"multiline": True, "default": "",
                                           "tooltip": "你想要什么，一两句话即可（中英文都行）。台词、场景、镜头要求写在这里。"}),
                "vlm_name": (vlms or [DEFAULT_VLM], {"default": DEFAULT_VLM if DEFAULT_VLM in vlms else (vlms[0] if vlms else DEFAULT_VLM)}),
                "realism": ("BOOLEAN", {"default": True,
                                        "tooltip": "按真实手机实拍质感写，并在开头加 Realism People LoRA 的触发词 r34l1sm"}),
                "max_tokens": ("INT", {"default": 1400, "min": 256, "max": 4096, "step": 64}),
                "keyframes": ("INT", {"default": 6, "min": 1, "max": 12,
                                      "tooltip": "从原视频/驱动视频里均匀取多少帧给 VLM 看"}),
            },
            "optional": {
                "ref_image_1": ("IMAGE",),
                "ref_image_2": ("IMAGE",),
                "ref_image_3": ("IMAGE",),
                "source_video": ("IMAGE", {"tooltip": "原视频 / 驱动视频的帧（24 fps）"}),
                "length": ("INT", {"forceInput": True, "tooltip": "目标视频帧数（24 fps），用来算时长"}),
                "override_prompt": ("STRING", {"multiline": True, "default": "",
                                               "tooltip": "不为空时直接用这里的提示词，跳过 VLM（可把预览里的结果复制过来手改）"}),
            },
        }

    RETURN_TYPES = ("STRING", "FLOAT")
    RETURN_NAMES = ("prompt", "swap_lora_strength")
    OUTPUT_TOOLTIPS = ("结构化提示词", "multi_edit 时：给了新人物图 = 1.0，否则 0.0（接 Character Swap LoRA 的强度）；其它任务恒为 1.0")
    FUNCTION = "write"
    CATEGORY = "h3_tools"
    OUTPUT_NODE = True

    def write(self, task, instruction, vlm_name, realism, max_tokens, keyframes,
              ref_image_1=None, ref_image_2=None, ref_image_3=None, source_video=None, length=None,
              override_prompt=""):
        slots = (ref_image_1, ref_image_2, ref_image_3)
        present = [role for role, r in zip(MULTI_ROLES, slots) if r is not None]
        if task in ("multi_character_swap", "scail_people"):  # slot k = the (k+1)-th person from the left in the source video
            present = [k for k, r in enumerate(slots) if r is not None]
        swap = (1.0 if "person" in present else 0.0) if task == "multi_edit" else 1.0
        if override_prompt and override_prompt.strip():
            text = override_prompt.strip()
            return {"ui": {"text": [text]}, "result": (text, swap)}

        refs = [r[:1] for r in slots if r is not None]
        frames = None
        times = []
        if source_video is not None:
            idx = _keyframes(source_video, keyframes)
            frames = [source_video[i:i + 1] for i in idx]
            times = [i / 24.0 for i in idx]
        seconds = (length / 24.0) if length else (source_video.shape[0] / 24.0 if source_video is not None else 5.0)

        sysmsg = system_prompt(task, realism, present)
        key = _digest(IR_VERSION, task, instruction, vlm_name, realism, max_tokens, keyframes, round(seconds, 2), sysmsg,
                      *refs, *(frames or []))
        os.makedirs(CACHE_DIR, exist_ok=True)
        cache = os.path.join(CACHE_DIR, f"{task}_{key}.txt")
        if os.path.exists(cache):
            with open(cache, encoding="utf-8") as fh:
                text = fh.read()
            logging.info(f"[H3ContextIR] reused cached prompt {cache}")
            return {"ui": {"text": [text]}, "result": (text, swap)}

        images, desc = [], []
        roles = present if task == "multi_edit" else ["person"] * len(refs) if task in ("multi_character_swap", "scail_people") else ["ref"] * len(refs)
        for i, (r, role) in enumerate(zip(refs, roles)):
            images.append(_fit(r, 768))
            use = {"background": "use only the place/environment",
                   "outfit": "use only the garment; ignore any person, pose and background in it",
                   "person": "use only the person (identity, hair, body, clothing); ignore its background",
                   }.get(role, "use only the place/environment" if task == "background_swap" else
                         ("the exact last frame of the video" if i == 1 else "the exact first frame of the video") if task == "image_to_video" else
                         "use the person and the place" if task in ("motion_transfer", "motion_transfer_ref") else
                         "use only the person/clothing it shows; ignore its background")
            desc.append(f"Image {len(images)} = <Picture {i + 1}> ({use}).")
        if frames and task != "scail_people":  # 11-25: shown the keyframes, the 8B VLM described the original people
            first = len(images) + 1
            for f in frames:
                images.append(_fit(f, 640))
            desc.append(f"Images {first}-{len(images)} = keyframes of the source/driving footage at "
                        + ", ".join(f"{t:.1f}s" for t in times) + " (for you to read; see the task for whether that video is attached).")
        assets = (multi_edit_assets(present) if task == "multi_edit" else
                  multi_char_assets(present) if task == "multi_character_swap" else
                  "none (you only write a text prompt; the video model sees the pictures separately)" if task == "scail_people" else
                  TASKS[task]["assets"])
        user = (f"Attached assets for the video model: {assets}\n"
                f"Images shown to you: {' '.join(desc) if desc else 'none'}\n"
                f"Target duration: {seconds:.1f} seconds.\n"
                f"User request: {instruction.strip() or '(no extra request; do the task faithfully)'}\n\n"
                f"Now write the prompt.")

        import comfy.model_management as mm
        import comfy.sd
        from . import _unload_all
        _unload_all()
        path = folder_paths.get_full_path_or_raise("text_encoders", vlm_name)
        # Build it on the GPU directly: under --lowvram ComfyUI puts text encoders on the CPU, and
        # re-targeting the patcher afterwards leaves generation running on the CPU copy (~1 token/s).
        clip = comfy.sd.load_clip(ckpt_paths=[path], embedding_directory=folder_paths.get_folder_paths("embeddings"),
                                  clip_type=comfy.sd.CLIPType.STABLE_DIFFUSION,
                                  model_options={"load_device": mm.get_torch_device(),
                                                 "offload_device": mm.text_encoder_offload_device()})
        try:
            if frames and task in PERFORMANCE_TASKS:
                # Read shot scale and motion from the keyframes alone, with no reference picture in view.
                # 11-25: a waist-up selfie as <Picture 1> made the 8B VLM call a full-body dance video a
                # "medium close-up" with no movement at all, and H3 followed the prompt: the dancer was
                # pushed up to the camera and the dance disappeared out of frame.
                if task in ("multi_character_swap", "scail_people"):
                    perf_q = ("These are keyframes of one video, at " + ", ".join(f"{t:.1f}s" for t in times) + ". "
                              "Several people are in it. Number them 1, 2, 3... from left to right as they stand in the "
                              "first keyframe. Answer in plain sentences:\n"
                              "1. PEOPLE: for each person, by number: where they stand (left / middle / right, front or "
                              "back), how much of the body is visible and how much of the frame height they fill"
                              + (". Nothing about their face, hair or clothes.\n" if task == "scail_people" else
                                 ", and the main colour of their top and bottom (only so they can be told apart; nothing "
                                 "about face or hair).\n")
                              + "2. MOVEMENT: what each person does, by number, in time order with the times: steps, dance "
                              "moves, arm and hand gestures, turns, changes of place, crossing or overlapping each other.\n"
                              "3. CAMERA: static, handheld, panning, zooming, or moving closer/farther.")
                    perf_words, perf_len = 260, 480
                else:
                    perf_q = ("These are keyframes of one video, at " + ", ".join(f"{t:.1f}s" for t in times) + ". "
                              "Do not describe the person's face, hair, skin or clothes. Answer in plain sentences:\n"
                              "1. SHOT SCALE: how much of the person's body is visible (head to feet / from the knees up / "
                              "from the waist up / head and shoulders), how much of the frame height the person fills, "
                              "and where they stand in the frame.\n"
                              "2. MOVEMENT: what the person does, in time order with the times: steps, dance moves, "
                              "arm and hand gestures, turns, moving toward or away from the camera.\n"
                              "3. CAMERA: static, handheld, panning, zooming, or moving closer/farther.")
                    perf_words, perf_len = 170, 320
                ptoks = clip.tokenize(perf_q, images=[_fit(f, 640) for f in frames],
                                      system_prompt="You are a precise visual describer of camera framing and body movement. "
                                                    f"Output plain sentences only, under {perf_words} words.")
                perf = clip.decode(clip.generate(ptoks, do_sample=False, max_length=perf_len, temperature=1.0, top_k=1,
                                                 top_p=1.0, min_p=0.0, repetition_penalty=1.05, seed=0, mtp=False)).strip()
                perf = re.sub(r"<think>.*?</think>", "", perf, flags=re.S).replace('"', "").strip()
                logging.info(f"[H3ContextIR] performance from keyframes: {perf[:500]}")
                who = ("each person's position and size in frame (person N = the N-th from the left, the same numbering "
                       "as the pictures), every movement of each person with its timing" if task in ("multi_character_swap", "scail_people")
                       else "the performer's position and size in frame, every movement with its timing")
                user = user.replace("\n\nNow write the prompt.",
                                    f"\nPERFORMANCE (read from the keyframes of the source video alone): {perf}\n"
                                    f"Use these notes for the shot scale, {who}, and the camera. The framing of the reference "
                                    f"pictures is irrelevant: a close-up portrait as a reference does NOT make this a close-up; "
                                    f"keep the source video's shot scale exactly, so the whole movement stays visible."
                                    f"\n\nNow write the prompt.")
            scene = ""
            if frames and _scene_from_frames(task, present):
                # Read the setting from the keyframes alone, with no reference picture in view, so the
                # 8B VLM cannot borrow a reference photo's background (seen in tests: hedge/diner leaks).
                stoks = clip.tokenize("Describe only the setting of these video frames in 2-3 sentences: the place, "
                                      "background objects, light (direction, colour, time of day) and framing. "
                                      "Do not describe any person.",
                                      images=[_fit(f, 640) for f in frames],
                                      system_prompt="You are a precise visual describer. Output plain sentences only.")
                scene = clip.decode(clip.generate(stoks, do_sample=False, max_length=160, temperature=1.0, top_k=1,
                                                  top_p=1.0, min_p=0.0, repetition_penalty=1.05, seed=0, mtp=False)).strip()
                scene = re.sub(r"<think>.*?</think>", "", scene, flags=re.S).replace('"', "").strip()
                logging.info(f"[H3ContextIR] scene from keyframes: {scene[:200]}")
                user = user.replace("\n\nNow write the prompt.",
                                    f"\nSCENE (read from the keyframes; use this, and only this, for the environment, light "
                                    f"and soundscape): {scene}\n\nNow write the prompt.")
            tokens = clip.tokenize(user, images=images, system_prompt=sysmsg)
            ids = clip.generate(tokens, do_sample=True, max_length=max_tokens, temperature=0.3, top_k=40,
                                top_p=0.9, min_p=0.0, repetition_penalty=1.05, seed=0, mtp=False)
            raw = clip.decode(ids)
        finally:
            del clip
            _unload_all()

        if task == "scail_people":
            text = re.sub(r"<think>.*?</think>", "", raw, flags=re.S).replace("<think>", "").replace("</think>", "")
            text = re.sub(r"<(?:Picture|Subject|Video) \d+>", "", text).replace('"', "").replace("“", "").replace("”", "")
            text = " ".join(text.split())
        else:
            text = _clean(raw, task)
            text = _restore_dialogue(text, instruction)
        if realism and task != "scail_people" and not text.startswith("r34l1sm"):
            text = "r34l1sm, " + text
        with open(cache, "w", encoding="utf-8") as fh:
            fh.write(text)
        logging.info(f"[H3ContextIR] wrote {cache} ({len(text.split())} words)")
        return {"ui": {"text": [text]}, "result": (text, swap)}


def _dilate(m, r):
    # square window = two 1-D passes; identical result, ~80x faster at r=128 on CPU
    m = F.max_pool2d(m, kernel_size=(2 * r + 1, 1), stride=1, padding=(r, 0))
    return F.max_pool2d(m, kernel_size=(1, 2 * r + 1), stride=1, padding=(0, r))


def _blur(x, r):
    k = 2 * r + 1
    return F.avg_pool2d(F.pad(x, (r, r, r, r), mode="reflect"), kernel_size=k, stride=1)


class H3HarmonizeToSource:
    """Match an inpainted H3 result's tone and grain to the source before compositing."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "generated": ("IMAGE",), "source": ("IMAGE",), "mask": ("MASK",),
            "band": ("INT", {"default": 24, "min": 4, "max": 128, "tooltip": "遮罩外参考带宽（像素）"}),
            "tone": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "色调/亮度对齐强度"}),
            "grain": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05, "tooltip": "补噪点强度（1 = 与原视频一致）"}),
            "smooth": ("FLOAT", {"default": 0.85, "min": 0.0, "max": 0.99, "step": 0.01, "tooltip": "逐帧校正的时间平滑，防闪"}),
        }}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "harmonize"
    CATEGORY = "h3_tools"

    def harmonize(self, generated, source, mask, band, tone, grain, smooth):
        n = min(generated.shape[0], source.shape[0])
        gen = generated[:n].float()
        src = source[:n].float()
        if src.shape[1:3] != gen.shape[1:3]:
            src = F.interpolate(src.movedim(-1, 1), size=gen.shape[1:3], mode="bilinear", align_corners=False).movedim(1, -1)
        m = mask.float()
        if m.dim() == 2:
            m = m[None]
        if m.shape[0] < n:
            m = torch.cat([m, m[-1:].expand(n - m.shape[0], -1, -1)])
        m = m[:n, None]
        if m.shape[-2:] != gen.shape[1:3]:
            m = F.interpolate(m, size=gen.shape[1:3], mode="bilinear", align_corners=False)
        inside = (m > 0.02).float()
        ring = (_dilate(inside, band) - inside).clamp(0, 1)  # just outside the edit: should match the source

        g = gen.movedim(-1, 1)
        s = src.movedim(-1, 1)
        g_lp, s_lp = _blur(g, 2), _blur(s, 2)  # tone stats on low-pass images so sensor noise does not skew contrast
        out = []
        prev_mu = prev_sd = prev_noise = None
        src_hf_all = s - s_lp
        for i in range(n):
            w = ring[i]
            cnt = w.sum()
            gi = g[i]
            if cnt < 64:
                out.append(gi)
                continue
            mu_g = (g_lp[i] * w).sum((1, 2)) / cnt
            mu_s = (s_lp[i] * w).sum((1, 2)) / cnt
            sd_g = (((g_lp[i] - mu_g[:, None, None]) ** 2 * w).sum((1, 2)) / cnt).sqrt().clamp_min(1e-4)
            sd_s = (((s_lp[i] - mu_s[:, None, None]) ** 2 * w).sum((1, 2)) / cnt).sqrt().clamp_min(1e-4)
            d_mu, r_sd = mu_s - mu_g, (sd_s / sd_g).clamp(0.8, 1.25)
            if prev_mu is not None:
                d_mu = smooth * prev_mu + (1 - smooth) * d_mu
                r_sd = smooth * prev_sd + (1 - smooth) * r_sd
            r = 1 + (r_sd - 1) * tone
            c = (gi - mu_g[:, None, None]) * r[:, None, None] + mu_g[:, None, None] + d_mu[:, None, None] * tone
            # grain gap measured after the tone correction, on luma
            c_hf = (c - _blur(c[None], 2)[0]).mean(0)
            s_hf = src_hf_all[i].mean(0)
            hf_c = ((c_hf ** 2 * w[0]).sum() / cnt).sqrt()
            hf_s = ((s_hf ** 2 * w[0]).sum() / cnt).sqrt()
            noise = (hf_s ** 2 - hf_c ** 2).clamp_min(0).sqrt() / 0.98  # high-pass keeps ~96% of white-noise variance
            if prev_noise is not None:
                noise = smooth * prev_noise + (1 - smooth) * noise
            prev_mu, prev_sd, prev_noise = d_mu, r_sd, noise
            if grain > 0 and noise > 0:
                gen_ = torch.Generator(device="cpu").manual_seed(1234 + i)
                luma = torch.randn((1,) + c.shape[1:], generator=gen_).to(c.device)
                c = c + luma * noise * grain
            out.append(c.clamp(0, 1))
        res = torch.stack(out).movedim(1, -1)
        if generated.shape[0] > n:
            res = torch.cat([res, generated[n:]])
        return (res,)


NODE_CLASS_MAPPINGS = {"H3ContextIRLocal": H3ContextIRLocal, "H3HarmonizeToSource": H3HarmonizeToSource}
NODE_DISPLAY_NAME_MAPPINGS = {"H3ContextIRLocal": "H3 Context-IR (local VLM prompt writer)",
                              "H3HarmonizeToSource": "H3 Harmonize To Source (tone + grain)"}
