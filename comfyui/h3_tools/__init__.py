"""Small local helpers for the MiniMax H3 short-video workflows.

H3PoseAlign: move/scale a rendered pose video so the driving dancer lines up with
the person in the reference image. Without it the first frame (reference image)
and the control skeleton disagree about where the person is and how big they
are, which is the main cause of melted bodies in motion transfer.
"""
import os

import folder_paths
import torch
import torch.nn.functional as F

# Extra VHS_VideoCombine formats (video/h3-x264: the H3 output encode). VHS registers
# this folder entry as an immutable empty tuple, so add_model_folder_path can't append to it.
_formats = folder_paths.folder_names_and_paths.get("VHS_video_formats", ((), set()))[0]
folder_paths.folder_names_and_paths["VHS_video_formats"] = (
    [*_formats, os.path.join(os.path.dirname(__file__), "video_formats")], {".json"})


def _frames(bboxes):
    # Normalise RTDETR_detect output to list[list[dict]].
    if isinstance(bboxes, dict):
        return [[bboxes]]
    if not isinstance(bboxes, list) or not bboxes:
        return [[]]
    if isinstance(bboxes[0], dict):
        return [bboxes]
    return bboxes


def _best(frame):
    if not frame:
        return None
    return max(frame, key=lambda d: d.get("score", 0) * d["width"] * d["height"])


def _anchor(box, anchor):
    x, y, w, h = box["x"], box["y"], box["width"], box["height"]
    cx = x + w / 2
    if anchor == "feet":
        return cx, y + h
    if anchor == "head":
        return cx, y
    return cx, y + h / 2


class H3PoseAlign:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "pose_images": ("IMAGE",),
            "drive_bboxes": ("BOUNDING_BOX", {"forceInput": True}),
            "ref_bboxes": ("BOUNDING_BOX", {"forceInput": True}),
            "anchor": (["auto", "feet", "center", "head"], {"default": "auto",
                       "tooltip": "auto: feet, or head when the dancer is cut off at the bottom of the frame; "
                                  "feet: full-body reference; head: reference cut off below the waist"}),
            "reference_frames": ("INT", {"default": 12, "min": 1, "max": 400,
                                 "tooltip": "Driving frames averaged to measure the dancer's size and position"}),
            "scale_mult": ("FLOAT", {"default": 1.0, "min": 0.25, "max": 4.0, "step": 0.01}),
        }}

    RETURN_TYPES = ("IMAGE", "FLOAT")
    RETURN_NAMES = ("aligned_pose", "scale")
    FUNCTION = "align"
    CATEGORY = "h3_tools"

    def align(self, pose_images, drive_bboxes, ref_bboxes, anchor, reference_frames, scale_mult):
        B, H, W, C = pose_images.shape
        ref = _best(_frames(ref_bboxes)[0])
        drive = [b for b in (_best(f) for f in _frames(drive_bboxes)[:reference_frames]) if b]
        if ref is None or not drive:
            print("[H3PoseAlign] no person box found; pose left unchanged")
            return (pose_images, 1.0)

        dh = sorted(b["height"] for b in drive)[len(drive) // 2]
        cut = sum(b["y"] + b["height"] >= 0.97 * H for b in drive) > len(drive) / 2  # dancer cut off at the bottom
        if anchor == "auto":
            anchor = "head" if cut else "feet"
            print(f"[H3PoseAlign] auto anchor -> {anchor}" + (" (driving video shows a partial body)" if cut else ""))
        da = [_anchor(b, anchor) for b in drive]
        dx = sorted(a[0] for a in da)[len(da) // 2]
        dy = sorted(a[1] for a in da)[len(da) // 2]
        rx, ry = _anchor(ref, anchor)
        if cut and ref["y"] + ref["height"] < 0.97 * H:
            # partial-body dancer vs full-body reference: the truncated height says nothing about body size;
            # use the narrowest typical width (arms closest to the body) instead
            dw = sorted(b["width"] for b in drive)[len(drive) // 4]
            s = ref["width"] / max(dw, 1.0) * scale_mult
            print("[H3PoseAlign] WARNING: the dance video shows a partial body but the reference is full-body; "
                  "for best results use a reference image framed like the dance video")
        else:
            s = ref["height"] / max(dh, 1.0) * scale_mult

        # Output pixel u samples input pixel (u - r) / s + d. affine_grid wants that
        # map in normalised [-1, 1] coords (align_corners=False); it is linear, so
        # fit it from the two end pixels.
        def norm_x(v): return (2 * v + 1) / W - 1
        def norm_y(v): return (2 * v + 1) / H - 1

        def lin(nfun, r, d, size):
            u0, u1 = 0.0, float(size - 1)
            i0 = nfun((u0 - r) / s + d); i1 = nfun((u1 - r) / s + d)
            o0 = nfun(u0); o1 = nfun(u1)
            a = (i1 - i0) / (o1 - o0)
            return a, i0 - a * o0
        ax, tx = lin(norm_x, rx, dx, W)
        ay, ty = lin(norm_y, ry, dy, H)
        theta = torch.tensor([[ax, 0, tx], [0, ay, ty]], dtype=torch.float32)

        out = []
        for i in range(0, B, 16):
            chunk = pose_images[i:i + 16].movedim(-1, 1).float()
            grid = F.affine_grid(theta.unsqueeze(0).expand(chunk.shape[0], 2, 3), chunk.shape, align_corners=False)
            out.append(F.grid_sample(chunk, grid.to(chunk.device), mode="bilinear",
                                     padding_mode="zeros", align_corners=False).movedim(1, -1))
        print(f"[H3PoseAlign] scale={s:.3f} drive_anchor=({dx:.0f},{dy:.0f}) ref_anchor=({rx:.0f},{ry:.0f})")
        return (torch.cat(out, 0).clamp(0, 1), float(s))


class H3FreeMemory:
    """Unload every model and collect garbage right before sampling.

    On a 12 GB / 30 GB machine the 11 GB text encoder, SDPose/SAM3 and the VAE
    are still resident when the sampler loads the DiT, which then OOMs. Their
    patchers sit in reference cycles, so dropping the last link is not enough:
    gc.collect() is what actually returns the RAM. Wire the model and the
    conditioning through this node so it runs after both are ready.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL",), "positive": ("CONDITIONING",)}}

    RETURN_TYPES = ("MODEL", "CONDITIONING")
    RETURN_NAMES = ("model", "positive")
    FUNCTION = "free"
    CATEGORY = "h3_tools"

    def free(self, model, positive):
        import comfy.model_management as mm
        # ComfyUI-GGUF (legacy lowvram) "releases the mmap" on first load by
        # round-tripping every offloaded layer through the GPU, which turns the
        # whole 10.6 GB DiT into anonymous RAM and OOMs a 30 GB box. Marking it
        # released keeps the weights as file-backed pages the kernel can reclaim.
        # Safe: quantized weights only get patches attached, others are replaced
        # (set_attr_param), so nothing writes into the read-only mapping.
        if hasattr(model, "mmap_released"):
            model.mmap_released = True
            model.named_modules_to_munmap = {}
        _unload_all()
        return (model, positive)


def _rss_gb():
    try:
        import psutil
        return psutil.Process().memory_info().rss / 2**30
    except Exception:
        return float("nan")


def _unload_all():
    import gc
    import comfy.model_management as mm
    mm.unload_all_models()
    gc.collect()
    mm.cleanup_models()
    mm.soft_empty_cache()
    # glibc keeps freed CPU tensors in its heap arenas; after SAM3 / SDPose / RT-DETR / text encoders are
    # unloaded that is several GB the 20 GiB service never gets back (OOM-killed head swap, 11-22).
    before = _rss_gb()
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass
    print(f"[H3FreeMemory] malloc_trim: process RSS {before:.1f} -> {_rss_gb():.1f} GB")
    try:
        import psutil
        print(f"[H3FreeMemory] RAM available {psutil.virtual_memory().available / 2**30:.1f} GB, "
              f"VRAM free {mm.get_free_memory() / 2**30:.1f} GB")
    except Exception:
        pass


class H3FreeMemoryForCLIP:
    """Unload every model before a text encoder pinned to the GPU loads.

    ComfyUI underestimates the size of quantized text encoders, so with models
    from a previous run still on the GPU (e.g. an H3 job) the Qwen-Image w4a8
    encoder OOMs instead of evicting them (10-28: first Qwen edit after H3).
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"clip": ("CLIP",)}}

    RETURN_TYPES = ("CLIP",)
    FUNCTION = "free"
    CATEGORY = "h3_tools"

    def free(self, clip):
        _unload_all()
        return (clip,)


class H3MaskBox:
    """Replace each frame's mask with its padded bounding box.

    Inpainting fills the exact silhouette it is given: swapping long hair for a
    short style through a "head, hair" mask makes H3 paint a hat into the left
    over hair shape (10-28 test, prompt "no hat" did not help). A box leaves room
    for the new hair and the background behind it.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"mask": ("MASK",),
                             "padding": ("FLOAT", {"default": 0.15, "min": 0.0, "max": 1.0, "step": 0.01,
                                                   "tooltip": "Extra margin on each side, as a fraction of the box size."})},
                "optional": {"stabilize": ("BOOLEAN", {"default": True,
                                                       "tooltip": "Same box size in every frame (the largest one), smoothed position, "
                                                                  "and frames with no detection reuse the nearest box. Stops the new "
                                                                  "hair from flickering back to the original hair."})}}

    RETURN_TYPES = ("MASK",)
    FUNCTION = "box"
    CATEGORY = "h3_tools"

    def box(self, mask, padding, stabilize=True):
        out = torch.zeros_like(mask)
        H, W = mask.shape[-2:]
        boxes = []
        for m in mask:
            ys, xs = torch.nonzero(m > 0.5, as_tuple=True)
            boxes.append(None if len(ys) == 0 else
                         (ys.min().item(), ys.max().item() + 1, xs.min().item(), xs.max().item() + 1))
        if stabilize and any(b is not None for b in boxes):
            valid = [i for i, b in enumerate(boxes) if b is not None]
            filled = [boxes[min(valid, key=lambda j: abs(j - i))] for i in range(len(boxes))]
            bh = max(b[1] - b[0] for b in filled)
            bw = max(b[3] - b[2] for b in filled)
            cy = [(b[0] + b[1]) / 2 for b in filled]
            cx = [(b[2] + b[3]) / 2 for b in filled]
            k = 3  # +-3 frames moving average on the centre
            sm = lambda c: [sum(c[max(0, i - k):i + k + 1]) / len(c[max(0, i - k):i + k + 1]) for i in range(len(c))]
            cy, cx = sm(cy), sm(cx)
            boxes = [(round(y - bh / 2), round(y + bh / 2), round(x - bw / 2), round(x + bw / 2)) for y, x in zip(cy, cx)]
        for i, b in enumerate(boxes):
            if b is None:
                continue
            y0, y1, x0, x1 = b
            py, px = round((y1 - y0) * padding), round((x1 - x0) * padding)
            out[i, max(0, y0 - py):min(H, y1 + py), max(0, x0 - px):min(W, x1 + px)] = 1.0
        return (out,)


VIDEO_EXTS = (".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v")


class H3MatchOverlap:
    """Drop the guide overlap from a continuation shot and undo its color drift.

    A continuation shot starts with the previous shot's tail pinned as a guide, so
    its first frames should reproduce that tail. Whatever per-channel mean/std
    difference remains there is drift (decode/re-encode, sampler); applying the
    same correction to the whole shot stops it compounding down the chain without
    flattening lighting changes the prompt asks for.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"images": ("IMAGE",), "guide": ("IMAGE",),
                             "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05})}}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "match"
    CATEGORY = "h3_tools"

    def match(self, images, guide, strength):
        n = min(guide.shape[0], images.shape[0] - 1)
        if n <= 0:  # first segment of a chain: nothing pinned, nothing to drop
            return (images,)
        gen, ref = images[:n], guide[-n:]
        dims = (0, 1, 2)
        g_mean, g_std = gen.mean(dims), gen.std(dims).clamp(min=1e-4)
        r_mean, r_std = ref.mean(dims), ref.std(dims)
        fixed = (images[n:] - g_mean) / g_std * r_std + r_mean
        return ((images[n:] + (fixed - images[n:]) * strength).clamp(0, 1),)


def _episode_shots(episode, folder="drama"):
    """Clips output/<folder>/<episode>_*, in name (= shot) order, preferring the copy with sound."""
    import folder_paths, os
    d = os.path.join(folder_paths.get_output_directory(), folder)
    names = sorted(f for f in os.listdir(d) if f.startswith(episode + "_") and f.lower().endswith(VIDEO_EXTS)) if os.path.isdir(d) else []
    # VideoCombine writes name.mp4 (silent) and name-audio.mp4; keep the one with sound.
    names = [f for f in names if "-audio." in f or "{}-audio.{}".format(*f.rsplit(".", 1)) not in names]
    return [(os.path.join(d, f), os.path.getmtime(os.path.join(d, f))) for f in names]


EPISODE_INPUT = ("STRING", {"default": "ep01", "tooltip": "Episode name; shots are output/drama/<episode>_shot_00001.mp4, ..."})


class H3EpisodeShot:
    """Load the latest (or first) shot of an episode, plus the save prefix for the next shot.

    "latest" lets the next-shot workflow be queued again and again without
    picking files: every run continues from whatever was generated last.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"episode": EPISODE_INPUT, "which": (["latest", "first"],)}}

    RETURN_TYPES = ("IMAGE", "AUDIO", "STRING")
    RETURN_NAMES = ("images", "audio", "save_prefix")
    FUNCTION = "load"
    CATEGORY = "h3_tools"

    @classmethod
    def IS_CHANGED(cls, episode, which):
        return str(_episode_shots(episode))

    def load(self, episode, which):
        shots = _episode_shots(episode)
        if not shots:
            raise ValueError(f"episode {episode!r} has no shots in output/drama yet; run the first-shot workflow first")
        images, audio, _ = _decode(shots[-1 if which == "latest" else 0][0], 100000)
        return (images, audio, f"drama/{episode}_shot")


class H3ConcatClips:
    """Join the shots of an episode in shot order, video and audio.

    With images/audio connected (segmented long videos), joins the first
    `take` saved clips plus those frames, so the result never depends on
    whether this run's own clip was written yet.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"episode": EPISODE_INPUT},
                "optional": {"folder": (["drama", "segments"],), "images": ("IMAGE",), "audio": ("AUDIO",),
                             "take": ("INT", {"default": -1, "min": -1, "max": 10000,
                                              "tooltip": "Saved clips to use; -1 = all."})}}

    RETURN_TYPES = ("IMAGE", "AUDIO", "INT")
    RETURN_NAMES = ("images", "audio", "shot_count")
    FUNCTION = "concat"
    CATEGORY = "h3_tools"

    @classmethod
    def IS_CHANGED(cls, episode, folder="drama", **kw):
        return str(_episode_shots(episode, folder))

    def concat(self, episode, folder="drama", images=None, audio=None, take=-1):
        shots = _episode_shots(episode, folder)
        if take >= 0:
            shots = shots[:take]
        parts = [_decode(path, 100000)[:2] for path, _ in shots]
        if images is not None:
            parts.append((images, audio))
        if not parts:
            raise ValueError(f"no clips in output/{folder} starting with {episode}_")
        sr = parts[0][1]["sample_rate"]
        waves = [p[1]["waveform"] if p[1]["sample_rate"] == sr else
                 _resample(p[1]["waveform"], p[1]["sample_rate"], sr) for p in parts]
        return (torch.cat([p[0] for p in parts]), {"waveform": torch.cat(waves, dim=-1), "sample_rate": sr}, len(parts))


def _resample(wave, src, dst):
    import comfy.audio
    return comfy.audio.resample(wave, src, dst)


# First segment 124 frames (5.2 s). Later ones are 107 frames whose first 5 are pinned to the previous
# segment's end: guide frames are extra sequence rows, and with the ControlNet loaded 124+22 already
# overflowed the 12 GB GPU (LoRA patches failing per block, 10-28). 107+5 stays below the first segment.
SEGMENT_FIRST, SEGMENT_NEXT, SEGMENT_OVERLAP = 124, 107, 5


def _snap(n):
    """Largest valid H3 clip length (17k+5) not above n."""
    return n - (n - 5) % 17 if n >= 5 else 0


class H3SourceSegment:
    """Next ~5 s segment of a long source video, for swap workflows that run once per segment.

    12 GB of VRAM fits ~5 s of H3 at 480p (10 s OOMs a 20 GB RAM budget). Each run
    looks at the segments already saved for this video + task, cuts the next part
    of the source (overlapping the previous one by a few frames), and hands over the
    previous segment's last frames so the generated region stays continuous.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"video": (H3LoadVideo.INPUT_TYPES()["required"]["video"][0], {"video_upload": True}),
                             "task": ("STRING", {"default": "outfit",
                                                 "tooltip": "Segments are saved as output/segments/<video>_<task>_seg_*. "
                                                            "Change it to start a new attempt on the same video."})}}

    RETURN_TYPES = ("IMAGE", "AUDIO", "INT", "INT", "FLOAT", "BOOLEAN", "IMAGE", "INT", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("images", "audio", "length", "overlap_frames", "overlap_seconds", "continues", "previous_tail",
                    "segments_before", "job", "segment_prefix", "video_prefix")
    FUNCTION = "load"
    CATEGORY = "h3_tools"

    @classmethod
    def IS_CHANGED(cls, video, task):
        import folder_paths, os
        return f"{os.path.getmtime(folder_paths.get_annotated_filepath(video))} {_episode_shots(cls._job(video, task), 'segments')}"

    @staticmethod
    def _job(video, task):
        import os
        return f"{os.path.splitext(os.path.basename(video))[0]}_{task}"

    def load(self, video, task):
        import json, subprocess
        import folder_paths
        path = folder_paths.get_annotated_filepath(video)
        duration = float(json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", path],
                                                    capture_output=True, check=True).stdout)["format"]["duration"])
        total = int(duration * 24)
        job = self._job(video, task)
        done = _episode_shots(job, "segments")
        k = len(done)
        if k == 0:
            start, overlap = 0, 0
        else:
            start, overlap = SEGMENT_FIRST + (k - 1) * (SEGMENT_NEXT - SEGMENT_OVERLAP) - SEGMENT_OVERLAP, SEGMENT_OVERLAP
        length = _snap(min(SEGMENT_NEXT if k else SEGMENT_FIRST, total - start))
        if length <= overlap:
            raise ValueError(f"all {k} segments of {video} ({duration:.1f} s) are done for task {task!r}; "
                             f"the full video is the newest output/video/{job}_*.mp4")
        images, audio, _ = _decode(path, length, start / 24)
        tail = _decode(done[-1][0], 100000)[0][-SEGMENT_OVERLAP:] if k else torch.zeros(1, 64, 64, 3)
        return (images, audio, length, overlap, overlap / 24, k > 0, tail, k, job,
                f"segments/{job}_seg", f"video/{job}")


# SCAIL-2 (Wan 2.1) is trained on 81-frame chunks that continue from the previous chunk's last 5 frames.
SCAIL_CHUNK, SCAIL_OVERLAP = 81, 5


class H3SCAILSegment:
    """Next 81-frame (3.4 s) chunk of the driving video for SCAIL-2, run once per chunk.

    Same bookkeeping as H3SourceSegment: chunks already saved as
    output/segments/<video>_<task>_seg_* decide where this run starts. Chunk k>0
    re-reads the 5 driving frames the previous chunk ended on, and previous_tail
    (that chunk's own last frames) is fed to WanSCAILToVideo.previous_frames so the
    person and background carry over. First chunk: previous_tail is empty (0 frames),
    which WanSCAILToVideo and H3MatchOverlap both treat as "no anchor".
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"video": (H3LoadVideo.INPUT_TYPES()["required"]["video"][0], {"video_upload": True}),
                             "task": ("STRING", {"default": "scail",
                                                 "tooltip": "Chunks are saved as output/segments/<video>_<task>_seg_*. "
                                                            "Change it (e.g. scail2) to start over on the same video."}),
                             "max_chunks": ("INT", {"default": 0, "min": 0, "max": 1000,
                                                    "tooltip": "Stop after this many chunks (0 = until the video ends)."})}}

    RETURN_TYPES = ("IMAGE", "AUDIO", "INT", "IMAGE", "FLOAT", "INT", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("images", "audio", "length", "previous_tail", "overlap_seconds",
                    "segments_before", "job", "segment_prefix", "video_prefix")
    FUNCTION = "load"
    CATEGORY = "h3_tools"

    @classmethod
    def IS_CHANGED(cls, video, task, max_chunks=0):
        import folder_paths, os
        return f"{os.path.getmtime(folder_paths.get_annotated_filepath(video))} {_episode_shots(H3SourceSegment._job(video, task) + '_seg', 'segments')}"

    def load(self, video, task, max_chunks=0):
        import json, subprocess
        import folder_paths
        path = folder_paths.get_annotated_filepath(video)
        duration = float(json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", path],
                                                    capture_output=True, check=True).stdout)["format"]["duration"])
        total = int(duration * 24)
        job = H3SourceSegment._job(video, task)
        clips = f"{job}_seg"  # not just job: task "scail" must not match the clips of task "scail_2"
        done = _episode_shots(clips, "segments")
        k = len(done)
        start = k * (SCAIL_CHUNK - SCAIL_OVERLAP)
        overlap = SCAIL_OVERLAP if k else 0
        avail = min(SCAIL_CHUNK, total - start)
        length = avail - (avail - 1) % 4 if avail >= 1 else 0  # Wan needs 4n+1 frames
        if (max_chunks and k >= max_chunks) or length <= overlap + 4:
            raise ValueError(f"all {k} chunks of {video} ({duration:.1f} s) are done for task {task!r}; "
                             f"the full video is the newest output/video/{job}_*.mp4 "
                             f"(change task to start over)")
        images, audio, length = _decode(path, length, start / 24)
        length = length - (length - 1) % 4
        images = images[:length]
        if k:
            tail = _decode(done[-1][0], 100000)[0][-SCAIL_OVERLAP:]
        else:
            tail = torch.zeros(0, 64, 64, 3)
        print(f"[H3SCAILSegment] {job}: chunk {k + 1}, driving frames {start}-{start + length - 1} of {total}"
              + (f", anchored on the last {SCAIL_OVERLAP} frames of {done[-1][0]}" if k else ""))
        return (images, audio, length, tail, overlap / 24, k, clips, f"segments/{clips}", f"video/{job}")


class H3SegmentGuide:
    """Pin the previous segment's last frames at the start of this one; pass through on the first segment.

    Choosing with a lazy If/Else switch instead made ComfyUI encode the 13 GB
    text encoder twice per run under --cache-none (~13 min wasted, 10-28).
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"positive": ("CONDITIONING",), "latent": ("LATENT",), "vae": ("VAE",),
                             "previous_tail": ("IMAGE",), "continues": ("BOOLEAN", {"forceInput": True})}}

    RETURN_TYPES = ("CONDITIONING",)
    FUNCTION = "guide"
    CATEGORY = "h3_tools"

    def guide(self, positive, latent, vae, previous_tail, continues):
        if not continues:
            return (positive,)
        from comfy_extras.nodes_minimax_h3 import MiniMaxH3AddGuide
        return (MiniMaxH3AddGuide.execute(positive, latent, 0, vae=vae, image=previous_tail).args[0],)


class H3LoadVideo:
    """Load a video at 24 fps for H3, plus its soundtrack (or silence).

    VHS_LoadVideo raises when its audio output is wired and the file has no
    audio stream, which is common for screen recordings and re-encoded clips.
    """

    @classmethod
    def INPUT_TYPES(cls):
        import folder_paths, os
        d = folder_paths.get_input_directory()
        files = sorted(f for f in os.listdir(d) if f.lower().endswith(VIDEO_EXTS))
        return {"required": {
            "video": (files, {"video_upload": True}),
            "frames": ("INT", {"default": 124, "min": 5, "max": 3600, "step": 1,
                               "tooltip": "Frames to read at 24 fps (124 = 5.2 s). H3 snaps to 17k+5."}),
            "skip_seconds": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 3600.0, "step": 0.1}),
        }}

    RETURN_TYPES = ("IMAGE", "AUDIO", "INT")
    RETURN_NAMES = ("images", "audio", "frame_count")
    FUNCTION = "load"
    CATEGORY = "h3_tools"

    @classmethod
    def IS_CHANGED(cls, video, **kw):
        import folder_paths, os
        return os.path.getmtime(folder_paths.get_annotated_filepath(video))

    def load(self, video, frames, skip_seconds):
        import folder_paths
        return _decode(folder_paths.get_annotated_filepath(video), frames, skip_seconds)


def _decode(path, frames, skip_seconds=0.0):
    import json, subprocess
    import numpy as np
    probe = json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,width,height",
         "-of", "json", path], capture_output=True, check=True).stdout)
    streams = probe.get("streams", [])
    v = next(s for s in streams if s["codec_type"] == "video")
    w, h = int(v["width"]), int(v["height"])
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", str(skip_seconds), "-i", path, "-vf", "fps=24",
         "-frames:v", str(frames), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True, check=True).stdout
    n = len(raw) // (w * h * 3)
    if n == 0:
        raise ValueError(f"no frames decoded from {path}")
    images = torch.from_numpy(np.frombuffer(raw, np.uint8)[: n * w * h * 3].copy()
                              .reshape(n, h, w, 3)).float() / 255.0

    sr, duration = 44100, n / 24.0
    if any(s["codec_type"] == "audio" for s in streams):
        pcm = subprocess.run(
            ["ffmpeg", "-v", "error", "-ss", str(skip_seconds), "-i", path, "-t", f"{duration:.4f}",
             "-vn", "-ac", "2", "-ar", str(sr), "-f", "f32le", "-"],
            capture_output=True, check=True).stdout
        wave = torch.from_numpy(np.frombuffer(pcm, np.float32).copy()).reshape(-1, 2).T
    else:
        wave = torch.zeros(2, 0)
    target = int(round(duration * sr))
    if wave.shape[1] < target:
        wave = torch.nn.functional.pad(wave, (0, target - wave.shape[1]))
    audio = {"waveform": wave[:, :target].unsqueeze(0), "sample_rate": sr}
    return (images, audio, n)


NODE_CLASS_MAPPINGS = {"H3PoseAlign": H3PoseAlign, "H3FreeMemory": H3FreeMemory, "H3LoadVideo": H3LoadVideo,
                       "H3MaskBox": H3MaskBox, "H3FreeMemoryForCLIP": H3FreeMemoryForCLIP, "H3MatchOverlap": H3MatchOverlap, "H3ConcatClips": H3ConcatClips,
                       "H3EpisodeShot": H3EpisodeShot, "H3SourceSegment": H3SourceSegment,
                       "H3SegmentGuide": H3SegmentGuide, "H3SCAILSegment": H3SCAILSegment}
NODE_DISPLAY_NAME_MAPPINGS = {"H3PoseAlign": "H3 Pose Align To Reference",
                              "H3FreeMemory": "H3 Free Memory Before Sampling",
                              "H3LoadVideo": "H3 Load Video (24 fps + audio)",
                              "H3MaskBox": "H3 Mask To Padded Box",
                              "H3FreeMemoryForCLIP": "H3 Free Memory Before Text Encoder",
                              "H3MatchOverlap": "H3 Drop Overlap + Match Color",
                              "H3ConcatClips": "H3 Concat Episode Shots",
                              "H3EpisodeShot": "H3 Episode Shot (latest / first)",
                              "H3SourceSegment": "H3 Source Video Segment (next 5 s)",
                              "H3SegmentGuide": "H3 Pin Previous Segment (skips first)",
                              "H3SCAILSegment": "H3 SCAIL-2 Next Chunk (81 frames, run again to extend)"}

from .context_ir import NODE_CLASS_MAPPINGS as _IR_NODES, NODE_DISPLAY_NAME_MAPPINGS as _IR_NAMES  # noqa: E402
NODE_CLASS_MAPPINGS.update(_IR_NODES)
NODE_DISPLAY_NAME_MAPPINGS.update(_IR_NAMES)
from .te_gpu import NODE_CLASS_MAPPINGS as _TE_NODES, NODE_DISPLAY_NAME_MAPPINGS as _TE_NAMES  # noqa: E402
NODE_CLASS_MAPPINGS.update(_TE_NODES)
NODE_DISPLAY_NAME_MAPPINGS.update(_TE_NAMES)
from .bg_gpu import NODE_CLASS_MAPPINGS as _BG_NODES, NODE_DISPLAY_NAME_MAPPINGS as _BG_NAMES  # noqa: E402
NODE_CLASS_MAPPINGS.update(_BG_NODES)
NODE_DISPLAY_NAME_MAPPINGS.update(_BG_NAMES)
from .multi_ref import NODE_CLASS_MAPPINGS as _MR_NODES, NODE_DISPLAY_NAME_MAPPINGS as _MR_NAMES  # noqa: E402
NODE_CLASS_MAPPINGS.update(_MR_NODES)
NODE_DISPLAY_NAME_MAPPINGS.update(_MR_NAMES)
