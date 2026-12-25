"""Run the 13 GB H3 GGUF text encoder on the GPU (partially loaded) instead of the CPU.

Under --lowvram ComfyUI places text encoders on the CPU; the 32B Qwen3-VL then takes
~3.5 min per run. This loader reuses ComfyUI-GGUF's reader but builds the CLIP with the
GPU as load device, so ComfyUI streams the layers that do not fit.
"""
import sys

import folder_paths


def _gguf_base():
    import nodes
    base = nodes.NODE_CLASS_MAPPINGS.get("CLIPLoaderGGUF")
    if base is None:
        raise RuntimeError("ComfyUI-GGUF is not installed (CLIPLoaderGGUF missing)")
    return base, sys.modules[base.__module__]


class H3CLIPLoaderGGUFGPU:
    @classmethod
    def INPUT_TYPES(cls):
        import nodes
        base = nodes.NODE_CLASS_MAPPINGS.get("CLIPLoaderGGUF")
        names = base.get_filename_list() if base else []
        return {"required": {"clip_name": (names,), "type": (["minimax"], {"default": "minimax"})}}

    RETURN_TYPES = ("CLIP",)
    FUNCTION = "load"
    CATEGORY = "h3_tools"

    def load(self, clip_name, type="minimax"):
        import comfy.model_management as mm
        import comfy.sd
        base, mod = _gguf_base()
        loader = base()
        path = mod._resolve_clip_path(clip_name)
        data = loader.load_data([path])
        clip = comfy.sd.load_text_encoder_state_dicts(
            clip_type=getattr(comfy.sd.CLIPType, type.upper()),
            state_dicts=data,
            model_options={"custom_operations": mod.GGMLOps,
                           "load_device": mm.get_torch_device(),
                           "offload_device": mm.text_encoder_offload_device(),
                           "initial_device": mm.text_encoder_offload_device()},
            embedding_directory=folder_paths.get_folder_paths("embeddings"),
        )
        clip.patcher = mod.GGUFModelPatcher.clone(clip.patcher)
        # Same fix as H3FreeMemory does for the DiT: ComfyUI-GGUF "releases the mmap" on first load by
        # round-tripping every offloaded layer through the GPU, which copies the 12.7 GB encoder into
        # anonymous RAM (measured 11-25: RssAnon peak 12.8 GB, ComfyUI's 4 GB swap cap full; two global
        # OOM kills that day hit exactly this load). Marked as released, the offloaded weights stay
        # file-backed pages the kernel can drop and re-read instead of swapping.
        clip.patcher.mmap_released = True
        clip.patcher.named_modules_to_munmap = {}
        return (clip,)


NODE_CLASS_MAPPINGS = {"H3CLIPLoaderGGUFGPU": H3CLIPLoaderGGUFGPU}
NODE_DISPLAY_NAME_MAPPINGS = {"H3CLIPLoaderGGUFGPU": "H3 Text Encoder (GGUF, GPU)"}
