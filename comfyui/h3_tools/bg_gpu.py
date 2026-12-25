"""Run ComfyUI's background-removal model (BiRefNet) on the GPU.

comfy.bg_removal_model picks text_encoder_device() as its load device, which is the CPU under
--lowvram: 124 frames at 1024 px then take most of an hour. This node re-targets the model to the
GPU and processes the batch in small chunks.
"""
import torch


class H3RemoveBackgroundGPU:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"bg_removal_model": ("BACKGROUND_REMOVAL",), "image": ("IMAGE",),
                             "chunk": ("INT", {"default": 8, "min": 1, "max": 64})}}

    RETURN_TYPES = ("MASK",)
    RETURN_NAMES = ("mask",)
    FUNCTION = "run"
    CATEGORY = "h3_tools"

    def run(self, bg_removal_model, image, chunk):
        import comfy.model_management as mm
        dev = mm.get_torch_device()
        bg = bg_removal_model
        bg.load_device = dev
        bg.patcher.load_device = dev
        out = []
        for i in range(0, image.shape[0], chunk):
            out.append(bg.encode_image(image[i:i + chunk]).cpu())
        mm.unload_all_models()
        mm.soft_empty_cache()
        return (torch.cat(out, 0),)


NODE_CLASS_MAPPINGS = {"H3RemoveBackgroundGPU": H3RemoveBackgroundGPU}
NODE_DISPLAY_NAME_MAPPINGS = {"H3RemoveBackgroundGPU": "H3 Remove Background (GPU)"}
