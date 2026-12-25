"""SCAIL-2 multi-person reference: up to 3 character pictures -> the reference bundle WanSCAILToVideo wants.

SCAIL-2 binds identities by colour: the driving video's people get palette colours left to right
(SCAIL2ColoredMask, sort_by=left_to_right), and the reference must show every character with a mask in
the matching colour. The model expects one primary reference with all characters on it, plus optional
extra views (one character each, same colour) for more detail. This node builds both from separate
pictures: BiRefNet cuts each person out, the primary puts them side by side in slot order, and slot k
is paired with the k-th person from the left (object_indices, wired into SCAIL2ColoredMask).
"""
import torch
import torch.nn.functional as F

from comfy_extras.nodes_scail import DEFAULT_PALETTE


def _cutout(img, mask, thr):
    """img (H,W,3), mask (H,W) -> RGB crop and boolean mask cropped to the person's bounding box."""
    m = mask > thr
    ys, xs = torch.nonzero(m, as_tuple=True)
    if ys.numel() == 0:
        raise ValueError("H3SCAILMultiRef: no person found in a reference picture (background removal returned an empty mask)")
    y0, y1, x0, x1 = ys.min().item(), ys.max().item() + 1, xs.min().item(), xs.max().item() + 1
    return img[y0:y1, x0:x1], m[y0:y1, x0:x1]


def _place(canvas, cmask, crop, cm, color, box):
    """Fit crop into box=(x0, y0, w, h) keeping aspect, centred horizontally, standing on the box bottom."""
    bx, by, bw, bh = box
    h, w = crop.shape[:2]
    s = min(bw / w, bh / h)
    nw, nh = max(1, int(round(w * s))), max(1, int(round(h * s)))
    rc = F.interpolate(crop.permute(2, 0, 1)[None], size=(nh, nw), mode="bicubic", align_corners=False)[0].permute(1, 2, 0).clamp(0, 1)
    rm = F.interpolate(cm[None, None].float(), size=(nh, nw), mode="bilinear", align_corners=False)[0, 0] > 0.5
    x = int(bx + (bw - nw) / 2)
    y = int(by + bh - nh)
    region = canvas[y:y + nh, x:x + nw]
    canvas[y:y + nh, x:x + nw] = torch.where(rm[..., None], rc, region)
    mregion = cmask[y:y + nh, x:x + nw]
    cmask[y:y + nh, x:x + nw] = torch.where(rm[..., None], torch.tensor(color, dtype=cmask.dtype), mregion)


class H3SCAILMultiRef:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "bg_removal_model": ("BACKGROUND_REMOVAL",),
                "width": ("INT", {"default": 480, "min": 64, "max": 4096, "step": 16}),
                "height": ("INT", {"default": 832, "min": 64, "max": 4096, "step": 16}),
                "extra_views": ("BOOLEAN", {"default": True,
                                            "tooltip": "每个人再单独给一张大图（长相更准，采样多约 5%/人）"}),
                "threshold": ("FLOAT", {"default": 0.5, "min": 0.05, "max": 0.95, "step": 0.05}),
            },
            "optional": {
                "image_1": ("IMAGE", {"tooltip": "换掉原视频里从左数第 1 个人"}),
                "image_2": ("IMAGE", {"tooltip": "换掉原视频里从左数第 2 个人"}),
                "image_3": ("IMAGE", {"tooltip": "换掉原视频里从左数第 3 个人"}),
            },
        }

    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "STRING", "INT")
    RETURN_NAMES = ("reference_images", "reference_masks", "composite", "object_indices", "count")
    OUTPUT_TOOLTIPS = ("接 WanSCAILToVideo.reference_image（第 1 张是所有人的合成图，后面是每人的单独视角）",
                       "接 WanSCAILToVideo.reference_image_mask（替换模式：黑底彩色身份遮罩）",
                       "所有人的合成图（接 CLIPVisionEncode，也方便预览）",
                       "接 SCAIL2ColoredMask.object_indices：原视频里要换的人（按从左到右的序号）",
                       "参考人物数")
    FUNCTION = "build"
    CATEGORY = "h3_tools"

    def build(self, bg_removal_model, width, height, extra_views, threshold, image_1=None, image_2=None, image_3=None):
        import comfy.model_management as mm
        slots = [(k, im[:1, :, :, :3]) for k, im in enumerate((image_1, image_2, image_3)) if im is not None]
        if not slots:
            raise ValueError("H3SCAILMultiRef: connect at least one character picture")
        if len(slots) > len(DEFAULT_PALETTE):
            raise ValueError("H3SCAILMultiRef: too many characters for the SCAIL-2 palette")

        dev = mm.get_torch_device()
        bg_removal_model.load_device = dev
        bg_removal_model.patcher.load_device = dev
        cuts = []
        for _, im in slots:
            mask = bg_removal_model.encode_image(im).cpu()[0]
            if mask.shape != im.shape[1:3]:
                mask = F.interpolate(mask[None, None].float(), size=im.shape[1:3], mode="bilinear", align_corners=False)[0, 0]
            cuts.append(_cutout(im[0].cpu().float(), mask, threshold))
        mm.unload_all_models()
        mm.soft_empty_cache()

        n = len(cuts)
        W, H = width, height
        grey = 0.5
        comp = torch.full((H, W, 3), grey)
        comp_m = torch.zeros((H, W, 3))
        col = W / n
        for i, (crop, cm) in enumerate(cuts):
            pad = col * 0.04
            _place(comp, comp_m, crop, cm, DEFAULT_PALETTE[i], (i * col + pad, H * 0.05, col - 2 * pad, H * 0.91))
        images, masks = [comp], [comp_m]
        if extra_views and n > 1:
            for i, (crop, cm) in enumerate(cuts):
                v = torch.full((H, W, 3), grey)
                vm = torch.zeros((H, W, 3))
                _place(v, vm, crop, cm, DEFAULT_PALETTE[i], (W * 0.05, H * 0.04, W * 0.9, H * 0.92))
                images.append(v)
                masks.append(vm)
        indices = ",".join(str(k) for k, _ in slots)
        return (torch.stack(images), torch.stack(masks), comp[None], indices, n)


NODE_CLASS_MAPPINGS = {"H3SCAILMultiRef": H3SCAILMultiRef}
NODE_DISPLAY_NAME_MAPPINGS = {"H3SCAILMultiRef": "H3 SCAIL-2 多人参考图（拼图 + 身份遮罩）"}
