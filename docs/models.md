# 模型和组件下载链接

由 `python3 download_models.py --markdown > docs/models.md` 从 `manifest.json` 生成，请不要手改。

一般不用手动下载：`python3 download_models.py <组名> --yes` 会断点续传、核对校验值，并放到正确的目录。
手动下载时，把文件放到「存放位置」，文件名要和表里一致。`TELA` 指 `~/.tela/models`，`COMFYUI` 指 ComfyUI 的 `models/`。
国内可以把链接里的 `huggingface.co` 换成 `hf-mirror.com`；标 ✓ 的在 ModelScope 也有同一份文件。

## 随仓库附带，不用下载

| 文件 | 大小 | 来源 |
|---|---:|---|
| `scripts/models/selfie_multi.tflite` | 16 MB | [MediaPipe selfie_multiclass](https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite) |
| `scripts/models/hand_landmarker.task` | 8 MB | [MediaPipe hand_landmarker](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task) |
| `scripts/models/selfie_segmenter.tflite` | 250 KB | [MediaPipe selfie_segmenter](https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite) |
| `scripts/models/pose_landmarker_full.task` | 9 MB | [MediaPipe pose_landmarker_full](https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task) |

ComfyUI 工作流、自写节点、预设、服务模板也都在仓库里，见 [comfyui.md](comfyui.md)。

## 程序

| 组件 | 大小 | 链接 |
|---|---:|---|
| Tela v0.6.3+hela3.1（cu128） | 641 MB | [tela-linux-x86_64-cu128.tar.gz](https://github.com/Gloridust/tela/releases/download/v0.6.3%2Bhela3.1/tela-linux-x86_64-cu128.tar.gz) |
| Tela v0.6.3+hela3.1（cu134） | 506 MB | [tela-linux-x86_64-cu134.tar.gz](https://github.com/Gloridust/tela/releases/download/v0.6.3%2Bhela3.1/tela-linux-x86_64-cu134.tar.gz) |
| 扩写提示词的语言模型 `ornith-1.5:9b` | 6.6 GB | [Ollama](https://ollama.com/library/ornith-1.5)，`ollama pull ornith-1.5:9b` |
| ComfyUI（只有 ComfyUI 工作流需要） | – | [426f5eea52](https://github.com/comfyanonymous/ComfyUI/tree/426f5eea52a7ece1dd599fff4cb6cd1f352ddd24) |
| ComfyUI 节点 ComfyUI-VideoHelperSuite | – | [4d907bee61](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite/tree/4d907bee61e92c2e65af3bd6383a4e4d356126d1) |
| ComfyUI 节点 ComfyUI-GGUF | – | [61843db580](https://github.com/molbal/ComfyUI-GGUF/tree/61843db580f8549a85b0a1ed850d550079fadfee) |

## best

默认组合需要的全部模型：动作迁移、角色替换（C2：Singularity v1.3 INT8）、换脸、2 倍超分、图片（约 82 GB，6 GB 显存预算就能跑）。共 81.6 GB。

| id | 下载 | 大小 | 存放位置 | ModelScope | 许可 |
|---|---|---:|---|:-:|---|
| `text-encoder-int4` | [qwen3vl_32b_minimax_h3_int4.safetensors](https://huggingface.co/sfumato-ai/MiniMax-H3-INT4/resolve/8d84e5ea06fcb341efb78478c2f5a947452f34d9/text_encoders/qwen3vl_32b_minimax_h3_int4.safetensors) | 14.7 GB | `TELA/text_encoders/qwen3vl_32b_minimax_h3_int4.safetensors` |  | Qwen3-VL Apache-2.0 + MiniMax-H3 Community License |
| `video-vae-int8` | [minimax_h3_video_vae_int8_convrot.safetensors](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_video_vae_int8_convrot.safetensors) | 2.8 GB | `TELA/vae/minimax_h3_video_vae_int8_convrot.safetensors` | [✓](https://modelscope.cn/models/Comfy-Org/MiniMax-H3/resolve/master/vae/minimax_h3_video_vae_int8_convrot.safetensors) | MiniMax-H3 Community License |
| `audio-vae-fp32` | [minimax_h3_audio_vae_fp32.safetensors](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_audio_vae_fp32.safetensors) | 605 MB | `TELA/vae/minimax_h3_audio_vae_fp32.safetensors` | [✓](https://modelscope.cn/models/Comfy-Org/MiniMax-H3/resolve/master/vae/minimax_h3_audio_vae_fp32.safetensors) | MiniMax-H3 Community License |
| `pika-ref2va-lora` | [pika_h3_flex_ref2va_v1_bf16.safetensors](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/loras/pika_h3_flex_ref2va_v1_bf16.safetensors) | 2.0 GB | `TELA/loras/pika_h3_flex_ref2va_v1_bf16.safetensors` | [✓](https://modelscope.cn/models/Comfy-Org/MiniMax-H3/resolve/master/loras/pika_h3_flex_ref2va_v1_bf16.safetensors) | MiniMax-H3 / Pika-H3-Flex license |
| `image-int4` | [minimax-h3-image-int4.safetensors](https://huggingface.co/sfumato-ai/MiniMax-H3-INT4/resolve/8d84e5ea06fcb341efb78478c2f5a947452f34d9/dit/minimax-h3-image-int4.safetensors) | 11.8 GB | `TELA/diffusion_models/minimax-h3-image-int4.safetensors` |  | MiniMax-H3-Image License |
| `ostris-image-vae` | [ostris_h3_image_vae_fp16.safetensors](https://huggingface.co/ostris/ostris_h3_image_vae/resolve/main/ostris_h3_image_vae_fp16.safetensors) | 1.2 GB | `TELA/vae/ostris_h3_image_vae_fp16.safetensors` | [✓](https://modelscope.cn/models/ostris/ostris_h3_image_vae/resolve/master/ostris_h3_image_vae_fp16.safetensors) | See upstream repo |
| `image-fidelity-lora` | [H3_Image_Fidelity_E10.safetensors](https://huggingface.co/banyenbkk/H3_Image_Reference_Fidelity/resolve/7672768a1e39058e2c93c28322a8f651ac321200/H3_Image_Fidelity_E10.safetensors) | 149 MB | `TELA/loras/H3_Image_Fidelity_E10.safetensors` |  | MiniMax-H3-Image Community License |
| `realism-people-lora` | [h3-realism-people-t2v-i2v-r2v.safetensors](https://huggingface.co/fal/MiniMax-H3-Realism-People-LoRA/resolve/main/h3-realism-people-t2v-i2v-r2v.safetensors) | 131 MB | `TELA/loras/h3-realism-people-t2v-i2v-r2v.safetensors` | [✓](https://modelscope.cn/models/fal/MiniMax-H3-Realism-People-LoRA/resolve/master/h3-realism-people-t2v-i2v-r2v.safetensors) | See upstream repo |
| `ig-tiktok-lora` | [ig_tiktok_aesthetic_h3_lora_v2_500.safetensors](https://huggingface.co/vpakarinen/insta-tiktok-aesthetics-h3-lora/resolve/main/ig_tiktok_aesthetic_h3_lora_v2_500.safetensors) | 155 MB | `TELA/loras/ig_tiktok_aesthetic_h3_lora_v2_500.safetensors` | [✓](https://modelscope.cn/models/vpakarinen/insta-tiktok-aesthetics-h3-lora/resolve/master/ig_tiktok_aesthetic_h3_lora_v2_500.safetensors) | Apache-2.0 |
| `handheld-lora` | [handheld_h3_100.safetensors](https://huggingface.co/neph1/minimax_h3_handheld_shaky_camera/resolve/main/handheld_h3_100.safetensors) | 78 MB | `TELA/loras/handheld_h3_100.safetensors` |  | See upstream repo |
| `character-swap-lora` | [h3_character_swap_v1.5.safetensors](https://huggingface.co/akatz-ai/MiniMax-H3-Character-Swap-LoRA/resolve/main/h3_character_swap_v1.5.safetensors) | 155 MB | `TELA/loras/h3_character_swap_v1.5.safetensors` | [✓](https://modelscope.cn/models/akatz-ai/MiniMax-H3-Character-Swap-LoRA/resolve/master/h3_character_swap_v1.5.safetensors) | MiniMax-H3 license / see upstream repo |
| `ref2va-int8` | [minimax_h3_ref2va_pruned_int8_convrot.safetensors](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors) | 21.0 GB | `TELA/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors` | [✓](https://modelscope.cn/models/Comfy-Org/MiniMax-H3/resolve/master/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors) | MiniMax-H3 Community License |
| `bfs-head-swap` | [minimax_h3_head_swap_v1.0_r32.safetensors](https://huggingface.co/Alissonerdx/Minimax-H3-ComfyUI/resolve/f72c793d5daefac8fd5a8be6c46a94d1831124ef/loras/minimax_h3_head_swap_v1.0_r32.safetensors) | 310 MB | `TELA/loras/minimax_h3_head_swap_v1.0_r32.safetensors` | [✓](https://modelscope.cn/models/Alissonerdx/Minimax-H3-ComfyUI/resolve/master/loras/minimax_h3_head_swap_v1.0_r32.safetensors) | BFS Head Swap License: free incl. commercial videos; no hosted API/SaaS; credit required above US$1M revenue |
| `relayvsr-x2-int8` | [relayvsr_x2_lightx2v_int8_convrot.safetensors](https://huggingface.co/Comfy-Org/RelayVSR/resolve/202c35eb0a5bb64b7017d5a09ea9acea87b7a081/diffusion_models/relayvsr_x2_lightx2v_int8_convrot.safetensors) | 5.2 GB | `TELA/diffusion_models/relayvsr_x2_lightx2v_int8_convrot.safetensors` | [✓](https://modelscope.cn/models/Comfy-Org/RelayVSR/resolve/master/diffusion_models/relayvsr_x2_lightx2v_int8_convrot.safetensors) | apache-2.0 |
| `relayvsr-vae-x2` | [relayvsr_flash_vae_x2_fp32.safetensors](https://huggingface.co/Comfy-Org/RelayVSR/resolve/202c35eb0a5bb64b7017d5a09ea9acea87b7a081/vae/relayvsr_flash_vae_x2_fp32.safetensors) | 128 MB | `TELA/vae/relayvsr_flash_vae_x2_fp32.safetensors` | [✓](https://modelscope.cn/models/Comfy-Org/RelayVSR/resolve/master/vae/relayvsr_flash_vae_x2_fp32.safetensors) | apache-2.0 |
| `motion-transfer-v2-lora` | [minimax_h3_motion_transfer_v2.0_ref2va_fro99.safetensors](https://huggingface.co/Alissonerdx/Minimax-H3-ComfyUI/resolve/f72c793d5daefac8fd5a8be6c46a94d1831124ef/loras/minimax_h3_motion_transfer_v2.0_ref2va_fro99.safetensors) | 395 MB | `TELA/loras/minimax_h3_motion_transfer_v2.0_ref2va_fro99.safetensors` | [✓](https://modelscope.cn/models/Alissonerdx/Minimax-H3-ComfyUI/resolve/master/loras/minimax_h3_motion_transfer_v2.0_ref2va_fro99.safetensors) | BFS Motion Transfer License: free incl. commercial videos; no hosted API/SaaS; credit required above US$1M revenue |
| `singularity-v13-int8` | [Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors](https://huggingface.co/WarmBloodAban/Minimax-h3_Singularity/resolve/c3acd74387f9d63eb949b89a0ae931d359a64583/Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors) | 21.0 GB | `TELA/diffusion_models/Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors` |  | Apache-2.0 |

## upscale

2 倍视频超分：RelayVSR（快）+ SeedVR2 3B（细节更多），约 9.3 GB，不在 all 里。共 9.3 GB。

前面已经列过：`relayvsr-x2-int8`、`relayvsr-vae-x2`。

| id | 下载 | 大小 | 存放位置 | ModelScope | 许可 |
|---|---|---:|---|:-:|---|
| `seedvr2-3b-int8` | [seedvr2_3b_int8_convrot.safetensors](https://huggingface.co/Comfy-Org/SeedVR2/resolve/a31b4bb015e3c4c5e0f518cfbe071c808e3929ce/diffusion_models/seedvr2_3b_int8_convrot.safetensors) | 3.5 GB | `TELA/diffusion_models/seedvr2_3b_int8_convrot.safetensors` | [✓](https://modelscope.cn/models/Comfy-Org/SeedVR2/resolve/master/diffusion_models/seedvr2_3b_int8_convrot.safetensors) | apache-2.0 |
| `seedvr2-vae` | [seedvr2_ema_vae_fp16.safetensors](https://huggingface.co/Comfy-Org/SeedVR2/resolve/a31b4bb015e3c4c5e0f518cfbe071c808e3929ce/vae/seedvr2_ema_vae_fp16.safetensors) | 501 MB | `TELA/vae/seedvr2_ema_vae_fp16.safetensors` | [✓](https://modelscope.cn/models/Comfy-Org/SeedVR2/resolve/master/vae/seedvr2_ema_vae_fp16.safetensors) | apache-2.0 |

## core

基础视频（角色替换 C2 底模）+ 动作迁移 / 图片共用模型 + 默认风格所需（约 82 GB）。共 81.6 GB。

前面已经列过：`text-encoder-int4`、`video-vae-int8`、`audio-vae-fp32`、`pika-ref2va-lora`、`image-int4`、`ostris-image-vae`、`image-fidelity-lora`、`singularity-v13-int8`。

| id | 下载 | 大小 | 存放位置 | ModelScope | 许可 |
|---|---|---:|---|:-:|---|
| `ref2va-int4` | [minimax-h3-ref2va-int4.safetensors](https://huggingface.co/sfumato-ai/MiniMax-H3-INT4/resolve/8d84e5ea06fcb341efb78478c2f5a947452f34d9/dit/minimax-h3-ref2va-int4.safetensors) | 11.8 GB | `TELA/diffusion_models/minimax-h3-ref2va-int4.safetensors` |  | MiniMax-H3 Community License |
| `fl2va-int4` | [minimax-h3-fl2va-int4.safetensors](https://huggingface.co/sfumato-ai/MiniMax-H3-INT4/resolve/8d84e5ea06fcb341efb78478c2f5a947452f34d9/dit/minimax-h3-fl2va-int4.safetensors) | 11.8 GB | `TELA/diffusion_models/minimax-h3-fl2va-int4.safetensors` |  | MiniMax-H3 Community License |
| `pika-hd-lora` | [pika_h3_flex_turbo_8step_hd_ref2va.safetensors](https://huggingface.co/Pika-Labs/Pika-H3-Flex-Turbo-LoRA/resolve/main/pika_h3_flex_turbo_8step_hd_ref2va.safetensors) | 3.9 GB | `TELA/loras/pika_h3_flex_turbo_8step_hd_ref2va.safetensors` | [✓](https://modelscope.cn/models/Pika-Labs/Pika-H3-Flex-Turbo-LoRA/resolve/master/pika_h3_flex_turbo_8step_hd_ref2va.safetensors) | MiniMax-H3 / Pika-H3-Flex license |

## image

仅图片相关：H3-Image DiT + Ostris VAE + 共用的文本编码器 + 两条图片可用 LoRA。共 28.1 GB。

前面已经列过：`text-encoder-int4`、`image-int4`、`ostris-image-vae`、`image-fidelity-lora`、`realism-people-lora`、`ig-tiktok-lora`。

## styles

写实 / IG-TikTok / 手持 / 换人 LoRA（约 0.5 GB）。共 519 MB。

前面已经列过：`realism-people-lora`、`ig-tiktok-lora`、`handheld-lora`、`character-swap-lora`。

## motion

动作迁移：INT8 DiT + ControlNet + ComfyUI SDPose/RT-DETR 模型（约 24 GB，需要本机 ComfyUI）。共 27.5 GB。

前面已经列过：`ref2va-int8`。

| id | 下载 | 大小 | 存放位置 | ModelScope | 许可 |
|---|---|---:|---|:-:|---|
| `controlnet-int8` | [minimax_h3_fun_controlnet_union_2.0_pruned_int8_convrot.safetensors](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/model_patches/minimax_h3_fun_controlnet_union_2.0_pruned_int8_convrot.safetensors) | 4.5 GB | `TELA/model_patches/minimax_h3_fun_controlnet_union_2.0_pruned_int8_convrot.safetensors` | [✓](https://modelscope.cn/models/Comfy-Org/MiniMax-H3/resolve/master/model_patches/minimax_h3_fun_controlnet_union_2.0_pruned_int8_convrot.safetensors) | MiniMax-H3 Community License |
| `sdpose-wholebody` | [sdpose_wholebody_fp16.safetensors](https://huggingface.co/Comfy-Org/SDPose/resolve/main/checkpoints/sdpose_wholebody_fp16.safetensors) | 1.9 GB | `COMFYUI/checkpoints/sdpose_wholebody_fp16.safetensors` | [✓](https://modelscope.cn/models/Comfy-Org/SDPose/resolve/master/checkpoints/sdpose_wholebody_fp16.safetensors) | MIT |
| `rtdetr-v4-hgnet` | [rt_detr_v4-x-hgnet_fp16.safetensors](https://huggingface.co/Comfy-Org/SDPose/resolve/main/diffusion_models/rt_detr_v4-x-hgnet_fp16.safetensors) | 124 MB | `COMFYUI/diffusion_models/rt_detr_v4-x-hgnet_fp16.safetensors` | [✓](https://modelscope.cn/models/Comfy-Org/SDPose/resolve/master/diffusion_models/rt_detr_v4-x-hgnet_fp16.safetensors) | MIT |

## v2

新引擎的 LoRA：Motion Transfer v2.0（动作迁移、旧角色替换回退 mt2）+ Head Swap v1.0（换脸），共约 0.7 GB，需要 INT8 底模，不在 all 里。共 705 MB。

前面已经列过：`bfs-head-swap`、`motion-transfer-v2-lora`。

## optional

AnyFlow2、latent upscaler、ComfyUI turbo LoRA 等可选项（约 10 GB）。共 10.2 GB。

| id | 下载 | 大小 | 存放位置 | ModelScope | 许可 |
|---|---|---:|---|:-:|---|
| `anyflow2-ref2va` | [anyflow2_h3_ref2va_33b_4step_bf16.safetensors](https://huggingface.co/sfumato-ai/AnyFlow2-H3-safetensors/resolve/main/anyflow2_h3_ref2va_33b_4step_bf16.safetensors) | 2.8 GB | `TELA/loras/anyflow2_h3_ref2va_33b_4step_bf16.safetensors` |  | Apache-2.0 |
| `anyflow2-t2va` | [anyflow2_h3_t2va_33b_4step_bf16.safetensors](https://huggingface.co/sfumato-ai/AnyFlow2-H3-safetensors/resolve/main/anyflow2_h3_t2va_33b_4step_bf16.safetensors) | 2.8 GB | `TELA/loras/anyflow2_h3_t2va_33b_4step_bf16.safetensors` |  | Apache-2.0 |
| `latent-upscaler` | [minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler/resolve/main/minimax_h3_latent_upscaler_3d_conv_v1/minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors) | 691 MB | `TELA/latent_upscale_models/minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors` |  | Apache-2.0 |
| `ref2v-turbo4-lora` | [minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/loras/minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors) | 2.0 GB | `TELA/loras/minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors` |  | MiniMax-H3 Community License |
| `fl2v-turbo8-lora` | [minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors) | 2.0 GB | `TELA/loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors` |  | MiniMax-H3 Community License |

## comfyui

ComfyUI 工作流 H3 ⓪–⑥ 和短剧 ①②（约 58 GB，其中一部分和默认组共用），不在 all 里。共 58.3 GB。

前面已经列过：`video-vae-int8`、`audio-vae-fp32`、`realism-people-lora`、`ig-tiktok-lora`、`handheld-lora`、`character-swap-lora`、`controlnet-int8`、`sdpose-wholebody`、`rtdetr-v4-hgnet`、`ref2v-turbo4-lora`、`fl2v-turbo8-lora`。

| id | 下载 | 大小 | 存放位置 | ModelScope | 许可 |
|---|---|---:|---|:-:|---|
| `h3-ref2va-gguf` | [minimax-h3-ref2va-Q4_0.gguf](https://huggingface.co/molbal/MiniMax-H3-GGUF/resolve/b45874371c61c49bf04096602f5527aac71b360b/minimax-h3-ref2va-Q4_0.gguf) | 11.4 GB | `COMFYUI/unet/minimax-h3-ref2va-Q4_0.gguf` |  | MiniMax-H3 Community License |
| `h3-fl2va-gguf` | [minimax_h3_fl2va_pruned_fp8_Q4_0.gguf](https://huggingface.co/molbal/MiniMax-H3-GGUF/resolve/b45874371c61c49bf04096602f5527aac71b360b/minimax_h3_fl2va_pruned_fp8_Q4_0.gguf) | 11.4 GB | `COMFYUI/unet/minimax_h3_fl2va_pruned_fp8_Q4_0.gguf` |  | MiniMax-H3 Community License |
| `h3-text-encoder-gguf` | [MiniMax-H3-TextEncoder-Qwen3VL-32B-abliterated-11.5G_vis.gguf](https://huggingface.co/pottokao/MiniMax-H3-TextEncoder-16GB-abliterated-GGUF/resolve/58964486de6d8954974b4b02aac8b8885666cc6e/MiniMax-H3-TextEncoder-Qwen3VL-32B-abliterated-11.5G_vis.gguf) | 12.6 GB | `COMFYUI/text_encoders/MiniMax-H3-TextEncoder-Qwen3VL-32B-abliterated-11.5G_vis.gguf` |  | Apache-2.0 |
| `sam31` | [sam3.1_multiplex_fp16.safetensors](https://huggingface.co/Comfy-Org/sam3.1/resolve/7bb8374780a725b4353ed31f3a9395c9742b5621/checkpoints/sam3.1_multiplex_fp16.safetensors) | 1.7 GB | `COMFYUI/checkpoints/sam3.1_multiplex_fp16.safetensors` |  | SAM License (see upstream repo) |
| `qwen3vl-8b-w4a8` | [qwen3vl_8b_w4a8.safetensors](https://huggingface.co/Comfy-Org/Qwen3-VL/resolve/6676014092425d9eb192d4f2974b5f04d5d6ca02/text_encoders/qwen3vl_8b_w4a8.safetensors) | 6.3 GB | `COMFYUI/text_encoders/qwen3vl_8b_w4a8.safetensors` |  | Apache-2.0 |
| `birefnet` | [birefnet.safetensors](https://huggingface.co/Comfy-Org/BiRefNet/resolve/884af709e9b795d89dafbf97f29c8d6a2386f5c6/background_removal/birefnet.safetensors) | 444 MB | `COMFYUI/background_removal/birefnet.safetensors` |  | MIT |

## scail2

ComfyUI 工作流 ⑦ ⑧ ⑧b（SCAIL-2，约 28 GB），不在 all 里。共 27.8 GB。

前面已经列过：`sam31`、`qwen3vl-8b-w4a8`、`birefnet`。

| id | 下载 | 大小 | 存放位置 | ModelScope | 许可 |
|---|---|---:|---|:-:|---|
| `scail2-gguf` | [wan2.1_14B_SCAIL_2-Q3_K_M.gguf](https://huggingface.co/vantagewithai/SCAIL-2-GGUF-ComfyUI/resolve/8d99a4251592b5e834169bf9faeebeb36c553e07/wan2.1_14B_SCAIL_2-Q3_K_M.gguf) | 9.1 GB | `COMFYUI/unet/wan2.1_14B_SCAIL_2-Q3_K_M.gguf` |  | MIT |
| `scail2-dpo-lora` | [wan2.1_SCAIL_2_DPO_lora_bf16.safetensors](https://huggingface.co/Comfy-Org/SCAIL-2/resolve/fe3c728bc793ba21ca674688f822afb709ad44fb/loras/wan2.1_SCAIL_2_DPO_lora_bf16.safetensors) | 1.2 GB | `COMFYUI/loras/wan2.1_SCAIL_2_DPO_lora_bf16.safetensors` |  | MIT |
| `lightx2v-lora` | [lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors](https://huggingface.co/Kijai/WanVideo_comfy/resolve/8260d429d19fd7a72304cad059160b95d843913f/Lightx2v/lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors) | 738 MB | `COMFYUI/loras/lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors` |  | See upstream repo |
| `wan21-vae` | [Wan2_1_VAE_bf16.safetensors](https://huggingface.co/Kijai/WanVideo_comfy/resolve/8260d429d19fd7a72304cad059160b95d843913f/Wan2_1_VAE_bf16.safetensors) | 254 MB | `COMFYUI/vae/Wan2_1_VAE_bf16.safetensors` |  | See upstream repo |
| `umt5-xxl` | [umt5_xxl_fp8_e4m3fn_scaled.safetensors](https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/ddc3310a3aea914622253a6ef0f14b114ef62f3d/split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors) | 6.7 GB | `COMFYUI/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors` |  | Apache-2.0 |
| `clip-vision-h` | [clip_vision_h.safetensors](https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/ddc3310a3aea914622253a6ef0f14b114ef62f3d/split_files/clip_vision/clip_vision_h.safetensors) | 1.3 GB | `COMFYUI/clip_vision/clip_vision_h.safetensors` |  | Apache-2.0 |

## qwen-image

ComfyUI 图片工作流（comfyui/user_h3/api/*_qi.api.json，约 14 GB，禁止商用），不在 all 里。共 14.4 GB。

前面已经列过：`qwen3vl-8b-w4a8`。

| id | 下载 | 大小 | 存放位置 | ModelScope | 许可 |
|---|---|---:|---|:-:|---|
| `qwen-image-21` | [qwen_image_2.1_turbo_int8_convrot.safetensors](https://huggingface.co/Comfy-Org/Qwen-Image-2.1/resolve/aacf31a6d48e707f352ecba714cee0680da3479b/diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors) | 7.3 GB | `COMFYUI/diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors` |  | Qwen Research License (no commercial use) |
| `qwen-image-21-vae` | [qwen_image_2.1_vae_bf16.safetensors](https://huggingface.co/Comfy-Org/Qwen-Image-2.1/resolve/aacf31a6d48e707f352ecba714cee0680da3479b/vae/qwen_image_2.1_vae_bf16.safetensors) | 676 MB | `COMFYUI/vae/qwen_image_2.1_vae_bf16.safetensors` |  | Qwen Research License (no commercial use) |
| `qwen-outfit-lora` | [qwen-image-2.1-outfit-swap.safetensors](https://huggingface.co/ausboss/Qwen-Image-2.1-Outfit-Swap-Consistency-LoRA/resolve/f0e0fc4e4c65527963d875536aa4e77fe1e9b165/qwen-image-2.1-outfit-swap.safetensors) | 159 MB | `COMFYUI/loras/qwen-image-2.1-outfit-swap.safetensors` |  | Qwen Research License (no commercial use) |

## lab

对照测试用：Motion Transfer / BFS 换人 v1.1 / Viggle Remake / CodecOPSD / TaoMate RefVSR（不在 all 里；Viggle 三种格式选一个：INT4、INT8 或 NVFP4）。共 73.4 GB。

| id | 下载 | 大小 | 存放位置 | ModelScope | 许可 |
|---|---|---:|---|:-:|---|
| `motion-transfer-lora` | [minimax_h3_motion_transfer_v1.0_ref2va.safetensors](https://huggingface.co/Alissonerdx/Minimax-H3-ComfyUI/resolve/5da7d6851a8f333e045f11ef6664cac3a544a82d/loras/minimax_h3_motion_transfer_v1.0_ref2va.safetensors) | 185 MB | `TELA/loras/minimax_h3_motion_transfer_v1.0_ref2va.safetensors` | [✓](https://modelscope.cn/models/Alissonerdx/Minimax-H3-ComfyUI/resolve/master/loras/minimax_h3_motion_transfer_v1.0_ref2va.safetensors) | BFS Motion Transfer License: free incl. commercial videos; no hosted API/SaaS; credit required above US$1M revenue |
| `bfs-character-swap-v11` | [minimax_h3_character_swap_v1.1_ref2va_fro.safetensors](https://huggingface.co/Alissonerdx/Minimax-H3-ComfyUI/resolve/5da7d6851a8f333e045f11ef6664cac3a544a82d/loras/minimax_h3_character_swap_v1.1_ref2va_fro.safetensors) | 81 MB | `TELA/loras/minimax_h3_character_swap_v1.1_ref2va_fro.safetensors` | [✓](https://modelscope.cn/models/Alissonerdx/Minimax-H3-ComfyUI/resolve/master/loras/minimax_h3_character_swap_v1.1_ref2va_fro.safetensors) | BFS Character Swap License: free incl. commercial videos; no hosted API/SaaS; credit required above US$1M revenue |
| `viggle-swap-int4` | [viggle-remake-swap-int4.safetensors](https://huggingface.co/sfumato-ai/Viggle-Remake-INT4/resolve/f243076c4718e2727f52c31f5774845d789235ea/dit/viggle-remake-swap-int4.safetensors) | 11.8 GB | `TELA/diffusion_models/viggle-remake-swap-int4.safetensors` |  | MiniMax-H3 Community License |
| `viggle-swap-int8` | [viggle_remake_swap_pruned_int8_convrot.safetensors](https://huggingface.co/Viggle/Viggle-Remake/resolve/7e5be143702dd53b9154482de673b8519ed2d4d6/int8/viggle_remake_swap_pruned_int8_convrot.safetensors) | 21.0 GB | `TELA/diffusion_models/viggle_remake_swap_pruned_int8_convrot.safetensors` | [✓](https://modelscope.cn/models/Viggle/Viggle-Remake/resolve/master/int8/viggle_remake_swap_pruned_int8_convrot.safetensors) | see LICENSE in the Viggle/Viggle-Remake repo |
| `viggle-swap-nvfp4` | [viggle-remake-swap-nvfp4.safetensors](https://huggingface.co/sfumato-ai/Viggle-Remake-NVFP4/resolve/f6f4f5960da764d347d7a375b40409e9b01ce611/dit/viggle-remake-swap-nvfp4.safetensors) | 12.8 GB | `TELA/diffusion_models/viggle-remake-swap-nvfp4.safetensors` |  | MiniMax-H3 Community License |
| `codecopsd-lora` | [codecopsd_minimax_h3_ref2va.safetensors](https://huggingface.co/HikariDawn/CodecOPSD-H3-Ref2VA/resolve/df3e4c2acc66046f035e621c7152416fe36d07ff/codecopsd_minimax_h3_ref2va.safetensors) | 2.6 GB | `TELA/loras/codecopsd_minimax_h3_ref2va.safetensors` | [✓](https://modelscope.cn/models/HikariDawn/CodecOPSD-H3-Ref2VA/resolve/master/codecopsd_minimax_h3_ref2va.safetensors) | MiniMax-H3 Community License |
| `refvsr-adapter` | [adapter.safetensors](https://huggingface.co/TaoLiveAIGC/TaoMate-RefVSR/resolve/af5609462769ef88096229319e75963ed65e4c79/adapter.safetensors) | 2.5 GB | `TELA/loras/taomate_refvsr_adapter.safetensors` | [✓](https://modelscope.cn/models/TaoLiveAIGC/TaoMate-RefVSR/resolve/master/adapter.safetensors) | MiniMax-H3 Community License (see the TaoMate-RefVSR repo) |
| `refvsr-upsampler` | [upsampler.safetensors](https://huggingface.co/TaoLiveAIGC/TaoMate-RefVSR/resolve/af5609462769ef88096229319e75963ed65e4c79/upsampler.safetensors) | 1.4 GB | `TELA/latent_upscale_models/taomate_refvsr_upsampler.safetensors` | [✓](https://modelscope.cn/models/TaoLiveAIGC/TaoMate-RefVSR/resolve/master/upsampler.safetensors) | MiniMax-H3 Community License (see the TaoMate-RefVSR repo) |
| `untmods-faceswap-lora` | [SS_FaceSwap_MiniMax_H3_REF2VA.safetensors](https://huggingface.co/UntMods/FaceSwap_MiniMaxH3_REF2VA/resolve/b2a5823ca64bc78d91725fbfcc576095bfceb764/SS_FaceSwap_MiniMax_H3_REF2VA.safetensors) | 66 MB | `TELA/loras/SS_FaceSwap_MiniMax_H3_REF2VA.safetensors` |  | apache-2.0 |
| `singularity-v3-int8` | [Minimax-h3_Singularity_ref2va_v3_pruned_int8.safetensors](https://huggingface.co/DataifyResearch/Minimax-h3_Singularity_V3/resolve/6a071b1cab44c5ace5b611644673683005d42653/Minimax-h3_Singularity_ref2va_v3_pruned_int8.safetensors) | 21.0 GB | `TELA/diffusion_models/Minimax-h3_Singularity_ref2va_v3_pruned_int8.safetensors` |  | See upstream repo |

## 可选模块（Sentinel7/h3）

第三方 LoRA，用 `tela-module list` 查看、`tela-module download <id>` 下载；其中多数是成人向，默认拒绝。清单在 `scripts/extended_modules.json`。
