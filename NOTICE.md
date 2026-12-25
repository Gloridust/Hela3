# Third-party notices / 第三方组件与许可证提示

Hela3 仓库本身（脚本、WebUI 封装、模型清单、安装/下载器）采用 MIT 许可（见 `LICENSE`）。**模型权重和第三方软件不在本仓库中再分发**，下载或安装时请遵守各自上游许可证：

| 组件 | 来源 | 许可证 / 备注 |
|---|---|---|
| Tela 引擎 v0.5.26 | https://github.com/sfumato-ai/tela | 上游仓库许可证（`NOASSERTION`/自定义）；安装时从官方 GitHub Release 下载 |
| MiniMax-H3 / MiniMax-H3-Image | https://huggingface.co/sfumato-ai/MiniMax-H3-INT4 、https://huggingface.co/Comfy-Org/MiniMax-H3 | MiniMax-H3 Community License + MiniMax-H3-Image License；Qwen3-VL 部分 Apache-2.0 |
| Qwen3-VL 32B 文本编码器 | `sfumato-ai/MiniMax-H3-INT4` / `Comfy-Org/MiniMax-H3` | Qwen3-VL Apache-2.0 + MiniMax-H3 条款 |
| Ostris H3 Image VAE | https://huggingface.co/ostris/ostris_h3_image_vae | license=other，见仓库 README |
| Pika H3 Flex / Turbo LoRA | https://huggingface.co/Pika-Labs/Pika-H3-Flex 、https://huggingface.co/Pika-Labs/Pika-H3-Flex-Turbo-LoRA | license=other，见上游仓库/License；Comfy-Org 镜像同源 |
| AnyFlow2 H3 LoRAs | https://huggingface.co/sfumato-ai/AnyFlow2-H3-safetensors | Apache-2.0 |
| 3D Latent Upscaler | https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler | Apache-2.0 |
| Realism People LoRA | https://huggingface.co/fal/MiniMax-H3-Realism-People-LoRA | license=other，见上游 |
| IG/TikTok Aesthetics LoRA | https://huggingface.co/vpakarinen/insta-tiktok-aesthetics-h3-lora | Apache-2.0 |
| Handheld Shaky Camera LoRA | https://huggingface.co/neph1/minimax_h3_handheld_shaky_camera | license=other，见上游 |
| H3 Character Swap LoRA v1.5 | https://huggingface.co/akatz-ai/MiniMax-H3-Character-Swap-LoRA | license=other / MiniMax-H3 条款，见上游 |
| SDPose Wholebody + RT-DETR | https://huggingface.co/Comfy-Org/SDPose | MIT |
| ComfyUI / VideoHelperSuite | https://github.com/comfyanonymous/ComfyUI 、https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite | 各自上游许可证；Hela3 不打包 ComfyUI 本体，`comfyui/` 只含本机用到的辅助节点/工作流（`h3_tools`、`user_h3`） |
| Sentinel7/h3 模块 | https://huggingface.co/Sentinel7/h3 | 第三方按需 LoRA，部分 NSFW；不随 Hela3 分发，下载者需自行确认许可与合规性 |
| MediaPipe 模型（selfie_multi / hand_landmarker / selfie_segmenter） | Google MediaPipe | 随仓库携带的小模型（约 24 MB），遵循 MediaPipe 上游许可 |

ComfyUI 相关辅助文件（`comfyui/h3_tools`、`comfyui/user_h3`）来自本机 ComfyUI 自定义节点/工作流，随 Hela3 以 MIT 方式整理；若其中包含第三方代码片段，请以对应上游条款为准。

免责声明：使用本仓库下载或运行的任何模型，应遵守当地法律法规及平台规则；不得生成违法、非自愿、未成年人相关或侵权内容。Sentinel7 目录中的 NSFW 模块默认禁止，需显式 `--allow-nsfw` 并自行承担责任。
