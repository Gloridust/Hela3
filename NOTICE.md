# Third-party notices / 第三方组件与许可证提示

Hela3 仓库本身（脚本、WebUI 封装、模型清单、安装/下载器）采用 MIT 许可（见 `LICENSE`）。**模型权重和第三方软件不在本仓库中再分发**，下载或安装时请遵守各自上游许可证：

| 组件 | 来源 | 许可证 / 备注 |
|---|---|---|
| Tela 引擎 v0.6.3+hela3.1（本仓库 fork，上游 [sfumato-ai/tela](https://github.com/sfumato-ai/tela) v0.6.3 + PR #585 temporal-align） | https://github.com/Gloridust/tela | BUSL-1.1：年收入、累计融资、年度预算任一达到 100 万美元要买商业授权；安装时从 fork 的 GitHub Release 下载；上游其他版本仍从官方 Release 下载 |
| MiniMax-H3 / MiniMax-H3-Image | https://huggingface.co/sfumato-ai/MiniMax-H3-INT4 、https://huggingface.co/Comfy-Org/MiniMax-H3 | MiniMax-H3 Community License + MiniMax-H3-Image License；Qwen3-VL 部分 Apache-2.0 |
| Qwen3-VL 32B 文本编码器 | `sfumato-ai/MiniMax-H3-INT4` / `Comfy-Org/MiniMax-H3` | Qwen3-VL Apache-2.0 + MiniMax-H3 条款 |
| Ostris H3 Image VAE | https://huggingface.co/ostris/ostris_h3_image_vae | license=other，见仓库 README |
| H3-Image Reference Fidelity LoRA | https://huggingface.co/banyenbkk/H3_Image_Reference_Fidelity | MiniMax-H3-Image Community License（对外提供托管服务，或年收入超过 100 万美元，需要 MiniMax 书面授权） |
| Pika H3 Flex / Turbo LoRA | https://huggingface.co/Pika-Labs/Pika-H3-Flex 、https://huggingface.co/Pika-Labs/Pika-H3-Flex-Turbo-LoRA | license=other，见上游仓库/License；Comfy-Org 镜像同源 |
| AnyFlow2 H3 LoRAs | https://huggingface.co/sfumato-ai/AnyFlow2-H3-safetensors | Apache-2.0 |
| 3D Latent Upscaler | https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler | Apache-2.0 |
| Realism People LoRA | https://huggingface.co/fal/MiniMax-H3-Realism-People-LoRA | license=other，见上游 |
| IG/TikTok Aesthetics LoRA | https://huggingface.co/vpakarinen/insta-tiktok-aesthetics-h3-lora | Apache-2.0 |
| Handheld Shaky Camera LoRA | https://huggingface.co/neph1/minimax_h3_handheld_shaky_camera | license=other，见上游 |
| BFS Motion Transfer v2.0 / Head Swap LoRA（默认用到） | https://huggingface.co/Alissonerdx/Minimax-H3-ComfyUI | Motion Transfer：可商用做视频，**不许做成 API/SaaS**，年收入超过 100 万美元要署名；Head Swap 上线前向作者确认 |
| H3 Character Swap LoRA v1.5 | https://huggingface.co/akatz-ai/MiniMax-H3-Character-Swap-LoRA | license=other / MiniMax-H3 条款，见上游 |
| Sentinel7/h3 模块 | https://huggingface.co/Sentinel7/h3 | 第三方按需 LoRA，部分 NSFW；不随 Hela3 分发，下载者需自行确认许可与合规性 |
| MediaPipe 模型（selfie_multi / hand_landmarker / selfie_segmenter / pose_landmarker_full） | Google MediaPipe | 随仓库携带的小模型（约 34 MB），遵循 MediaPipe 上游许可 |

**MiniMax 两个模型的授权不包括美国、欧盟、英国和韩国。** 要做成线上服务，先看 [`docs/production.md`](docs/production.md) 第 1 节。

免责声明：使用本仓库下载或运行的任何模型，应遵守当地法律法规及平台规则；不得生成违法、非自愿、未成年人相关或侵权内容。Sentinel7 目录中的 NSFW 模块默认禁止，需显式 `--allow-nsfw` 并自行承担责任。
