# 移植到线上：最终流程和参数

这一页是给移植同事看的。写的是 2027-01-02 定稿的默认流程：动作迁移为 Motion Transfer v2.0（2026-12-29 在 RTX PRO 6000 上用 12–15 秒完整视频跑过）；角色替换默认改为路线对照选出的 **C2**（Singularity v1.3 INT8 + Pika 6 步 + Character Swap v1.5 ×1.0，在 RTX 3060 上 73 帧 480×832 实测约 310 秒）。命令行、网页和 API 用的都是它，不需要另外调参数。

**以代码为准的地方**：`scripts/tela_motion.py`、`scripts/tela_video.py`、`scripts/tela_image.py` 和 `scripts/tela_engines.py`。任何一条命令加 `--dry-run` 都会打印实际执行的每一步，移植后可以拿来逐项对照。

**不要移植的旧东西**：`comfyui/` 里的 ComfyUI 工作流、`tela-serve`（8770 端口）、`docs/tela-reference.md` 里的参数，以及 `--motion-engine pose`、`--two-pass`、`--face-fix` 这些旧方案。它们留作备用，不是默认效果。

## 1. 上线前必须先处理：许可

这不是法律意见，请让负责法务的人确认。下面是 2026-12-29 读到的原文要点：

| 组件 | 用在哪 | 对线上服务的限制 |
|---|---|---|
| Motion Transfer v2.0 LoRA（[许可](https://huggingface.co/Alissonerdx/Minimax-H3-ComfyUI/blob/main/LICENSE_MOTION_TRANSFER.md)） | **动作迁移**（以及旧的角色替换回退方案 `mt2`） | **不许把权重或它的功能做成 API、SaaS 或其他远程服务，收费免费都不行**。公司内部用它做视频、卖成片可以；年收入超过 100 万美元要署名 |
| Singularity v1.3 Ref2VA INT8（`manifest.json` 标 Apache-2.0，上游 [WarmBloodAban/Minimax-h3_Singularity](https://huggingface.co/WarmBloodAban/Minimax-h3_Singularity)） | **角色替换默认（C2）** | 上线前向作者/上游核对模型许可；它是 MiniMax-H3 社区微调底模 |
| Character Swap v1.5 LoRA（[上游](https://huggingface.co/akatz-ai/MiniMax-H3-Character-Swap-LoRA)，`manifest.json` 标 MiniMax-H3 license / 见上游） | **角色替换默认（C2）**、两段流程一采 | 上线前向作者核对许可 |
| MiniMax-H3-Image（[许可](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/main/LICENSE)） | 全部图片功能 | **对第三方提供托管服务，或年收入超过 100 万美元，要先拿到 MiniMax 书面授权**；界面上要显示 “MiniMax-H3-Image” |
| MiniMax-H3（[许可](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE)） | 全部视频功能 | 年收入超过 2000 万美元要书面授权；界面上要显示 “MiniMax H3”；对外服务要有防滥用措施和举报入口，并让用户接受使用限制 |
| 上面两个 MiniMax 模型 | 全部 | **美国、欧盟、英国、韩国不在授权范围内**，模型和生成的内容都不能在这些地区使用 |
| Tela 引擎（[许可](https://github.com/sfumato-ai/tela/blob/v0.6.3/LICENSE)；本仓库 fork `Gloridust/tela` v0.6.3+hela3.1） | 全部 | 年收入、累计融资、年度预算任何一项达到 100 万美元，就要买商业授权（含关联公司） |
| Head Swap LoRA | 换脸 | `manifest.json` 里记的是同一作者的同类限制，上线前向作者确认 |

内部使用和对外服务的结论不同，先确定是哪一种。要对外提供动作迁移或角色替换，需要取得 Motion Transfer 作者的许可，或换掉这个 LoRA 重新调效果。

## 2. 最省事的移植方式

直接部署这个仓库，把 `tela-webui`（8771 端口）当作推理后端，业务系统调它的 API（[api.md](api.md)，Seedance 和 OpenAI 两种格式）。这样默认参数、准备步骤和提示词都不用重写。

```bash
git clone https://github.com/Gloridust/Hela3.git && cd Hela3
bash install.sh --with-tela
python3 download_models.py best --yes     # 约 82 GB，按固定版本下载并核对 SHA-256
hela3 llm                                 # 语言模型，不装效果会明显变差
hela3 doctor                              # 最后一行必须是 all checks passed
```

只想要接口、不要网页时，用反向代理只转发 `/v1/` 和 `/api/v3/`。

## 3. 所有视频功能共用的参数

| 项目 | 值 |
|---|---|
| 引擎 | Tela v0.6.3+hela3.1（`Gloridust/tela` fork，含 temporal-align；`tela render`） |
| 底模（动作迁移 / 换脸 / 从零生成） | `minimax_h3_ref2va_pruned_int8_convrot.safetensors`，`--quant dit=int8` |
| 底模（角色替换 C2） | `Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors`，`--quant dit=int8` |
| 文本编码器 | `qwen3vl_32b_minimax_h3_int4` |
| 加速 LoRA | `pika_h3_flex_ref2va_v1_bf16:1.0`（动作迁移和 C2 都用） |
| 角色替换额外 LoRA | `h3_character_swap_v1.5:1.0`（只有 C2） |
| 质感 LoRA | `h3-realism-people-t2v-i2v-r2v:0.6` |
| LoRA 挂载 | `:fold`（预先合并） |
| 采样 | 6 步，`--sampler lcm`，`--knots 1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0`，`--cfg 1.0`；角色替换 C2 另加 `--shift 12/3` |
| 稀疏注意力 | `--spark on` |
| 显存预算 | 20 GB 以上 `auto`；小显存见 README 5.1 |
| 帧率、帧数 | 24 帧/秒，帧数必须是 5 + 17k；15 秒 = 362 帧，362 帧以内一次做完 |
| 种子 | 默认 1489 |
| 超分 | 默认关；选 1080p 时用 RelayVSR 放大 2 倍 |
| 时间对齐（可选） | 默认 off。需要时动作迁移/角色替换可加 `--temporal-align redistribute`（可调 `mass/strength/cap/window/inside-mass` 并用 `--temporal-align-mask` 传主体遮罩）；`clock` 仅适合原生模型/按 clock 训练的 LoRA。Hela3 命令行、`/api/jobs` 和 WebUI 高级设置都支持 |

## 4. 每个视频功能的流程

| 功能 | 步骤（按顺序） | 额外 LoRA | 尺寸 |
|---|---|---|---|
| **动作迁移** `motion` | ① 按动作视频的景别裁照片（`match_framing.py`）② 语言模型描述照片里的人和场景 ③ 超过 141 帧，或没有得到场景描述时，抹掉动作视频的背景（`person_only.py`）④ 渲染：照片 `--ref …:0.92mp`、视频 `--ref`，保留原声 | Motion Transfer v2.0 `:1.0` | 0.92mp，跟照片比例 |
| **角色替换** `swap`（默认 C2） | 无抠图、无语言模型描述。① 渲染：照片 `--ref …:0.92mp`、视频 `--ref`，`--audio forced`；② 多人时按照片顺序逐个替换，上一轮成片作为下一轮视频 | Pika 6 步 `:1.0` + Character Swap v1.5 `:1.0`（底模 Singularity v1.3 INT8） | 0.92mp，跟视频比例 |
| **换脸** `face` | ① 照片抠出头部 ② 跟踪人脸、裁 640×640 特写、判断头的朝向（`face_track.py cut`）③ 渲染特写 ④ 贴回原视频，背对镜头的帧不贴（`face_track.py paste`） | Head Swap v1.0 `:1.0` | 特写 640×640，成片同原视频 |
| **文字 / 图片 / 参考图生成视频** | ① 语言模型把一句话写成完整描述（`prompt_expand.py`）② 渲染，`--audio generate` | 无 | 0.92mp |
| **单独超分** | RelayVSR，`--upscaler relayvsr:x2` | 无 | 宽高各 2 倍 |

- **动作迁移和旧 `mt2` 角色替换的第 ② 步描述不能省**：没有描述时，12 秒的 `mt2` 角色替换会整段保留原来的人；默认 C2 角色替换不需要描述。
- 提示词模板在 `tela_motion.py`（`default_swap_prompt`，C2 和多人逐轮都用它）、`tela_engines.py`（`motion_v2_prompt`、`group_swap_prompt` 等）和 `prompt_expand.py`，请原样搬，不要翻译或精简。
- 每次实际用的提示词存在成片旁边的 `.prompt.txt`，用来核对移植结果。

## 5. 图片功能

| 项目 | 值 |
|---|---|
| 底模 | `minimax-h3-image-int4`，`--quant dit=w4a8 --quant text=w4a8` |
| LoRA（`:branch`） | 没有参考图：`h3-realism-people-t2v-i2v-r2v:0.6`；有参考图：`H3_Image_Fidelity_E10:1` |
| 参考图 | `--ref …:0.92mp` |
| 尺寸 | 约 1600 万像素，宽高是 32 的倍数；`--quality fast` 约 400 万 |
| 提示词 | 同样先由语言模型扩写 |

换装、换背景、写真是同一条流程，只是固定指令不同（`tela_image.py` 的 `RECIPES`）。

## 6. 运行环境

- 在这些版本上测过：Python 3.12、mediapipe 1.4.0、opencv 5.1.0、numpy 2.5.5、scipy 1.18.1、pillow 13.0.0；NVIDIA 驱动 595.71.05；ffmpeg 要带 libx264。
- 语言模型：Ollama 的 `ornith-1.5:9b`（本机 ID `e5df7dcdd8a2`）。换别的模型会改变提示词，效果要重新核对。
- **一张卡同时只跑一个任务**。并行两条只省约 6%，还可能显存不足；要提高产量就加卡，每张卡一个实例，由业务侧排队。
- 用时和显存见 [autodl.md](autodl.md) 的实测数据。PRO 6000 上 12 秒动作迁移约 126 秒，业务侧的超时要留够。C2 角色替换在 PRO 6000 上还没有实测；3060 上 73 帧 480×832 的对照测试约 310 秒。

## 7. 上线注意

- `HELA3_API_KEY` 默认为空，不检查身份。它只保护 `/v1/` 和 `/api/v3/`，**不保护网页和 `/api/*`**，所以 8771 不能直接暴露到公网。
- 队列和任务记录是单机文件（`~/.local/state/tela-webui/`），没有用户、配额、计费和多机调度，这些要业务侧做。
- 成片在 `~/tela-output/webui/`，不会自动清理。
- 没有内容审核。换脸和角色替换要确认有照片和视频里真人的同意，生成内容要按当地规定标识。
- 可选的成人向模块不在默认模型里，默认关闭，线上不要开。

## 8. 移植后怎么验收

1. 同样的素材、默认种子，对照 `--dry-run` 打印的命令，逐项一致。
2. 用 12–15 秒的素材测，不要只测 5 秒：角色替换换不掉人、换脸贴到后脑勺这两个问题，都只在长片里出现过。
3. 换不同的人、包含转身的动作各测一条，从头看到尾。

已知小瑕疵：动作迁移里个别手势会变，例如 OK 手势变成张开手掌。
