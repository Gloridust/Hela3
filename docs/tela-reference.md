# Tela · MiniMax-H3 低显存引擎（RTX 3060 12 GB / 32 GB RAM）

Tela（`sfumato-ai/tela`）v0.5.26，已装到 `~/.local/bin/tela`。它用 W4A8/INT4 权重 + NVMe 流式换页，把 H3 压到 12 GB 显卡上跑；显存和 ComfyUI 共用，跑之前可以关掉 ComfyUI（`~/bin/comfyui-h3.sh stop`）腾出 ~1–2 GB。

- **常驻 HTTP 服务**：`tela serve`，`systemd --user` 单元 `tela-serve.service`，监听 `127.0.0.1:8770`（`--start-free`，空闲 300 秒自动卸载显存）。
- **图形化面板**：本地 WebUI `http://127.0.0.1:8771`，`systemd --user` 单元 `tela-webui.service`；应用菜单里搜「Tela H3 视频工作台」。两个 Tab：**视频生成**（角色迁移/换人、人物换装、背景替换、两阶段锁脸、骨架动作迁移、手机质感、Sentinel7/h3 扩展 LoRA 按需下载）与 **图片生成 · MiniMax-H3-Image**（文生图、角色写真/迁移、人物换装、背景替换、自由多图）。共享任务队列/进度/预览下载。

> 原来的 ComfyUI 整套东西**没有动**：模型仍是 `~/Documents/Github/ComfyUI/models/` 的原文件，Tela 只是用**硬链接**复用了同一批权重（改/删一份不影响另一份）。

## 1. 目录与已装模型

```
~/.local/bin/tela                           # 引擎二进制（版本 0.5.26）
~/.local/presets/{default,anyflow2-ref2va,anyflow2-t2va,viggle-remake}.txt, recipes.json
~/.tela/models/
  diffusion_models/
    minimax-h3-ref2va-int4.safetensors                         11.77 GB  Ref2VA 主模型（照片/视频参考换人）
    minimax-h3-fl2va-int4.safetensors                          11.77 GB  FL2VA 主模型（首尾帧 / I2V / T2V）
    minimax_h3_ref2va_pruned_int8_convrot.safetensors          20.97 GB  Ref2VA INT8（骨架 ControlNet 必须用 INT8）
    minimax-h3-image-int4.safetensors                          11.78 GB  MiniMax-H3-Image INT4（图片生成/编辑，16MP 静帧）
  text_encoders/
    qwen3vl_32b_minimax_h3_int4.safetensors                    14.73 GB  Qwen3-VL 32B W4A8 文本/视觉编码器
  vae/                                                         (硬链接自 ComfyUI)
    minimax_h3_video_vae_int8_convrot.safetensors              2.81 GB
    minimax_h3_audio_vae_fp32.safetensors                      605 MB
    ostris_h3_image_vae_fp16.safetensors                       1.17 GB   Ostris 2D Image VAE（H3-Image 静帧解码用）
  model_patches/
    minimax_h3_fun_controlnet_union_2.0_pruned_int8_convrot.safetensors  4.53 GB  骨架/深度/边缘 ControlNet
  latent_upscale_models/
    minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors    691 MB   3D 潜空间放大（1.5MP 二采）
  loras/
    pika_h3_flex_ref2va_v1_bf16.safetensors                    1.96 GB  Ref2VA 6 步加速（Tela 默认）
    pika_h3_flex_turbo_8step_hd_ref2va.safetensors             3.91 GB  8 步 HD 精修（二采 / 高细节）
    anyflow2_h3_ref2va_33b_4step_bf16.safetensors              1-2 GB   Ref2VA 4 步加速（更省时间）
    anyflow2_h3_t2va_33b_4step_bf16.safetensors               1-2 GB   FL2VA/T2VA 4 步加速
    minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors 1.96 GB  （ComfyUI 原文件硬链接）
    minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors  1.96 GB  首尾帧 8 步 LightX2V（硬链接）
    h3_character_swap_v1.5.safetensors                         155 MB   akatz 换人 LoRA（两段流程一采 0.65）
    h3-realism-people-t2v-i2v-r2v.safetensors                  131 MB   写实人像 Realism People（触发词 r34l1sm）
    ig_tiktok_aesthetic_h3_lora_v2_500.safetensors             155 MB   IG/TikTok 审美
    handheld_h3_100.safetensors                                78 MB    手持晃动
```

环境（已写进 `~/.config/environment.d/90-tela.conf`、`~/.zshrc`、`~/.bashrc`）：

```bash
export COMFYUI_MODELS="/home/gloridust/Documents/Github/ComfyUI/models"
export TELA_OUTPUT_DIR="$HOME/tela-output"
```

加 `--vram-budget 6gb` 给别的桌面程序（浏览器、SenseVoice 等常占 4 GB 左右显存）留余量；想更保守可用 `4gb`。`--ram-budget` 不设时自动用空闲内存；`~/.cache/tela` 是缓存和 spill 目录，可随时删。

本仓库配套脚本（都在 `~/.local/bin/` 有软链）：

| 命令 / 文件 | 作用 |
|---|---|
| `tela-motion` | 照片（可多张）+ 舞蹈/动作视频：默认 Ref2VA 换人；`--mode outfit` 人物换装（逐帧衣服遮罩重绘，只换衣服）；`--mode background` 背景替换（蒙版重绘）；`--two-pass` 两阶段锁脸精修；`--mode pose` 骨架引导；`--phone` 输出抖音手机质感 |
| `tela-pose` | 从视频抽 OpenPose 风格骨架视频（SDPose + RT-DETR，跑 ComfyUI；WebUI 骨架模式会自动启停 ComfyUI） |
| `tela-image` | MiniMax-H3-Image 图片生成/编辑（T2I、角色写真、人物换装（遮罩重绘只换衣服）、背景替换、自由多图；`--look natural|real|tiktok`，`real`/`--realism` 叠加 Realism People LoRA 0.6 + 实拍描述，`tiktok` 叠加 Realism 0.5 + IG/TikTok 0.5 + 手机随手拍描述） |
| `tela serve` | 常驻 OpenAI 兼容 HTTP 服务（`127.0.0.1:8770`），模型/缓存热着，供 API 或 ComfyUI 薄节点调用；WebUI 每次出片前会让它 `/free` 卸载显存 |
| `~/tools/tela/webui.py` + `webui.html` | 本地 WebUI 后端/前端，监听 `127.0.0.1:8771`（纯 Python 标准库，无额外依赖） |
| `~/tools/tela/bg_mask.py` + `models/selfie_segmenter.tflite` | 背景替换用的人物蒙版生成（MediaPipe Selfie Segmenter；用 `~/tools/replica-eval/.venv/bin/python`，可用 `TELA_MASK_PYTHON` 换环境） |
| `~/tools/tela/outfit_mask.py` + `outfit_mask_frames.py` + `garment_cutout.py` + `models/{selfie_multi.tflite,hand_landmarker.task}` | 人物换装：单帧/逐帧衣服遮罩（脸、眼镜、手、背景保持像素不变）+ 服装参考图裁成「纯衣服」cutout（去掉参考图里的人脸/手/背景）；同样用 mediapipe venv |
| `tela-module` | 可选第三方 LoRA 模块管理（Sentinel7/h3 目录 106 个 / 共 43 GB；`list` / `info` / `download` / `remove` / `path`，按需下载到 `~/.tela/models/loras/sentinel7/`） |
| `~/tools/tela/extended_modules.json` + `sync_modules.py` | 模块目录（从 HuggingFace 仓库树 + 各 README 提取标题/标签/触发词/推荐权重/成人向标记）及重建脚本 |
| `~/tools/tela/open_webui.sh` + 应用菜单 `tela-webui.desktop` | 一键确保服务启动并用默认浏览器打开 WebUI |

快速检查：

```bash
tela doctor
tela pull ref2va --quant dit=w4a8 --quant text=w4a8 --offline   # 应全部 [ok]
```

## 2. 首尾帧 / 参考图能力

### 2.1 首尾帧（FL2VA）

`minimax-h3-fl2va-int4.safetensors` 支持 `--first-frame` / `--last-frame`（只有首帧就是 I2V；首尾给同一张图就是无缝循环）。

```bash
# 8 步 LightX2V（快）：可同时给首帧 + 尾帧，也可以只给其中一张
tela render \
  --checkpoint minimax-h3-fl2va-int4.safetensors --spark on --vram-budget 6gb \
  --lora minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors:1.0:branch \
  --sampler euler --cfg 1.0 --shift 6/3 \
  --knots 1.0,0.976744,0.947368,0.909091,0.857143,0.782609,0.666667,0.461538,0.0 \
  --first-frame start.png --last-frame end.png \
  --frames 124 --audio generate --seed 42 \
  --prompt "Smooth handheld phone shot walking from the doorway into the street, natural ambient sound." \
  -o ~/tela-output/start2end.mp4
```

要点：
- 不传 `--size` 时宽高比来自首帧/尾帧；`--frames` 用 `17k+5`（124 = 5.2s、243 = 10.1s、362 = 15.1s）。
- `--audio generate` 会配音；要静音改 `--audio none`；想用外部配乐 `--audio /path/music.wav`。
- 不想加 LoRA 想要更高质量：用 25 步 base（`--lora none --sampler euler --steps 25 --shift 6/3 --cfg 1.0`），慢很多。
- 4 步加速可用 AnyFlow2：`--lora none --lora anyflow2_h3_t2va_33b_4step_bf16.safetensors:1.0:branch --sampler euler --steps 4 --shift 12/3`。

### 2.2 参考图（Ref2VA）

默认就是 Ref2VA：`--ref <图片|视频|音频>` 按出现顺序编号为 `<Picture 1>`、`<Video 1>`、`<Audio 1>`，prompt 里引用。照片换人、多图组合、多视频/多音色融合都走这条路。

```bash
# 光照片生成/说话：参考图 + 可选音频，生成 5.2s
tela render --checkpoint minimax-h3-ref2va-int4.safetensors --spark on --vram-budget 6gb \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --sampler lcm --knots 1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0 --cfg 1.0 \
  --ref face.png:0.92mp --size 736x1024 --frames 124 --audio generate --seed 42 \
  --prompt @prompt.txt -o ~/tela-output/refimg.mp4
```

- 视频参考最多 16 个；**两个以上 `--ref <video>` 时不能同时用 `--ref-tokens pcrg` 或 `--ref-mask`**（用默认 `full`）。只想借视频的风格/运动但不锁像素可写 `--ref mood.mp4:prompt`。
- `--ref-cache auto` 在参考 token 多时自动缓存（省时间，显存紧张或开窗口时会自动关）。
- 4 步加速（更快、略省显存）：`--lora none --lora anyflow2_h3_ref2va_33b_4step_bf16.safetensors:1.0:branch --sampler euler --steps 4 --shift 12/3 --cfg 1.0`（等价 `--preset anyflow2-ref2va` 的 INT4 写法）。

### 2.3 图片生成与常用图片玩法（MiniMax-H3-Image）

Tela 原生支持 **MiniMax-H3-Image**（16 MP 单帧图片模型，6 步 Euler，cfg 1.0）：
- 权重：`~/.tela/models/diffusion_models/minimax-h3-image-int4.safetensors`（11.78 GB，INT4/W4A8）+ `~/.tela/models/vae/ostris_h3_image_vae_fp16.safetensors`（1.17 GB，Ostris 2D Image VAE，避免 3D VAE 的 16px 接缝）。
  - 来源：<https://huggingface.co/sfumato-ai/MiniMax-H3-INT4/resolve/main/dit/minimax-h3-image-int4.safetensors>、<https://huggingface.co/ostris/ostris_h3_image_vae/resolve/main/ostris_h3_image_vae_fp16.safetensors>。
  - 文本编码器复用本机已有 `text_encoders/qwen3vl_32b_minimax_h3_int4.safetensors`（w4a8）。

```bash
# 文生图（默认 6 步；尺寸需为 32 的倍数）
tela-image --recipe t2i --size 1024x1024 --seed 42 \
  --prompt "Overcast morning street of a quiet coastal town, wet asphalt, 35mm documentary photo." \
  --out ~/tela-output/t2i.png

# 角色写真 / 角色迁移（1 张人物照 → <Picture 1>；默认 natural 最保五官/眼镜）
tela-image --recipe portrait --ref ~/Photos/me.png --size 1024x1536 \
  --out ~/tela-output/portrait.png
# 想要更重颗粒/实拍质感可加 --look real，但实测可能弱化眼镜/发色等细节

# 人物换装（人物照 + 服装参考图；只换衣服）
# 人物照只做画布/遮罩；送给模型的是裁出的纯衣服参考图（单图 <Picture 1>）
tela-image --recipe outfit --ref ~/Photos/me.png --ref ~/Photos/shirt.png --size 1024x1536 \
  --out ~/tela-output/outfit.png

# 背景替换（主体/人物照 <Picture 1> + 背景参考 <Picture 2>）
tela-image --recipe background --ref ~/Photos/me.png --ref ~/Photos/beach.png --size 1024x1536 \
  --out ~/tela-output/background.png

# 自由多图 / 改图（1–4 张参考图，prompt 里用 <Picture 1..N>）
tela-image --ref a.png --ref b.png --size 1280x1792 \
  --prompt "Studio macro photograph of the bottle from <Picture 1> on the stone plinth from <Picture 2>, 90mm lens." \
  --out ~/tela-output/combine.png
```

- 不写 `--prompt` 时，`portrait` / `outfit` / `background` 会用内置六段式/紧凑模板；WebUI 会自动填入可编辑模板。
- **质感 / LoRA**：`--look natural`（默认）不加 LoRA；`--look real`（或旧参数 `--realism`）= 提示词追加自然肤质/织物纹理/35mm 纪实描述 + `h3-realism-people-t2v-i2v-r2v.safetensors:0.6:branch`；`--look tiktok` = Realism 0.5 + `ig_tiktok_aesthetic_h3_lora_v2_500:0.5:branch` + 手机随手拍描述。两条 H3 视频 LoRA 的块尺寸和 H3-Image DiT 一致，实测在图片模型上可正常加载（1MP 约 24s；与视频同款 LoRA 直接复用）。额外 LoRA 用 `--lora 文件名[:权重[:branch|fold|ref]]`。
- **人物换装逻辑（2026-12-25 修正，遮罩重绘）**：完整参考图直接重绘会改脸/背景/姿势，所以 `outfit` 现在先给人物照生成衣服遮罩（`outfit_mask.py`：脸/眼镜/手/头发上方/背景为黑，其余人物为白），把服装参考图运行 `garment_cutout.py` 裁成灰底纯衣服图（若是真人穿着照，去掉人脸/手/背景；平铺商品图自动回退原图），Tela 只看到这一张衣服参考 `<Picture 1>`，命令加 `--canvas <人物照> --mask <遮罩>:feather=8 --denoise 1.0`，只重画遮罩区域；渲染完自动删除临时遮罩/cutout。实测 `mepose.WEBP + mlgirl.png` 928×1664 25.5 秒，保留原人物脸/眼镜/手/姿势/房间，只把黑色露肩上衣换成白色背心（`~/tela-output/test-image-outfit-fixed2.png`）。旧版同时传人物+服装两张参考或只改文字模板时，模型要么不改衣服、要么把人脸/房间一起换掉。
- **人物写真（`portrait`）**：默认 natural 能保住眼镜/五官（`~/tela-output/test-image-portrait-natural.png`）；`--look real` 的 Realism People LoRA 可能把眼镜/发色弱化，WebUI 图片页「质感」默认已改为 **自然**。背景替换（`--recipe background`）用主体照 + 背景参考两张参考图，实测保留主角脸/眼镜/衣服/姿势换成卧室背景（`~/tela-output/test-image-background-real.png`）。T2I/自由多图沿用同一命令路径（T2I 1024² 实测 18.9 秒）。
- 支持尺寸预设：`square`(1024x1024)、`portrait`(1024x1536)、`story`(864x1536)、`landscape`(1536x864)、`hd`(1536x1536)、`2k`(1536x2048)、`4mp`(1792x2240)、`16mp`(3552x4736，原生大图，3060 上很慢)；也可直接 `WxH`（32 的倍数，256–4736，≤16MP）。
- 图片任务与视频任务共用 WebUI 队列（一次只跑一个）；`tela-image` 和 `tela-motion` 渲染前都会自动调用本机 `tela serve` 的 `POST /free` 释放它占用的显存。
- 仍可用 Ref2VA 抠 4–8 MP 静帧（`--frames 1` + `--sampler euler --steps 25 --shift 3/3`），但精细人像/换装/背景优先用 H3-Image。

## 3. 人物照片 + 舞蹈视频动作迁移

### 3.1 最简单：Ref2VA 换人（单遍，推荐先用这个）

```bash
tela-motion \
  --photo ~/Photos/person.png \
  --video ~/Videos/dance.mp4 \
  --look real \
  --out ~/tela-output/dance-swap.mp4
```

它会：自动把 `<Picture 1>` 给照片、`<Video 1>` 给舞蹈视频；自动套 6 段换人模板 prompt（舞蹈视频有声音就 `--audio forced` 原声照搬，静音就 `--audio none`）；用 6 步 Pika；`--look real` 叠 Realism People 0.6。

常用选项：
- `--preset anyflow` 4 步更快；`--preset pika8` 用 lcm 8 步（X 帖子的采样设置）。
- `--size 0.70mp`（显存/速度更稳）或 `--size 720x1280`；不传默认 `0.92mp`，宽高比跟舞蹈视频。
- `--frames 107` 只截前 4.5s（短一点迭代快；不传会自动按视频长度并向下对齐 `17k+5`）。
- `--look tiktok` = Realism 0.5 + TikTok 0.6 + Handheld 1.2；也可单独 `--realism 0.6 --tiktok 0.4 --handheld 1.2 --character-swap 0.4`。
- `--phone` 额外产出 `<名字>-phone.mp4`（1080p 竖屏/横屏、CAS 锐化 + 胶片噪声 + bt709 faststart，等同 ComfyUI 的 `h3-phone-1080p` 配方）。
- 自定义提示词：`--prompt-file my.txt`（里面用 `<Picture 1>` / `<Video 1>` / `<Audio 1>`）。每个输出旁边会留一份 `.prompt.txt`、`.stage1.prompt.txt`、`.stage2.prompt.txt` 方便回看/复用。
- `--dry-run` 只打印将执行的 `tela` 命令，不跑。

### 3.2 X 帖子的两阶段锁脸流程（`--two-pass`）

X 帖子的核心参数：一采稳重锁动作 + 换人打底（0.70 MP、lcm 8 步、`video_shift 12`、Pika Flex 1.0 + Character Swap **0.65**）；二采 3D Latent 放大到 1.5 MP + 低 denoise 0.28 精修去油光（euler 4 步、Pika 8-step HD **0.60**、**只喂参考图、不再喂参考视频**）。

Tela 没有 ComfyUI 的 Mie-Tela 节点，但等价流程已经封进 `tela-motion --two-pass`（两遍 `tela render`）：

```bash
tela-motion \
  --photo ~/Photos/person.png \
  --video ~/Videos/subway.mp4 \
  --two-pass --frames 243 \
  --out ~/tela-output/subway-swap-1.5mp.mp4
```

| 阶段 | X 帖子（ComfyUI / 5090） | 本机 Tela 实现 |
|---|---|---|
| 一采分辨率 | 0.70 MP | `--size 0.70mp`，宽高比跟视频（默认 `--two-pass` 自动用 0.70mp） |
| 一采采样 | lcm / 8 steps / shift 12 | `--preset pika8`（lcm 8 步，shift 12/3）；也可 `--preset pika`（Pika 官方 6 步 knots）或 `--preset anyflow`（4 步最快） |
| 一采 LoRA | Pika Flex ref2va 1.0 + Character Swap 0.65 | `pika_h3_flex_ref2va_v1_bf16:1.0:branch` + `h3_character_swap_v1.5:0.65:branch`（可用 `--character-swap` 改） |
| 二采放大 | `minimax_h3_latent_upscaler_3d` 到 1.5 MP | 默认 `--refine-mode canvas`：第二遍 `--canvas stage1.mp4 --size 1.5mp --denoise 0.28`（像素重采样 + 低 denoise 重绘，可按 X 帖子切到 HD LoRA、只喂参考图）；想用 3D 潜空间放大可 `--refine-mode latent`（`--latent-upscaler …:denoise=0.28:steps=4:euler:size=…` + 全白 mask，Tela 会连带重跑一遍 stage1） |
| 二采采样 | euler / 4 steps / denoise 0.28 | `--sampler euler --steps 4`，denoise 0.28 写在 `--latent-upscaler` 的 `:denoise=`（`--refine-denoise` 可调） |
| 二采 LoRA | Pika Flex turbo 8-step HD 0.60 | `pika_h3_flex_turbo_8step_hd_ref2va:0.6:branch`（`--refine-hd-lora` 可调） |
| 二采参考 | 只喂参考图（不喂参考视频） | `--ref photo:0.92mp`，`--canvas` 接第一遍成片，不再带 `<Video 1>` |
| 二采显存 | VAE TileShare + 26 GB 预算 | Tela 自带分块/流式 + `--vram-budget 6gb`（12 GB 卡上可跑） |

说明：
- Tela 的 `--latent-upscaler` 带 `--canvas` 做 refine 时必须同时给 `--mask`（脚本的 `--refine-mode latent` 会自动生成 1×1 全白 mask），而且 Tela 的 refine 模式不会跳过 stage1（只有 TaoMate-RefVSR 的 upscale-only 才跳过），等于先重跑一遍一采再放大——所以默认用 **`--refine-mode canvas`**（两条 `tela` 命令，第二遍 `--canvas stage1.mp4 --size 1.5mp --denoise 0.28` 直接低 denoise 重绘到 1.5MP，同样换 HD LoRA、只喂参考图、保留第一遍音频）。`--latent-upscaler minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors` 仍可用在单条命令的两段生成（同 LoRA 栈）。
- 二采只给参考图 + 低 denoise，能压掉廉价 AI 塑料油光、补肤质发丝，同时不抢原片的微表情和手部动作。**换人 LoRA 不要拉满（0.65 左右）**是 X 帖子的关键经验，一采里动作/手部/手机遮挡越复杂越明显。
- 10 秒 243 帧在 3060 上会很久（5090 都分层跑）；先用 `--frames 39` / `73` / `107` 小样确认人物/动作/锁定正常，再跑整段。`--keep-stage1` 保留一采中间文件，方便只重跑二采。
- 如果一采用 lcm 8 步不配 Pika 的 6 步 knots（X 的写法），脚本在 `--preset pika8` 下**不传 `--knots`**、只传 `--shift 12/3 --steps 8`；想严格用 Pika 官方 6 步就 `--preset pika`。

### 3.3 骨架引导（ControlNet，必须 INT8 主模型）

**重要限制（Tela 源码写死）**：`--controlnet` 只支持 INT8/BF16 DiT，**不能和 INT4 主模型一起用**；而且要求单遍（不能开 `--step-cache`、`--ref-cache`、`pcrg`、`--window-frames`、`--canvas` 等）。所以骨架模式已自动切到 INT8 权重 `minimax_h3_ref2va_pruned_int8_convrot.safetensors`（21 GB，靠 NVMe 流式 + 6 GB 显存预算）并且文本编码器仍用 W4A8 INT4 省显存。

1) 先抽骨架（脚本已实测：`dancer_field_pose.mp4` 39 帧 → 1024×586 39 帧 H.264，36 秒，含模型首次加载）：

```bash
~/bin/comfyui-h3.sh start      # 需要 ComfyUI 的 SDPose 节点
tela-pose ~/Videos/dance.mp4 -o ~/Videos/dance-pose.mp4 --frames 107
```

`tela-pose` 用 ComfyUI 里的 `SDPose wholebody` + `RT-DETR`（`sdpose_wholebody_fp16.safetensors`），把单个人体转成 Fun ControlNet 能吃的骨架视频（黑底彩色骨架，1024 长边，24fps）。默认取整段并对齐到 `17k+5`、最多 651 帧（27.1s，因为 ControlNet 不支持窗口）；想只取一段用 `--frames`、`--start`。多人场景默认只取最大的一人（`--max-detections` 可改）。

2) 用骨架驱动照片里的人：

```bash
tela-motion --mode pose \
  --photo ~/Photos/person.png \
  --video ~/Videos/dance.mp4 \
  --pose-video ~/Videos/dance-pose.mp4 \
  --frames 107 \
  --out ~/tela-output/dance-pose.mp4
```

骨架模式会自动用 INT8 主模型 + `minimax_h3_fun_controlnet_union_2.0_pruned_int8_convrot:1.0:0.0:1.0` + `--control`（`--controlnet-strength` 可调，默认 1.0 从头到尾），原舞蹈视频的音轨通过 `--audio <video>` 保留。想换采样可传 `--sampler/--steps`、`--realism/--tiktok/--handheld` 等；骨架模式不能用 `--two-pass`（ControlNet 与两段潜空间放大互斥）。

ComfyUI 里原本就有一套已经调好的动作迁移工作流（`ComfyUI/user/h3/api/motion_transfer.api.json` + `H3PoseAlign` 对齐骨架到照片里人物的位置/脚底），也能直接用；配合 `--look real` 与 `--phone` 可以达到写实质感。Tela 骨架模式目前不做 `H3PoseAlign` 那种自动对齐——照片尽量用全身、构图接近的原视频；否则骨架大小/位置会按 `--control` 的中心裁切直接套到画面。

### 3.4 写实 / 抖音质感：LoRA、提示词、手机后处理

已有可用的本地 LoRA（无需再下载）：

| 用途 | 文件 | 推荐强度 | 备注 |
|---|---|---|---|
| 写实皮肤/手机实拍感 | `h3-realism-people-t2v-i2v-r2v.safetensors` | 0.6（I2V/换人），0.8（首帧 I2V） | 触发词 `r34l1sm`；`--realism` 或 `--look real` 会自动加触发词 |
| 抖音/IG 社交视频审美 | `ig_tiktok_aesthetic_h3_lora_v2_500.safetensors` | 0.4–0.8 | `--tiktok`（`--look tiktok` 默认 0.6） |
| 手持晃动/抓拍感 | `handheld_h3_100.safetensors` | 1.2–1.7 | `--handheld`（`--look tiktok` 默认 1.2） |
| 换人（两段一采用） | `h3_character_swap_v1.5.safetensors` | 0.65 | `--character-swap 0.65` / `--two-pass` 默认 |

Tela 官方技能文档也提了第三方 `MMH3-RealismSlider-V1.safetensors`（INT4 用 `:0.5:branch`、INT8 用 `:0.5`）可选；本机没下（HuggingFace 没有公开模型名，Civitai 可搜），本机已有的 `h3-realism-people` 就是 fal 官方推出的 Realism People LoRA，已够用。

提示词层面（`skills/tela/models/minimax-h3.md`）比堆 LoRA 更影响“实拍 vs AI 塑料感”：
- 避免 `cinematic / photorealistic / hyperrealistic / 8K / masterpiece / epic`、黄金夕阳光晕、浅景深奶油虚化、塑料磨皮、青橙 HDR。
- 要写：阴天窗光/室内顶灯等**平光**、手机深景深或 28–35mm 纪实镜头、轻微自然手持漂移、哑光低对比手机曝光、可见毛孔/碎发/棉布纹理。
- 镜头要具体写：景别/机位 + 运动动词 + 方向 + 幅度 + 跟随主体；不要写“动态运镜/电影感运镜”。

**手机成片后处理**（`--phone` 自动做，等同 ComfyUI `h3-phone-1080p.json` 的 ffmpeg 链）：

```
scale 长边→1080（lanczos，竖屏→竖屏 1080、横屏→高 1080 裁 16:9 居中）
→ cas=0.35 轻锐化
→ noise=c0s=4:c1s=2:allf=t+u（胶片颗粒/时域噪声）
→ bt709 色彩矩阵 → libx264 CRF17 slow high profile g48 aq-mode3 yuv420p + AAC 192k + faststart
```

`tela-motion --phone` 会在原输出旁生成 `<name>-phone.mp4`，不会改原片。想自己调色/加字幕，可先出 `--crf 12` 的母版再用 ffmpeg 做手机化。

### 3.5 多人替换（多张参考照）

`--photo` 可以重复多次（WebUI 里最多 4 张），第 i 张照片自动对应 `<Picture i>`，视频仍是 `<Video 1>`；内置六段式 Prompt 会把每个 `<Subject i>` 绑定到对应照片，并用 `--hint` 说明它替换画面里的哪个人。

```bash
tela-motion \
  --photo ~/Photos/man.png   --hint "the man on the left wearing a black shirt" \
  --photo ~/Photos/woman.png --hint "the woman on the right wearing a white dress" \
  --video ~/Videos/group.mp4 \
  --frames 107 --size 0.70mp --preset pika --look real \
  --out ~/tela-output/group-swap.mp4
```

- `--hint` 按 `--photo` 出现顺序一一对应，可只给部分；不填时双人默认「左边的人 / 右边的人」，三人默认「左 / 中 / 右」，但**强烈建议明确写位置+服装/发型**（英文更稳）。
- `--two-pass` 直接支持多人（两遍都会带全部人物参考照）；`--mode pose` 骨架模式目前只支持 1 张照片。
- 限制：多参考 Ref2VA 不是逐人脸检测替换，模型靠 prompt 理解「照片 ↔ 视频里的人」。**2 人**一般可用；**3 人及以上**、交叉走位、遮挡、背身/侧脸多时容易身份混淆、漏换或特征融合。最稳的方案是按镜头拆开，或逐个用 `tela render --canvas/--mask` 区域重绘；需要时再扩展遮罩流程。
- 自定义 Prompt 可用 `--prompt-file` 覆盖内置模板（此时请自己写清 `<Subject i>`、`<Picture i>`、`<Video 1>` 的对应关系）。

### 3.6 视频常用功能：人物换装 / 背景替换 / 角色迁移

WebUI 视频页「生成方式 / 常用功能」提供 5 种模式（CLI 对应 `tela-motion --mode ...`）：

| 功能 | WebUI / CLI | 输入 | 引用绑定 |
|---|---|---|---|
| 角色迁移 / 换人 | `--mode swap`（默认，可 `--two-pass`） | 视频 + 1–4 张人物照（`--hint` 说明位置） | 人物照 = `<Picture 1..N>`，视频 = `<Video 1>` |
| 人物换装（只换衣服） | `--mode outfit --outfit-photo 服装图` | 视频 + 服装参考图（必填，不收人物照） | 原视频作 canvas，逐帧衣服遮罩；服装 cutout = `<Picture 1>` |
| 背景替换 | `--mode background --background-photo 背景图 [--background-desc 描述]` | 视频 + 背景参考图（必填；保留视频原人物） | 背景 `<Picture 1>`；用 MediaPipe 人物蒙版 + `--canvas/--mask` 只重绘背景 |
| 两阶段锁脸 | `--two-pass` | 视频 + 人物照 | 一采 0.70mp 换人 + 二采 1.5mp 精修 |
| 骨架动作迁移 | `--mode pose` | 视频 + 1 张人物照 | 骨架 ControlNet |

```bash
# 人物换装（只换衣服：保留视频原人物脸/动作/背景/原声，不换人；要换人用默认 swap 模式）
tela-motion --mode outfit \
  --outfit-photo ~/Photos/denim_shirt.png \
  --video ~/Videos/dance.mp4 --frames 107 --size 0.70mp \
  --out ~/tela-output/outfit-swap.mp4

# 背景替换（保留视频原人物，只换背景；建议写一句背景描述，效果更稳）
tela-motion --mode background \
  --background-photo ~/Photos/beach.png \
  --background-desc "sunny beach with blue sea, white sand, soft afternoon light" \
  --video ~/Videos/dance.mp4 --frames 107 --size 0.70mp \
  --out ~/tela-output/bg-replace.mp4
```

- **人物换装（只换衣服）**：`outfit` 不再接收 `--photo`（要换人用角色迁移/两阶段）。流程与背景替换同款 canvas/mask，但蒙版相反：截取前 N 帧做成 canvas → `outfit_mask_frames.py` 用 MediaPipe multi-class + hand landmarker 生成逐帧「衣服可编辑区」蒙版（白=人物脸以下、排除脸/眼镜/手；黑=脸/头发上方/手/背景）→ 服装参考经 `garment_cutout.py` 裁成纯衣服 cutout → Tela `--canvas canvas.mp4 --mask mask.mp4:feather=8 --denoise 1.0 --ref <garment-cutout>:0.92mp`，音频用 canvas 里的原声。实测 `video_双马尾_0.mp4 + mlgirl.png` 5f 0.70mp 37.5 秒，原人物脸/双马尾/动作/厨房背景/原声保留，白色长袖换成参考里的白色背心（`~/tela-output/test-video-outfit-masked-5f.mp4`）；旧的单遍 Ref2VA `--mode outfit` 实测完全不换衣服（模型只跟视频里的原服装走），已弃用。
- 限制（换装）：逐帧 MediaPipe 分割在手臂交叠、长发遮住大片衣服或人物被严重遮挡时可能漏改/边缘轻微抖动；服装 cutout 会保留参考图里整套可见衣服（如模特上身背心+下身裤子），平铺商品图没有人物上下文会自动回退成整张商品图；长视频逐帧蒙版约 0.05–0.1 秒/帧。
- **背景替换**：`background` 不接收 `--photo`（始终保留视频原人物）。流程：截取前 N 帧做成 canvas → MediaPipe Selfie Segmenter 生成每帧人物蒙版（背景白、人物黑）→ Tela `--canvas canvas.mp4 --mask mask.mp4:invert:feather=8 --denoise 0.95 --ref 背景图` 只重绘背景。蒙版生成很快（~0.03 秒/帧，107 帧约 3 秒）；`--background-desc`（WebUI 的「背景描述」输入框）可写清目标场景/光线/材质，不写时只用 `<Picture 1>` 通用描述，背景跟随度会弱一些。`--size` 默认 0.70mp。需要 `TELA_MASK_PYTHON`（默认 `~/tools/replica-eval/.venv/bin/python`，含 mediapipe+opencv）。
- 提示词可由 `--prompt` / `--prompt-file` 覆盖；可叠加 `--look real|tiktok`、`--preset`、`--module` 等现有选项（`--preset anyflow` 也可）。
- 写实质感：视频页「真实质感」下拉内置 Realism People（`--look real`）与 TikTok（Realism + IG/TikTok aesthetic + Handheld）；图片页也有「质感」下拉（`自然` / `真人实拍` = Realism People 0.6 / `手机随手拍` = Realism 0.5 + IG/TikTok 0.5），对应 `tela-image --look`。Sentinel7/h3 目录没有通用的非成人写实图片模块（写实类只有两个 NSFW，默认隐藏；扩展模块只叠加到视频任务）。
- 限制：服装/蒙版边缘极复杂、遮挡严重时可能需重跑或换参考图；背景替换依赖人物蒙版，多人/大幅遮挡场景可能把部分背景锁在蒙版里。

### 3.7 扩展模块（Sentinel7/h3 可选 LoRA，按需下载）

来自 <https://huggingface.co/Sentinel7/h3>（标注 `not-for-all-audiences`，106 个 LoRA、共 43 GB）。本机**不预装**，只在选中时按需下载单个文件到 `~/.tela/models/loras/sentinel7/<id>__<name>.safetensors`；目录里的 106 条元数据已缓存，默认只展示 12 个非成人模块，其余 94 个成人向模块默认隐藏（`--all` 或 WebUI 勾选「显示成人向」，下载/提交前仍需确认）。

**CLI：**

```bash
tela-module list                 # 默认 12 个非成人模块（✓ 表示已下载）
tela-module list --all           # 全部 106 个（含成人向）
tela-module list --search swap   # 搜索
tela-module info 3412620         # 详情：大小/标签/触发词/推荐权重/URL
tela-module download 3412620                 # 下载单个（~77 MB）
tela-module download 3228867 3246346         # 多个
tela-module download --all-safe              # 下载全部 12 个非成人模块（约 2.4 GB）
tela-module download <id> --nsfw             # 成人向模块需显式 --nsfw
tela-module remove <id>                      # 删除本地文件（保留目录元数据）
tela-module path 3412620                     # 打印（必要时先下载）本地路径
```

**在换人 / 两阶段 / 骨架命令里叠加**（`--module` 可重复；可写 `ID[:权重[:scope]]`，权重默认取模块推荐值，scope 默认 `branch`）：

```bash
tela-motion --photo mepose.WEBP --video dance.mp4 --frames 107 \
  --module 3412620:0.8 \
  --out ~/tela-output/swap-bfs.mp4

# 动作增强（Motion Booster V2，简短触发词会自动加到 Prompt 最前面；--no-module-triggers 可关）
tela-motion --photo mepose.WEBP --video dance.mp4 --frames 107 \
  --module 3228867:0.7 --out ~/tela-output/swap-motion.mp4
```

- 模块选择会写入发给 `tela render` 的 `--lora <绝对路径>:<权重>:<scope>`，与 Pika 底模 LoRA、Realism/TikTok 等一起叠加；**不建议一次叠很多个**（显存/画质都会受影响）。
- 触发词：目录里短触发词（≤40 字符且为纯 ASCII，如 `dynv2`、`doing the zero-two dance`）标记 `auto_trigger`，`tela-motion` 默认自动前置（和 Realism 的 `r34l1sm` 一样）；长模板触发词（如 BFS 角色替换）不自动注入，内置六段式 Prompt 直接可用。
- 非成人可选项（部分）：**BFS 角色替换 v1.1**（id `3412620`，80.7 MB，推荐先试）、BFS v1.0（`3401556`，620 MB）、BFS Head Swap（`3352167`）、**H3 Motion Booster V2**（`3228867`，155 MB，触发词 `dynv2`）、Ref2VA Motion V2（`3246346`）、Motion Booster Anime（`3299686`）、Timefreeze（`3383271`）、Zero-Two / Hip Sway / Hip Gyration 舞蹈动作（`3264304`/`3264303`/`3257629`）、Side Splits Start（`3428248`，FL2VA）、Bobby's General Purpose H-LoRA（`3270361`）。
- 成人向模块：用 `tela-module list --nsfw` 或 `--all` 查看元数据；符合当地法律并确认用途后，CLI 加 `--nsfw`、`tela-motion` 加 `--allow-nsfw`，或 WebUI 里勾选显示并确认下载/提交。请勿生成违法或未经同意的内容。
- 磁盘：仓库合计约 43 GB，本机空间有限，**只下需要的**；`tela-module download` 和 WebUI 下载前都会检查可用空间（需求 + 1 GB 余量），下载使用 `curl -C -` 可续传，先写 `.part` 再原子改名。
- 维护：HuggingFace 仓库更新后跑 `python3 ~/tools/tela/sync_modules.py --refresh` 重新生成 `extended_modules.json`（README 缓存在 `/tmp/h3-readmes`，进程重启会丢）。

## 4. 常驻服务与 WebUI

### 4.1 `tela serve`（systemd 用户服务）

- 单元文件：`~/.config/systemd/user/tela-serve.service`
- 监听：`127.0.0.1:8770`（Tela 默认 `8765` 已被 VibeHub 桥接占用，所以换 8770）
- 启动参数：Ref2VA INT4 主模型、`--quant dit=w4a8 --quant text=w4a8`、`--spark on`、`--vram-budget 6gb`、`--preview off`、`--start-free`（启动不加载权重，首个请求才加载）、`--idle-unload-seconds 300`（空闲 5 分钟释放显存）、`--allow-local-paths`（本机 127.0.0.1 调试用）、`--work-dir ~/.cache/tela-serve`。

```bash
export XDG_RUNTIME_DIR=/run/user/1000 DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus
systemctl --user status tela-serve.service
curl -s http://127.0.0.1:8770/health
curl -s http://127.0.0.1:8770/v1/models

# OpenAI 兼容异步视频接口（详见 https://github.com/sfumato-ai/tela/blob/main/docs/cli.md 的 Persistent Server）
curl -s -X POST http://127.0.0.1:8770/v1/videos \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"...","refs":["/abs/photo.png:0.92mp","/abs/dance.mp4"],"frames":73,"size":"0.70mp"}'
```

> 注意：`tela serve` 和 WebUI 里的 `tela-motion` 共用同一块显卡。WebUI 任务开始前会自动调 `POST /free` 让 serve 释放显存；`--idle-unload-seconds 300` 也会在空闲时自动释放。

### 4.2 本地 WebUI（`http://127.0.0.1:8771`）

- 单元文件：`~/.config/systemd/user/tela-webui.service`；桌面入口：应用菜单「Tela H3 视频工作台」或 `~/tools/tela/open_webui.sh`
- 后端：`~/tools/tela/webui.py`（Python 3 标准库，无 pip 依赖），状态目录 `~/.local/state/tela-webui/`（`jobs.json` + 上传文件），输出目录 `~/tela-output/webui/<任务id>/`
- 功能：
  - **顶部两个 Tab**：`视频生成` / `图片生成 · H3-Image`；任务队列在右侧常驻，视频与图片任务顺序执行
  - 视频页：上传参考视频 + 人物照片（角色迁移/两阶段最多 4 张，骨架仅 1 张；换装/背景模式不需要人物照且隐藏照片区）；多张照片时每张有「位置说明」（`--hint`）
  - 视频生成方式：**角色迁移 / 换人**、**人物换装**、**背景替换**、两阶段锁脸、骨架动作迁移（骨架模式自动起停 ComfyUI，只支持 1 张照片）；换装模式出现「服装参考图」上传槽并隐藏人物照片区（只换衣服保留原人物），背景模式出现「背景参考图 + 背景描述（可选）」并隐藏人物照片区（保留视频原人物）
  - 图片页：文生图 T2I / 参考图改图（角色写真·迁移、人物换装、背景替换、自由多图）；参考图槽显示 `<Picture N>` 编号；推荐模板（换装模板按遮罩重绘改写：`<Picture 1>` 仅作服装参考、保留人物脸/手/背景）、质感下拉（默认自然 / 真人实拍 / 手机随手拍）、尺寸预设 + 自定义 WxH、种子
  - 选项：预设、写实质感、尺寸、帧数（留空自动对齐 17k+5）、种子、手机 1080p 版、自定义 Prompt、二采尺寸
  - **扩展模块**：搜索/分类筛选、默认隐藏成人向（勾选后显示）、单个下载（带进度条、可删除/续传）、选择后调权重（默认推荐值，0.05–1.5），随任务传给 `tela-motion --module`
  - 单任务顺序队列、实时状态/进度/日志、取消任务、成片与手机版在线预览和下载；任务记录重启后保留
  - 顶部显示 `tela serve` / ComfyUI 状态，可一键让 `tela serve` 释放显存
- 常用管理命令：

```bash
systemctl --user restart tela-serve.service tela-webui.service
journalctl --user -u tela-serve -f
journalctl --user -u tela-webui -f
```

## 5. 12 GB 显存 / RTX 3060 经验

- 用 `--vram-budget 6gb`（脚本默认）；卡上常驻浏览器/语音模型会占 4 GB 左右，`tela doctor` 会显示 `free`。真的很紧可 `4gb`（更慢，但能跑）。
- 第一次跑会花时间载入/转换/缓存（text encoder 14.7 GB + DiT 11.8 GB；INT8 21 GB 走 NVMe），之后会复用 `~/.cache/tela/w4a4` 的缓存。`~/.cache/tela/spill` 可删。
- 时间：3060 上 5 秒（107–124 帧）0.7–0.92 MP 的 6 步 Pika / 4 步 AnyFlow 通常几分钟级；10 秒 243 帧或 INT8 21 GB 流式会明显更久。先用小 `--frames` + `--size 0.70mp` 试通再拉长。
- 显存不够时 Tela 会自动窗口化（`--window-frames`），窗口化会关掉 `--ref-cache`/`--step-cache`；Ref2VA 长视频可显式 `--window-frames 124 --window-blend pin`（不要用 `average`/`warmup` 配 `dpmpp_*`/`er_sde` 等单步历史采样器）。
- 采样器：`lcm`（Pika 6 步）、`euler`（AnyFlow 4 步、LightX2V 8 步、精修）、`piflow`、`res_multistep`、`dpmpp_2m` 等；`--steps` 和 `--knots` 不要同时给（除非用官方 knots 的预设写法）。
- 磁盘：当前 `~/.tela/models` 约 70 GB（含 21 GB INT8）；不够时可删 `minimax_h3_ref2va_pruned_int8_convrot.safetensors`（放弃 Tela 骨架模式，ComfyUI 骨架仍可用）和 `~/.cache/wowtype-lm` 等无关缓存。

## 6. 已验证 / 回滚

实测记录（2026-12-25，RTX 3060 12 GB，`--vram-budget 6gb`，`--preview off`）：

- **模型完备性**：`tela pull ref2va --quant dit=w4a8 --quant text=w4a8 --offline` 4/4 `[ok]`；`tela doctor` 识别 3 个主模型（Ref2VA INT4 / FL2VA INT4 / Ref2VA INT8）、text_encoder=1、vae=2、lora=10，ffmpeg ok。全部下载完成后磁盘剩约 27–28 GiB。
- **Ref2VA 换人（单遍 Pika 6 步）**：5 帧 544×960（0.50 MP）约 38–53 秒；22 帧 640×1152（0.70 MP）约 91 秒（DiT 63.5s + 编解码）。`--ref photo:0.92mp --ref video` + 6 段模板 prompt 正常换人并保留舞蹈动作/原声。
- **用户测试素材**（`~/Downloads/comfy-test-source/mepose.WEBP` + `video_双马尾_0.mp4`，`--look real --phone --frames 73 --size 0.70mp`）：73 帧 640×1152、3.04 秒、232 秒（DiT 179s / 解码 22s / 编码 13s）；人脸、眼镜、发型、黑色露肩衣服都换成 mepose 的人，动作/手势/节奏来自双马尾视频；`-phone.mp4` 输出 1080×1920 8.1 MB。产物在 `~/tela-output/test-mepose-swap-73f.mp4` / `-phone.mp4`。
- **照片选取教训**：用 1344×896 的纯脸部特写（`example_freckled_curly_girl.png`）去换街头全身舞者时，模型没有换脸（保留了原舞者）；换成竖构图半身/全身照（`ref_person_gesture.png` 或 `mepose.WEBP`）立即正常。**换人请用与目标视频景别相近的竖构图半身/全身照，不要用大头特写。**
- **风格 LoRA 叠加**：Pika 6 步 + Realism 0.5 + TikTok 0.6 + Handheld 1.2 + Character Swap 0.65 同时加载成功（5 帧 0.50 MP / 44 秒）。
- **FL2VA 首尾帧**：INT4 FL2VA + 本地硬链接的 LightX2V 8 步 LoRA（`:branch`）+ 首帧/尾帧各一张，5 帧 736×1312（0.92 MP）72 秒，关键帧编码 568 ms，输出正常无音轨（`--audio none`）。
- **两阶段 `--two-pass`（X 帖子流程）**：一采 Pika 8 步 lcm + Character Swap 0.65（5 帧 512×896，45 秒）；二采 `--canvas stage1.mp4 --denoise 0.28 --steps 4 --sampler euler --lora pika_h3_flex_turbo_8step_hd_ref2va:0.6:branch --ref photo` 仅喂参考图（5 帧，29 秒，采样仅 3.8 秒）；两遍产物与音频都正常。
- **骨架 `--mode pose`（ControlNet）**：`--checkpoint minimax_h3_ref2va_pruned_int8_convrot.safetensors --quant dit=int8 --quant text=w4a8`（文本编码器可以继续用 INT4，已实测通过）+ `--controlnet minimax_h3_fun_controlnet_union_2.0_pruned_int8_convrot:1.0:0.0:1.0 --control pose.mp4`，5 帧 960×544（0.50 MP）76 秒；50/50 块流式读 NVMe，峰值显存 5.12 GiB；输出画面按骨架动作生成。`tela-pose` 抽骨架实测见上（36 秒 / 39 帧）。
- **手机后处理 `--phone`**：在真实测试输出上跑通，1080×1920 + AAC 192k + faststart；ffmpeg 滤镜链在本机 ffmpeg 8.0.1 验证无报错。
- **完整视频 260 帧**（`mepose.WEBP` + `video_双马尾_0.mp4`，`--frames 260 --size 0.70mp --preset pika --look real --phone`）：260 帧 10.83 秒、640×1152、H.264 + AAC，**1350.1 秒（22.5 分钟）**，自动 3 窗口联合（每步 170–277 秒），DiT 1245.1s / encode 25.3s / decode 49.4s，峰值显存 5.21 GiB；`-phone.mp4` 为 1080×1920 26 MB。抽帧检查 0.5/4.5/5.0/9.0/10.5 秒，人脸、眼镜、发型与服装全程一致，窗口接缝正常。产物 `~/tela-output/test-mepose-swap-full.mp4` / `-phone.mp4`。
- **多人替换**：`tela-motion` 支持重复 `--photo` + 每张对应 `--hint`，内置 `<Subject N>` / `<Picture N>` 六段式 Prompt；CLI `--dry-run` 和 WebUI 多照片上传、提示词、`--module` 参数构建均验证通过。**双人 107f 完整出片尚未跑完**（首轮因 0.92MP 长任务占用 GPU 推迟，补测时被取消），需要时用 WebUI 或 `/tmp/test-webui-multi.mjs` 补测（素材 `ComfyUI/input/three_dance.mp4`，`kt.png` + `mepose.WEBP`）。
- **常驻服务 / WebUI**：`tela-serve.service`（8770，start-free，`/health` 200、`/v1/models` 3 个模型）；`POST /v1/videos` 实测 `refs=[ref_person_gesture.png:0.92mp, example_street_dancer.mp4]` 5 帧 544×960，35.3 秒完成，输出 185 KB。`tela-webui.service`（8771）headless Chrome 验证：两个 Tab、5 种视频模式、扩展模块搜索/下载/选中/权重、图片页玩法/参考图槽/模板、队列状态、输出预览和下载均无控制台错误。WebUI 端到端图片任务：人物换装（2 参考图，1024×1024，seed 42，`--realism`）约 43 秒，任务卡显示 `<img>` 预览和下载（`/tmp/webui-image-done.png`）；`tela serve` 与 CLI 渲染前自动 `/free`。
- **图片生成（H3-Image）**：模型下载 `minimax-h3-image-int4.safetensors`（11.78 GB）+ `ostris_h3_image_vae_fp16.safetensors`（1.17 GB，2D Image VAE）。T2I 1024×1024 实测 **18.9 秒**（DiT 5.6s，VAE 0.4s，peak 5.00 GiB），输出正常；**人物换装（遮罩重绘）** 928×1664 25.5 秒，只换衣服保留脸/眼镜/手/姿势/背景（`test-image-outfit-fixed2.png`）；**角色写真** natural 29.5 秒保留眼镜五官（`test-image-portrait-natural.png`），real LoRA 33.7 秒会弱化眼镜；**背景替换** real 43.7 秒保留人物与姿势、换成参考卧室（`test-image-background-real.png`）；自由多图走同一参考图路径。
- **视频常用功能**：`--mode outfit`（人物换装，遮罩重绘）`video_双马尾_0.mp4` 5f 0.70mp 37.5 秒，peak ~5.0 GiB，原人物脸/动作/背景/原声保留，衣服换成参考里的白色背心，输出 `~/tela-output/test-video-outfit-masked-5f.mp4`；旧 Ref2VA 方式实测不换衣服已废弃。`--mode background`（背景替换）用 MediaPipe Selfie Segmenter 生成逐帧人物蒙版（5 帧 1.21 秒，约 0.03 秒/帧）+ Tela `--canvas/--mask`。**最终版 `--background-desc` 实测通过**：`video_双马尾_0.mp4` 5f 0.70mp，42.5 秒，peak 5.04 GiB，原人物（脸/眼镜/衣服/动作）完整保留，背景从房间换成参考图里的卧室（橙色窗帘/床/木地板），输出 `~/tela-output/test-background-desc-5f.mp4`；WebUI 的「背景参考图 + 背景描述」已接通后端（旧标签页曾用前端兜底拼 Prompt）。
- **20.75 秒长视频实测**：WebUI 默认 0.92MP（→800×1216）、498 帧、Pika 6 步自动切成 28 个 39 帧窗口，总耗时 **3261 秒（54.4 分钟）**，6 步采样 3069 秒（596/584/474/472/469/469 秒），峰值显存 5.21 GiB。对比 10.83 秒 0.70MP（260 帧、3 窗口）22.5 分钟；15 秒 0.70MP 预计 35–45 分钟，0.92MP 约 55–65 分钟。
- **扩展模块（Sentinel7/h3）**：目录 106 个/42.96 GB（12 个非成人模块 + 94 个成人向默认隐藏）；`tela-module list/info` 正常；WebUI 下载 BFS 角色替换 v1.1（80.7 MB）成功；NSFW 未确认时 `/api/modules/download` 返回 400。**实拍渲染已验证**：WebUI 勾选 BFS v1.1 ×0.8（5f、0.50MP）成功加载 `lora_branch attached ... 1971.6 MiB` 并出片（54.8 秒，peak 5.18 GiB），输出 `~/tela-output/webui/20261225-042654-c21ae2/three_dance-swap.mp4`。顺带修了 WebUI 一个 bug：选中扩展模块时提示文字被当成阻塞项，导致「加入队列」按钮永久禁用；已把选中模块数改为非阻塞提示并实测提交成功。
- **图片质感 LoRA 实测**：H3-Image + `h3-realism-people...:0.6:branch` 加载成功（104 factor pairs / 125 MiB，1MP 23.7 秒），对比无 LoRA 画面细节/对比略高；`--look tiktok`（Realism 0.5 + IG/TikTok 0.5）也验证可加载出图。注意写实 LoRA 在 portrait 上可能弱化眼镜/发色，默认质感已改为 natural；换装/背景用遮罩或强保留上下文，real 也正常。

备注：`~/.cache/tela` 约 100 MB（prompt cache）；`~/.tela/models` 约 78 GB。如果不打算用 Tela 的 ControlNet 骨架模式，可以删掉 `~/.tela/models/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors`（20.97 GB）腾空间；ComfyUI 的骨架迁移工作流仍可照常用。

回滚（卸载 Tela 相关）：
```bash
# 停服务（记得先 export XDG_RUNTIME_DIR / DBUS_SESSION_BUS_ADDRESS）
systemctl --user disable --now tela-webui.service tela-serve.service
# 停 ComfyUI（如果为抽骨架开的）
~/bin/comfyui-h3.sh stop
rm -f ~/.local/bin/tela ~/.local/bin/tela-motion ~/.local/bin/tela-pose ~/.local/bin/tela-image ~/.local/bin/tela-module
rm -f ~/.config/systemd/user/tela-serve.service ~/.config/systemd/user/tela-webui.service
rm -f ~/.local/share/applications/tela-webui.desktop
systemctl --user daemon-reload
rm -rf ~/tools/tela ~/.tela            # 注意 ~/.tela 是硬链接，删了不影响 ComfyUI 原模型
rm -rf ~/.local/state/tela-webui ~/tela-output/webui ~/.cache/tela-serve
rm -f ~/.config/environment.d/90-tela.conf ~/.local/presets/{default,anyflow2-ref2va,anyflow2-t2va,viggle-remake}.txt ~/.local/presets/recipes.json
# 从 ~/.zshrc / ~/.bashrc 删「Tela MiniMax-H3」那几行
```
