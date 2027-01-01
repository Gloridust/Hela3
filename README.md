# Hela3 — Tela MiniMax-H3 本地视频 / 图片工作台整合包

Hela3 把本机跑 **Tela MiniMax-H3**（本仓库维护的 fork `Gloridust/tela` **v0.6.3+hela3.1**，已合并上游 PR #585 的 temporal-align 时间对齐）所需的自研脚本、WebUI、遮罩工具、预设、systemd 服务模板和**模型清单 / 一键下载器**收拢到一个仓库里；以后都维护这个仓库。

- **从零生成**：写一句中文，或者再给几张参考图（人物、服装、物品、场景），生成图片或带声音的视频。提示词会自动扩写。
- **基于视频的三条线路**：**动作迁移**（保留照片的人物、服装和场景，只借用视频的动作与原声）、**角色替换**（保留视频的场景、构图、动作和原声，把人物换成照片里的人，支持多人）、**换脸**（只改面部，头发、身体、衣服和背景都取自原视频）。三条线路都可以再做 2 倍超分，也可以单独放大一段视频。
- 图片：文字生图 / 参考图生图 / 换装 / 换背景 / 人物写真，默认约 1600 万像素。做好的图可以直接拿去「图片生成」视频或动作迁移。
- **时间对齐（新，默认关）**：动作迁移和角色替换可在高级设置里开启 Tela 0.6.3+ 的 `--temporal-align`（`redistribute` 或 `clock`，`redistribute` 支持 `mass/strength/cap/window/inside-mass` 调参和图片/视频主体遮罩的 `invert/grow/feather`），让参考视频的动作、口型和生成画面在时间上更对齐。默认 `off`，不改现有默认参数和速度。
- 进阶/旧版：视频两段锁脸、人物换装、背景替换仍保留在 `tela-motion` CLI 里；WebUI 展示从零生成、三条主线路和视频超分。WebUI 不展示 Sentinel7/h3 扩展包列表，只提供一个「成人向模块（一键启用）」开关；除只放大现有画面的视频超分外，所有视频模式（从零生成、换脸、动作迁移、角色替换）都支持叠加。
- 目标机器：Linux x86_64 + NVIDIA GPU，按显卡自动选参数（见 5.1），同一时间只跑一个 GPU 任务。
- **大模型不进 git**：仓库只带小脚本与 ~34 MB 的 MediaPipe 小模型；视频/图片大模型通过 `download_models.py` 一键下载，支持断点续传、SHA-256 校验、`HF_ENDPOINT` 镜像、分组下载。
- 本仓库是后续维护的唯一源头（旧 `~/tools/tela` 仅作为历史备份，install.sh 之后命令行与 WebUI 都使用本仓库代码）。

> 详细的旧版使用笔记在 [`docs/tela-reference.md`](docs/tela-reference.md)。本 README 是整合包入口；冲突时以本 README 和脚本 `--help` 为准。

---

## 1. 快速开始

```bash
# 1) 获取仓库（可放任意目录；本机沿用 ~/Documents/Github/）
git clone https://github.com/Gloridust/Hela3.git ~/Documents/Github/Hela3
cd ~/Documents/Github/Hela3

# 2) 安装 Tela 引擎 + 写 wrappers / 预设 / systemd / 桌面入口 / 遮罩 venv
bash install.sh --with-tela

# 3) 下载默认组合需要的全部模型（约 82 GB；可先 --dry-run 看计划）。不同显卡都用这一组
python3 download_models.py best --yes

# 4) 装扩写提示词的语言模型（约 6.6 GB，用 Ollama）。不装也能生成，但文字和参考图生成的效果会差一截
hela3 llm

# 5) 检查：最后一行必须是 all checks passed，这时默认效果就和我们调好的一样
hela3 doctor

# 6) 启动并打开 WebUI（http://127.0.0.1:8771/）
hela3 webui
# 或 systemctl --user start tela-webui
```

**要移植到线上服务**：先看 [`docs/production.md`](docs/production.md)，里面是每个功能的最终流程、参数和上线注意事项。

租用云端 GPU（AutoDL RTX 5090）时不用上面的步骤，见 [`docs/autodl.md`](docs/autodl.md)：一条命令部署和更新、回滚、5090 配置档、计费规则和空闲自动关机。

已经装过本机旧环境时：运行 `bash install.sh` 会把 `~/.local/bin/tela-*`、`~/.local/presets`、systemd 单元和桌面入口接到本仓库（旧文件自动留 `.bak-<时间>` 备份，**不会**动 `~/.tela/models` 和 `~/tela-output`）。如果复用旧 `~/tools/replica-eval/.venv`，install.sh 只建软链，不复制 855 MB 环境。

检查安装 / 模型是否齐全：

```bash
hela3 doctor
hela3 status
python3 download_models.py --check best
python3 download_models.py --check all --verify   # 全量 SHA-256（大文件较慢）
python3 download_models.py --list                 # 查看分组、模型 id、目标路径
```

---

## 2. 模型分组与一键下载

`manifest.json` 是唯一模型清单：记录每个文件的 HF repo、revision/path、目标目录、大小、SHA-256、许可证。`download_models.py` 只下载选中的组：

| 组 | 内容 | 约大小 |
|---|---|---:|
| **`best`** | **默认**：动作迁移（Motion Transfer v2.0）、角色替换 C2（Singularity v1.3 INT8 + Pika + Character Swap v1.5）、换脸、2 倍超分和图片用到的全部模型 | ~82 GB |
| `core` | C2 角色替换用的 Singularity v1.3 INT8 底模 + 旧的 INT4 组合（Ref2VA INT4 DiT、FL2VA INT4 DiT、Qwen3-VL 32B INT4 文本编码器、Video/Audio VAE、Pika Ref2VA LoRA、Pika 8-step HD LoRA、H3-Image INT4 DiT、Ostris Image VAE） | ~82 GB |
| `image` | 仅图片相关：H3-Image DiT + Ostris VAE + 共用文本编码器 + 两条图片可用 LoRA（与 `core` 有重叠） | ~27 GB |
| `styles` | Realism People、IG/TikTok Aesthetic、Handheld、Character Swap v1.5 LoRA | ~0.5 GB |
| `motion` | 动作迁移：INT8 Ref2VA DiT + Fun ControlNet Union 2.0（`~/.tela/models`）+ SDPose / RT-DETR（`ComfyUI/models`） | ~24 GB |
| `optional` | AnyFlow2 Ref2VA/T2VA LoRA、3D Latent Upscaler、Turbo LoRA（可选） | ~7 GB |
| `comfyui` / `scail2` / `qwen-image` | ComfyUI 工作流用的模型，见 [`docs/comfyui.md`](docs/comfyui.md)（不在 `all` 里） | 58 / 28 / 14 GB |
| `v2` | 新方案的 LoRA：Motion Transfer v2.0 + Head Swap（需要 INT8 底模，不在 `all` 里） | 0.7 GB |
| `upscale` | 2 倍超分：RelayVSR + SeedVR2 3B（不在 `all` 里） | 9.3 GB |
| `all` | 以上全部（含动作迁移）+ Tela 引擎（已装则跳过） | ~120 GB |
| `engine` | Tela v0.6.3+hela3.1 可执行文件（`Gloridust/tela` fork release，含 temporal-align；按驱动自动选 cu134/cu128，SHA-256 校验） | ~0.5–0.7 GB |

常用命令：

```bash
python3 download_models.py --dry-run core styles     # 只看会下什么
python3 download_models.py core --yes                # 只下核心
python3 download_models.py styles --yes
python3 download_models.py --id realism-people-lora --verify
python3 download_models.py motion --yes              # 动作迁移（视频动作 + 骨架提取）
python3 download_models.py all --yes                 # 一键全部（含引擎）
HF_ENDPOINT=https://hf-mirror.com python3 download_models.py core --yes
HF_TOKEN=hf_xxx python3 download_models.py --id image-int4   # gated 仓库需要 token
python3 download_models.py --dest-tela /data/tela-models core --yes
```

行为：
- 默认模型目录 `$TELA_MODELS`（`~/.tela/models`）。
- 目标文件存在且大小一致则跳过；`.part` 断点续传；下载完校验大小与 SHA-256 后原子改名；校验失败自动重试 3 次。
- 非交互环境需要 `--yes` 才会真正下载；`--check` 在缺文件时退出码 1（适合脚本/CI）。
- **Sentinel7/h3 模块不进 `all`**：它们是第三方按需 LoRA（部分 NSFW），用 `tela-module list/download` 单独管理，默认拒绝 NSFW；详见 §7。

**手动下载**：每个大文件的直链、大小、存放位置和许可证都在 [`docs/models.md`](docs/models.md)（由 `manifest.json` 生成，改清单后运行 `python3 download_models.py --markdown > docs/models.md`）。

**什么在仓库里**：脚本、网页、预设、ComfyUI 工作流和自写节点、四个 MediaPipe 小模型、服务模板。**什么不在**：模型权重、Tela 引擎、扩写提示词的语言模型、ComfyUI 本体，都有下载链接或安装命令。

---

## 3. 命令速查

安装后 `~/.local/bin/` 下会有：`tela`（引擎二进制）、`tela-image`、`tela-video`、`tela-motion`、`tela-module`、`hela3`、`tela-open-webui`。

### 3.1 从零生成：图片（`tela-image`）和视频（`tela-video`）

只写一句话就行，中文也可以；默认值就是实测效果最好的组合。

```bash
# 图片
tela-image "雨夜的小巷，一位穿黄色雨衣的女孩回头看镜头" --out rain.png
tela-image "她穿着图2的外套，背着图3的包，站在图4的书店里挑书" --ref person.jpg --ref jacket.jpg --ref bag.jpg --ref shop.jpg
tela-image --recipe outfit --ref person.jpg --ref jacket.jpg          # 换装：人物、姿势、背景不变
tela-image --recipe background --ref person.jpg --ref shop.jpg        # 换背景：光线跟着新场景走
tela-image "秋天公园长椅上，米色风衣，笑得很开心" --recipe portrait --ref person.jpg

# 视频（默认 5 秒，带环境声和音乐）
tela-video "清晨的海边，一只柯基追着浪花跑，跑到镜头前抖了抖身上的水"
tela-video "她把头发别到耳后，转身走开几步，回头对镜头笑" --image person.jpg      # 图片是第一帧
tela-video "她合上书，抬头微笑" --mode i2v --image start.jpg --image end.jpg             # 指定第一帧和最后一帧
tela-video "她穿着图2的外套走进图3的书店，抽出一本书翻开看" --mode r2v --image person.jpg --image jacket.jpg --image shop.jpg
# 用提示词改一段视频，或参考它拍新的（可再加最多 4 张 --image）
tela-video "把向日葵换成粉色玫瑰" --video flowers.mp4
```

- 图片：`--aspect 3:4`、`--quality fast`（约 400 万像素，更快）、`--size WxH`、`--look natural`。视频：`--seconds 2–15`、`--aspect`、`--silent`、`--upscale relayvsr`、`--phone`。
- 比例不写就自动选；换装、换背景和「图片生成」跟第一张图一致。
- 写「动漫」「水彩」这类画风时，会自动不加真人质感 LoRA。
- 要人物说话：写成 `她说：“今天天气真好。”`，台词会原样念出来，画面上不会有字幕。中文实测正确，两个人对话也行。要画面里出现文字（招牌等），把字放在引号里即可。
- 参考图每张只放一样东西效果最好：人物用正面清晰的照片，服装和物品用干净的商品图。

**自动扩写提示词**（`scripts/prompt_expand.py`）：H3 要用很长、有固定结构的英文描述，直接写一句话出来的画面会平淡、人物僵硬。脚本会让一个能看图的语言模型把一句话写成完整描述，每次 10–20 秒，写完立刻让出显存。

- 默认用本机 Ollama 里已装的、能看图的模型（2.5–13 GB 里选最大的）。优先用推荐的 `ornith-1.5:9b`，默认效果是用它调出来的；没有就运行 `hela3 llm` 安装。
- 用别的服务：设 `HELA3_LLM_URL`（OpenAI 兼容地址）、`HELA3_LLM_MODEL`、`HELA3_LLM_KEY`。这时你的文字和参考图会发给那个服务。
- 一个都没有时改用内置模板，能出图，效果差一些。`HELA3_LLM=off` 固定用模板。
- 已经写好的长英文提示词不会被改；`--expand off` 强制原样使用。实际用的提示词存在成品旁边的 `.prompt.txt`。

**用到的模型**：图片是 H3-Image INT4，文字生图加 Realism LoRA，有参考图时换成 Reference Fidelity LoRA；视频是 Ref2VA INT8 + Pika 6 步 + Realism，再用 RelayVSR 放大 2 倍，不需要另外下载文生视频模型。

**用时**（默认参数，含加载模型和扩写提示词，不超分；PRO 6000 的语言模型常驻显存，扩写只要 1–4 秒）：

| 内容 | PRO 6000 96 GB（2026-12-29） | 5090（2026-12-28，含超分，不含 10–20 秒扩写） | 3060 12 GB（同左） |
|---|---|---|---|
| 文字生成视频 | 15 秒片 124 秒 | 5 秒片 50 秒，10 秒片 103 秒 | 5 秒片 321 秒 |
| 图片生成视频 | 15 秒片 130 秒 | 5 秒片 54 秒 | 没测 |
| 3–4 张参考图生成视频 | 15 秒片 146 秒 | 5 秒片 71 秒，14 秒片 187 秒 | 没测 |
| 文字生图，1600 万像素 | 16 秒 | 13 秒 | 103 秒 |
| 多张参考图生图 | 24 秒 | 26 秒 | 没测 |
| 换装 / 换背景 / 写真 | 18–22 秒 | 17–21 秒 | 没测 |

处理视频的几条线路见 [`docs/autodl.md`](docs/autodl.md) 的实测数据。

视频成片约 90 万像素（竖屏约 864×1088），超分后宽高各 2 倍。已知的小毛病：人物快速转身时，手偶尔会错位一两帧，换个种子重做即可；图片里不重要的角落（例如脚下）偶尔不合理。

### 3.2 视频（`tela-motion`）

**不用指定 LoRA、模块或引擎**：命令行和 WebUI 的默认值就是目前实测效果最好的组合，只要给照片和视频。默认带写实质感（`--look real`），不要就写 `--look natural`。**默认不超分**，成片约 720p；要更清晰就加 `--upscale relayvsr`（多十几秒，宽高各 2 倍），网页在「清晰度」里选，接口写 `1080p`；已有的视频用 `--mode upscale` 单独放大。命令行默认处理整段视频，WebUI 在显存 20 GB 以上的机器上也默认处理整段（生成视频默认 10 秒），小显存默认只做前 3 秒；WebUI 还会多出一份手机质感版（命令行加 `--phone`）。

```bash
# 换脸（只换面部；照片要五官清楚）和 2 倍超分
tela-motion --mode face --photo face.png --video clip.mp4 --out ~/tela-output/face.mp4
tela-motion --mode upscale --video clip.mp4 --out ~/tela-output/clip-2x.mp4

# 角色替换（沿用视频场景/构图/动作/原声，把角色换成参考图角色；也可替换猫/动物等）
tela-motion --mode swap --photo person.png --video dance.mp4 --out ~/tela-output/swap.mp4
# 指定替换对象（猫/动物/动画或画面里有多人时建议写 --hint；单人也可用）
tela-motion --mode swap --photo person.png --hint "the cat on the left wearing a straw hat" \
  --video twocats.mp4 --out ~/tela-output/cat-to-person.mp4

# 动作迁移（保留图片人物/服装/场景，只借用视频动作与原声；不需要 ComfyUI）
tela-motion --mode motion --photo image.png --video dance.mp4 --out ~/tela-output/motion.mp4
# 旧的骨架方案 + 人脸精修（只对旧方案有用；加了 --face-fix 就会改用旧方案，INT8 机器不要加）
tela-motion --mode motion --photo image.png --video dance.mp4 --face-fix --out ~/tela-output/motion-facefix.mp4

# 多人替换（--photo 重复，--hint 说明各自替换谁；默认 C2 按照片顺序逐个替换）
tela-motion --mode swap --photo man.png --hint "the man on the left in black" \
  --photo woman.png --hint "the woman on the right" --video duo.mp4 --out ~/tela-output/duo-swap.mp4
# 更快的一次性多人替换（改用旧 ref2va 方案，可能只换到一个/混脸，适合人类清晰双人画面）
# 在命令末尾加 --single-pass-swap

# 两段锁脸（0.70MP 换人 + 1.5MP 低重绘精修；更慢，脸更稳）
tela-motion --mode swap --photo person.png --video dance.mp4 --two-pass --out ~/tela-output/swap-2p.mp4

# 旧版 CLI 模式（WebUI 已隐藏；换装/换场景建议先用图片页生成新图，再做动作迁移）
# tela-motion --mode outfit --outfit-photo garment.png --video dance.mp4 --out ~/tela-output/outfit.mp4
# tela-motion --mode background --background-photo scene.png --background-desc "cozy sunlit bedroom" \
#   --video dance.mp4 --out ~/tela-output/bg.mp4
```

通用选项：
- `--look natural|real|tiktok`：视频风格（real=Realism People 0.6；tiktok=Realism 0.5 + IG/TikTok 0.6 + Handheld 1.2）；也可 `--realism/--tiktok/--handheld/--character-swap` 单独调强度。角色替换默认带 `h3_character_swap_v1.5` LoRA：C2 默认方案用 1.0，旧的 mt2 / ref2va 方案用 0.65（`--character-swap` 可调，设 0 关闭）。
- `--preset pika|pika8|anyflow`、`--sampler/--steps/--knots`、`--size 0.92mp`、`--frames N`、`--seed`、`--prompt/--prompt-file`（默认作为完整提示词**整段替换**内置模板；要作为附加修改叠加到模板上写 `--merge-prompt`；旧的 `--replace-prompt` 仍兼容且等同于默认行为）。
- `--phone`：额外输出 1080p 手机感版本。
- `--face-fix`（仅 `motion`）：动作迁移成片后再跑一遍 Tela `--facefix` 裁剪重绘（OpenCV 自动生成逐帧人脸遮罩，跳过首帧保留原图；INT4 Ref2VA + `--denoise 0.80`，强调保留参考图身份/眼镜并保持成片表情口型），明显改善默认分辨率下全身小脸的五官糊/嘴部变形，约多花 1–2 分钟（73 帧实测约 2 分钟）；`--face-fix-denoise` 可调（默认 0.80）。
- `--temporal-align off|clock|redistribute`（默认 `off`）：Tela temporal attention alignment。`redistribute` 对动作迁移 `ref/ref-v2` 和角色替换 `ref2va/mt2/c2` 有效，通常更贴参考视频的动作/口型，也会更慢（关闭部分加速缓存）；可用 `--temporal-align-mass/--temporal-align-strength/--temporal-align-cap/--temporal-align-window/--temporal-align-inside-mass` 调参（留空用 Tela 默认 0.8 / 2 / 10 / 0.2 / 0.35），用 `--temporal-align-mask path[:invert|:grow=N|:feather=N]` 传主体遮罩（图片或视频，`inside-mass` 需要遮罩）。`clock` 只改参考视频时间轴，适合原生模型或按 clock 训练的 LoRA，不建议配普通 Pika / Motion Transfer LoRA。旧骨架方案、换脸、两段锁脸、换装/背景替换、超分、从零生成都不支持。
- `--module <id[:权重[:scope]]>`：叠 Sentinel7 模块（见 §7）。
- 精度说明：普通视频速度优先用 INT4 Ref2VA（w4a8）；`--two-pass --refine-mode latent` 需要 `optional` 里的 3D latent upscaler，默认的 canvas refine 不需要。
- `--two-pass` 只支持 `swap`；`outfit/background` 不接受 `--photo`。
- `motion` 一次最多 651 帧（约 27 秒），362 帧（15 秒）以内一次做完。以下只对旧的骨架方案（`--motion-engine pose` 或网页勾选「使用旧方案」）有效：由 ComfyUI 提取骨架，再用 ControlNet 渲染；超过 39 帧（大显存 73 帧）会分段拼接；可以加人脸精修。
- **动作迁移的参考图要选全身/半身、景别与动作视频接近的图**（实测 `colgirl.png` 全身图 + 全身舞：房间/床/窗帘、人物、衣服全程保持不变，动作跟随视频）；如果拿大头自拍特写配全身舞，图片里本来就没有完整身体和场景，模型只能自己补画看不到的部分，无法保证原背景原服装完全不变。
- 角色替换支持人类、猫/动物、动画/装扮角色：内置提示词不再限定「人」，而是按 `--hint` 找到要替换的角色并完整换成参考图角色；`--hint` 单人也可使用（例如 `the cat on the left wearing a straw hat`），背景保持视频原场景，不会复制参考图的房间。实测 `twocats.mp4` 两只猫可分别换成两个人物。
- **多人替换**用 `--hint` 说明每张照片替换谁；未写时 2 人默认左/右，3 人左/中/右，4 人按 #1–#4。默认的 C2 方案按照片顺序逐个替换（每轮只替换一人，上一轮成片作为下一轮视频），角色对应更准，也支持猫/动物等非人角色，耗时随人数增加；`--single-pass-swap` 会改用旧的 ref2va 方案一次生成所有人（更快，但多人/非人角色可能只换到一个或混脸）。
- **WebUI 视频页**除了从零生成的三个按钮（文字生成、图片生成、参考生成；参考生成里可以再上传一段视频，按提示词改它或参考它拍新的），还有四个处理视频的按钮：**换脸**（1 张人脸照片 + 1 段视频）、**视频超分**（1 段视频）、**动作迁移**（1 张参考图 + 1 段动作视频）和**角色替换**（1–4 张角色照片 + 1 段参考视频，支持猫等非人角色；单人也可填位置/替换对象；默认自动用 C2 方案）；默认「真人实拍 · 手机质感」（`--look real` + `--phone` 1080×1920），输出 `0.92mp`（可选 `0.70mp` / `0.50mp`）；时长默认值见 3.2 开头；预设、精确帧数和种子在高级设置里；动作迁移（非旧方案）和角色替换的高级设置里还有「时间对齐」：默认关闭，可选 `redistribute`（可调 5 个参数、上传主体遮罩并设 invert/grow/feather）或 `clock`，旧方案/换脸/超分/从零生成会自动隐藏；「成人向模块（一键启用）」在提交按钮上方，从零生成、换脸、动作迁移、角色替换都能勾选（视频超分只放大现有画面，不能叠加）。
- **WebUI 完整提示词模板**：处理视频和从零生成的高级设置里都可以「载入当前内置模板」直接修改；修改后提交会作为完整提示词**替换**内置模板（动作迁移/替换类也不再自动描述照片，从零生成不再自动扩写）。不修改模板时，处理视频上方「自定义提示词」框仍按附加修改叠加（提交时带 `merge_prompt: true`）。

### 3.2.1 外部接口

**接别的程序用 OpenAI 或 Seedance（火山方舟）格式**，两家的官方 SDK 只改地址就能用，每个功能对应一个模型名，见 [`docs/api.md`](docs/api.md)：

```bash
curl http://127.0.0.1:8771/v1/models
curl http://127.0.0.1:8771/api/v3/contents/generations/tasks -H 'Content-Type: application/json' \
  -d '{"model":"hela3-video","content":[{"type":"text","text":"清晨的海边，一只柯基追着浪花跑"}],"ratio":"9:16","duration":5}'
```

下面是网页自己用的接口：


网页提交任务用的就是这套接口，端口 8771。**只传素材和模式就行**：没写或写 `null` 的字段都用和网页相同的默认值（引擎、LoRA、写实质感、不超分、尺寸），不写 `frames` 就处理整段视频。

```bash
B=http://127.0.0.1:8771
up() { curl -s --data-binary @"$2" "$B/api/upload?kind=$1&name=$(basename "$2")" | python3 -c 'import json,sys; print(json.load(sys.stdin)["id"])'; }
P=$(up photo person.png); V=$(up video dance.mp4)

# mode：motion 动作迁移 / swap 角色替换 / face 换脸 / upscale 视频超分（不传 photos）
curl -s "$B/api/jobs" -d "{\"mode\":\"motion\",\"photos\":[{\"upload_id\":\"$P\"}],\"video_upload_id\":\"$V\"}"
curl -s "$B/api/jobs/<任务 id>"                      # status：queued / running / done / error / cancelled；outputs 是文件名
curl -s -o out.mp4 "$B/api/jobs/<任务 id>/file/<文件名>"
```

从零生成用同一个接口，写一句话就行：

```bash
curl -s "$B/api/jobs" -d '{"mode":"t2v","prompt":"清晨的海边，一只柯基追着浪花跑"}'
curl -s "$B/api/jobs" -d "{\"mode\":\"i2v\",\"prompt\":\"她转身对镜头笑\",\"photos\":[\"$P\"]}"          # r2v：photos 给 1–6 张参考图
curl -s "$B/api/jobs" -d '{"kind":"image","prompt":"雨夜的小巷，一位穿黄色雨衣的女孩"}'
curl -s "$B/api/jobs" -d "{\"kind\":\"image\",\"preset\":\"outfit\",\"refs\":[\"$P\",\"$J\"]}"   # preset：t2i / free / outfit / background / portrait
```

- 从零生成的可选字段：`aspect`、`look`、`seed`（不写固定是 1489，想每次不同就自己传）、`expand:false`（不扩写）；视频还有 `seconds`、`silent`、`phone`、`upscale`、`size`，图片还有 `quality`（`hd` / `fast`）、`size`。
- 处理视频的可选字段：`frames`（24 帧/秒，73 约 3 秒）、`size`（`0.50mp` 更快）、`seed`、`phone`（默认多出一份手机质感版）、`face_pick`、`prompt`（默认整段替换内置模板；要叠加在模板上写 `merge_prompt: true`）；多人替换给 `photos` 每项加 `hint`。时间对齐默认关：`temporal_align` 写 `off` / `clock` / `redistribute`，`redistribute` 可加 `temporal_align_mass/strength/cap/window/inside_mass`；遮罩先 `POST /api/upload?kind=photo` 或 `kind=video` 上传，再传 `temporal_align_mask_upload_id` 及 `temporal_align_mask_invert/grow/feather`（`inside_mass` 需要遮罩）。
- 要关掉默认项：`"look":"natural"`、`"phone":false`；要超分写 `"upscale":"relayvsr"`。
- 接口没有鉴权，只监听本机；远程用 SSH 隧道（`autodl/hela3-autodl up`），不要直接暴露到公网。
- `tela serve`（8770）是引擎原始接口，不带上面这些默认组合，外部调用请用 8771。
- 默认用到的 BFS LoRA 不允许做成给别人用的在线 API / SaaS，见下一节末尾的许可说明。

### 3.2.2 引擎选择与实测结论

`--motion-engine` 和 `--swap-engine` 默认是 `auto`：下载了 `best` 组（INT8 底模 + 新 LoRA + Singularity v1.3）时用新方案，12 GB 显卡也一样。角色替换默认选 **C2**（Singularity v1.3 INT8 + Pika 6 步 + Character Swap v1.5 ×1.0，`--spark on`，不抠人物背景、不叠加 Motion Transfer LoRA）；C2 所需的三个模型缺任何一个时，回退到 `mt2`（有 Motion Transfer v2.0 LoRA）或 `ref2va`。没下载动作迁移的新模型时，网页会提示先下载、不出动作迁移，命令行会警告后走旧的骨架方案：照片和视频景别不同时，它会不理会骨架、自己编一段动作。WebUI 高级设置里可以勾选「使用旧方案」。命令行、WebUI 和两套 API 都走同一套默认。

| 线路 | 新方案（默认） | 做法 | 为什么选它 |
|---|---|---|---|
| 动作迁移 | `ref-v2` | 照片 + 动作视频直接作参考，加 Motion Transfer v2.0 LoRA；不提骨架，不用 ComfyUI | 旧的骨架方案在两组素材上手势都不对；新方案逐帧跟得上，还省掉约 31 秒提骨架 |
| 角色替换 | `c2` | Singularity v1.3 INT8 底模 + Pika 6 步 + Character Swap v1.5 ×1.0；照片和视频直接作参考，不抠背景，不叠 Motion Transfer LoRA；多人逐个替换 | 两组素材的路线对照里身份、服装、视频原场景保留最好（3060 上 480×832、73 帧约 310 秒，显存峰值增量约 5.4 GiB）；旧的 mt2 换人后容易把视频房间换成照片房间，情绪/眼睛也有偏差 |
| 换脸 | `--face-engine head` | 跟踪人脸裁出特写 → BFS Head Swap LoRA 重画 → 校正肤色，只把面部贴回原视频 | 五官、眼镜最像，张嘴和视线跟着原片；`repaint` 会丢表情，UntMods FaceSwap LoRA 基本没换成 |
| 2 倍超分 | `--upscale relayvsr` | RelayVSR INT8 | 5 秒视频约 12 秒做完；SeedVR2 画质接近但慢约 10 倍，TaoMate-RefVSR 出现橙色色块 |

已知局限：

- **旧的 `mt2` 角色替换会先描述照片里的人**（需要语言模型）。没有描述时，5 秒的片子能换成，12 秒的会整段保留原来的人。默认的 C2 不用描述，直接以照片和视频作参考。
- **动作迁移的三步准备**（自动，不用设置）：先把照片裁成和动作视频一样的景别（`--no-match-framing` 关闭）；再让语言模型描述照片里的人和场景，写进提示词；没有语言模型时改为抹掉动作视频的背景。少了这几步，换个随机种子就可能用上动作视频的背景、发型，或者开头先出现照片里的站姿。照片只有半身、动作视频是全身时，看不到的部分由模型补画。
- **动作迁移超过约 6 秒**（141 帧）时，动作视频的房间会压过照片的房间，所以长片自动先把动作视频的背景抹灰（`--plain-motion`）。这样能保住照片那种房间，片子里前后一致，但家具和照片会有出入；要求和照片的场景严格一致时，每条控制在 5 秒左右。
- **换脸**：照片里有刘海或鬓发时，会带一点到脸侧；脸被手挡住、转到侧后方时，那几帧可能不自然。选发际线清楚的正脸照最好。视频里有多张脸时用 `--face-pick left|right|center`。
- **多人替换**要写清楚每张照片换谁：`--photo a.png --hint "the cat on the left" --photo b.png --hint "the cat on the right"`。
- 以上结论来自两三组素材、每组一两个随机种子，换素材时请先出一条短片确认。

更快：`--size 0.50mp`，5 秒片从 55–64 秒降到 41–49 秒，成片仍有 1024×1856。LoRA 默认预先合并进 INT8 权重（`--lora-mode fold`，画面不变，快约 7%）。Spark 稀疏度再调低没有变快。

其余引擎保留在命令行里，供对照（默认方案和经典 ref2va / mt2 用 `best` 组；对照引擎的模型在 `lab` 组，`python3 download_models.py --list` 查看）：

| 用法 | 做法 | 实测 |
|---|---|---|
| `--motion-engine ref` | 同 `ref-v2`，不加 LoRA | 5 秒内和 `ref-v2` 接近 |
| `--motion-engine lora` | Motion Transfer v1.0，引导 latent | 背景变成视频的场景，慢约八成 |
| `--motion-engine pose` | 骨架 + ControlNet（INT4 机器的默认） | 手势不准 |
| `--swap-engine mt2` | 旧的默认（没有 C2 模型时自动回退）：照片抠背景 + Motion Transfer v2.0，多人一次生成 | 能用，但场景和身份保留不如 C2 |
| `--swap-engine ref2va` | 官方 INT8 底模 + 照片/视频直接参考 | 经典路线；`--two-pass` 和 `--single-pass-swap` 用它 |
| `--swap-engine bfs` | BFS Character Swap v1.1，引导 latent | 换得准，但渲染慢约八成，会多出手表、身材偏壮 |
| `--swap-engine viggle` | Viggle Remake Swap | 脸偏向原视频人物 |
| `--swap-engine figure` | 参考 OpenJutsu：原人物变成灰色人偶，只重画人物区域 | 女生组好，男生组手的位置错 |
| `--codec-prune` | CodecOPSD 剪参考 token | 一组素材完全失败，省的时间也不多 |
| `--base-model <文件名>` | 换底模（C2 默认已是 Singularity v1.3；其它引擎默认官方 INT8） | 其他底模没有系统测过 |
| `--two-pass --stage1-video x.mp4` | 对现成的片子再精修一遍 | 比直接超分更糊 |

BFS 的 Motion Transfer、Character Swap、Head Swap LoRA 可以商用出片，但不允许做成在线 API / SaaS；年收入超过 100 万美元的组织商用需要署名。换脸和换人只用于你有权使用的照片和视频。

同一段素材跑多个方案，记录耗时、峰值显存，并拼成带标注的对比视频：

```bash
python3 scripts/ab_compare.py swap --photo person.png --video dance.mp4 --only standard,fast,bfs-cut --out ~/tela-output/ab
# 套件：motion swap face speed upscale refine；--list 只看命令；已完成的会跳过
```

### 3.3 常驻服务、WebUI 与输出

- `tela-serve.service`（可选，**旧的 INT4 配方，不是默认效果**；没下 INT4 模型时不会启动）：`http://127.0.0.1:8770`，`--start-free --vram-budget 6gb --idle-unload-seconds 300`；任务前 CLI/WebUI 会请求 `/free` 让出显存。
- `tela-webui.service`：`http://127.0.0.1:8771/`，队列串行执行 GPU 任务（上传、表单、成人向模块一键启用、下载结果）。
- `~/tela-output/`：CLI 输出；`~/tela-output/webui/<job-id>/`：WebUI 任务输出；`~/.local/state/tela-webui/`：队列状态与上传文件。
- `hela3 start|stop|restart [serve|webui|all]`、`hela3 status`、`hela3 logs serve|webui`、`hela3 webui`、`hela3 doctor`。
- 桌面入口 **Tela H3 视频工作台**（`~/.local/share/applications/tela-webui.desktop`）调用 `scripts/open_webui.sh`（启动服务并打开浏览器）。
- systemd 用户单元由 `systemd/*.service.in` 生成；修改仓库模板后重新 `bash install.sh --restart`（确保没有正在跑的 GPU 任务）。

---

## 4. 目录结构

```
Hela3/
├── README.md / LICENSE / NOTICE.md
├── manifest.json            # 模型 + 引擎 + 小模型清单（唯一数据源）
├── download_models.py       # 一键下载/校验（分组、断点续传、SHA-256、镜像）
├── install.sh / uninstall.sh # 写入用户级 wrappers、presets、systemd、desktop、venv
├── hela3.py / ~/.local/bin/hela3  # 统一入口（install/download/start/status/doctor/webui/update）
├── scripts/
│   ├── tela_motion.py       # 视频 motion/swap（并保留 legacy two-pass/outfit/background）
│   ├── tela_engines.py      # 各引擎的命令与提示词（Motion Transfer / 换脸 / BFS / Viggle），由 tela_motion.py 调用
│   ├── face_track.py        # 换脸：跟踪人脸裁特写、生成遮罩、校色贴回
│   ├── person_cutout.py     # 把照片里的人物抠到灰底 / 裁出头像
│   ├── match_framing.py    # 动作迁移：按动作视频的景别裁照片
│   ├── person_only.py       # 长动作视频：只留人物，背景抹灰
│   ├── grey_figure.py       # figure 引擎：把人物变成灰色人偶并生成重绘遮罩
│   ├── ab_compare.py        # 同一素材跑多个方案，出对比视频和耗时/显存表
│   ├── extract_pose.py      # ComfyUI SDPose/RT-DETR 动作骨架提取（motion 模式用）
│   ├── face_mask.py         # 人脸遮罩生成（OpenCV Haar，供 motion --face-fix 的 Tela --facefix 使用）
│   ├── setup_comfyui.sh / comfyui_ctl.sh # 一键装 ComfyUI + 工作流；启动和停止
│   ├── setup_comfyui_motion.sh # 只给旧骨架方案：往已有 ComfyUI 装节点与动作模型
│   ├── tela_image.py        # 图片：文字 / 参考图 / 换装 / 换背景 / 写真
│   ├── tela_video.py        # 视频：文字 / 图片 / 参考图生成
│   ├── prompt_expand.py     # 把一句话扩写成 H3 的提示词
│   ├── webui.py / webui.html # 本地 WebUI 后端与页面
│   ├── api_compat.py        # OpenAI 和 Seedance 格式的接口
│   ├── outfit_mask_frames.py / garment_cutout.py
│   ├── bg_mask.py           # 背景替换逐帧人物遮罩
│   ├── tela_modules.py / extended_modules.json / sync_modules.py
│   ├── open_webui.sh / install_tela.sh
│   └── models/              # 随仓库携带的小模型：selfie_multi.tflite、hand_landmarker.task、selfie_segmenter.tflite、pose_landmarker_full.task（~34 MB）
├── comfyui/                 # 14 个界面工作流（workflows/）、接口版工作流和生成脚本（user_h3/）、自写节点（h3_tools/）
├── presets/                 # Tela recipes.json 与示例预设（install.sh 复制到 ~/.local/presets）
├── docs/production.md        # 移植到线上：最终流程和参数
├── systemd/                 # tela-serve.service.in / tela-webui.service.in
├── desktop/                 # tela-webui.desktop.in
├── config/                  # 90-tela.conf.in
├── autodl/                  # AutoDL 云端部署：hela3-autodl（本机命令）、remote/（服务器端）、profiles/（显卡配置档）
├── tests/                   # python3 -m unittest discover -s tests（不需要 GPU）
├── docs/api.md              # OpenAI / Seedance 接口
├── docs/models.md           # 所有模型的下载直链
├── docs/comfyui.md          # ComfyUI 工作流
├── docs/autodl.md           # AutoDL 部署、更新、回滚、省钱
├── docs/tela-reference.md   # 旧版详细参考文档
└── requirements-mask.txt    # mediapipe / opencv / numpy / pillow / scipy（遮罩 venv）
```

安装后的路径：
- `~/.local/bin/{tela,tela-image,tela-video,tela-motion,tela-module,hela3,tela-open-webui}`
- `~/.local/presets/`（`recipes.json` 供 `tela pull`；其他为 Tela 预设示例）
- `~/.local/share/hela3/venv` → 遮罩 Python 环境（复用旧 venv 时为软链）
- `~/.config/systemd/user/tela-{serve,webui}.service`
- `~/.config/environment.d/90-tela.conf`（`HELA3_HOME`、`TELA_MODELS`、`TELA_OUTPUT_DIR`、`TELA_RECIPES`、`TELA_MASK_PYTHON`；**下次图形登录生效**）
- `~/.tela/models/` 保持原样（大模型不搬动，脚本直接读取）

---

## 5. 环境变量

| 变量 | 默认 | 说明 |
|---|---|---|
| `TELA_BIN` | `~/.local/bin/tela` | Tela 可执行文件 |
| `TELA_MODELS` | `~/.tela/models` | 视频/图片模型根目录（`diffusion_models/`、`text_encoders/`、`vae/`、`loras/`、`model_patches/`、`latent_upscale_models/`） |
| `TELA_OUTPUT_DIR` | `~/tela-output` | 输出根目录；WebUI 输出在其下 `webui/` |
| `TELA_RECIPES` | `~/.local/presets/recipes.json` | `tela pull` 读取的自定义 recipe |
| `TELA_MASK_PYTHON` | `~/.local/share/hela3/venv/bin/python`（或旧 venv） | 有 mediapipe+opencv 的 Python |
| `TELA_SERVE_URL` | `http://127.0.0.1:8770` | CLI/WebUI 让显存前请求的 serve 地址 |
| `TELA_WEBUI_HOST` / `TELA_WEBUI_PORT` | `127.0.0.1` / `8771` | WebUI 监听 |
| `TELA_WEBUI_STATE` | `~/.local/state/tela-webui` | WebUI 队列/上传目录 |
| `HF_TOKEN` | 空 | 下载 gated 仓库模型时使用（也可 `--token`） |
| `HF_ENDPOINT` | `https://huggingface.co` | Hugging Face 镜像，如 `https://hf-mirror.com` |
| `TELA_MODULE_DIR` | `~/.tela/models/loras/sentinel7` | Sentinel7 模块缓存目录 |
| `HELA3_VRAM_BUDGET` | 自动，见 5.1 | `tela-motion` / `tela-image` / WebUI 任务的显存预算 |
| `HELA3_RAM_BUDGET` | 自动，见 5.1 | Tela 主机内存预算（`--ram-budget`）：30 GB 主机默认 `16gb`，16 GB 默认 `12gb`，48 GB 及以上自动 |
| `HELA3_VIDEO_DIT` | 自动，见 5.1 | 换人、换装、背景、人脸精修用的主模型精度：`int4` 或 `int8` |
| `HELA3_MOTION_MAX_FRAMES` | 自动，见 5.1 | 旧的骨架方案单段最多帧数（5+17k），超过就分段拼接 |
| `HELA3_LLM_URL` / `HELA3_LLM_MODEL` / `HELA3_LLM_KEY` | 空（用本机 Ollama） | 扩写提示词的语言模型，见 3.1；`HELA3_LLM=off` 关掉 |
| `HELA3_DEFAULT_SIZE` | `0.92mp` | 默认生成尺寸（之后再放大 2 倍） |
| `COMFYUI_DIR` | `~/Documents/Github/ComfyUI` | 动作迁移用 ComfyUI 目录（骨架模型默认在其 `models/` 下） |
| `HELA3_API_KEY` | 空 | OpenAI / Seedance 接口的 key；空 = 只给本机用、不检查。不保护网页，见 `docs/api.md` |
| `HELA3_PUBLIC_URL` | 空（按请求地址） | 经反向代理访问时，返回的下载链接用这个地址 |
| `COMFYUI_CTL` | `~/bin/comfyui-h3.sh`，没有就用 `scripts/comfyui_ctl.sh` | WebUI 自动启停 ComfyUI 的控制脚本（`start`/`stop`） |
| `COMFYUI_URL` | `http://127.0.0.1:8188` | ComfyUI API 地址 |

命令行里换路径不需要改脚本，设环境变量即可；例如 `TELA_MODELS=/data/models tela-motion ...`。

### 5.1 按显卡自动配置

网页、命令行和外部接口启动时都会读显卡型号、显存、是否接着桌面，以及已经下载的模型，再自动选参数（`scripts/hw_profile.py`）。上表里手动设置的变量优先。看这台机器选了什么：`python3 scripts/hw_profile.py`，或看 `hela3 doctor`、WebUI 顶部。

| 显卡 | 显存预算：接着桌面 / 不接 | 视频方案 | 验证情况 |
|---|---|---|---|
| 8 GB | 5 GB / 5 GB | 新方案 | 没测；最低测到 6 GB 预算 |
| 12 GB（3060、4070） | 6 GB / 9 GB | 新方案 | 5090 上按 6、9 GB 预算跑通三条线路；3060 真机跑过 3 秒动作迁移：连超分 210 秒，整机显存峰值 9.3 GB |
| 16 GB（4060 Ti、5080） | 10 GB / 13 GB | 新方案 | 5090 占掉 16 GB 后跑通 |
| 24 GB（3090、4090） | 自动 | 新方案 | 5090 占掉 8 GB 后跑通 |
| 32 GB（5090） | 自动 | 新方案 | 实测 |
| 48 GB 以上（PRO 6000 96 GB） | 自动 | 新方案，扩写用的语言模型常驻显存 | PRO 6000 真机跑过全部功能，峰值约 34 GB |

- 所有显卡默认用同一个模型、同样的步数和尺寸，成片尺寸也一样；显存小只是慢一些。73 帧动作迁移在 5090 上：6 GB 预算 56 秒，9 GB 39 秒，自动 33 秒。
- 新方案要先下载 `best` 组。
- 长片：引擎在小显存预算下会自己把长片分段，接缝处房间会变样，所以 362 帧（15 秒）以内总是一次做完。6 GB 预算在 5090 上实测动作迁移 10 秒 111 秒、14 秒 186 秒，显存峰值不到 5.8 GB，动作和房间全程一致；换人 14 秒 188 秒。再长的片子一次做完动作会跑偏，所以按每段最多 362 帧分段，后一段接着前一段的末尾 22 帧做：动作迁移 20 秒用 334 秒，动作和房间一致。换人超过 14 秒、任何线路超过 20 秒的分段没测过。
- 内存：30 GB 主机默认给引擎 `--ram-budget 16gb`（16 GB 主机 `12gb`，48 GB 及以上自动）。Tela 按这个上限只留 1/8（30 GB 主机默认会留 3.8 GB），给系统留约 2 GB 即可让 1080p 长片的解码内存检查通过；6 GB 显存预算下 16 GB 内存上限是 Tela 官方验证过的组合。要改设 `HELA3_RAM_BUDGET`（如 `12gb`、`auto`）。
- 旧的骨架方案一次最多跑的帧数也按显存选：39（30 GB 以下）、73（30 GB 以上）、141（44 GB 以上，没测）。

---

## 6. 系统要求与排障

- **GPU**：8 GB 以上的 NVIDIA 显卡，显存预算自动选（见 5.1）。**不要同时跑两个 GPU 任务**（CLI 或两个 WebUI 标签页也不行），会 OOM。WebUI 队列本身串行。
- **内存**：30 GB 内存可跑；首次加载 32B 文本编码器较慢；常驻服务空闲 300 秒会卸载模型。
- **报 `needs ... GiB host RAM, but only ... GiB headroom is available`**：Tela 在解码前检查主机内存。Hela3 已按主机内存给 `--ram-budget`（30 GB 主机 `16gb`）；仍失败可设 `HELA3_RAM_BUDGET=12gb`（或 `auto` 恢复 Tela 自动）、缩短片段、降低 `size`，或关掉浏览器等占内存的程序。
- **磁盘**：默认组合约 90 GB（模型 82 GB、语言模型 6.6 GB、引擎和 Python 环境约 2 GB）；下载前用 `--dry-run` / `--check` 看剩余空间。`~/.tela/models` 里旧模型若与别处共享硬链接，不要随意删除原文件。
- **动作迁移报 ComfyUI/姿态提取器不可用**：需要本机有 ComfyUI，先跑 `bash scripts/setup_comfyui_motion.sh --yes` 准备 `h3_tools` / `user/h3` / VideoHelperSuite 与 `motion` 模型；再确认 `~/bin/comfyui-h3.sh start` 或 `COMFYUI_CTL` 可用、`~/Documents/Github/ComfyUI/models/checkpoints/sdpose_wholebody_fp16.safetensors` 与 `diffusion_models/rt_detr_v4-x-hgnet_fp16.safetensors` 存在。
- **命令找不到**：确认 `~/.local/bin` 在 `PATH`；或重新运行 `bash install.sh`。`tela` 版本用 `tela --version`。
- **WebUI 显示服务未启动**：`hela3 status`；`systemctl --user status tela-serve tela-webui`；`hela3 logs serve`。
- **换装/背景报缺 mediapipe Python**：运行 `bash install.sh`（会再准备 venv）或 `python3 -m venv ~/.local/share/hela3/venv && ~/.local/share/hela3/venv/bin/pip install -r requirements-mask.txt -i https://pypi.org/simple`，再设 `TELA_MASK_PYTHON`。
- **下载报 401/403**：仓库可能需要 `HF_TOKEN`，先在 Hugging Face 网页接受对应模型许可证；国内网络可用 `HF_ENDPOINT=https://hf-mirror.com`。
- **`environment.d` 不生效**：注销重登一次；systemd 服务已在 install.sh 里写死环境变量，不依赖登录环境。
- **维护更新**：`cd ~/Documents/Github/Hela3 && git pull --ff-only && bash install.sh`（需要时 `--restart`）；或 `hela3 update`。更新后 `hela3 doctor`。新增模型：编辑 `manifest.json`（写清 `groups/root/dest/repo/rev/path/size/sha256/license`）→ 用 `download_models.py --check` 验证 → 提交；不需要改下载器逻辑。

---

## 7. Sentinel7/h3 可选模块（按需下载，默认拒绝 NSFW）

`scripts/tela_modules.py`（`tela-module`）从 Hugging Face `Sentinel7/h3` 读取目录（`scripts/extended_modules.json`），文件按需下载到 `~/.tela/models/loras/sentinel7/`：

```bash
tela-module list                 # 查看模块与是否已下载
tela-module info <id>
tela-module download <id>        # 普通模块
tela-module download <id> --allow-nsfw   # 明确同意后才允许 adult/NSFW 模块
tela-motion --module <id>:0.8 ...        # 叠加到动作迁移/角色替换等视频任务
tela-video --module <id>:0.8 ...         # 叠加到从零生成视频（t2v/i2v/r2v/v2v）
```

注意：该目录不少模块是 NSFW/成人向，且第三方模块为视频专用；Hela3 不捆绑任何 Sentinal7 权重，也不会在 `download_models.py all` 里下载它们。请自行确认当地法律、平台规则与同意（禁止未成年人、非自愿或违法内容）。`sync_modules.py` 可刷新目录。

**WebUI 简化界面**：视频页不再显示各个扩展包，只保留一个「成人向模块（一键启用）」复选框；首次勾选确认后自动下载约 0.57 GB 的通用成人向模块 `HMNSFW - AIO Sex LoRA - V4`（id `3516839`，权重 0.8）并在任务中叠加，取消勾选即停用（文件留在缓存）。该开关对从零生成（文字/图片/参考图/参考视频）、换脸、动作迁移、角色替换都可用；视频超分没有生成步骤，不叠加模块。需要选其他具体模块时仍可用 CLI `tela-module`。

许可证与免责声明见 [`NOTICE.md`](NOTICE.md)。

---

## 8. 维护约定（给后续的 agent / 开发者）

- 本仓库是源；机器上的 `~/.local/bin/tela-*`、WebUI、systemd 都指向这里。修改脚本请直接改本仓库并测试（`py_compile`、`--dry-run`、小规模真实/审计），然后 `bash install.sh` 让服务/入口生效。
- 大模型与第三方权重不提交；只改 `manifest.json` 和文档。下载器不依赖第三方 Python 包。
- 涉及 GPU 的验证：先看 `hela3 status` / WebUI 队列；**不要杀用户正在跑的 WebUI 任务**，也不要和用户任务同时跑 GPU 测试；遵守 `--vram-budget 6gb`。
- 每次改动更新本 README 或 `docs/` 与版本说明；保留 0600 凭据在 `~/.secrets/`，不要把 token 写进仓库。
- 改动本机服务/端口/配置后，按全局约定追加到 `~/AGENTS.md` 变更日志。

## 9. 许可

- Hela3 自研整合脚本与服务配置：MIT（见 `LICENSE`）。
- Tela 引擎（上游 `sfumato-ai/tela`；本仓库 fork 为 `Gloridust/tela`，仅合入 temporal-align 并由 fork Release 构建）及 MiniMax-H3 / MiniMax-H3-Image / Qwen3-VL / 各 LoRA 权重各自遵循上游许可证，详见 `NOTICE.md` 与各 Hugging Face / GitHub 仓库页面。模型权重不随本仓库分发。
