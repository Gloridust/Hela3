# 把 Hela3 部署到 AutoDL（RTX 5090）

本机一条命令把指定的 commit 推到实例，服务只监听实例内部，通过 SSH 隧道使用。所有命令在本机仓库目录执行。

- 部署脚本：`autodl/hela3-autodl`（本机）、`autodl/remote/`（服务器端）
- 配置档：`autodl/profiles/rtx5090.env`
- AutoDL 的规则按 2026-12-26 的官方文档整理，链接附在每条后面；价格以控制台显示为准。

## 1. 第一次部署

**租机器时选**：1 张 RTX 5090、镜像 PyTorch 2.7 或 2.8 + CUDA 12.8 + Ubuntu 22.04、数据盘至少 100 GB。

默认模型共 61 GB，免费的 50 GB 数据盘放不下，需要扩容。扩容部分按天收费，关机也收；官方写的约 0.0066 元/GB/天，多 50 GB 大约每天 0.33 元（[数据盘](https://www.autodl.com/docs/local_disk/)）。

```bash
# 1) 保存连接信息、生成专用密钥，然后按它的提示加公钥
autodl/hela3-autodl init "ssh -p 12345 root@connect.xxx.seetacloud.com"

# 2) 只读检查：显卡、驱动、内存、磁盘
autodl/hela3-autodl check

# 3) 推代码并启动 WebUI
autodl/hela3-autodl deploy

# 4) 装引擎、ffmpeg、Python 环境和扩写提示词用的语言模型（旧的骨架方案才需要加 --with-motion）
autodl/hela3-autodl setup

# 5) 下载模型（后台进行，断线不影响）
autodl/hela3-autodl models
autodl/hela3-autodl models --check   # 看进度

# 6) 打开隧道，浏览器访问 http://127.0.0.1:18771
autodl/hela3-autodl up
```

连接信息和密钥只在本机：`~/.config/hela3/autodl.env`、`~/.ssh/autodl`。仓库里没有地址、端口或密码。

**省 GPU 费用的做法**：1–5 步全部可以在无卡模式下做（已在真机上这样装过）。在控制台选「无卡模式开机」，做完关机，再正常开机渲染。无卡模式 0.1 元/小时，只有 0.5 核 CPU 和 2 GB 内存；同一账号同时只能有一个。它会释放 GPU，再次带卡开机时可能要等空闲的卡（[省钱绝招](https://www.autodl.com/docs/save_money/)）。

只想先用一部分功能，可以少下一些：

| 组 | 用途 | 大小 |
|---|---|---:|
| `video` | 文字 / 图片 / 参考图生成视频，动作迁移、角色替换、换脸 | 42.3 GB |
| `image` | 图片页（配合 `video` 里的文本编码器） | 13.1 GB |
| `upscale` | 2 倍超分 | 9.3 GB |
| `motion` | 旧的骨架动作迁移，新方案用不到 | 6.6 GB |
| `twopass` | `--two-pass` 两段锁脸，默认不下 | 3.9 GB |

三条视频线路都只需要 `video`，加上 `upscale` 约 52 GB。50 GB 的盘先只下 `models video` 就能用，不能超分。下载前会检查数据盘够不够。

**文件从哪里下**（2026-12-26 在西部区这台机器的无卡模式下实测）：

| 内容 | 来源 | 原因 |
|---|---|---|
| Tela 引擎、ComfyUI 源码 | 本机从 GitHub 下载并核对校验值，再由 `setup` 传上去 | 服务器直连 GitHub：网页 12 秒才打开，发布文件和 git 都超时 |
| 模型 | ModelScope 和 hf-mirror 同时下 | 15 个文件里 12 个在 ModelScope 有校验值相同的副本；hf-mirror 单连接 1–3 MB/s，开多连接更慢 |
| 扩写提示词用的 Ollama 和语言模型（约 8 GB） | 清华的 conda-forge 镜像、Ollama 模型仓库 | GitHub 不可用；ModelScope 上的 Ollama 太旧，跑不了能看图的新模型 |
| Python 包 | 清华源 | 镜像自带的阿里云源返回 403 |

这次下完四组共 65 GB 用了 5 小时 14 分：ModelScope 那 38 GB 用了 2 小时 41 分（平均 4 MB/s），其余 26.6 GB 走 hf-mirror，平均 1.4 MB/s。无卡模式按 0.1 元/小时算，下载约 0.5 元。装环境另外用了约 20 分钟。

AutoDL 的「学术加速」（`/etc/network_turbo`）**已经停用**：脚本还在，但只会输出一句停止维护的提示。官方文档页还没有更新。

## 2. 平时怎么用

```bash
# 在 AutoDL 控制台开机后
autodl/hela3-autodl up         # 启动服务 + 打开隧道
autodl/hela3-autodl pull       # 成片同步回 ~/tela-output/autodl
autodl/hela3-autodl poweroff   # 没有任务时关机
```

`status` 看版本、显存、任务和磁盘；`logs webui|comfyui|models|idle` 看日志；`run tela-motion ...` 在服务器上跑命令行。

实例重启后服务不会自己起来，AutoDL 文档里没有开机自启动的功能，所以每次开机后要执行一次 `up`。如果控制台里的 SSH 指令变了，重新执行 `init`。

## 3. 更新和回滚

```bash
git pull                            # 或切到要发的分支
autodl/hela3-autodl deploy          # 部署当前 HEAD；也可以写 commit
autodl/hela3-autodl rollback        # 回到上一个版本
autodl/hela3-autodl rollback 1a2b3c4d
```

- 只部署已提交的内容；重复执行没有副作用。
- **有任务就不更新**：WebUI 的任务或上传、命令行渲染、模型下载、ComfyUI 任务，任何一个在进行就退出（退出码 75），什么都不改。
- **两道失败保护**：新版本先在临时端口上试启动，不过就不切换；切换后没起来，自动换回旧版本。
- 模型、成片、任务记录、Python 环境都在版本目录外面，更新和回滚都不会动它们。服务器保留最近 4 个版本。

服务器上的目录（都在数据盘，换镜像或重置系统也不会丢）：

```
/root/autodl-tmp/hela3/
├── current -> releases/<commit>   # 正在用的版本
├── releases/   engine/   tools/   venv-mask/   ComfyUI/
├── models/     outputs/  state/    logs/        cache/
└── config/local.env               # 这台机器自己的设置，更新时保留
```

**为什么不用 GitHub Actions 或服务器自动拉取**：实例经常关机，地址和端口也可能变，Actions 多数时候会连不上，还要把 SSH 私钥放进公开仓库的 Secrets。服务器定时拉取没法在更新前征得你同意，而且在这台机器上实测，`git ls-remote` 直连 GitHub 40 秒都没有返回，学术加速也已停用，所以自动拉取在这里行不通。从本机推送没有这些问题。

## 4. 5090 配置档

Tela v0.5.26 的发布包自带 `sm_120`（5090）内核。它有两个版本，`setup` 按驱动自动选：驱动支持 CUDA 13.0 以上（R580+）用 `cu134`，12.8 以上（R570+）用 `cu128`。无卡模式下 `nvidia-smi` 不能运行，改看内核驱动的版本号。

显存预算、底模精度、默认尺寸和旧方案的单段长度由 `scripts/hw_profile.py` 按显卡自动选（README 5.1），换成别的卡不用改配置；`status` 会显示选了什么。配置档只剩模型清单和不启动 `tela serve`。

| 项目 | 3060 | 5090 | 依据 |
|---|---|---|---|
| 显存预算 | `6gb` | `auto` | 32 GB 不用边算边换 |
| 视频主模型 | INT8（下载 `best` 组后） | INT8 | 画质基准，在 Blackwell 上也比 W4A8 快；少下 23.5 GB |
| 文本编码器 | INT4 | INT4 | 官方测得和 INT8 的余弦相似度 0.9999 |
| 默认分辨率 | 同 5090 | 0.70mp，再放大 2 倍 | 比直接出 0.92mp 清晰，超分只多约 12 秒 |
| 视频引擎 | 同 5090（下载 `best` 组后） | Motion Transfer v2.0 / Head Swap | 见 README 3.2.2 |
| 旧动作迁移的单段长度 | 39 帧 | 73 帧 | 默认 3 秒一次出完，没有接缝 |
| `tela serve` | 常驻 | 不启动 | WebUI 任务各自启动引擎，常驻只会占显存 |

依据来自 Tela 的 [README](https://github.com/sfumato-ai/tela) 和 [v0.5.26 发布说明](https://github.com/sfumato-ai/tela/releases/tag/v0.5.26)。官方给的 5090 成绩是 73 帧、736×416、8 步：INT8 16.1 秒，NVFP4 13.0 秒。

改单项设置：在服务器的 `config/local.env` 里写，例如 `export HELA3_MOTION_MAX_FRAMES=141`，再执行 `restart`。这个值必须是 5+17k（39、73、124、141……）。

**实测数据**（2026-12-28，这台 RTX 5090 32 GB，驱动 595.71.05，Tela 0.5.26 cu134，INT8 主模型）。耗时是整条命令从开始到出文件的时间，含加载模型；显存是 `nvidia-smi` 看到的整卡峰值，总量 31.8 GiB。除特别注明外都是 124 帧（5.2 秒）、默认 0.70mp 再用 RelayVSR 放大 2 倍，每组素材跑一次：

| 任务 | 成片 | 耗时 | 峰值显存 |
|---|---|---:|---:|
| 动作迁移，标准 | 1280×2240、1408×1920（跟照片的比例） | 55 秒（两组素材都是） | 23.3 GiB |
| 动作迁移，0.50mp + 2 倍超分 | 1024×1856 | 41 / 44 秒 | 23.1 GiB |
| 角色替换，标准 | 1280×2240 | 61 / 64 秒 | 23.3 GiB |
| 角色替换，0.50mp + 2 倍超分 | 1024×1856 | 46 / 49 秒 | 23.1 GiB |
| 角色替换，两个人一次换 | 1984×1472 | 72 秒 | – |
| 角色替换，243 帧（10 秒） | 1280×2240 | 128 秒 | 24.7 GiB（未超分时测） |
| 动作迁移，243 帧，未超分 | 704×960 | 103 秒 | 24.5 GiB |
| 换脸 | 1440×2560（原片 720×1280） | 73 秒 | 22.9 GiB |
| 文生图，WebUI | 1024×1024 | 7 秒 | 12.5 GiB |

各步骤占多少（124 帧）：动作迁移和角色替换的主渲染约 42 秒，超分三步共约 12 秒；换脸的主渲染 35 秒，用 CPU 跟踪人脸 17 秒，贴回 6 秒，超分 15 秒。WebUI 默认的 3 秒片（73 帧）：动作迁移 39 秒、角色替换 40 秒左右，含手机质感版。

**旧方案，仅供参考**（WebUI 勾选「使用旧方案」，73 帧 0.70mp）：主渲染 30 秒，人脸精修 37 秒（其中找人脸 10 秒，`face_mask.py` 改成按帧并行之前是 33 秒），另外要启动 ComfyUI 并提取骨架约 48 秒。它要占 30.1 GiB 显存。

显存不够时，先把 `HELA3_VRAM_BUDGET` 改成 `20gb` 或更小，再考虑把 `HELA3_DEFAULT_SIZE` 改成 `0.50mp`。命令行里临时设的同名变量会被配置档盖掉，要写进 `config/local.env`。

**社区数据，仅供参考**（X 用户 @fanju_ai，5090 32 GB，ComfyUI 里的 Tela 0.5.18，INT8、6 步；不含 ControlNet，我们没有复现）：

| 帧数和分辨率 | 耗时 | 峰值显存 |
|---|---:|---:|
| 124 帧 544×960 | 42.8 秒 | 25.2 GB |
| 260 帧 480×864 | 74.8 秒 | 24.9 GB |
| 243 帧 672×1216 | 129.3 秒 | 26.6 GB |

他还提到模型从 NVMe 加载 7 秒，从机械硬盘加载要 280 秒，所以模型要放本地数据盘，不要直接从 `/root/autodl-fs` 读。这台机器的数据盘跳过缓存直接读模型文件是 5.4 GB/s。

**没有采用的**：NVFP4 权重快约两成，但和 INT8 的画面有可见差别（PSNR 约 25 dB），动作迁移又只能用 INT8，要多占 12.8 GB 磁盘；它也不在 `manifest.json` 里。

**试用新版 Tela**：默认用仓库固定的 v0.5.26。v0.6.0 改了 ControlNet 的显存管理，想只在服务器上试，在 `config/local.env` 里加 `export HELA3_TELA_VERSION=0.6.0`，再执行 `setup`；删掉这行再执行一次就退回。本机不受影响。

## 5. 计费规则

| 问题 | 结论 | 来源 |
|---|---|---|
| 怎么算钱 | 开机开始、关机结束，精确到秒，最低 0.01 元。按开机时间算，不看 GPU 有没有在用 | [计费](https://www.autodl.com/docs/price/) |
| 关机后还收费吗 | 实例不收；扩容的数据盘继续按天收，直到缩容或释放 | [计费](https://www.autodl.com/docs/price/)、[数据盘](https://www.autodl.com/docs/local_disk/) |
| 数据留多久 | 连续关机 15 天，实例被释放，数据清空且找不回来。主机下架也会释放，至少提前 7 天提示 | [数据保留](https://www.autodl.com/docs/instance_data/) |
| 关机后卡还在吗 | 不预留。再开机时可能没有空闲的卡，只能等，或克隆实例到别的主机 | [计费](https://www.autodl.com/docs/price/) |
| 包日 / 包周 / 包月 | 可以和按量互转。包期内不管开不开机都算时间，但会预留 GPU；转回按量时，已用部分按更短周期的单价折算后退款 | [计费](https://www.autodl.com/docs/price/) |
| 文件存储 | `/root/autodl-fs`，20 GB 内免费，超出 0.01 元/GB/天，同地区的实例共用 | [文件存储](https://www.autodl.com/docs/fs/) |

**能不能用程序控制开关机**

| 方式 | 开机 | 关机 | 说明 |
|---|---|---|---|
| 普通实例（现在这台） | 只能在控制台 | 实例里执行 `/usr/bin/shutdown` | 官方对比表写明没有 API（[对比](https://www.autodl.com/docs/instance_pro/)） |
| 容器实例 Pro | API | API | 要实名认证。不绑定主机，关机 60 天才释放；没有数据盘，系统盘是网络盘，要付费扩容；API 不支持无卡开机（[API](https://www.autodl.com/docs/instance_pro_api/)） |
| 弹性部署 | API | API | 只对企业开放；数据盘固定 50 GB，关机后数据即释放（[说明](https://www.autodl.com/docs/elastic_deploy/)） |

现阶段用普通实例 + 空闲自动关机就够了。经常遇到「关机后没有空闲的卡」，或者想从本机一条命令开机，再考虑换成 Pro。

官方把 `/usr/bin/shutdown` 作为「跑完自动关机」的做法推荐，但没有直接写「执行后停止计费」。按「关机结束计费」的规则可以推出来，第一次用时请到控制台确认实例变成「已关机」。

## 6. 空闲自动关机

默认关闭。打开后，空闲满 N 分钟就关机：

```bash
autodl/hela3-autodl idle 30     # 30 分钟；关闭用 idle off
autodl/hela3-autodl keep 3h     # 接下来 3 小时不关
```

- **算作在忙**：WebUI 的任务、上传和下载，命令行渲染，ComfyUI 任务，模型下载，部署和安装，GPU 利用率 10% 以上。
- **不算在忙**：只开着网页或 SSH 窗口。要在服务器上手动做事，先用 `keep`。
- 关机前先停止接收新任务，再检查一遍，确认最近一小时的成片大小正确，把数据写入磁盘，然后才执行关机。
- 设置会保留，但每次开机后要执行 `up` 才开始计时。**开了机却没执行 `up`，不会自动关机**，这种情况请在控制台另设定时关机。

## 7. 安全

- WebUI 没有登录验证，只监听实例内部的 127.0.0.1，请一直用隧道访问。
- 不要把它映射到 6006 / 6008：AutoDL 会给这两个端口分配公网地址（[端口说明](https://www.autodl.com/docs/port/)），任何人打开都能用你的 GPU、看你的成片。
- 专用密钥 `~/.ssh/autodl` 没有口令。不用这台机器后，到控制台删掉对应的公钥。
