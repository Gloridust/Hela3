# ComfyUI 工作流

**这些不是最终的生产流程。** 默认效果来自网页、命令行和 API，它们不需要 ComfyUI；移植到线上请看 [production.md](production.md)。这里的工作流是另外几条较早的路线，参数和默认流程不同，也没有逐个重新出片核对，只给想在 ComfyUI 里自己改流程的人用。

工作流、自写节点和启动脚本都在仓库的 `comfyui/` 和 `scripts/` 里；大模型不在仓库里，下载链接见 [models.md](models.md)。

## 安装

```bash
bash scripts/setup_comfyui.sh --models comfyui        # ComfyUI + 节点 + 工作流 + H3 工作流的模型（约 58 GB，已有的不重下）
bash scripts/comfyui_ctl.sh open                      # 启动并打开 http://127.0.0.1:8188，工作流在左侧列表里
bash scripts/comfyui_ctl.sh stop
```

- 装在 `~/Documents/Github/ComfyUI`，换位置设 `COMFYUI_DIR`。已经有的 ComfyUI、节点和同名工作流都不会被覆盖。
- ComfyUI 和两个节点包固定在测试过的提交上（写在 `manifest.json` 的 `comfyui` 里）。
- 已经给网页下载过的模型不用下第二份：脚本会写一个 `extra_model_paths.yaml`，让 ComfyUI 直接读 `~/.tela/models`。
- 先看会做什么：加 `--dry-run`。

## 有哪些工作流

| 工作流（`comfyui/workflows/`） | 做什么 | 模型组 |
|---|---|---|
| H3 ⓪ 图生视频 | 首帧、可选尾帧 → 约 5 秒带声音的视频 | `comfyui` |
| H3 ① 换装 / ② 换头 / ③ 换背景 | 只重画一个区域，其余逐帧保持原视频 | `comfyui` |
| H3 ④ 动作迁移 | 骨架方案（旧），默认的新方案在网页里 | `comfyui` |
| H3 ⑤ 换人 / ⑤b 多人换人 | 整个人换成新角色，最多 3 人 | `comfyui` |
| H3 ⑥ 组合替换 | 换人、换装、换背景任意组合 | `comfyui` |
| ⑦ SCAIL-2 动作迁移 / ⑧ 换人 / ⑧b 多人换人 | Wan 2.1 路线 | `scail2` |
| 短剧 ① 第一镜 / ② 接下一镜 / ③ 拼接成片 | 一镜接一镜拍连续剧情 | `comfyui` |
| `comfyui/user_h3/api/*_qi.api.json` | 图片换装、换头、换背景（Qwen-Image 2.1，**禁止商用**） | `qwen-image` |

每个工作流里都有一张中文说明，写着要改哪些地方。打开后先把示例图片和视频换成自己的，示例素材没有放进仓库。

`comfyui/user_h3/api/` 是同一批工作流的接口格式，可以用命令提交：`python3 comfyui/user_h3/run.py comfyui/user_h3/api/motion_transfer.api.json`。

## 检查过什么

2026-12-29 用 `setup_comfyui.sh` 装了一份全新的 ComfyUI，只放清单里的模型，25 个工作流用到的节点和模型文件全部能找到。这一步检查的是文件齐不齐，没有把每个工作流重新出一遍片。
