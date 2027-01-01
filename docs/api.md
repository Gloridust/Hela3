# API：OpenAI 格式和 Seedance 格式

网页服务（`tela-webui`，默认 `http://127.0.0.1:8771`）同时提供两套接口。请求会变成和网页一样的任务，进同一个队列，默认参数也是网页上那套调好的组合（动作迁移默认 Motion Transfer v2.0，角色替换默认 **C2**：Singularity v1.3 INT8 + Pika 6 步 + Character Swap v1.5）。

| | OpenAI 格式 | Seedance 格式（火山方舟 Ark） |
|---|---|---|
| base_url | `http://127.0.0.1:8771/v1` | `http://127.0.0.1:8771/api/v3` |
| 视频 | `POST /videos` → 轮询 `GET /videos/{id}` → `GET /videos/{id}/content` | `POST /contents/generations/tasks` → 轮询 `GET …/tasks/{id}` → 下载 `content.video_url` |
| 图片 | `POST /images/generations`、`/images/edits` | `POST /images/generations` |

**两种格式一样吗？** 图片接口基本一样，视频接口不一样：路径、请求体、状态名和返回结果都不同，所以分别实现了。两边的官方 Python SDK 都实际测过，只改 `base_url` 就能用。新项目建议用 Seedance 格式：它能分别标明首帧、尾帧、参考图和参考视频。OpenAI 官方的视频接口已在 2026-09-24 停止服务，它的格式不会再变。

## 模型名就是功能

| `model` | 做什么 | 图片 | 视频 |
|---|---|---|---|
| `hela3-video` | 文字、首帧（可加尾帧）、参考图或参考视频生成视频，2–15 秒，带声音 | 0–6（有视频时最多 4） | 可选 |
| `hela3-motion` | 动作迁移：图里的人做视频里的动作，保留图里的场景 | 1 | 必须 |
| `hela3-swap` | 角色替换：换掉视频里的人（或猫等角色），保留视频的背景和动作；默认最佳方案 C2 | 1–4 | 必须 |
| `hela3-face` | 换脸 | 1 | 必须 |
| `hela3-upscale` | 视频 2 倍超分 | 0 | 必须 |
| `hela3-image` | 文字生图；带 1–8 张图时按参考图生成 | 0–8 | – |
| `hela3-image-outfit` | 换装：图 1 的人穿上图 2 的衣服 | 2 | – |
| `hela3-image-background` | 换背景：图 1 的主体放进图 2 的地方 | 2 | – |
| `hela3-image-portrait` | 写真：给图里的人拍新照片 | 1 | – |

现成客户端里写死的名字也认：`sora-*`、`seedance*`、`doubao-seedance-*` 当作 `hela3-video`；`gpt-image-*`、`dall-e-*`、`seedream*`、`doubao-seedream-*` 当作 `hela3-image`。`GET /v1/models` 返回这张表。

## Seedance 格式

```python
from volcenginesdkarkruntime import Ark   # pip install volcengine-python-sdk
import time
ark = Ark(base_url="http://127.0.0.1:8771/api/v3", api_key="none")

# 文字生成视频
task = ark.content_generation.tasks.create(
    model="hela3-video",
    content=[{"type": "text", "text": "清晨的海边，一只柯基追着浪花跑"}],
    resolution="1080p", ratio="9:16", duration=5)
while (r := ark.content_generation.tasks.get(task_id=task.id)).status in ("queued", "running"):
    time.sleep(3)
print(r.status, r.content.video_url)
```

各个功能只是 `model` 和 `content` 不同：

```jsonc
// 首帧 / 首尾帧（role 不写就是首帧）
{"model": "hela3-video", "content": [
  {"type": "text", "text": "她转过身对镜头笑"},
  {"type": "image_url", "image_url": {"url": "https://…/a.jpg"}, "role": "first_frame"},
  {"type": "image_url", "image_url": {"url": "https://…/b.jpg"}, "role": "last_frame"}]}

// 参考图：人物、衣服、物品、场景，按顺序是图1、图2……
{"model": "hela3-video", "content": [
  {"type": "text", "text": "她穿着图2的外套走进图3的书店"},
  {"type": "image_url", "image_url": {"url": "…"}, "role": "reference_image"},
  {"type": "image_url", "image_url": {"url": "…"}, "role": "reference_image"},
  {"type": "image_url", "image_url": {"url": "…"}, "role": "reference_image"}]}

// 动作迁移；换成 hela3-swap 是换人，hela3-face 是换脸；hela3-upscale 只放视频
{"model": "hela3-motion", "duration": 5, "content": [
  {"type": "image_url", "image_url": {"url": "…"}, "role": "reference_image"},
  {"type": "video_url", "video_url": {"url": "…"}, "role": "reference_video"}]}
```

| 参数 | 说明 |
|---|---|
| `resolution` | `480p`、`720p`（默认）、`1080p`、`4k`，和官方写法一样；大小写都认，返回时一律用官方的小写。`1080p`、`4k` 会加一步 2 倍超分，多等十几秒；`4k` 是超分后再放大，细节不如真 4K |
| `ratio` | `16:9`、`4:3`、`1:1`、`3:4`、`9:16`、`21:9`、`adaptive`（默认）。有参考视频的功能跟随素材 |
| `duration` / `frames` | 秒数或帧数。`hela3-video` 是 2–15 秒，默认 5，有参考视频时默认跟视频一样长；有参考视频的功能默认处理整段，写了就只取前面这么多秒 |
| `seed` | 不写或 `-1` 时随机，结果里会返回实际用的值 |
| `generate_audio` | `false` 不要声音 |
| `return_last_frame` | `true` 时多给一张 `content.last_frame_url`，可以当下一段的首帧 |
| `output_format` | 只有 `mp4` |
| `callback_url` | 状态变化时把任务对象 POST 过去 |
| `execution_expires_after` | 排队超过这么多秒就作废 |

- 提示词末尾的 `--rs 720p --rt 16:9 --dur 5 --seed 1` 也认。`watermark` 不起作用：从不加水印。
- 不支持：参考音频、样片任务（`draft_task`）、组图、流式返回；会直接报错。
- `GET …/tasks` 支持 `page_num`、`page_size`、`filter.status`、`filter.model`、`filter.task_ids`。`DELETE` 取消排队的任务，或删除已结束的任务和文件。

图片：`ark.images.generate(model="hela3-image", prompt="…", image=["…"], size="2K")`。`size` 可以写 `1K`、`1.5K`、`2K`、`3K`、`4K` 或 `宽x高`；`response_format` 是 `url`（默认）或 `b64_json`；要多张时传 `n`。

## OpenAI 格式

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8771/v1", api_key="none", timeout=1800)

video = client.videos.create_and_poll(model="hela3-video", prompt="一只柯基追着浪花跑", seconds="5", size="720x1280")
client.videos.download_content(video.id).write_to_file("out.mp4")

# 一张图 = 首帧
client.videos.create(model="hela3-video", prompt="她转过身笑", input_reference=open("a.jpg", "rb"))

# 有视频的功能：OpenAI 没有这个字段，用 extra_body 加 video；大视频先上传
clip = client.files.create(file=open("dance.mp4", "rb"), purpose="user_data")
client.videos.create(model="hela3-motion", prompt="", input_reference=open("me.jpg", "rb"), extra_body={"video": clip.id})

# 图片
r = client.images.generate(model="hela3-image", prompt="雨夜的小巷", size="1024x1536")
r = client.images.edit(model="hela3-image-outfit", prompt="", image=[open("me.jpg", "rb"), open("jacket.jpg", "rb")])
```

```bash
# curl 可以重复传 input_reference
curl http://127.0.0.1:8771/v1/videos -F model=hela3-swap -F prompt= -F seconds=5 \
  -F video=@clip.mp4 -F input_reference=@left.png -F input_reference=@right.png
```

- `seconds` 可以是 2–15 的任意数；`size` 可以是任意 `宽x高`，成片就是这个尺寸。`size` 不写时约 720p；短边超过 768 才会加一步 2 倍超分。已有的视频单独放大用 `hela3-upscale`。
- `input_reference`：一张是首帧，两张以上是参考图。要改时写 `hela3`，例如两张图做首尾帧：`{"mode": "i2v"}`；一张图只作参考：`{"mode": "r2v"}`。
- `input_reference`、`video`、`image` 都可以是表单文件、网址、data URL、`file-…`，或已完成视频的 id（`video_…`）。
- 也有 `GET /videos`（列表）、`DELETE /videos/{id}`（取消或删除）、`POST /videos/edits`、`POST /videos/{id}/remix`（同样的图和种子，换提示词）、`content?variant=thumbnail|spritesheet`。
- 图片接口会等到生成完才返回，前面有视频在排队时要等更久，客户端超时请设长。断开连接就等于取消。`quality` 的 `low`、`medium` 更快。不支持 `mask`、透明背景和流式返回。

## 两种格式都适用

**`hela3` 对象**：这两种格式里没有的设置放这里，都可以不写。

| 功能 | 可以写 |
|---|---|
| `hela3-video` | `mode`（`t2v`/`i2v`/`r2v`；有参考视频时自动用 `v2v`）、`video_use`（`auto` 按提示词判断 / `edit` 改这段视频 / `new` 只作参考拍新的）、`sound`（`auto`/`original`/`generate`/`none`，只对参考视频有效）、`look`（`auto`/`real`/`natural`）、`expand`（`false` = 原样使用提示词）、`upscale`（`none`/`relayvsr`/`seedvr2`） |
| 有参考视频的功能 | `upscale`、`look`、`face_pick`（`largest`/`left`/`right`/`center`）、`hints`（每张图换掉谁，例如 `["左边的女人", "右边的男人"]`）、`prompt`；角色替换默认 C2，多人按照片顺序逐个替换，与网页/命令行一致 |
| 图片 | `look`、`expand`、`quality`（`hd`/`fast`） |

**提示词**：`hela3-motion`、`hela3-swap`、`hela3-face`、`hela3-upscale` 默认用内置指令；请求里给了 `prompt`（或 `hela3.prompt`）时，**整段替换**内置模板，不会和内置指令拼接。从零生成（`hela3-video` / 图片）的 `prompt` 默认自动扩写，`hela3.expand=false` 时原样使用。

**文件怎么传**：网址、data URL（base64）或先 `POST /v1/files` 上传再用 `file-…`（Seedance 格式写 `asset://file-…`）。官方的 Seedance 不收 base64 视频，这里可以。

**安全**：

- 默认只监听本机，不需要 key，`api_key` 随便填。
- 设了 `HELA3_API_KEY` 之后，两套接口都要带 `Authorization: Bearer <key>`；返回的下载链接自带签名，不用再带 key。
- 设置方法：`systemctl --user edit tela-webui`，写两行 `[Service]` 和 `Environment=HELA3_API_KEY=你的key`，再 `systemctl --user restart tela-webui`（先确认没有任务在跑）。
- 没设 key 时，来自其他网页的调用和通过域名的访问会被拒绝。
- key **只保护这两套接口**，不保护网页和 `/api/*`。要给别的机器用，请用反向代理只转发 `/v1/` 和 `/api/v3/`，并把对外地址写进 `HELA3_PUBLIC_URL`，下载链接才会正确。

**许可**：动作迁移用的 Motion Transfer v2.0 LoRA（旧角色替换退路 `mt2` 也会用到）**不允许把权重或它的功能做成对外提供的 API / SaaS**；角色替换默认的 C2 用 Singularity v1.3 底模（`manifest.json` 标 Apache-2.0）和 Character Swap v1.5 LoRA，换脸用 BFS Head Swap，H3-Image 的参考图 LoRA 对外托管也要先取得 MiniMax 书面授权。这套接口是给你自己的程序用的；要对外提供服务，先按 [production.md](production.md) 核清各模型许可。换脸和换人只用于你有权使用的照片和视频。

**错误**：都是 `{"error": {"message", "type", "param", "code"}}`。400 参数不对，401 key 不对，403 见上面的安全说明，404 没有这个模型或任务，503 服务正在更新。生成失败时查询任务会看到 `failed` 和原因。

## 网页自己的接口

`POST /api/upload`、`POST /api/jobs`、`GET /api/jobs/{id}` 仍然可用，字段见 README 3.2.1。动作迁移 / 角色替换的时间对齐也走这里：`temporal_align`（`off`/`clock`/`redistribute`）、`temporal_align_mass/strength/cap/window/inside_mass`、遮罩上传后传 `temporal_align_mask_upload_id` 及 `temporal_align_mask_invert/grow/feather`。
