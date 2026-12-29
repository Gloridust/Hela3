"""HTTP APIs in the formats of OpenAI (/v1/...) and Volcengine Ark, i.e. Seedance and Seedream (/api/v3/...).

Both are translations: a request becomes the same job the WebUI would queue (webui.create_job), so checks, defaults and
the queue are shared. docs/api.md describes it for users.
"""
import base64
import binascii
import hashlib
import hmac
import io
import ipaddress
import json
import math
import mmap
import os
import random
import re
import select
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path

import prompt_expand
import tela_image

API_KEY = os.environ.get("HELA3_API_KEY", "")
PUBLIC_URL = os.environ.get("HELA3_PUBLIC_URL", "").rstrip("/")
MAX_JSON = 256 * 1024 * 1024  # pictures may be inside as base64

# id: (what it does, takes a video, pictures allowed, job fields)
MODELS = {
    "hela3-video": ("文字、首帧/尾帧图、参考图或参考视频生成视频，2–15 秒，带声音", False, (0, 6), {}),
    "hela3-motion": ("动作迁移：图片里的人做视频里的动作，保留图片的场景", True, (1, 1), {"mode": "motion"}),
    "hela3-swap": ("角色替换：把视频里的人换成图片里的人，保留视频的背景和动作", True, (1, 4), {"mode": "swap"}),
    "hela3-face": ("换脸：只换视频里的脸", True, (1, 1), {"mode": "face"}),
    "hela3-upscale": ("视频 2 倍超分", True, (0, 0), {"mode": "upscale"}),
    "hela3-image": ("文字生图；带 1–8 张参考图时按参考图生成", None, (0, tela_image.MAX_REFS), {"kind": "image"}),
    "hela3-image-outfit": ("换装：图 1 的人穿上图 2 的衣服", None, (2, 2), {"kind": "image", "preset": "outfit"}),
    "hela3-image-background": ("换背景：图 1 的主体放进图 2 的地方", None, (2, 2), {"kind": "image", "preset": "background"}),
    "hela3-image-portrait": ("写真：给图里的人拍新照片", None, (1, 1), {"kind": "image", "preset": "portrait"}),
}
# Names existing clients have built in.
ALIASES = ((re.compile(r"sora|(doubao-|dreamina-)?seedance"), "hela3-video"), (re.compile(r"gpt-image|dall-e|chatgpt-image|(doubao-|dreamina-)?seedream"), "hela3-image"))
# What the "hela3" object of a request may set, by kind of job.
EXTRAS = {"video": {"mode", "look", "expand", "upscale", "phone_finish", "video_use", "sound"}, "edit": {"look", "upscale", "face_pick", "hints", "prompt"},
          "image": {"look", "expand", "quality"}}
OPENAI_STATUS = {"queued": "queued", "starting": "queued", "running": "in_progress", "done": "completed"}
ARK_STATUS = {"queued": "queued", "starting": "queued", "running": "running", "done": "succeeded", "cancelled": "cancelled"}
FINAL = ("done", "error", "cancelled")


class ApiError(Exception):
    def __init__(self, status, code, message, param=None):
        super().__init__(message)
        self.status, self.code, self.param = status, code, param


def bad(message, param=None):
    return ApiError(400, "invalid_value", message, param)


# ------------------------------------------------------------------ reading a request

def sniff(head):
    """(kind, extension) of a picture or video from its first bytes."""
    for magic, ext in ((b"\xff\xd8\xff", ".jpg"), (b"\x89PNG", ".png"), (b"GIF8", ".gif"), (b"BM", ".bmp")):
        if head.startswith(magic):
            return "photo", ext
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "photo", ".webp"
    if head[4:8] == b"ftyp":
        return ("photo", ".heic") if head[8:12] in (b"heic", b"heix", b"mif1", b"avif") else ("video", ".mov" if head[8:12] == b"qt  " else ".mp4")
    if head.startswith(b"\x1aE\xdf\xa3"):
        return "video", ".webm"
    return None, None


def multipart(handler, length, content_type, folder):
    """Fields of a multipart body as {name: [text or (filename, bytes-like)]}. The body goes to disk first: videos are large."""
    m = re.search(r'boundary="?([^";]+)"?', content_type)
    if not m:
        raise bad("multipart 请求缺少 boundary")
    mark = b"--" + m.group(1).encode("latin-1")
    spool = tempfile.TemporaryFile(dir=folder)
    left = length
    while left > 0:
        chunk = handler.rfile.read(min(1 << 20, left))
        if not chunk:
            raise bad("上传未完成")
        spool.write(chunk)
        left -= len(chunk)
    spool.flush()
    data = mmap.mmap(spool.fileno(), 0, access=mmap.ACCESS_READ)
    spool.close()  # the mapping keeps the data
    fields = {}
    at = data.find(mark)
    while at >= 0:
        start = at + len(mark)
        if data[start:start + 2] == b"--":
            break
        end = data.find(b"\r\n" + mark, start)
        head_end = data.find(b"\r\n\r\n", start)
        if end < 0 or head_end < 0 or head_end > end:
            raise bad("multipart 格式错误")
        head = data[start:head_end].decode("utf-8", "replace")
        name = re.search(r'[; ]name="([^"]*)"', head)
        filename = re.search(r'filename="([^"]*)"', head)
        if name:
            value = memoryview(data)[head_end + 4:end]
            key = name.group(1).removesuffix("[]")
            fields.setdefault(key, []).append((filename.group(1), value) if filename else bytes(value).decode("utf-8", "replace"))
        at = end + 2
    return fields


class ViewReader:
    """read(n) over a memoryview, without copying a whole video into memory."""

    def __init__(self, view):
        self.view, self.at = view, 0

    def read(self, n):
        part = bytes(self.view[self.at:self.at + n])
        self.at += len(part)
        return part


def size_of(value, param="size"):
    m = re.fullmatch(r"(\d{2,5})\s*[xX*×]\s*(\d{2,5})", str(value).strip())
    if not m:
        raise bad(f"{param} 格式应为 宽x高，例如 1280x720", param)
    w, h = int(m.group(1)), int(m.group(2))
    if not 1 / 3 <= w / h <= 3 or min(w, h) < 128 or w * h > 17_000_000:
        raise bad(f"{param} 超出范围：宽高比 1:3 到 3:1，每边至少 128，总共不超过约 1700 万像素", param)
    return w // 2 * 2, h // 2 * 2


def number(value, param, low, high, kind=int):
    try:
        v = kind(str(value))
    except ValueError:
        raise bad(f"{param} 必须是数字", param) from None
    if not low <= v <= high:
        raise bad(f"{param} 需在 {low} 到 {high} 之间", param)
    return v


def truth(value):
    return value if isinstance(value, bool) else str(value).strip().lower() in ("1", "true", "yes", "on")


class Api:
    def __init__(self, web):
        self.web = web  # attribute access to the running webui module
        self.shown = {}  # job id -> highest progress reported, so that it never goes back

    # -------------------------------------------------------------- access

    def check_access(self, h):
        if API_KEY:
            given = h.headers.get("Authorization", "").removeprefix("Bearer ").strip()
            if not hmac.compare_digest(given.encode(), API_KEY.encode()):
                raise ApiError(401, "invalid_api_key", "API key 不正确：请求头要带 Authorization: Bearer <HELA3_API_KEY>")
            return
        # Without a key only programs on this machine or its network may call, not a web page the user happens to open:
        # its requests carry another Origin, or reach this server under a domain name of that page.
        host = h.headers.get("Host", "")
        name = urllib.parse.urlsplit("//" + host).hostname or ""
        try:
            ipaddress.ip_address(name)
        except ValueError:
            if name and "." in name and not name.endswith((".local", ".localhost", ".lan")):
                raise ApiError(403, "api_key_required", "通过域名访问时必须先设置 HELA3_API_KEY") from None
        origin = h.headers.get("Origin")
        if origin and urllib.parse.urlsplit(origin).netloc != host:
            raise ApiError(403, "api_key_required", "从其他网页调用时必须先设置 HELA3_API_KEY")

    def sign(self, job_id, name):
        return hmac.new(API_KEY.encode(), f"{job_id}/{name}".encode(), hashlib.sha256).hexdigest()[:32]

    def output_url(self, h, job_id, name):
        base = PUBLIC_URL or f"{h.headers.get('X-Forwarded-Proto', 'http')}://{h.headers.get('X-Forwarded-Host') or h.headers.get('Host')}" if h else PUBLIC_URL
        base = base or f"http://127.0.0.1:{self.web.PORT}"
        return f"{base}/v1/outputs/{job_id}/{urllib.parse.quote(name)}" + (f"?sig={self.sign(job_id, name)}" if API_KEY else "")

    # -------------------------------------------------------------- material

    def store(self, name, source, kind=None, length=None, param=None):
        head = source.read(16)
        found, ext = sniff(head)
        if not found or (kind and found != kind):
            wanted = {"photo": "图片（JPEG、PNG、WebP）", "video": "视频（MP4、MOV、WebM）", None: "图片或视频"}[kind]
            raise bad(f"需要{wanted}，收到的文件不是", param)
        stem = Path(self.web.safe_name(name or "", "") or ("photo" if found == "photo" else "video")).stem or "file"
        whole = type("Joined", (), {"read": lambda _, n, rest=[head]: rest.pop() if rest else source.read(n)})()
        meta = self.web.store_upload(found, stem + ext, whole, length)
        if found == "video" and not meta.get("video"):
            raise bad("视频无法读取", param)
        return meta

    def material(self, value, kind, param):
        """An upload from any of the ways the two formats pass a file: a form file, a URL, a data URL, or an id from here."""
        if isinstance(value, tuple):
            return self.store(value[0], ViewReader(value[1]), kind, len(value[1]), param)
        if isinstance(value, dict):
            value = next((value[k] for k in ("file_id", "image_url", "video_url", "url", "id") if value.get(k)), None)
            if isinstance(value, dict):
                value = value.get("url")
        if not isinstance(value, str) or not value.strip():
            raise bad(f"{param} 里没有可用的文件", param)
        value = value.strip()
        if value.startswith("data:"):
            head, _, data = value.partition(",")
            if not head.endswith(";base64"):
                raise bad(f"{param} 的 data URL 必须是 base64", param)
            try:
                raw = base64.b64decode(data, validate=False)
            except (binascii.Error, ValueError):
                raise bad(f"{param} 的 base64 无法解码", param) from None
            return self.store(kind, io.BytesIO(raw), kind, len(raw), param)
        if value.startswith(("http://", "https://")):
            path = urllib.parse.urlsplit(value).path
            m = re.fullmatch(r"/v1/outputs/([\w-]+)/([^/]+)", path)
            own = self.own_output(m.group(1), urllib.parse.unquote(m.group(2))) if m else None
            if own:  # one of our own results, no need to fetch it over HTTP
                return self.material_file(own, kind, param)
            try:
                req = urllib.request.Request(value, headers={"User-Agent": "Mozilla/5.0 (compatible; api-client)"})
                with urllib.request.urlopen(req, timeout=60) as r:
                    return self.store(urllib.parse.unquote(Path(path).name), r, kind, None, param)
            except (OSError, ValueError) as e:
                if isinstance(e, self.web.BadRequest):
                    raise
                raise bad(f"{param} 的链接下载失败：{e}", param) from None
        value = value.removeprefix("asset://")
        if value.startswith("file-"):
            meta = self.web.upload_meta(value.removeprefix("file-"))
            if not meta or meta["kind"] != kind:
                raise bad(f"{param}：没有这个文件，或类型不对：{value}", param)
            return meta
        job = self.find(value)
        if job and job["status"] == "done":
            return self.material_file(self.web.OUT_ROOT / job["id"] / job["outputs"][0]["name"], kind, param)
        raise bad(f"{param} 要给网址、data URL、file-… 或已完成任务的 id", param)

    def material_file(self, path, kind, param):
        with open(path, "rb") as f:
            return self.store(path.name, f, kind, None, param)

    # -------------------------------------------------------------- a request becomes a job

    def model(self, name, kind, default):
        name = str(name or default).strip()
        found = name if name in MODELS else next((to for rx, to in ALIASES if rx.match(name.lower())), None)
        if not found or (MODELS[found][1] is None) != (kind == "image"):
            usable = [m for m, v in MODELS.items() if (v[1] is None) == (kind == "image")]
            raise ApiError(404, "model_not_found", f"没有模型 {name}；可用：" + "、".join(usable), "model")
        return found

    def extras(self, value, kind):
        if isinstance(value, str) and value.strip():
            try:
                value = json.loads(value)
            except ValueError:
                raise bad("hela3 必须是 JSON 对象", "hela3") from None
        value = value or {}
        if not isinstance(value, dict) or set(value) - EXTRAS[kind]:
            raise bad("hela3 只接受：" + "、".join(sorted(EXTRAS[kind])), "hela3")
        return dict(value)

    def video_job(self, protocol, asked, *, prompt, first=None, last=None, refs=(), video=None, seconds=None, want=None,
                  aspect="auto", seed=None, silent=False, extras=None, record=None):
        """Queue a video job. want: {} for the full tuned size, {"w","h"} or {"short"}; it also decides how large to render."""
        model = self.model(asked, "video", "hela3-video")
        _, needs_video, (low, high), fields = MODELS[model]
        extra = self.extras(extras, "edit" if needs_video else "video")
        want, notes = dict(want or {}), []
        pictures = [p for p in (first, last) if p] + list(refs)
        body = dict(fields)
        body["seed"] = random.randrange(2 ** 31) if seed is None or seed < 0 else seed
        short = min(want["w"], want["h"]) if "w" in want else want.get("short")
        if not low <= len(pictures) <= high:
            raise bad(f"{model} 需要 {low if low == high else f'{low}–{high}'} 张图片，收到 {len(pictures)} 张")
        if needs_video:
            if not video:
                raise bad(f"{model} 需要一段视频")
            if "w" in want:  # the picture or the video decides the shape
                want = {"short": short}
                notes.append("画面比例跟随素材，size 只用来决定清晰度")
            info = video["video"]
            length = min(seconds or info["duration"], info["duration"])
            if body["mode"] in ("motion", "face") and length > 27.1:
                raise bad(f"视频太长（{length:.1f} 秒），{model} 一次最多 27 秒；可以用时长参数只取前面一段")
            if seconds and seconds < info["duration"]:
                # The engines work on 5 + 17k frames: the nearest count that the video is long enough for.
                body["frames"] = min(5 + 17 * max(0, round((seconds * 24 - 5) / 17)), self.web.snap_frames_24(info["duration"]))
            body.update(photos=[{"upload_id": p["id"], "hint": h} for p, h in zip(pictures, (extra.pop("hints", None) or []) + [""] * 9)],
                        video_upload_id=video["id"], phone=False)
            own = extra.pop("prompt", None)
            if own or prompt_expand.is_finished(prompt or ""):
                body["prompt"] = own or prompt  # replaces the tuned instructions, so only when it is clearly meant to
            elif (prompt or "").strip():
                notes.append(f"{model} 不使用普通提示词，用的是内置的指令")
            if silent:
                want["mute"] = True
            if short and short > 768 and body["mode"] != "upscale":
                self.sharper(body, notes)
        else:
            if video:
                if extra.get("mode") not in (None, "v2v"):
                    raise bad("带参考视频时 mode 只能是 v2v", "hela3")
                body["video_upload_id"] = video["id"]
            body["mode"] = extra.pop("mode", None) or "v2v" if video else extra.pop("mode", None) or ("r2v" if refs else "i2v" if first else "t2v")
            body.update(photos=[{"upload_id": p["id"]} for p in pictures], prompt=prompt, aspect=aspect, silent=silent)
            if seconds:
                body["seconds"] = seconds
            if short and short <= 768:  # small enough without the 2x step
                area = 0.42 if short <= 540 else 0.90
                body["size"] = "x".join(map(str, tela_image.dimensions(want["w"] / want["h"], area * 1024 ** 2))) if "w" in want else f"{area}mp"
            else:
                if short:
                    self.sharper(body, notes)
                if "w" in want:
                    body["size"] = "x".join(map(str, tela_image.dimensions(want["w"] / want["h"], 0.90 * 1024 ** 2)))
            if "w" in want:
                body["aspect"] = tela_image.nearest_ratio(want["w"] / want["h"])
        body.update({("phone" if k == "phone_finish" else k): v for k, v in extra.items()})
        keep = {**(record or {}), "protocol": protocol, "model": str(asked or model), "seconds": seconds or body.get("seconds") or (
            round(video["video"]["duration"], 2) if video else 5), "notes": notes, "at": int(time.time())}
        return self.web.create_job(body, {"api": keep, "want": want})

    def image_jobs(self, protocol, asked, *, prompt, pictures=(), count=1, want=None, seed=None, quality=None, extras=None):
        model = self.model(asked, "image", "hela3-image")
        extra = self.extras(extras, "image")
        want = dict(want or {})
        low, high = MODELS[model][2]
        if not low <= len(pictures) <= high:
            raise bad(f"{model} 需要 {low if low == high else f'{low}–{high}'} 张图片，收到 {len(pictures)} 张")
        body = {**MODELS[model][3], "prompt": prompt, "refs": [p["id"] for p in pictures]}
        area = want["w"] * want["h"] if "w" in want else want.get("area")
        # Rendered at 4 or 16 megapixels in any case, the range the model is good at, and then scaled down.
        fast = quality in ("low", "medium", "standard") or (area and area <= 4_300_000 and quality not in ("high", "xhigh", "max", "hd"))
        body["quality"] = "fast" if fast else "hd"
        body.update(extra)
        if "w" in want:
            ratio = want["w"] / want["h"]
            body["size"] = "x".join(map(str, tela_image.dimensions(ratio, tela_image.QUALITY[body["quality"]] if body["quality"] in tela_image.QUALITY else 4e6)))
            body["aspect"] = tela_image.nearest_ratio(ratio)
        seed = random.randrange(2 ** 31) if seed is None or seed < 0 else seed
        keep = {"protocol": protocol, "model": str(asked or model), "at": int(time.time())}
        return [self.web.create_job({**body, "seed": seed + i}, {"api": keep, "want": want}) for i in range(count)]

    def wait(self, h, jobs):
        """Block until the jobs are finished, as the picture APIs are synchronous. Drops them when the client hangs up."""
        ids = [j["id"] for j in jobs]
        while True:
            found = [self.web.find_job(i) for i in ids]
            if all(j is None or j["status"] in FINAL for j in found):
                break
            try:
                gone = select.select([h.connection], [], [], 0.4)[0] and h.connection.recv(1, socket.MSG_PEEK) == b""
            except OSError:
                gone = True
            if gone:
                for i in ids:
                    self.web.cancel_job(i)
                raise ConnectionResetError
        for j in found:
            if j is None or j["status"] != "done":
                raise ApiError(500, "generation_failed", self.failure(j))
        return found

    # -------------------------------------------------------------- jobs shown to clients

    def find(self, ident):
        job = self.web.find_job(re.sub(r"^(video_|cgt-)", "", str(ident)))
        return job if job and (job["params"].get("kind") or "video") == "video" else None

    def need(self, ident):
        job = self.find(ident)
        if not job:
            raise ApiError(404, "not_found", f"没有这个任务：{ident}")
        return job

    def sharper(self, body, notes):
        """The caller wants more than 768 lines, which takes the 2x step."""
        if "relayvsr" in self.web.ready_upscalers():
            body["upscale"] = "relayvsr"
        else:
            notes.append("超分模型还没下载，成片按普通方式放大：python3 download_models.py upscale --yes")

    @staticmethod
    def notes(job):
        """Remarks for the client, among them that a request was not expanded, which costs quality."""
        plain = "内置模板" in (job.get("log") or "")
        return list((job["params"].get("api") or {}).get("notes") or []) + (
            ["没有扩写提示词的语言模型，用了内置模板，效果会差一些；安装：hela3 llm"] if plain else [])

    @staticmethod
    def failure(job):
        if not job:
            return "任务已被删除"
        if job["status"] == "cancelled":
            return "任务已取消"
        errors = [x.strip() for x in (job.get("log") or "").split("\n") if re.search(r"error|out of memory|not found|failed", x, re.I)]
        return (job.get("error") or "生成失败") + (f"（{errors[-1][:300]}）" if errors else "")

    def progress(self, job):
        if job["status"] in FINAL:
            self.shown.pop(job["id"], None)
            return 100 if job["status"] == "done" else 0
        if job["status"] != "running":
            return 0
        stage, step = job.get("stage") or "", (job.get("progress") or 0) / 100
        low, high = (1, 5) if "提示词" in stage else (80, 98) if "超分" in stage or "后处理" in stage else (5, 80)
        now = max(self.shown.get(job["id"], 1), int(low + (high - low) * step))
        self.shown[job["id"]] = now
        return now

    def own_output(self, job_id, name):
        job = self.web.find_job(job_id)
        names = {o.get(k) for o in (job or {}).get("outputs", []) for k in ("name", "view")}
        return self.web.OUT_ROOT / job_id / name if name in names else None

    def shape(self, job):
        """Pixel size and length of a finished video, read once and kept with the job."""
        api = job["params"].setdefault("api", {})
        if job["status"] == "done" and not api.get("made"):
            api["made"] = self.web.probe_video(self.web.OUT_ROOT / job["id"] / job["outputs"][0]["name"]) or {}
        return api.get("made") or {}

    def finished_at(self, job):
        from datetime import datetime
        try:
            return int(datetime.fromisoformat(job["finished_at"]).timestamp())
        except (TypeError, ValueError):
            return None

    def openai_video(self, job):
        p = job["params"]
        api, made, want = p.get("api") or {}, self.shape(job), p.get("want") or {}
        status = OPENAI_STATUS.get(job["status"], "failed")
        seconds = made.get("duration") or api.get("seconds") or p.get("seconds") or 0
        out = {"id": "video_" + job["id"], "object": "video", "created_at": int(job["created_ts"]), "completed_at": self.finished_at(job) if status == "completed" else None,
               "expires_at": None, "model": api.get("model") or "hela3-video", "status": status, "progress": self.progress(job), "prompt": p.get("prompt") or api.get("prompt") or None,
               "seconds": f"{round(seconds, 1):g}", "size": f"{made['w']}x{made['h']}" if made else f"{want['w']}x{want['h']}" if "w" in want else "auto",
               "remixed_from_video_id": api.get("remix"), "error": None, "seed": p.get("seed")}
        if status == "failed":
            out["error"] = {"code": "cancelled" if job["status"] == "cancelled" else "generation_failed", "message": self.failure(job)}
        if self.notes(job):
            out["notes"] = self.notes(job)
        return out

    def ark_task(self, job, h=None):
        p = job["params"]
        api, made = p.get("api") or {}, self.shape(job)
        status = "expired" if api.get("expired") else ARK_STATUS.get(job["status"], "failed")
        stamp = self.finished_at(job) or int(job.get("started_at") or job["created_ts"])
        out = {"id": "cgt-" + job["id"], "model": api.get("model") or "hela3-video", "status": status, "error": None,
               "created_at": int(job["created_ts"]), "updated_at": stamp, "seed": p.get("seed"), "service_tier": "default", "priority": 0,
               "execution_expires_after": api.get("expires", 172800), "generate_audio": not (p.get("silent") or (p.get("want") or {}).get("mute")), "draft": False,
               "duration": round(made.get("duration") or api.get("seconds") or 0), "framespersecond": 24}
        if made:
            w, height = made["w"], made["h"]
            tokens = int(w * height * 24 * made["duration"] / 1024)
            out.update(resolution=api.get("resolution") or min(ARK_SHORT, key=lambda k: abs(math.log(ARK_SHORT[k] / min(w, height)))), ratio=min(ARK_RATIOS, key=lambda r: abs(math.log(w / height / ratio_of(r)))),
                       content={"video_url": self.output_url(h, job["id"], job["outputs"][0]["name"])}, usage={"completion_tokens": tokens, "total_tokens": tokens})
            last = next((o["name"] for o in job["outputs"] if o["name"].endswith("-last.png")), None)
            if last:
                out["content"]["last_frame_url"] = self.output_url(h, job["id"], last)
        if status in ("failed", "expired"):
            out["error"] = {"code": "TaskExpired" if status == "expired" else "InternalServiceError", "message": "排队超过 execution_expires_after" if status == "expired" else self.failure(job)}
        if self.notes(job):
            out["notes"] = self.notes(job)
        return out

    def remove(self, job):
        """Cancel a waiting or running job; delete a finished one with its files."""
        if job["status"] in FINAL:
            self.web.forget_job(job["id"])
            shutil.rmtree(self.web.OUT_ROOT / job["id"], ignore_errors=True)
        else:
            self.web.cancel_job(job["id"])

    # -------------------------------------------------------------- OpenAI

    def openai_create_video(self, f, remix=None):
        if f.get("characters"):
            raise bad("不支持 characters；人物用参考图传入", "characters")
        refs = [self.material(v, "photo", "input_reference") for v in listed(f.get("input_reference"))]
        video = listed(f.get("video") or f.get("input_video"))
        video = self.material(video[0], "video", "video") if video else None
        size = f.get("size")
        want = dict(zip("wh", size_of(size))) if size and size != "auto" else {}
        extras = self.extras(f.get("hela3"), "edit" if video else "video")
        frames = len(refs) == 1 or extras.get("mode") == "i2v"  # one picture is the first frame, as in OpenAI's API; several are references
        if extras.get("mode") == "r2v":
            frames = False
        return self.video_job("openai", f.get("model"), prompt=f.get("prompt") or "", first=refs[0] if refs and frames else None,
                              last=refs[1] if frames and len(refs) > 1 else None, refs=refs[2:] if frames else refs, video=video,
                              seconds=number(f["seconds"], "seconds", 1, 90, float) if f.get("seconds") else None, want=want,
                              seed=number(f["seed"], "seed", -1, 2 ** 31 - 1) if f.get("seed") not in (None, "") else None,
                              silent=truth(f.get("silent", False)), extras=extras, record={"prompt": str(f.get("prompt") or "")[:8000]})

    def openai_remix(self, job, f):
        p = job["params"]
        if p["mode"] not in self.web.CREATE_MODES:
            raise bad("只有 hela3-video 生成的视频能 remix")
        if not str(f.get("prompt") or "").strip():
            raise bad("缺少 prompt", "prompt")
        body = {**{k: p[k] for k in ("mode", "aspect", "look", "seed", "expand", "seconds", "size", "phone", "silent")}, "upscale": p["upscale"] or "none",
                "prompt": f["prompt"], "photos": [{"upload_id": x["upload_id"]} for x in p["photos"]],
                **({"video_upload_id": p["video"]["upload_id"], "video_use": p.get("video_use"), "sound": p.get("sound")} if p.get("video") else {})}
        api = {**(p.get("api") or {}), "protocol": "openai", "remix": "video_" + job["id"], "notes": [], "at": int(time.time())}
        api.pop("made", None)
        return self.web.create_job(body, {"api": api, "want": p.get("want") or {}})

    def openai_images(self, h, f, edit):
        if f.get("mask"):
            raise bad("不支持 mask：在 prompt 里说明要改哪里即可", "mask")
        if truth(f.get("stream", False)):
            raise bad("不支持 stream", "stream")
        if f.get("background") == "transparent":
            raise bad("不支持透明背景", "background")
        fmt = {"png": "png", "jpeg": "jpg", "jpg": "jpg", "webp": "webp"}.get(f.get("output_format") or "png")
        if not fmt:
            raise bad("output_format 只支持 png、jpeg、webp", "output_format")
        if fmt == "webp" and not self.web.webp_writer():
            raise bad("这台机器不能写 WebP（需要 Pillow，运行 install.sh 会装）；请用 png 或 jpeg", "output_format")
        pictures = [self.material(v, "photo", "image") for v in listed(f.get("image")) + listed(f.get("images"))]
        if edit and not pictures:
            raise bad("缺少 image", "image")
        size = f.get("size")
        want = dict(zip("wh", size_of(size))) if size and size != "auto" else {}
        jobs = self.image_jobs("openai", f.get("model"), prompt=f.get("prompt") or "", pictures=pictures, count=number(f.get("n") or 1, "n", 1, 10),
                               want={**want, "format": fmt}, quality=f.get("quality"), extras=f.get("hela3"),
                               seed=number(f["seed"], "seed", -1, 2 ** 31 - 1) if f.get("seed") not in (None, "") else None)
        data = []
        for job in self.wait(h, jobs):
            path = self.web.OUT_ROOT / job["id"] / job["outputs"][0]["name"]
            if f.get("response_format") == "url":
                data.append({"url": self.output_url(h, job["id"], path.name)})
            else:
                data.append({"b64_json": base64.b64encode(path.read_bytes()).decode()})
        return {"created": int(time.time()), "data": data, "output_format": f.get("output_format") or "png"}

    def openai_content(self, h, job, variant):
        if job["status"] != "done":
            raise ApiError(409 if job["status"] not in FINAL else 404, "video_not_ready", "视频还没有完成" if job["status"] not in FINAL else self.failure(job))
        path = self.web.OUT_ROOT / job["id"] / job["outputs"][0]["name"]
        if variant == "video":
            return h.send_file(path, path.name)
        if variant not in ("thumbnail", "spritesheet"):
            raise bad("variant 必须是 video、thumbnail 或 spritesheet", "variant")
        out = path.with_name(path.stem + ("-thumb.jpg" if variant == "thumbnail" else "-sheet.jpg"))
        if not out.exists():
            length = self.shape(job).get("duration") or 1
            how = "scale=-2:640" if variant == "thumbnail" else f"fps={15 / length:.4f},scale=-2:320,tile=5x3"
            if subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(path), "-vf", how, "-frames:v", "1", str(out)]).returncode:
                raise ApiError(500, "server_error", "缩略图生成失败")
        h.send_file(out)

    # -------------------------------------------------------------- Ark

    def ark_create(self, f):
        flags, texts, pics, video = {}, [], {"first_frame": [], "last_frame": [], "reference_image": []}, None
        content = f.get("content")
        if not isinstance(content, list) or not content:
            raise bad("content 必须是非空数组", "content")
        for item in content:
            kind = item.get("type") if isinstance(item, dict) else None
            role = item.get("role") if kind else None
            if kind == "text":
                text, found = ark_flags(str(item.get("text") or ""))
                texts.append(text)
                flags.update(found)
            elif kind == "image_url":
                if (role or "first_frame") not in pics:
                    raise bad(f"图片的 role 不支持 {role}", "content")
                pics[role or "first_frame"].append(self.material(item.get("image_url"), "photo", "image_url"))
            elif kind == "video_url":
                if video:
                    raise bad("只支持一段参考视频", "content")
                video = self.material(item.get("video_url"), "video", "video_url")
            else:
                raise bad(f"content 不支持 {kind}（可用：text、image_url、video_url）", "content")
        opt = {**flags, **{k: v for k, v in f.items() if v is not None}}
        first, last, refs = pics["first_frame"], pics["last_frame"], pics["reference_image"]
        if video or f.get("model") in MODELS and MODELS[f["model"]][1]:
            refs, first, last = first + last + refs, [], []  # these models have one kind of picture
        if (first or last) and refs:
            raise bad("首帧/尾帧和参考图不能同时使用", "content")
        if len(first) > 1 or len(last) > 1 or (last and not first):
            raise bad("首帧最多 1 张；有尾帧时必须有首帧", "content")
        resolution, ratio = str(opt.get("resolution") or "").strip().lower(), str(opt.get("ratio") or "adaptive").strip().lower()
        if not resolution and not (f.get("model") in MODELS and MODELS[f["model"]][3].get("mode") == "upscale"):
            resolution = "720p"  # the official default
        if str(opt.get("output_format") or "mp4").lower() != "mp4":
            raise bad("output_format 只支持 mp4", "output_format")
        want = {}
        if resolution:
            if resolution not in ARK_SHORT:
                raise bad("resolution 只支持 " + "、".join(ARK_SHORT), "resolution")
            want["short"] = ARK_SHORT[resolution]
        if ratio not in ("adaptive", "keep_ratio"):
            if ratio not in ARK_RATIOS:
                raise bad("ratio 只支持 adaptive、" + "、".join(ARK_RATIOS), "ratio")
            if want:
                r, n = ratio_of(ratio), want.pop("short")
                want.update(w=round(n * max(1, r) / 2) * 2, h=round(n / min(1, r) / 2) * 2)
        else:
            ratio = "auto"
        if truth(opt.get("return_last_frame", False)):
            want["last_frame"] = True
        seconds = opt.get("duration")
        if opt.get("frames"):
            seconds = number(opt["frames"], "frames", 5, 2000) / 24
        elif seconds not in (None, "", -1, "-1"):
            seconds = number(seconds, "duration", 1, 90, float)
        else:
            seconds = None
        callback = str(opt.get("callback_url") or "")
        if callback and not callback.startswith(("http://", "https://")):
            raise bad("callback_url 必须是 http(s) 网址", "callback_url")
        prompt = "\n".join(t for t in texts if t)
        record = {"prompt": prompt[:8000], "resolution": resolution or None, "callback": callback or None,
                  "expires": number(opt.get("execution_expires_after") or 172800, "execution_expires_after", 60, 259200)}
        return self.video_job("ark", f.get("model"), prompt=prompt, first=first[0] if first else None, last=last[0] if last else None, refs=refs, video=video,
                              seconds=seconds, want=want, aspect=ratio, seed=number(opt["seed"], "seed", -1, 2 ** 31 - 1) if opt.get("seed") not in (None, "") else None,
                              silent=not truth(opt.get("generate_audio", True)), extras=f.get("hela3"), record=record)

    def ark_list(self, h, q):
        get = lambda k, d=None: (q.get(k) or [d])[0]  # noqa: E731
        page, per = number(get("page_num", 1), "page_num", 1, 500), number(get("page_size", 20), "page_size", 1, 500)
        ids = {i.removeprefix("cgt-") for i in q.get("filter.task_ids", [])}
        with self.web.LOCK:
            jobs = [j for j in self.web.JOBS if (j["params"].get("api") or {}).get("protocol") == "ark" and j["params"].get("kind") != "image"]
        items = [self.ark_task(j, h) for j in jobs if not ids or j["id"] in ids]
        items = [t for t in items if get("filter.status") in (None, t["status"]) and get("filter.model") in (None, t["model"])]
        return {"total": len(items), "items": items[(page - 1) * per:page * per]}

    def ark_images(self, h, f):
        if f.get("sequential_image_generation") == "auto":
            raise bad("不支持组图（sequential_image_generation=auto）；要多张时用 n", "sequential_image_generation")
        for name in ("stream", "layer_decomposition"):
            if truth(f.get(name, False)):
                raise bad(f"不支持 {name}", name)
        fmt = {"png": "png", "jpeg": "jpg"}.get(f.get("output_format") or "png")
        if not fmt or f.get("background") == "transparent":
            raise bad("output_format 只支持 png、jpeg，不支持透明背景", "output_format")
        size, want = str(f.get("size") or ""), {}
        tier = re.fullmatch(r"(1|1\.5|2|3|4)[kK]", size)
        if tier:
            want = {"area": int((float(tier.group(1)) * 1024) ** 2)}
        elif size and size != "adaptive":
            want = dict(zip("wh", size_of(size)))
        pictures = [self.material(v, "photo", "image") for v in listed(f.get("image"))]
        jobs = self.image_jobs("ark", f.get("model"), prompt=f.get("prompt") or "", pictures=pictures, count=number(f.get("n") or 1, "n", 1, 10),
                               want={**want, "format": fmt}, extras=f.get("hela3"), seed=number(f["seed"], "seed", -1, 2 ** 31 - 1) if f.get("seed") not in (None, "") else None)
        data, tokens = [], 0
        for job in self.wait(h, jobs):
            path = self.web.OUT_ROOT / job["id"] / job["outputs"][0]["name"]
            w, height = picture_size(path)
            tokens += w * height // 256
            how = {"b64_json": base64.b64encode(path.read_bytes()).decode()} if f.get("response_format") == "b64_json" else {"url": self.output_url(h, job["id"], path.name)}
            data.append({**how, "size": f"{w}x{height}", "output_format": f.get("output_format") or "png"})
        return {"model": str(f.get("model") or "hela3-image"), "created": int(time.time()), "data": data,
                "usage": {"input_images": len(pictures), "generated_images": len(data), "output_tokens": tokens, "total_tokens": tokens}}

    # -------------------------------------------------------------- background: callbacks and expiry

    def watch(self):
        while True:
            time.sleep(1)
            with self.web.LOCK:
                jobs = [j for j in self.web.JOBS if (j["params"].get("api") or {}).get("protocol") == "ark"]
            for job in jobs:
                api = job["params"]["api"]
                if job["status"] == "queued" and time.time() - job["created_ts"] > api.get("expires", 172800):
                    api["expired"] = True
                    self.web.cancel_job(job["id"])
                if not api.get("callback") or api.get("told") == job["status"] or job["status"] == "starting":
                    continue
                api["told"] = job["status"]
                self.web.save_jobs()
                threading.Thread(target=self.call_back, args=(api["callback"], self.ark_task(job)), daemon=True).start()

    @staticmethod
    def call_back(url, task):
        req = urllib.request.Request(url, json.dumps(task, ensure_ascii=False).encode(), {"Content-Type": "application/json"})
        for delay in (1, 5, 0):
            try:
                urllib.request.urlopen(req, timeout=10).read()
                return
            except (OSError, ValueError):
                time.sleep(delay)

    # -------------------------------------------------------------- routing

    def body(self, h, folder):
        length = int(h.headers.get("Content-Length") or 0)
        ctype = h.headers.get("Content-Type", "")
        h.body_taken = True
        if length > self.web.MAX_UPLOAD_BYTES:
            raise ApiError(413, "request_too_large", "请求体过大")
        if ctype.startswith("multipart/form-data"):
            fields = multipart(h, length, ctype, folder) if length else {}
            return {k: v if len(v) > 1 or isinstance(v[0], tuple) else v[0] for k, v in fields.items()}
        if length > MAX_JSON:
            raise ApiError(413, "request_too_large", "JSON 请求体过大；大文件先用 POST /v1/files 上传，或给网址")
        try:
            data = json.loads(h.rfile.read(length) or b"{}")
        except ValueError:
            raise bad("请求体不是有效的 JSON") from None
        if not isinstance(data, dict):
            raise bad("请求体必须是 JSON 对象")
        return data

    def handle(self, h, method):
        """Answer an API request."""
        url = urllib.parse.urlsplit(h.path)
        ark = url.path.startswith("/api/v3/")
        path = url.path.removeprefix("/api/v3" if ark else "/v1").rstrip("/")
        q = urllib.parse.parse_qs(url.query)
        try:
            m = re.fullmatch(r"/outputs/([\w-]+)/([^/]+)", path)
            if m and not ark and method in ("GET", "HEAD"):  # links in answers work without the key: they carry a signature
                name = urllib.parse.unquote(m.group(2))
                if API_KEY and not hmac.compare_digest((q.get("sig") or [""])[0].encode(), self.sign(m.group(1), name).encode()):
                    raise ApiError(403, "invalid_signature", "链接的签名不对")
                out = self.own_output(m.group(1), name)
                if not out:
                    raise ApiError(404, "not_found", "文件不存在")
                with self.web.track_request():
                    return h.send_file(out)
            self.check_access(h)
            if method == "POST":
                self.web.check_drain()
                # Every way in is one of these two, so a page on another site cannot use a "simple" form or text request.
                if not h.headers.get("Content-Type", "").startswith(("application/json", "multipart/form-data")):
                    raise bad("Content-Type 必须是 application/json 或 multipart/form-data")
            answer = (self.ark if ark else self.openai)(h, method, path, q)
            if answer is not None:
                h.send_json(answer)
        except ApiError as e:
            self.error(h, ark, e)
        except self.web.BadRequest as e:
            self.error(h, ark, bad(str(e)))
        except self.web.Draining as e:
            self.error(h, ark, ApiError(503, "server_is_updating", str(e)))
        except (BrokenPipeError, ConnectionResetError):
            h.close_connection = True

    @staticmethod
    def error(h, ark, e):
        h.close_connection = True
        left = int(h.headers.get("Content-Length") or 0)
        if not getattr(h, "body_taken", False) and left <= 32 << 20:
            h.rfile.read(left)  # otherwise the client sees a broken connection instead of this answer
        kind = {401: "authentication_error", 403: "permission_error", 404: "not_found_error"}.get(e.status, "invalid_request_error" if e.status < 500 else "server_error")
        code = {"invalid_value": "InvalidParameter", "invalid_api_key": "AuthenticationError", "model_not_found": "InvalidEndpointOrModel.NotFound",
                "not_found": "ResourceNotFound"}.get(e.code, e.code) if ark else e.code
        h.send_json({"error": {"message": str(e), "type": kind, "param": e.param, "code": code}}, e.status)

    def openai(self, h, method, path, q):
        folder = self.web.STATE_DIR
        if method in ("GET", "HEAD"):
            if path == "/models":
                return {"object": "list", "data": [{"id": k, "object": "model", "created": 1766880000, "owned_by": "hela3", "description": v[0]} for k, v in MODELS.items()]}
            m = re.fullmatch(r"/models/([\w.-]+)", path)
            if m and m.group(1) in MODELS:
                return {"id": m.group(1), "object": "model", "created": 1766880000, "owned_by": "hela3", "description": MODELS[m.group(1)][0]}
            if path == "/videos":
                return self.openai_list(q)
            m = re.fullmatch(r"/videos/([\w-]+)(/content)?", path)
            if m and m.group(2):
                with self.web.track_request():
                    return self.openai_content(h, self.need(m.group(1)), (q.get("variant") or ["video"])[0])
            if m:
                return self.openai_video(self.need(m.group(1)))
            m = re.fullmatch(r"/files/file-([a-f0-9]{12})(/content)?", path)
            if m:
                meta = self.web.upload_meta(m.group(1))
                if not meta:
                    raise ApiError(404, "not_found", "没有这个文件")
                return h.send_file(meta["path"]) if m.group(2) else file_object(meta)
        elif method == "DELETE":
            m = re.fullmatch(r"/videos/([\w-]+)", path)
            if m:
                job = self.need(m.group(1))
                self.remove(job)
                return {"id": "video_" + job["id"], "object": "video.deleted", "deleted": True}
        elif method == "POST":
            if path in ("/videos", "/videos/edits"):
                f = self.body(h, folder)
                if path == "/videos/edits" and not (f.get("model") and f.get("video")):
                    raise bad("edits 需要 video，并用 model 说明做什么：hela3-motion、hela3-swap、hela3-face 或 hela3-upscale", "model")
                return self.openai_video(self.web.find_job(self.openai_create_video(f)["id"]))
            m = re.fullmatch(r"/videos/([\w-]+)/remix", path)
            if m:
                return self.openai_video(self.web.find_job(self.openai_remix(self.need(m.group(1)), self.body(h, folder))["id"]))
            if path in ("/images/generations", "/images/edits"):
                return self.openai_images(h, self.body(h, folder), path.endswith("edits"))
            if path == "/files":
                got = listed(self.body(h, folder).get("file"))
                if not got or not isinstance(got[0], tuple):
                    raise bad("缺少 file", "file")
                return file_object(self.material(got[0], None, "file"))
        raise ApiError(404, "unknown_url", f"没有这个接口：{method} /v1{path}")

    def openai_list(self, q):
        get = lambda k, d=None: (q.get(k) or [d])[0]  # noqa: E731
        with self.web.LOCK:
            jobs = [j for j in self.web.JOBS if (j["params"].get("api") or {}).get("protocol") == "openai" and j["params"].get("kind") != "image"]
        if get("order", "desc") == "asc":
            jobs.reverse()
        after = get("after")
        if after:
            at = next((i for i, j in enumerate(jobs) if "video_" + j["id"] == after), None)
            if at is None:
                raise bad("after 不是列表里的视频", "after")
            jobs = jobs[at + 1:]
        n = number(get("limit", 20), "limit", 0, 100)
        data = [self.openai_video(j) for j in jobs[:n]]
        return {"object": "list", "data": data, "first_id": data[0]["id"] if data else None, "last_id": data[-1]["id"] if data else None, "has_more": len(jobs) > n}

    def ark(self, h, method, path, q):
        tasks = "/contents/generations/tasks"
        if path == tasks and method == "POST":
            return {"id": "cgt-" + self.ark_create(self.body(h, self.web.STATE_DIR))["id"]}
        if path == tasks and method in ("GET", "HEAD"):
            return self.ark_list(h, q)
        m = re.fullmatch(tasks + r"/([\w-]+)", path)
        if m and method in ("GET", "HEAD"):
            return self.ark_task(self.need(m.group(1)), h)
        if m and method == "DELETE":
            job = self.need(m.group(1))
            if job["status"] in ("starting", "running"):
                raise ApiError(400, "InvalidAction.RunningTaskDeletion", "正在生成的任务不能取消；要停止请用网页或 DELETE /v1/videos/{id}")
            self.remove(job)
            return {}
        if path == "/images/generations" and method == "POST":
            return self.ark_images(h, self.body(h, self.web.STATE_DIR))
        raise ApiError(404, "unknown_url", f"没有这个接口：{method} /api/v3{path}")


ARK_RATIOS = ("16:9", "4:3", "1:1", "3:4", "9:16", "21:9")
ARK_SHORT = {"480p": 480, "720p": 720, "1080p": 1080, "4k": 2160}  # spelled as in the official documentation
ARK_FLAGS = {"rs": "resolution", "resolution": "resolution", "rt": "ratio", "ratio": "ratio", "dur": "duration", "duration": "duration", "seed": "seed",
             "frames": "frames", "wm": None, "watermark": None, "cf": None, "camerafixed": None, "fps": None, "framespersecond": None}


def ratio_of(text):
    a, b = text.split(":")
    return int(a) / int(b)


def ark_flags(text):
    """Split "prompt --rs 720p --dur 5" into the prompt and its settings."""
    found = {}

    def take(m):
        name = m.group(1).lower()
        if name not in ARK_FLAGS:
            return m.group(0)
        if ARK_FLAGS[name]:
            found[ARK_FLAGS[name]] = m.group(2)
        return " "
    return re.sub(r"(?:^|\s)--([A-Za-z]+)[ =]+(\S+)", take, text).strip(), found


def listed(value):
    return [] if value in (None, "") else value if isinstance(value, list) else [value]


def picture_size(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=width,height", "-of", "csv=p=0", str(path)], capture_output=True, text=True).stdout
    w, h = out.split()[0].split(",")[:2]
    return int(w), int(h)


def file_object(meta):
    return {"id": "file-" + meta["id"], "object": "file", "bytes": meta["size"], "created_at": int(os.path.getmtime(meta["path"])), "filename": meta["name"],
            "purpose": "vision", "status": "processed"}
