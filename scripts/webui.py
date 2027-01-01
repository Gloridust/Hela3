#!/usr/bin/env python3
"""Lightweight local WebUI for Tela MiniMax-H3 motion transfer.

Backend: Python stdlib only. Queue jobs run `tela-motion` (same tested pipeline as CLI);
before each job it asks the persistent `tela serve` (127.0.0.1:8770) to unload VRAM.
Listens on 127.0.0.1:8771 by default.
"""
import json
import math
import mimetypes
import os
import re
import select
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import api_compat  # noqa: E402
import hw_profile  # noqa: E402
import prompt_expand  # noqa: E402
import tela_engines  # noqa: E402
import tela_image  # noqa: E402
import tela_modules  # noqa: E402
import tela_motion  # noqa: E402
import tela_video  # noqa: E402

HOST = os.environ.get("TELA_WEBUI_HOST", "127.0.0.1")
PORT = int(os.environ.get("TELA_WEBUI_PORT", "8771"))
SERVE_URL = os.environ.get("TELA_SERVE_URL", "http://127.0.0.1:8770")
TELA_MOTION = os.environ.get("TELA_MOTION", os.path.expanduser("~/.local/bin/tela-motion"))
TELA_IMAGE = os.environ.get("TELA_IMAGE", os.path.expanduser("~/.local/bin/tela-image"))
TELA_VIDEO = os.environ.get("TELA_VIDEO", os.path.expanduser("~/.local/bin/tela-video"))
COMFYUI_URL = os.environ.get("COMFYUI_URL", "http://127.0.0.1:8188")
_OWN_CTL = Path.home() / "bin/comfyui-h3.sh"  # an older hand-made script keeps working
COMFYUI_CTL = os.environ.get("COMFYUI_CTL") or str(_OWN_CTL if _OWN_CTL.exists() else Path(__file__).with_name("comfyui_ctl.sh"))
POSE_SCRIPT = Path(__file__).with_name("extract_pose.py")
OUT_ROOT = Path(os.environ.get("TELA_OUTPUT_DIR", os.path.expanduser("~/tela-output"))).expanduser() / "webui"
STATE_DIR = Path(os.environ.get("TELA_WEBUI_STATE", os.path.expanduser("~/.local/state/tela-webui"))).expanduser()
UPLOAD_DIR = STATE_DIR / "uploads"
JOBS_FILE = STATE_DIR / "jobs.json"
HTML_FILE = Path(__file__).with_name("webui.html")
MAX_UPLOAD_BYTES = int(os.environ.get("TELA_WEBUI_MAX_UPLOAD_MB", "1024")) * 1024 * 1024
MAX_LOG_CHARS = 24000
# Chosen from the graphics card; HELA3_* variables pin single values.
MODELS_DIR = Path(os.environ.get("TELA_MODELS") or "~/.tela/models").expanduser()
VRAM_BUDGET = hw_profile.settings(MODELS_DIR)["vram_budget"]
RAM_BUDGET = hw_profile.settings(MODELS_DIR)["ram_budget"]
DEFAULT_SIZE = hw_profile.settings(MODELS_DIR)["default_size"]
SERVE_ENABLED = os.environ.get("HELA3_SERVE", "1") != "0" and (
    Path(os.environ.get("TELA_MODELS") or "~/.tela/models").expanduser() / "diffusion_models/minimax-h3-ref2va-int4.safetensors").exists()
# While this file exists new uploads / jobs / module downloads are refused, so a deploy or an
# automatic shutdown cannot race with a job that is just being submitted.
DRAIN_FILE = STATE_DIR / "drain"

LOCK = threading.RLock()
JOBS = []
WORKER_WAKE = threading.Event()
MODULE_DL = {}
MODULE_DL_LOCK = threading.Lock()
ACTIVE_LOCK = threading.Lock()
ACTIVE_REQUESTS = 0
LAST_ACTIVITY = time.time()
WEBP_WRITER = None  # found on first use
PROMPT_WRITER = {"at": 0.0, "name": None}


class Draining(Exception):
    pass


class BadRequest(ValueError):
    """The request cannot be queued; the text says why, for the person who sent it."""


def check_drain():
    if DRAIN_FILE.exists():
        raise Draining("服务器正在更新或准备关机，暂不接收新任务，请稍后再试")


class track_request:
    """Count a user-driven transfer (upload, submit, download) as activity while it runs."""

    def __enter__(self):
        global ACTIVE_REQUESTS, LAST_ACTIVITY
        with ACTIVE_LOCK:
            ACTIVE_REQUESTS += 1
            LAST_ACTIVITY = time.time()

    def __exit__(self, *exc):
        global ACTIVE_REQUESTS, LAST_ACTIVITY
        with ACTIVE_LOCK:
            ACTIVE_REQUESTS -= 1
            LAST_ACTIVITY = time.time()


def module_downloads_active():
    with MODULE_DL_LOCK:
        return sum(1 for d in MODULE_DL.values() if d.get("state") == "downloading")


# ---------------------------------------------------------------- state helpers

def now_iso():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def ensure_dirs():
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)


def module_public(m):
    mid = m["id"]
    with MODULE_DL_LOCK:
        dl = dict(MODULE_DL.get(mid) or {})
    is_dl = tela_modules.is_downloaded(m)
    part_bytes = 0
    if not is_dl:
        pp = tela_modules.part_path(m)
        try:
            part_bytes = pp.stat().st_size if pp.exists() else 0
        except OSError:
            part_bytes = 0
    if is_dl:
        state, nbytes = "downloaded", int(m["size"])
    elif dl.get("state") == "downloading" or (dl.get("state") == "done" and part_bytes < int(m["size"])):
        state, nbytes = "downloading", int(dl.get("bytes") or part_bytes)
    elif dl.get("state") == "error":
        state, nbytes = "error", int(dl.get("bytes") or part_bytes)
    elif part_bytes > 0:
        state, nbytes = "partial", int(part_bytes)
    else:
        state, nbytes = "missing", 0
    return {
        "id": mid, "name": m["name"], "title": m["title"], "label": m["label"],
        "category": m["category"], "nsfw": bool(m.get("nsfw")), "tags": m.get("tags", []),
        "trigger": m.get("trigger", ""), "auto_trigger": bool(m.get("auto_trigger")),
        "weight": m.get("weight", 0.8), "size": int(m["size"]),
        "path": m["path"], "downloaded": is_dl, "state": state, "bytes": nbytes,
        "error": dl.get("error", ""),
    }


ADULT_PRESET_ID = "3516839"  # HMNSFW - AIO Sex LoRA - V4 (general-purpose adult module)
ADULT_PRESET_WEIGHT = 0.8


def module_catalog_payload():
    cat = tela_modules.load_catalog()
    return {
        "repo": cat.get("repo"), "source": cat.get("source"), "note": cat.get("note"),
        "total_bytes": cat.get("total_bytes"), "count": cat.get("count"),
        "cache_dir": str(tela_modules.CACHE),
        "adult_preset": {"id": ADULT_PRESET_ID, "weight": ADULT_PRESET_WEIGHT},
        "modules": [module_public(m) for m in cat.get("modules", [])],
    }


def start_module_download(mod):
    mid = mod["id"]
    with MODULE_DL_LOCK:
        cur = MODULE_DL.get(mid)
        if cur and cur.get("state") == "downloading":
            return False
        MODULE_DL[mid] = {"state": "downloading", "bytes": 0, "size": int(mod["size"]), "error": ""}

    def worker():
        def cb(done, total):
            with MODULE_DL_LOCK:
                cur = MODULE_DL.get(mid)
                if cur and cur.get("state") == "downloading":
                    cur["bytes"] = int(done)
                    cur["size"] = int(total)
        try:
            tela_modules.download(mod, progress_cb=cb, quiet=True)
            with MODULE_DL_LOCK:
                MODULE_DL[mid] = {"state": "done", "bytes": int(mod["size"]), "size": int(mod["size"]), "error": ""}
        except Exception as e:  # noqa: BLE001
            with MODULE_DL_LOCK:
                cur = MODULE_DL.get(mid) or {}
                MODULE_DL[mid] = {"state": "error", "bytes": cur.get("bytes", 0),
                                  "size": int(mod["size"]), "error": str(e)}

    threading.Thread(target=worker, name=f"module-dl-{mid}", daemon=True).start()
    return True


def load_jobs():
    global JOBS
    if JOBS_FILE.exists():
        try:
            data = json.loads(JOBS_FILE.read_text(encoding="utf-8"))
            if isinstance(data, list):
                JOBS = data
        except Exception:
            JOBS = []
    for j in JOBS:
        if j.get("status") in ("running", "starting"):
            j["status"] = "error"
            j["error"] = "WebUI 重启时任务被中断"
            j["stage"] = "已中断"
            j["finished_at"] = now_iso()
    save_jobs()


def save_jobs():
    with LOCK:
        tmp = JOBS_FILE.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(JOBS, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, JOBS_FILE)


def find_job(job_id):
    with LOCK:
        for j in JOBS:
            if j.get("id") == job_id:
                return j
    return None


def update_job(job_id, save=False, **fields):
    with LOCK:
        j = next((x for x in JOBS if x.get("id") == job_id), None)
        if not j:
            return None
        j.update(fields)
        if save:
            tmp = JOBS_FILE.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(JOBS, ensure_ascii=False, indent=1), encoding="utf-8")
            os.replace(tmp, JOBS_FILE)
        return j


ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")


def append_log(job_id, chunk):
    chunk = ANSI_RE.sub("", chunk or "")
    with LOCK:
        j = next((x for x in JOBS if x.get("id") == job_id), None)
        if not j:
            return
        log = (j.get("log") or "") + chunk
        if len(log) > MAX_LOG_CHARS:
            log = log[-MAX_LOG_CHARS:]
        j["log"] = log


# ---------------------------------------------------------------- utilities

def safe_name(name, fallback="file"):
    name = os.path.basename(str(name or "")).strip()
    name = re.sub(r"[\x00-\x1f/\\:*?\"<>|]+", "_", name)
    name = name.strip(" .") or fallback
    return name[:120]


def upload_meta(upload_id):
    if not re.fullmatch(r"[a-f0-9]{12}", str(upload_id or "")):
        return None
    d = UPLOAD_DIR / upload_id
    meta_file = d / "meta.json"
    if not meta_file.exists():
        return None
    try:
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        meta["path"] = str(d / meta["stored_name"])
        return meta
    except Exception:
        return None


def upload_name(name, kind):
    name = safe_name(name, "photo.jpg" if kind == "photo" else "video.mp4")
    if not Path(name).suffix:  # some of the tools further on go by the extension
        name += ".jpg" if kind == "photo" else ".mp4"
    return name


def store_upload(kind, name, source, length=None, mime="application/octet-stream"):
    """Keep a picture or video for later jobs and return its description. source is a file object; without a length it
    is read to its end, and refused when it is larger than an upload may be."""
    uid = uuid.uuid4().hex[:12]
    d = UPLOAD_DIR / uid
    d.mkdir(parents=True, exist_ok=True)
    dest = d / name
    limit = MAX_UPLOAD_BYTES if length is None else length
    size = 0
    with dest.open("wb") as f:
        while size < limit + (length is None):
            chunk = source.read(min(256 * 1024, limit + (length is None) - size))
            if not chunk:
                break
            f.write(chunk)
            size += len(chunk)
    if size == 0 or (length is not None and size != length) or size > MAX_UPLOAD_BYTES:
        shutil.rmtree(d, ignore_errors=True)
        raise BadRequest("文件过大" if size > MAX_UPLOAD_BYTES else "上传未完成" if size else "空文件")
    meta = {"id": uid, "kind": kind, "name": name, "stored_name": name, "size": size, "mime": mime, "created": now_iso()}
    info = probe_video(dest) if kind == "video" else None
    if info:
        meta["video"] = info
    (d / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    return {**meta, "path": str(dest)}


def probe_video(path):
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)],
            capture_output=True, text=True, check=True, timeout=20,
        ).stdout
        d = json.loads(out)
        v = next((s for s in d.get("streams", []) if s.get("codec_type") == "video"), None)
        if not v:
            return None
        return {
            "w": int(v.get("width", 0)), "h": int(v.get("height", 0)),
            "duration": float(d.get("format", {}).get("duration", 0) or 0),
            "has_audio": any(s.get("codec_type") == "audio" for s in d.get("streams", [])),
        }
    except Exception:
        return None


def http_json(url, method="GET", timeout=2.0):
    req = urllib.request.Request(url, method=method, data=b"" if method == "POST" else None)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def serve_health():
    try:
        return http_json(SERVE_URL + "/health", timeout=1.5)
    except Exception:
        return None


def free_serve_vram():
    try:
        urllib.request.urlopen(urllib.request.Request(SERVE_URL + "/free", method="POST", data=b""), timeout=8).read()
        return True
    except Exception:
        return False


def comfyui_up():
    try:
        http_json(COMFYUI_URL + "/system_stats", timeout=1.0)
        return True
    except Exception:
        return False


def ensure_comfyui(job_id):
    """Start local ComfyUI for pose extraction if needed. Returns True if we started it."""
    if comfyui_up():
        return False
    update_job(job_id, save=True, stage="启动动作提取器（ComfyUI）")
    append_log(job_id, f"\n[webui] ComfyUI 未运行，尝试启动 {COMFYUI_CTL} start ...\n")
    try:
        subprocess.run([COMFYUI_CTL, "start"], capture_output=True, text=True, timeout=100)
    except Exception as e:
        raise RuntimeError(f"启动 ComfyUI 失败：{e}")
    for _ in range(60):
        if comfyui_up():
            append_log(job_id, "[webui] ComfyUI ready\n")
            return True
        time.sleep(1.5)
    raise RuntimeError(f"动作骨架提取器启动超时（ComfyUI 8188 不可达；可手动运行 {COMFYUI_CTL} start）")


def free_comfyui():
    try:
        req = urllib.request.Request(
            COMFYUI_URL + "/free",
            data=json.dumps({"unload_models": True, "free_memory": True}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        urllib.request.urlopen(req, timeout=10).read()
    except Exception:
        pass


def stop_comfyui(job_id):
    update_job(job_id, save=True, stage="关闭动作提取器释放显存")
    try:
        subprocess.run([COMFYUI_CTL, "stop"], capture_output=True, text=True, timeout=45)
    except Exception as e:
        append_log(job_id, f"\n[webui] 关闭 ComfyUI 失败（不影响任务）：{e}\n")


def snap_frames_24(duration):
    n = int(round(duration * 24))
    cands = [5 + 17 * k for k in range(0, 200) if 5 + 17 * k <= n]
    return cands[-1] if cands else 5


def run_capture(cmd, timeout=120, job_id=None):
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if job_id and proc.stdout:
            append_log(job_id, proc.stdout[-3000:])
        return proc.returncode == 0, (proc.stdout or "") + (proc.stderr or "")
    except Exception as e:
        return False, str(e)


# ---------------------------------------------------------------- job runner

def models_dir():
    return Path(os.environ.get("TELA_MODELS") or os.path.expanduser("~/.tela/models")).expanduser()


def prompt_writer():
    """prompt_expand.writer(), asked at most every 30 seconds because the page polls the status."""
    if time.time() - PROMPT_WRITER["at"] > 30:
        PROMPT_WRITER.update(at=time.time(), name=prompt_expand.writer())
    return PROMPT_WRITER["name"]


def ready_upscalers():
    return tela_engines.ready_upscalers(models_dir())


def job_engine(p):
    """Which engine a motion or swap job uses; "classic" in the form keeps the older route."""
    if p["mode"] not in ("motion", "swap"):
        return None
    plain = p.get("engine", "auto") != "classic" and p.get("preset") != "anyflow"
    if p["mode"] == "swap" and len(p.get("photos") or []) > 1 and p.get("sequential_swap") is False:
        plain = False  # single-pass multi-person swap needs the ref2va route
    motion, swap = tela_engines.resolve_auto(
        p["mode"], "auto", "auto", int8=hw_profile.settings(models_dir())["video_dit"].lower() == "int8", plain=plain,
        models=models_dir())
    return motion if p["mode"] == "motion" else swap


TEMPORAL_ALIGN_PARAMS = ("mass", "strength", "cap", "window", "inside_mass")


def parse_temporal_align(body, mode, engine, preset):
    """Validate WebUI temporal-align options and return the param fields stored with the job."""
    ta = str(body.get("temporal_align") or "off").strip().lower()
    if ta not in ("off", "clock", "redistribute"):
        raise BadRequest("temporal_align 必须是 off / clock / redistribute")
    values = {}
    for name in TEMPORAL_ALIGN_PARAMS:
        key = f"temporal_align_{name}"
        raw = body.get(key)
        if raw in (None, ""):
            values[key] = None
            continue
        try:
            val = float(raw)
        except (TypeError, ValueError):
            raise BadRequest(f"{key} 必须是数字")
        lo, hi, label = tela_motion.TEMPORAL_ALIGN_LIMITS[key]
        if not math.isfinite(val) or not lo <= val <= hi:
            raise BadRequest(f"{key} 需在 {lo:g}–{hi:g} 之间")
        values[key] = val
    mask_id = body.get("temporal_align_mask_upload_id")
    mask = None
    if mask_id:
        meta = upload_meta(mask_id)
        if not meta or meta.get("kind") not in ("photo", "video"):
            raise BadRequest("时间对齐遮罩上传无效（需要图片或视频）")
        mask = {"upload_id": meta["id"], "name": meta["name"], "path": meta["path"], "kind": meta["kind"]}
    mask_invert = bool(body.get("temporal_align_mask_invert", False))
    mask_grow = body.get("temporal_align_mask_grow")
    mask_feather = body.get("temporal_align_mask_feather")
    for key, raw in (("temporal_align_mask_grow", mask_grow), ("temporal_align_mask_feather", mask_feather)):
        if raw in (None, ""):
            continue
        try:
            val = float(raw)
        except (TypeError, ValueError):
            raise BadRequest(f"{key} 必须是非负整数")
        if not math.isfinite(val) or val < 0 or val != int(val):
            raise BadRequest(f"{key} 必须是非负整数")
    if mask_grow in (None, ""):
        mask_grow = None
    else:
        mask_grow = int(float(mask_grow))
    if mask_feather in (None, ""):
        mask_feather = None
    else:
        mask_feather = int(float(mask_feather))
    has_params = mask is not None or any(v is not None for v in values.values()) or mask_grow is not None or mask_feather is not None
    if ta == "off":
        if has_params:
            raise BadRequest("时间对齐参数和遮罩需要 temporal_align=redistribute")
    else:
        if ta == "clock" and has_params:
            raise BadRequest("clock 时间对齐不支持遮罩或重分配参数")
        if mode not in ("motion", "swap"):
            raise BadRequest("时间对齐只支持动作迁移和角色替换")
        resolved = job_engine({"mode": mode, "preset": preset, "engine": engine})
        if mode == "motion" and resolved not in ("ref-v2", "ref"):
            raise BadRequest("时间对齐不支持旧的骨架动作迁移方案（请取消「使用旧方案」）")
        if mode == "swap" and resolved not in ("c2", "mt2", "ref2va"):
            raise BadRequest("时间对齐不支持当前角色替换方案")
        if ta == "redistribute":
            if mask_grow is not None or mask_feather is not None or mask_invert:
                if mask is None:
                    raise BadRequest("时间对齐遮罩修饰需要先上传遮罩")
            if values["temporal_align_inside_mass"] is not None and mask is None:
                raise BadRequest("temporal_align_inside_mass 需要先上传时间对齐遮罩")
    return {
        "temporal_align": ta,
        **values,
        "temporal_align_mask": mask,
        "temporal_align_mask_invert": mask_invert if mask else False,
        "temporal_align_mask_grow": mask_grow if mask else None,
        "temporal_align_mask_feather": mask_feather if mask else None,
    }


def build_motion_cmd(job, out_path, pose_video=None):
    p = job["params"]
    photos = p["photos"]
    video = p["video"]
    mode = p["mode"]
    cmd = [TELA_MOTION]
    for ph in photos:
        cmd += ["--photo", ph["path"]]
    # multi-person hints only; outfit/background take <= 1 person photo
    if mode in ("swap", "two-pass") and photos:
        for ph in photos:
            cmd += ["--hint", ph.get("hint") or ""]
    if video and video.get("path"):
        cmd += ["--video", video["path"]]
    engine = job_engine(p)
    if mode == "motion":
        cmd += ["--mode", "motion", "--motion-engine", engine]
        if pose_video:
            cmd += ["--pose-video", str(pose_video)]
        if engine == "pose" and p.get("face_fix", True):
            cmd += ["--face-fix"]
    elif mode == "face":
        cmd += ["--mode", "face", "--face-pick", p.get("face_pick") or "largest"]
    elif mode == "upscale":
        cmd += ["--mode", "upscale"]
    elif mode == "two-pass":
        cmd += ["--two-pass"]
    if mode == "swap" and engine == "mt2":
        cmd += ["--swap-engine", "mt2", "--photo-cutout"]
    elif mode == "swap":
        cmd += ["--swap-engine", engine]
        if len(photos) > 1:
            cmd += ["--sequential-swap" if p.get("sequential_swap", True) else "--single-pass-swap"]
    elif mode == "outfit":
        cmd += ["--mode", "outfit"]
        if p.get("mode_ref"):
            cmd += ["--outfit-photo", p["mode_ref"]["path"]]
    elif mode == "background":
        cmd += ["--mode", "background"]
        if p.get("mode_ref"):
            cmd += ["--background-photo", p["mode_ref"]["path"]]
        if p.get("background_desc"):
            cmd += ["--background-desc", p["background_desc"]]
    if p.get("preset"):
        cmd += ["--preset", p["preset"]]
    # Always say it: leaving these out would mean "use the defaults", not "off".
    cmd += ["--look", p.get("look") or "natural"]
    if mode != "upscale" or p.get("upscale"):
        cmd += ["--upscale", p.get("upscale") or "none"]
    if p.get("size") and mode not in ("face", "upscale"):
        cmd += ["--size", p["size"]]
    if p.get("frames"):
        cmd += ["--frames", str(int(p["frames"]))]
    if p.get("seed") is not None:
        cmd += ["--seed", str(int(p["seed"]))]
    if p.get("phone"):
        cmd += ["--phone"]
    if p.get("prompt"):
        cmd += ["--prompt", p["prompt"]]
        if p.get("merge_prompt"):
            cmd += ["--merge-prompt"]
    modules = p.get("modules") or []
    for m in modules:
        cmd += ["--module", f"{m['id']}:{float(m.get('weight', 0.8)):g}"]
    if any(m.get("nsfw") for m in modules):
        cmd += ["--allow-nsfw"]
    if modules and not p.get("module_triggers", True):
        cmd += ["--no-module-triggers"]
    if mode == "two-pass" and p.get("refine_size"):
        cmd += ["--refine-size", p["refine_size"]]
    ta = str(p.get("temporal_align") or "off")
    if ta in ("clock", "redistribute"):
        cmd += ["--temporal-align", ta]
        if ta == "redistribute":
            for name in TEMPORAL_ALIGN_PARAMS:
                key = f"temporal_align_{name}"
                if p.get(key) is not None:
                    cmd += [f"--{key.replace('_', '-')}", f"{float(p[key]):g}"]
            mask = p.get("temporal_align_mask")
            if mask and mask.get("path"):
                spec = mask["path"]
                if p.get("temporal_align_mask_invert"):
                    spec += ":invert"
                if p.get("temporal_align_mask_grow") is not None:
                    spec += f":grow={int(p['temporal_align_mask_grow'])}"
                if p.get("temporal_align_mask_feather") is not None:
                    spec += f":feather={int(p['temporal_align_mask_feather'])}"
                cmd += ["--temporal-align-mask", spec]
    cmd += ["--vram-budget", VRAM_BUDGET, "--preview", "off"]
    if RAM_BUDGET:
        cmd += ["--ram-budget", RAM_BUDGET]
    cmd += ["--out", str(out_path)]
    return cmd


def prompt_template_payload(body):
    """Built-in prompt for the current mode and engine, shown in the WebUI so it can be edited."""
    if not isinstance(body, dict):
        raise BadRequest("请求体必须是对象")
    kind = str(body.get("kind") or "processing")
    mode = str(body.get("mode") or ("t2v" if kind == "create" else "motion"))
    if kind == "create":
        if mode not in CREATE_MODES:
            raise BadRequest("mode 无效")
        request = str(body.get("request") or "").strip() or "在这里写画面里发生什么"
        try:
            n_images = max(0, int(body.get("photos") or 0))
        except (TypeError, ValueError):
            n_images = 0
        use = str(body.get("video_use") or "auto")
        if use not in ("auto", "edit", "new"):
            use = "auto"
        text = prompt_expand.template(mode, request, n_images, use, bool(body.get("keep_sound", True)))
        if mode == "i2v":
            try:
                seconds = float(body.get("seconds") or 5)
            except (TypeError, ValueError):
                seconds = 5.0
            text = prompt_expand.frame_line(seconds, n_images > 1) + text
        return {"kind": "create", "mode": mode, "template": text,
                "note": "这是内置模板（不调用语言模型）。修改后会作为完整提示词原样提交，不再自动扩写。"}
    if mode not in ("swap", "motion", "face", "upscale", "two-pass", "outfit", "background"):
        raise BadRequest("mode 无效")
    if mode == "upscale":
        return {"kind": "processing", "mode": mode, "template": "", "note": "视频超分不使用提示词模板。"}
    tm = tela_motion
    has_audio = bool(body.get("has_audio", True))
    raw_hints = body.get("hints") or []
    if not isinstance(raw_hints, list):
        raise BadRequest("hints 必须是数组")
    hints = [str(h or "").strip()[:300] for h in raw_hints][:4]
    preset = str(body.get("preset") or "")
    if preset not in ("", "pika", "pika8", "anyflow"):
        preset = ""
    engine_choice = "classic" if body.get("engine") == "classic" else "auto"
    seq = bool(body.get("sequential_swap", len(hints) > 1))
    engine = job_engine({"mode": mode, "preset": preset, "engine": engine_choice,
                         "photos": [None] * max(1, len(hints)), "sequential_swap": seq})
    if mode == "motion":
        if engine == "ref-v2":
            text = tela_engines.motion_v2_prompt(has_audio, keep_scene=False)
        elif engine == "ref":
            text = tela_engines.motion_ref_prompt(has_audio, False)
        elif engine == "lora":
            text = tela_engines.motion_lora_prompt(has_audio, False)
        else:
            text = tm.default_motion_prompt(has_audio)
    elif mode == "swap":
        if engine == "mt2":
            if len(hints) > 1 and not seq:
                names = [h or f"character #{i + 1}" for i, h in enumerate(hints)]
                text = tela_engines.group_swap_prompt(has_audio, names)
            elif len(hints) > 1:
                text = tm.default_swap_prompt(has_audio, [hints[0]])
            else:
                text = tela_engines.motion_v2_prompt(has_audio, keep_scene=True, hint=(hints[0] if hints else ""))
        elif len(hints) > 1 and seq:
            text = tm.default_swap_prompt(has_audio, [hints[0]])
        else:
            text = tm.default_swap_prompt(has_audio, hints or [""])
    elif mode == "face":
        text = tela_engines.head_prompt(None)
    elif mode == "outfit":
        text = tm.default_outfit_masked_prompt(has_audio)
    elif mode == "background":
        text = tm.default_background_prompt(has_audio, str(body.get("background_desc") or "").strip()[:600])
    else:
        text = tm.default_swap_prompt(has_audio, hints or [""])
    return {"kind": "processing", "mode": mode, "engine": engine or "", "template": text,
            "note": "这是当前模式/引擎的内置模板。修改后会替换内置模板（不再叠加自定义提示词，也不会自动描述照片）。"}


CREATE_MODES = {"t2v": (0, 0), "i2v": (1, 2), "r2v": (1, tela_video.MAX_IMAGES["r2v"]), "v2v": (0, tela_video.MAX_IMAGES["v2v"])}  # number of pictures


def build_create_cmd(job, out_path):
    """Text, first frame, reference pictures or a reference video to video (tela_video.py)."""
    p = job["params"]
    cmd = [TELA_VIDEO, "--mode", p["mode"], "--prompt", p["prompt"], "--aspect", p["aspect"],
           "--look", p["look"], "--expand", "auto" if p["expand"] else "off", "--upscale", p.get("upscale") or "none", "--seed", str(p["seed"])]
    if p.get("seconds"):  # a reference video sets the length when this is missing
        cmd += ["--seconds", f"{p['seconds']:g}"]
    if p["mode"] == "v2v":
        cmd += ["--video", p["video"]["path"], "--video-use", p.get("video_use") or "auto", "--sound", p.get("sound") or "auto"]
    for ph in p["photos"]:
        cmd += ["--image", ph["path"]]
    if p.get("size"):
        cmd += ["--size", p["size"]]
    modules = p.get("modules") or []
    for m in modules:
        cmd += ["--module", f"{m['id']}:{float(m.get('weight', 0.8)):g}"]
    if any(m.get("nsfw") for m in modules):
        cmd += ["--allow-nsfw"]
    if modules and not p.get("module_triggers", True):
        cmd += ["--no-module-triggers"]
    cmd += ["--silent"] if p.get("silent") else []
    cmd += ["--phone"] if p.get("phone") else []
    cmd += ["--vram-budget", VRAM_BUDGET]
    if RAM_BUDGET:
        cmd += ["--ram-budget", RAM_BUDGET]
    return cmd + ["--out", str(out_path)]


def build_image_cmd(job, out_path):
    p = job["params"]
    cmd = [TELA_IMAGE, "--recipe", p.get("preset") or "auto", "--look", p.get("look") or "auto", "--aspect", p.get("aspect") or "auto",
           "--quality", p.get("quality") or "hd", "--expand", "auto" if p.get("expand", True) else "off",
           "--seed", str(int(p.get("seed", 1489))), "--vram-budget", VRAM_BUDGET, "--out", str(out_path)]
    if RAM_BUDGET:
        cmd += ["--ram-budget", RAM_BUDGET]
    if p.get("size"):
        cmd += ["--size", p["size"]]
    if p.get("prompt"):
        cmd += ["--prompt", p["prompt"]]
    for ref in p.get("refs") or []:
        cmd += ["--ref", ref["path"]]
    return cmd


def stream_process(job_id, cmd, env, stage_map=None):
    """Run cmd, stream combined stdout to job log, return exit code. Handles cancel."""
    append_log(job_id, "\n$ " + " ".join(cmd) + "\n")
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
        env=env, start_new_session=True, bufsize=0,
    )
    fd = proc.stdout.fileno()
    buf = ""
    last_save = 0.0
    last_stage_line = ""
    while True:
        if find_job(job_id).get("cancel_requested"):
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=4)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
            append_log(job_id, "\n[webui] 已取消\n")
            return 130
        r, _, _ = select.select([fd], [], [], 0.4)
        if r:
            chunk = os.read(fd, 1024)
            if not chunk:
                break
            text = chunk.decode("utf-8", "replace")
            append_log(job_id, text)
            buf = (buf + text).replace("\r\n", "\n").replace("\r", "\n")
            while "\n" in buf:
                line, buf = buf.split("\n", 1)
                line = line.strip()
                if not line:
                    continue
                stage = None
                if stage_map:
                    for prefix, label in stage_map.items():
                        if line.startswith(prefix):
                            stage = label
                            break
                if line.startswith(("[swap]", "[pass1]", "[pass2]", "[phone]", "[outfit]", "[background]", "[image]")):
                    stage = stage or line.split("]")[0].strip("[") + " 运行中"
                if stage:
                    if stage != last_stage_line:
                        last_stage_line = stage
                        update_job(job_id, stage=stage, progress=0, progress_text="")
                    else:
                        update_job(job_id, stage=stage)
                ms = re.search(r"step=(\d+)/(\d+)", line)
                if ms:
                    step, total = int(ms.group(1)), int(ms.group(2))
                    mw = re.search(r"window=(\d+)/(\d+)", line)
                    detail = f"步骤 {step}/{total}"
                    if mw:
                        detail = f"窗口 {mw.group(1)}/{mw.group(2)} · " + detail
                    elif "phase=joint" in line:
                        detail += " · 多窗口联合"
                    pct = max(0, min(99, int(round(step * 100.0 / max(1, total)))))
                    update_job(job_id, progress=pct, progress_text=detail)
                # update log tail in UI periodically
            now = time.time()
            if now - last_save > 0.8:
                last_save = now
                save_jobs()
        if proc.poll() is not None:
            # drain remaining
            while True:
                r, _, _ = select.select([fd], [], [], 0.05)
                if not r:
                    break
                chunk = os.read(fd, 4096)
                if not chunk:
                    break
                append_log(job_id, chunk.decode("utf-8", "replace"))
            break
    rc = proc.wait()
    save_jobs()
    return rc


def webp_writer():
    """Command that turns a PNG (first argument) into a WebP (second), or None. Many ffmpeg builds cannot write WebP."""
    global WEBP_WRITER
    if WEBP_WRITER is None:
        WEBP_WRITER = []
        code = "import sys; from PIL import Image; Image.open(sys.argv[1]).convert('RGB').save(sys.argv[2], 'WEBP', quality=95)"
        for python in (os.environ.get("TELA_MASK_PYTHON"), os.path.expanduser("~/.local/share/hela3/venv/bin/python"), sys.executable):
            if python and os.path.exists(python) and subprocess.run([python, "-c", "from PIL import features; assert features.check('webp')"],
                                                                    capture_output=True).returncode == 0:
                WEBP_WRITER = [python, "-c", code]
                break
    return WEBP_WRITER or None


def finish_output(path, want):
    """Bring a finished picture or video to what an API client asked for; returns the path and a last-frame picture or None.

    want: w + h (fill, then crop to exactly that), short (length of the short side) or area (pixels, only downwards),
    format (pictures), mute, last_frame."""
    video = path.suffix == ".mp4"
    scale = ""
    if want.get("w"):
        scale = f"scale={want['w']}:{want['h']}:force_original_aspect_ratio=increase:flags=lanczos,crop={want['w']}:{want['h']},setsar=1"
    elif want.get("area"):
        scale = "scale='trunc(iw*min(1,sqrt({0}/(iw*ih)))/2)*2':'trunc(ih*min(1,sqrt({0}/(iw*ih)))/2)*2':flags=lanczos".format(want["area"])
    elif want.get("short"):
        n = want["short"]
        scale = f"scale='if(lt(iw,ih),{n},-2)':'if(lt(iw,ih),-2,{n})':flags=lanczos"
    suffix = "." + want["format"] if want.get("format") and not video else path.suffix
    mute = video and want.get("mute")
    if mute and not scale:
        made = path.with_name("." + path.stem + ".mute.mp4")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(path), "-c", "copy", "-an", str(made)], check=True)
        os.replace(made, path)
    if scale or suffix != path.suffix:
        made = path.with_name("." + path.stem + ".fit" + (".png" if suffix == ".webp" else suffix))
        quality = (["-c:v", "libx264", "-crf", "16", "-preset", "medium", "-pix_fmt", "yuv420p", *(["-an"] if mute else ["-c:a", "copy"]), "-movflags", "+faststart"]
                   if video else {".jpg": ["-q:v", "2"]}.get(suffix, []))
        run = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(path), *(["-vf", scale] if scale else []), *quality, str(made)],
                             capture_output=True, text=True)
        if run.returncode:
            raise RuntimeError("按请求的尺寸输出时出错：" + run.stderr[-300:])
        if suffix == ".webp":
            png, made = made, made.with_suffix(".webp")
            subprocess.run([*webp_writer(), str(png), str(made)], check=True)
            png.unlink()
        path.unlink()
        path = path.with_suffix(suffix)
        os.replace(made, path)
    last = None
    if video and want.get("last_frame"):
        last = path.with_name(path.stem + "-last.png")
        # -update keeps overwriting, so the file ends up holding the final frame
        if subprocess.run(["ffmpeg", "-v", "error", "-y", "-sseof", "-1", "-i", str(path), "-update", "1", str(last)]).returncode:
            last = None
    return path, last


def run_job(job_id):
    job = find_job(job_id)
    if not job or job.get("status") == "cancelled" or job.get("cancel_requested"):
        return
    p = job["params"]
    kind = p.get("kind") or "video"
    out_dir = OUT_ROOT / job_id
    out_dir.mkdir(parents=True, exist_ok=True)
    if kind == "image":
        out_path = out_dir / f"image-{p.get('preset') or 'free'}-{int(p.get('seed', 1489))}.png"
    else:
        video_stem = safe_name(Path(p["video"]["name"]).stem, "video") if p.get("video") else safe_name(Path(p["photos"][0]["name"]).stem, "photo") if p.get("photos") else "text"
        mode_tag = {"swap": "swap", "motion": "motion", "two-pass": "2pass",
                    "outfit": "outfit", "background": "background", "face": "face", "upscale": "2x"}.get(p["mode"], p["mode"])
        out_path = out_dir / f"{video_stem}-{mode_tag}.mp4"

    update_job(job_id, save=True, status="running", started_at=time.time(), finished_at=None,
               stage="准备中", error="", log=(p.get("prompt_note") + "\n") if p.get("prompt_note") else "",
               outputs=[], cancel_requested=False, progress=0, progress_text="")
    free_serve_vram()

    env = os.environ.copy()
    env.update({
        "HOME": os.path.expanduser("~"),
        "PATH": os.path.expanduser("~/.local/bin") + os.pathsep + env.get("PATH", "/usr/bin:/bin"),
        "PYTHONUNBUFFERED": "1",
        "TELA_OUTPUT_DIR": str(Path(os.environ.get("TELA_OUTPUT_DIR", os.path.expanduser("~/tela-output"))).expanduser()),
        "TELA_MODELS": os.path.expanduser(os.environ.get("TELA_MODELS", "~/.tela/models")),
        "TELA_OVERWRITE": "1",
    })
    try:
        if kind == "image":
            update_job(job_id, save=True, stage="生图中")
            cmd = build_image_cmd(job, out_path)
            stage_map = {"[prompt]": "撰写提示词中", "[image]": "生图中"}
            rc = stream_process(job_id, cmd, env, stage_map)
            if rc == 130:
                update_job(job_id, save=True, status="cancelled", stage="已取消", finished_at=now_iso())
                return
            if rc != 0:
                raise RuntimeError(f"tela-image 退出码 {rc}")
            if not out_path.exists():
                raise RuntimeError("任务结束但没有找到输出图片")
            out_path, _ = finish_output(out_path, p.get("want") or {})
            outputs = [{"name": out_path.name, "label": "图片", "size": out_path.stat().st_size}]
            small = out_path.with_name(out_path.stem + "-view.jpg")  # the original is 20 MB and more, too slow to show over a tunnel
            if subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(out_path), "-vf", "scale='min(1600,iw)':'min(1600,ih)':"
                               "force_original_aspect_ratio=decrease:flags=lanczos", "-q:v", "2", str(small)]).returncode == 0:
                outputs[0]["view"] = small.name
            update_job(job_id, save=True, status="done", stage="完成", finished_at=now_iso(), outputs=outputs,
                       progress=100, progress_text="")
            return
        pose_video = None
        if p["mode"] == "motion" and job_engine(p) == "pose":
            frames = p.get("frames")
            if not frames:
                vinfo = probe_video(p["video"]["path"])
                if not vinfo:
                    raise RuntimeError("无法读取动作视频信息")
                frames = snap_frames_24(vinfo.get("duration") or 0)
                if frames > 651:
                    raise RuntimeError(f"动作迁移单段上限 651 帧（视频约 {vinfo.get('duration', 0):.1f} 秒，请把视频时长选短一些）")
                p["frames"] = frames
            if int(frames) > 651:
                raise RuntimeError("动作迁移单段上限 651 帧，请把视频时长选短一些")
            update_job(job_id, save=True, stage="提取动作骨架中")
            started_comfy = ensure_comfyui(job_id)
            try:
                pose_video = out_dir / "pose.mp4"
                pcmd = [sys.executable, str(POSE_SCRIPT), p["video"]["path"], "-o", str(pose_video), "--frames", str(int(frames))]
                append_log(job_id, "\n$ " + " ".join(pcmd) + "\n")
                prc = subprocess.run(pcmd, env=env, capture_output=True, text=True, timeout=900)
                append_log(job_id, (prc.stdout or "") + (prc.stderr or ""))
                if find_job(job_id).get("cancel_requested"):
                    raise RuntimeError("__cancelled__")
                if prc.returncode != 0 or not pose_video.exists():
                    raise RuntimeError("动作骨架提取失败（需要本机 ComfyUI + SDPose/RT-DETR，详见日志）")
            finally:
                free_comfyui()
                if started_comfy:
                    stop_comfyui(job_id)
            update_job(job_id, save=True, stage="动作迁移推理中")
        elif p["mode"] == "two-pass":
            update_job(job_id, save=True, stage="一采换人中")
        elif p["mode"] == "outfit":
            update_job(job_id, save=True, stage="换装推理中")
        elif p["mode"] == "background":
            update_job(job_id, save=True, stage="背景替换中")
        else:
            update_job(job_id, save=True, stage="推理中")

        cmd = build_create_cmd(job, out_path) if p["mode"] in CREATE_MODES else build_motion_cmd(job, out_path, pose_video=pose_video)
        stage_map = {
            "[prompt]": "撰写提示词中", "[create]": "生成视频中",
            "[pass1]": "一采换人中", "[pass2]": "二采精修中",
            "[motion]": "动作迁移推理中", "[motion-pose]": "提取动作骨架中",
            "[motion-split]": "动作迁移推理中", "[motion-stitch]": "动作迁移推理中",
            "[motion-face]": "人脸精修中",
            "[photo-cutout]": "人物抠图中", "[guide]": "准备参考视频中", "[swap-mt2]": "角色替换中", "[swap-c2]": "角色替换中",
            "[motion-ref": "动作迁移推理中", "[performer]": "分离动作视频的人物中", "[framing]": "对齐照片取景中", "[describe]": "描述照片中", "[face-photo]": "识别人脸中", "[face-track]": "跟踪视频人脸中", "[face-still]": "准备新脸中",
            "[face-repaint]": "换脸中", "[face-lora": "换脸中", "[face-head]": "换脸中", "[face-paste]": "贴回原视频中",
            "[upscale]": "2 倍超分中",
            "[swap]": "推理中", "[phone]": "手机质感后处理中",
            "[outfit]": "换装推理中", "[background]": "背景替换中", "[source-frame]": "提取人物参考帧",
        }
        rc = stream_process(job_id, cmd, env, stage_map)
        if rc == 130:
            update_job(job_id, save=True, status="cancelled", stage="已取消", finished_at=now_iso())
            return
        if rc != 0:
            raise RuntimeError(f"tela-motion 退出码 {rc}")
        if not out_path.exists():
            raise RuntimeError("任务结束但没有找到输出视频")
        out_path, last_frame = finish_output(out_path, p.get("want") or {})
        outputs = [{"name": out_path.name, "label": "成片", "size": out_path.stat().st_size}]
        phone_path = out_path.with_name(out_path.stem + "-phone.mp4")
        if phone_path.exists():
            outputs.append({"name": phone_path.name, "label": "手机质感 1080p", "size": phone_path.stat().st_size})
        if last_frame:
            outputs.append({"name": last_frame.name, "label": "尾帧", "size": last_frame.stat().st_size})
        update_job(job_id, save=True, status="done", stage="完成", finished_at=now_iso(), outputs=outputs,
                   progress=100, progress_text="")
    except Exception as e:
        if str(e) == "__cancelled__":
            update_job(job_id, save=True, status="cancelled", stage="已取消", finished_at=now_iso())
        else:
            update_job(job_id, save=True, status="error", stage="失败", finished_at=now_iso(), error=str(e))


def next_queued():
    """Oldest waiting job; JOBS is kept newest first."""
    return next((j for j in reversed(JOBS) if j.get("status") == "queued"), None)


def worker_loop():
    while True:
        job_id = None
        with LOCK:
            j = next_queued()
            if j:
                job_id = j.get("id")
                j["status"] = "starting"
                tmp = JOBS_FILE.with_suffix(".json.tmp")
                tmp.write_text(json.dumps(JOBS, ensure_ascii=False, indent=1), encoding="utf-8")
                os.replace(tmp, JOBS_FILE)
        if job_id:
            with track_request():
                run_job(job_id)
            continue
        WORKER_WAKE.wait(timeout=1.5)
        WORKER_WAKE.clear()


# ---------------------------------------------------------------- HTTP server

def enqueue_job(p):
    jid = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
    job = {
        "id": jid, "created": now_iso(), "created_ts": time.time(), "status": "queued",
        "params": p, "stage": "排队中", "log": "", "outputs": [], "error": "",
        "started_at": None, "finished_at": None, "returncode": None, "cancel_requested": False,
        "progress": 0, "progress_text": "",
    }
    with LOCK:
        check_drain()
        JOBS.insert(0, job)
    save_jobs()
    WORKER_WAKE.set()
    with LOCK:
        out = json.loads(json.dumps({k: v for k, v in job.items() if k != "params"}))
        out["params_summary"] = job_summary(job)
    return out


def cancel_job(job_id):
    """Stop a waiting or running job; False when there is no such job."""
    with LOCK:
        j = next((x for x in JOBS if x.get("id") == job_id), None)
        if not j:
            return False
        if j.get("status") in ("queued", "starting"):
            j.update(status="cancelled", stage="已取消", finished_at=now_iso())
        elif j.get("status") == "running":
            j.update(cancel_requested=True, stage="正在取消…")
    save_jobs()
    return True


def forget_job(job_id):
    with LOCK:
        JOBS[:] = [j for j in JOBS if j.get("id") != job_id]
    save_jobs()


class _Module:
    """This module's names as attributes; it may run as __main__, so api_compat.py cannot import it."""

    def __getattr__(self, name):
        return globals()[name]


API = api_compat.Api(_Module())


class Handler(BaseHTTPRequestHandler):
    server_version = "TelaWebUI/1.0"

    def log_message(self, fmt, *args):
        sys.stderr.write("[webui] %s - %s\n" % (self.address_string(), fmt % args))

    def send_json(self, obj, status=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_error_json(self, status, msg):
        self.send_json({"error": msg}, status)

    def send_file(self, path, download_name=None):
        path = Path(path)
        try:
            st = path.stat()
        except OSError:
            self.send_error_json(404, "文件不存在")
            return
        size = st.st_size
        ctype = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        if path.suffix.lower() == ".mp4":
            ctype = "video/mp4"
        start, end = 0, size - 1
        status = 200
        rng = self.headers.get("Range")
        if rng and rng.startswith("bytes=") and size > 0:
            try:
                spec = rng[6:].split(",")[0].strip()
                a, b = spec.split("-", 1)
                if a == "":
                    start = max(0, size - int(b))
                else:
                    start = int(a)
                    if b:
                        end = min(size - 1, int(b))
                if start >= size or start > end:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.end_headers()
                    return
                status = 206
            except Exception:
                start, end, status = 0, size - 1, 200
        length = end - start + 1
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(length))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "no-store")
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        if download_name:
            quoted = urllib.parse.quote(download_name)
            self.send_header("Content-Disposition", f"attachment; filename*=UTF-8''{quoted}")
        self.end_headers()
        if self.command == "HEAD":
            return
        try:
            with path.open("rb") as f:
                f.seek(start)
                remain = length
                while remain > 0:
                    chunk = f.read(min(256 * 1024, remain))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remain -= len(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def read_body(self, max_bytes=2 * 1024 * 1024):
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if length > max_bytes:
            raise ValueError("请求体过大")
        return self.rfile.read(length) if length > 0 else b""

    # ---------------- GET

    def is_api(self):
        return self.path.startswith(("/v1/", "/api/v3/"))

    def do_HEAD(self):
        self.do_GET()

    def do_DELETE(self):
        if self.is_api():
            API.handle(self, "DELETE")
        else:
            self.send_error_json(404, "not found")

    def do_GET(self):
        if self.is_api():
            API.handle(self, self.command)
            return
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)
        try:
            if path == "/favicon.ico":
                self.send_response(204)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if path in ("/", "/index.html"):
                body = HTML_FILE.read_text(encoding="utf-8").replace(
                    "__HELA3_DEFAULT_SIZE__", DEFAULT_SIZE).replace(
                    "__HELA3_WHOLE_CLIPS__", "yes" if hw_profile.whole_clips() else "no").replace(
                    "__HELA3_UPSCALERS__", ",".join(ready_upscalers())).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(body)
                return
            if path == "/api/status":
                h = serve_health()
                with LOCK:
                    summary = {
                        "queued": sum(1 for j in JOBS if j.get("status") in ("queued", "starting")),
                        "running": sum(1 for j in JOBS if j.get("status") == "running"),
                        "done": sum(1 for j in JOBS if j.get("status") == "done"),
                    }
                self.send_json({
                    "serve": h, "serve_url": SERVE_URL,
                    "serve_enabled": SERVE_ENABLED, "prompt_model": prompt_writer(), "machine": hw_profile.describe(models_dir()),
                    "jobs": summary, "output_dir": str(OUT_ROOT),
                    "active_requests": ACTIVE_REQUESTS, "last_activity": LAST_ACTIVITY,
                    "module_downloads": module_downloads_active(),
                    "draining": DRAIN_FILE.exists(),
                    "now": time.time(),
                })
                return
            if path == "/api/modules":
                self.send_json(module_catalog_payload())
                return
            if path == "/api/jobs":
                with LOCK:
                    jobs = []
                    for j in JOBS:
                        item = {k: v for k, v in j.items() if k not in ("params", "log")}
                        item["params_summary"] = job_summary(j)
                        item["log_tail"] = (j.get("log") or "")[-3000:]
                        jobs.append(item)
                jobs.sort(key=lambda x: x.get("created_ts", 0), reverse=True)
                self.send_json({"jobs": jobs})
                return
            m = re.fullmatch(r"/api/jobs/([a-zA-Z0-9\-]+)", path)
            if m:
                j = find_job(m.group(1))
                if not j:
                    self.send_error_json(404, "任务不存在")
                    return
                with LOCK:
                    item = json.loads(json.dumps({k: v for k, v in j.items() if k != "params"}))
                    item["params_summary"] = job_summary(j)
                self.send_json(item)
                return
            m = re.fullmatch(r"/api/jobs/([a-zA-Z0-9\-]+)/file/([^/]+)", path)
            if m:
                j = find_job(m.group(1))
                name = urllib.parse.unquote(m.group(2))
                if not j or name not in {o.get(k) for o in j.get("outputs", []) for k in ("name", "view")}:
                    self.send_error_json(404, "成片不存在")
                    return
                p = OUT_ROOT / j["id"] / safe_name(name)
                with track_request():
                    self.send_file(p, download_name=name if "download" in qs else None)
                return
            m = re.fullmatch(r"/api/uploads/([a-f0-9]{12})/content", path)
            if m:
                meta = upload_meta(m.group(1))
                if not meta:
                    self.send_error_json(404, "上传文件不存在")
                    return
                self.send_file(meta["path"])
                return
            self.send_error_json(404, "not found")
        except Exception as e:
            self.send_error_json(500, str(e))

    # ---------------- POST

    def do_POST(self):
        with track_request():
            if self.is_api():
                API.handle(self, "POST")
            else:
                self.handle_post()

    def handle_post(self):
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)
        try:
            if path in ("/api/upload", "/api/jobs", "/api/modules/download"):
                check_drain()
            if path == "/api/upload":
                self.handle_upload(qs)
                return
            if path == "/api/jobs":
                self.handle_create_job()
                return
            if path == "/api/prompt-template":
                raw = self.read_body()
                try:
                    body = json.loads(raw.decode("utf-8"))
                except Exception:
                    self.send_error_json(400, "JSON 格式错误")
                    return
                self.send_json(prompt_template_payload(body))
                return
            if path == "/api/modules/download":
                raw = self.read_body()
                try:
                    body = json.loads(raw.decode("utf-8"))
                except Exception:
                    self.send_error_json(400, "JSON 格式错误")
                    return
                ident = str((body or {}).get("id") or "")
                try:
                    mod = tela_modules.find_module(ident)
                except KeyError as e:
                    self.send_error_json(404, str(e).strip("'"))
                    return
                if mod.get("nsfw") and not (body or {}).get("accept_nsfw"):
                    self.send_error_json(400, "成人向模块：需要先确认才能下载")
                    return
                if not tela_modules.is_downloaded(mod):
                    try:
                        tela_modules.check_disk(mod)
                    except Exception as e:  # noqa: BLE001
                        self.send_error_json(400, str(e))
                        return
                    start_module_download(mod)
                self.send_json({"ok": True, "module": module_public(mod)})
                return
            if path == "/api/modules/remove":
                raw = self.read_body()
                try:
                    body = json.loads(raw.decode("utf-8"))
                except Exception:
                    self.send_error_json(400, "JSON 格式错误")
                    return
                ident = str((body or {}).get("id") or "")
                try:
                    mod = tela_modules.find_module(ident)
                except KeyError as e:
                    self.send_error_json(404, str(e).strip("'"))
                    return
                with MODULE_DL_LOCK:
                    cur = MODULE_DL.get(mod["id"])
                    if cur and cur.get("state") == "downloading":
                        self.send_error_json(400, "模块正在下载中，请稍候")
                        return
                    MODULE_DL.pop(mod["id"], None)
                removed = tela_modules.remove(mod)
                self.send_json({"ok": True, "removed": removed, "module": module_public(mod)})
                return
            if path == "/api/free":
                ok = free_serve_vram()
                self.send_json({"ok": ok})
                return
            m = re.fullmatch(r"/api/jobs/([a-zA-Z0-9\-]+)/cancel", path)
            if m:
                if not cancel_job(m.group(1)):
                    self.send_error_json(404, "任务不存在")
                    return
                self.send_json({"ok": True})
                return
            self.send_error_json(404, "not found")
        except BadRequest as e:
            self.send_error_json(400, str(e))
        except Draining as e:
            self.close_connection = True
            self.send_error_json(503, str(e))
        except Exception as e:
            self.send_error_json(500, str(e))

    def handle_upload(self, qs):
        kind = (qs.get("kind") or ["photo"])[0]
        if kind not in ("photo", "video"):
            self.send_error_json(400, "kind 必须是 photo 或 video")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if length <= 0:
            self.send_error_json(400, "空文件")
            return
        if length > MAX_UPLOAD_BYTES:
            self.send_error_json(413, "文件过大")
            return
        raw_name = self.headers.get("X-Filename") or urllib.parse.quote((qs.get("name") or ["upload"])[0])
        try:
            name = urllib.parse.unquote(raw_name)
        except Exception:
            name = raw_name
        name = upload_name(name, kind)
        meta = store_upload(kind, name, self.rfile, length, self.headers.get("Content-Type", "application/octet-stream"))
        self.send_json({"id": meta["id"], "kind": kind, "name": name, "size": length,
                        "url": f"/api/uploads/{meta['id']}/content", **(meta.get("video") and {"video": meta["video"]} or {})})

    def handle_create_job(self):
        raw = self.read_body()
        try:
            body = json.loads(raw.decode("utf-8"))
        except Exception:
            self.send_error_json(400, "JSON 格式错误")
            return
        if not isinstance(body, dict):
            self.send_error_json(400, "请求体必须是对象")
            return
        self.send_json(create_job(body))


def parse_modules(body):
    """Check requested extension modules; return (modules, module_triggers)."""
    raw_modules = body.get("modules") or []
    if not isinstance(raw_modules, list) or len(raw_modules) > 8:
        raise BadRequest("模块最多选 8 个")
    accept_nsfw = bool(body.get("accept_nsfw_modules", False))
    modules = []
    seen_mods = set()
    for item in raw_modules:
        if isinstance(item, str):
            item = {"id": item}
        if not isinstance(item, dict):
            raise BadRequest("模块参数格式错误")
        try:
            mod = tela_modules.find_module(str(item.get("id") or ""))
        except KeyError as e:
            raise BadRequest(str(e).strip("'"))
        if mod["id"] in seen_mods:
            raise BadRequest(f"模块重复：{mod['label']}")
        seen_mods.add(mod["id"])
        if mod.get("nsfw") and not accept_nsfw:
            raise BadRequest(f"成人向模块「{mod['label']}」需要先勾选确认")
        if not tela_modules.is_downloaded(mod):
            raise BadRequest(f"模块「{mod['label']}」尚未下载完成")
        try:
            mw = float(item.get("weight", mod.get("weight", 0.8)))
        except Exception:
            raise BadRequest("模块权重必须是数字")
        if not (0.05 <= mw <= 1.5):
            raise BadRequest("模块权重需在 0.05–1.5 之间")
        modules.append({
            "id": mod["id"], "label": mod["label"], "name": mod["name"],
            "weight": round(mw, 3), "nsfw": bool(mod.get("nsfw")),
        })
    return modules, bool(body.get("module_triggers", True))


def create_job(body, extra=None):
    """Check a request in the format of POST /api/jobs and queue it; BadRequest says what is wrong with it.

    extra goes into the job as it is (api_compat.py keeps the original request and the wanted output size there)."""
    body = {k: v for k, v in body.items() if v is not None}  # null means "use the default", like leaving it out
    if (body.get("kind") or "video") == "image":
        return create_image_job(body, extra)
    mode = body.get("mode", "swap")
    if mode in CREATE_MODES:
        return create_video_job(body, mode, extra)
    if mode not in ("swap", "motion", "face", "upscale", "two-pass", "outfit", "background"):
        raise BadRequest("mode 必须是 t2v / i2v / r2v / v2v / motion / swap / face / upscale")
    raw_photos = body.get("photos") or []
    if not isinstance(raw_photos, list):
        raise BadRequest("photos 必须是数组")
    if mode == "background":
        if raw_photos:
            raise BadRequest("背景替换会保留视频原人物，不需要人物照片（要用照片换人请用角色迁移/换人）")
    elif mode == "outfit":
        if raw_photos:
            raise BadRequest("人物换装只换衣服并保留视频原人物，不需要人物照片（要换人请用角色迁移/换人）")
    elif mode == "upscale":
        if raw_photos:
            raise BadRequest("视频超分不需要照片")
    elif mode == "face":
        if len(raw_photos) != 1:
            raise BadRequest("换脸需要 1 张清晰的人脸照片")
        if not (models_dir() / "loras" / tela_engines.LORA_HEAD_SWAP).exists():
            raise BadRequest("换脸模型还没下载：python3 download_models.py v2 --yes")
    elif mode == "motion":
        if len(raw_photos) != 1:
            raise BadRequest("动作迁移需要 1 张参考图片（保留原图的人物、服装和场景）")
    else:
        if not (1 <= len(raw_photos) <= 4):
            raise BadRequest("需要 1–4 张人物照片")
    photos = []
    for ph in raw_photos:
        meta = upload_meta((ph or {}).get("upload_id"))
        if not meta or meta.get("kind") != "photo":
            raise BadRequest("人物照片上传无效")
        hint = "" if mode == "motion" else str((ph or {}).get("hint") or "").strip()[:300]
        photos.append({"upload_id": meta["id"], "name": meta["name"], "path": meta["path"], "hint": hint})
    mode_ref = None
    if mode in ("outfit", "background"):
        ref_key = "outfit_upload_id" if mode == "outfit" else "background_upload_id"
        ref_meta = upload_meta(body.get(ref_key))
        if not ref_meta or ref_meta.get("kind") != "photo":
            raise BadRequest("请上传服装参考图" if mode == "outfit" else "请上传背景参考图")
        mode_ref = {"upload_id": ref_meta["id"], "name": ref_meta["name"], "path": ref_meta["path"]}
    vid_meta = upload_meta(body.get("video_upload_id"))
    if not vid_meta or vid_meta.get("kind") != "video":
        raise BadRequest("请上传视频")
    video = {"upload_id": vid_meta["id"], "name": vid_meta["name"], "path": vid_meta["path"]}
    preset = body.get("preset") or ""
    if preset not in ("", "pika", "pika8", "anyflow"):
        raise BadRequest("preset 无效")
    look = body.get("look") or "real"
    if look not in ("natural", "real", "tiktok"):
        raise BadRequest("look 无效")
    raw_size = body.get("size", DEFAULT_SIZE)
    size = str(DEFAULT_SIZE if raw_size is None else raw_size).strip()
    if size and not re.fullmatch(r"(\d+(\.\d+)?mp|\d{2,4}x\d{2,4})", size):
        raise BadRequest("size 格式应为 0.92mp 或 720x1280")
    refine_size = str(body.get("refine_size") or "").strip()
    if refine_size and not re.fullmatch(r"(\d+(\.\d+)?mp|\d{2,4}x\d{2,4})", refine_size):
        raise BadRequest("refine_size 格式无效")
    frames = body.get("frames")
    if frames in ("", None):
        frames = None
    else:
        try:
            frames = int(frames)
        except Exception:
            raise BadRequest("帧数必须是整数")
        if frames < 5 or frames > 2000:
            raise BadRequest("帧数需在 5–2000 之间")
        if mode in ("motion", "face") and frames > 651:
            raise BadRequest("单段上限 651 帧（约 27 秒），请把视频时长选短一些")
    try:
        seed = int(body.get("seed", 1489))
    except Exception:
        raise BadRequest("seed 必须是整数")
    prompt = str(body.get("prompt") or "").strip()[:16000]
    # A supplied prompt replaces the built-in template by default. merge_prompt=True opts into appending it instead
    # (the WebUI's short custom prompt field does this explicitly); replace_prompt is kept for old callers.
    merge_prompt = bool(body.get("merge_prompt", False))
    if merge_prompt and body.get("replace_prompt") is True:
        raise BadRequest("replace_prompt 和 merge_prompt 不能同时为 true")
    replace_prompt = not merge_prompt
    if body.get("replace_prompt") is True and not prompt:
        raise BadRequest("完整提示词不能为空")
    prompt_note = ""
    if prompt and replace_prompt:
        prompt_note = f"使用完整提示词（{len(prompt)} 字）替换内置模板，不再叠加自定义提示词。"
    elif prompt and merge_prompt:
        mode_label = {"swap": "角色替换", "motion": "动作迁移", "face": "换脸", "upscale": "视频超分",
                      "two-pass": "两阶段锁脸", "outfit": "人物换装", "background": "背景替换"}.get(mode, mode)
        prompt_note = (f"自定义提示词「{prompt[:60]}」将作为附加修改叠加在{mode_label}的内置模板上（不会覆盖模板）。")
    background_desc = str(body.get("background_desc") or "").strip()[:600] if mode == "background" else ""
    phone = bool(body.get("phone", True)) and mode != "upscale"
    face_fix = bool(body.get("face_fix", True))
    # Off unless asked for; enlarging a clip is also a function of its own (mode "upscale").
    upscale = str(body.get("upscale") or "")
    upscale = "" if upscale == "none" else upscale
    if mode == "upscale" and not upscale:
        upscale = "relayvsr"
    if upscale not in ("", "relayvsr", "seedvr2"):
        raise BadRequest("upscale 无效")
    if upscale and upscale not in ready_upscalers():
        raise BadRequest("超分模型还没下载：python3 download_models.py upscale --yes")
    face_pick = str(body.get("face_pick") or "largest")
    if face_pick not in ("largest", "left", "right", "center"):
        raise BadRequest("face_pick 无效")
    engine = "classic" if body.get("engine") == "classic" else "auto"
    if mode == "motion" and engine == "auto" and preset != "anyflow" and job_engine({"mode": mode, "preset": preset}) != "ref-v2":
        # Without the Motion Transfer LoRA the result may not follow the video at all; never pick that silently.
        raise BadRequest("动作迁移模型还没下载：python3 download_models.py best --yes（旧的骨架方案经常不跟动作，"
                                  "确实要用就在高级设置里勾选「使用旧方案」）")
    temporal = parse_temporal_align(body, mode, engine, preset)
    sequential_swap = bool(body.get("sequential_swap", len(photos) > 1))
    modules, module_triggers = parse_modules(body)
    p = {
        "kind": "video",
        "photos": photos, "video": video, "mode": mode, "preset": preset, "look": look,
        "size": size, "frames": frames, "seed": seed, "phone": phone, "prompt": prompt, "replace_prompt": replace_prompt,
        "merge_prompt": merge_prompt, "prompt_note": prompt_note, "refine_size": refine_size, "modules": modules,
        "module_triggers": module_triggers,
        "mode_ref": mode_ref, "background_desc": background_desc, "face_fix": face_fix,
        "sequential_swap": sequential_swap, "upscale": upscale, "face_pick": face_pick, "engine": engine,
        **temporal,
    }
    return enqueue_job({**p, **(extra or {})})


def pictures(items):
    """Uploads named by a list of ids or {"upload_id": id}."""
    found = []
    for item in items if isinstance(items, list) else [None]:
        meta = upload_meta(item.get("upload_id") if isinstance(item, dict) else item)
        if not meta or meta.get("kind") != "photo":
            raise BadRequest("图片上传无效")
        found.append({"upload_id": meta["id"], "name": meta["name"], "path": meta["path"], "hint": ""})
    return found


def common_create_fields(body, looks):
    """prompt, aspect, look, seed and expand, shared by picture and video creation."""
    try:
        seed = int(body.get("seed", 1489))
    except (TypeError, ValueError):
        raise BadRequest("seed 必须是整数")
    aspect, look = str(body.get("aspect") or "auto"), str(body.get("look") or "auto")
    if aspect not in ("auto", *prompt_expand.RATIOS):
        raise BadRequest("aspect 必须是 auto 或 " + " / ".join(prompt_expand.RATIOS))
    if look not in looks:
        raise BadRequest("look 必须是 " + " / ".join(looks))
    return {"prompt": str(body.get("prompt") or "").strip()[:16000], "aspect": aspect, "look": look, "seed": seed,
            "expand": bool(body.get("expand", True))}


def create_video_job(body, mode, extra=None):
    p = common_create_fields(body, ("auto", "real", "natural"))
    photos = pictures(body.get("photos") or [])
    low, high = CREATE_MODES[mode]
    if not low <= len(photos) <= high:
        raise BadRequest({"t2v": "文字生成视频不需要图片", "i2v": "图片生成视频需要 1 张首帧图（可再加 1 张尾帧图）",
                          "r2v": f"参考生成视频需要 1–{high} 张参考图", "v2v": f"参考视频最多再加 {high} 张图片"}[mode])
    video, use, sound = None, str(body.get("video_use") or "auto"), str(body.get("sound") or "auto")
    if mode == "v2v":
        meta = upload_meta(body.get("video_upload_id"))
        if not meta or meta.get("kind") != "video":
            raise BadRequest("请上传参考视频")
        if use not in ("auto", "edit", "new"):
            raise BadRequest("video_use 必须是 auto / edit / new")
        if sound not in ("auto", "original", "generate", "none"):
            raise BadRequest("sound 必须是 auto / original / generate / none")
        info = meta.get("video") or {}
        if info.get("duration") and info["duration"] < 1:
            raise BadRequest("参考视频至少要 1 秒")
        if sound == "original" and info and not info.get("has_audio"):
            raise BadRequest("这段视频没有声音，不能保留原声")
        video = {"upload_id": meta["id"], "name": meta["name"], "path": meta["path"]}
    if not p["prompt"]:
        raise BadRequest("请写明要怎么改这段视频，或参考它拍什么" if video else "请用一句话说明视频里发生什么")
    try:
        seconds = None if video and not body.get("seconds") else float(body.get("seconds", 5))
    except (TypeError, ValueError):
        seconds = 0
    if seconds is not None and not 2 <= seconds <= tela_video.MAX_SECONDS:
        raise BadRequest(f"seconds 需在 2–{tela_video.MAX_SECONDS} 之间")
    size = str(body.get("size") or "").strip().lower()
    if size and not re.fullmatch(r"(0\.\d+|1(\.\d+)?)mp|\d{3,4}x\d{3,4}", size):
        raise BadRequest("size 格式应为 0.92mp 或 1280x736")
    upscale = str(body.get("upscale") or "none")
    if upscale != "none" and upscale not in ready_upscalers():
        raise BadRequest("超分模型还没下载：python3 download_models.py upscale --yes")
    if not tela_video.ready():
        raise BadRequest("视频模型还没下载：python3 download_models.py best --yes")
    modules, module_triggers = parse_modules(body)
    return enqueue_job({**p, "kind": "video", "mode": mode, "photos": photos, "video": video, "seconds": seconds, "size": size,
                        "upscale": "" if upscale == "none" else upscale, "phone": bool(body.get("phone", False)),
                        "silent": bool(body.get("silent", False)), "modules": modules, "module_triggers": module_triggers,
                        **({"video_use": use, "sound": sound} if video else {}), **(extra or {})})


def create_image_job(body, extra=None):
    p = common_create_fields(body, ("auto", "real", "natural", "tiktok"))
    refs = pictures(body.get("refs") or [])
    preset = body.get("preset") or ("free" if refs else "t2i")
    limits = {"t2i": (0, 0), "free": (1, tela_image.MAX_REFS), **{k: v[0] for k, v in tela_image.RECIPES.items()}}
    if preset not in limits:
        raise BadRequest("图片 preset 必须是 " + " / ".join(limits))
    low, high = limits[preset]
    if not low <= len(refs) <= high:
        raise BadRequest({"t2i": "文生图不需要参考图", "portrait": "写真需要 1 张人物照", "outfit": "换装需要 2 张图：人物照 + 服装图",
                          "background": "换背景需要 2 张图：主体照片 + 背景图", "free": f"需要 1–{high} 张参考图"}[preset])
    if not p["prompt"] and preset in ("t2i", "free"):
        raise BadRequest("请用一句话描述想要的画面")
    quality = body.get("quality") or "hd"
    if quality not in tela_image.QUALITY:
        raise BadRequest("quality 必须是 hd 或 fast")
    size = str(body.get("size") or "").strip().lower()
    if size:
        m = re.fullmatch(r"(\d{3,4})x(\d{3,4})", size)
        w, h = (int(m.group(1)), int(m.group(2))) if m else (0, 0)
        if not m or w % 32 or h % 32 or min(w, h) < 256 or max(w, h) > tela_image.MAX_SIDE or w * h > 17_000_000:
            raise BadRequest(f"size 格式为 WxH：32 的倍数，每边 256–{tela_image.MAX_SIDE}，总共不超过约 1700 万像素")
    return enqueue_job({**p, "kind": "image", "mode": "ref" if refs else "t2i", "preset": preset, "refs": refs,
                        "quality": quality, "size": size, **(extra or {})})


def job_summary(job):
    p = job.get("params") or {}
    looks = {"real": "真人实拍", "tiktok": "手机随手拍", "natural": "自然"}
    said = (p.get("prompt") or "").replace("\n", " ")
    said = said[:60] + ("…" if len(said) > 60 else "")
    shape = p.get("size") or ("" if p.get("aspect", "auto") == "auto" else p["aspect"])
    if (p.get("kind") or "video") == "image":
        name = {"t2i": "文生图", "portrait": "写真", "outfit": "换装", "background": "换背景"}.get(p.get("preset"), "参考图生图")
        bits = [f"图片 · {name}", said, " + ".join(r.get("name", "?") for r in p.get("refs") or []), shape,
                "快速" if p.get("quality") == "fast" else "", looks.get(p.get("look"), "")]
        return " · ".join(b for b in bits if b)
    if p.get("mode") in CREATE_MODES:
        name = {"t2v": "文字生成视频", "i2v": "图片生成视频", "r2v": "参考生成视频",
                "v2v": {"edit": "改视频", "new": "参考视频拍新片"}.get(p.get("video_use"), "参考视频")}[p["mode"]]
        bits = [name, said, " + ".join(x.get("name", "?") for x in ([p["video"]] if p.get("video") else []) + (p.get("photos") or [])),
                f"{p['seconds']:g} 秒" if p.get("seconds") else "跟视频一样长", shape,
                "2 倍超分" if p.get("upscale") else "", "手机质感 1080p" if p.get("phone") else "", looks.get(p.get("look"), "")]
        mods = p.get("modules") or []
        if mods:
            bits.append("模块: " + ", ".join(f"{m.get('label') or m.get('id')}×{float(m.get('weight', 0.8)):g}" for m in mods))
        return " · ".join(b for b in bits if b)
    photo_names = [ph.get("name", "?") for ph in p.get("photos", [])]
    photos_txt = " + ".join(photo_names) if len(photo_names) <= 2 else f"{len(photo_names)} 张人物照"
    mode_txt = {"swap": "角色替换", "motion": "动作迁移", "face": "换脸", "upscale": "视频超分", "two-pass": "两阶段锁脸",
                "outfit": "人物换装", "background": "背景替换"}.get(p.get("mode"), p.get("mode"))
    if not photo_names:
        photos_txt = "保留视频原人物（自动取帧）"
    photo_label = "图片" if p.get("mode") == "motion" else "人物"
    video_label = "动作视频" if p.get("mode") == "motion" else "视频"
    bits = [mode_txt, f"{video_label}: {p.get('video', {}).get('name', '?')}"]
    if p.get("mode") != "upscale":
        bits.append(f"{photo_label}: {photos_txt}")
    if p.get("upscale"):
        bits.append({"relayvsr": "2 倍超分（快）", "seedvr2": "2 倍超分（细节）"}.get(p["upscale"], p["upscale"]))
    if p.get("mode_ref"):
        label = "服装参考" if p.get("mode") == "outfit" else "背景参考"
        bits.append(f"{label}: {p['mode_ref'].get('name', '?')}")
    if p.get("background_desc"):
        bits.append("背景描述: " + p["background_desc"][:30])
    if p.get("preset"):
        bits.append(f"预设: {p['preset']}")
    if p.get("look"):
        look_label = {"real": "真人实拍", "tiktok": "TikTok 手持胶片", "natural": "自然"}.get(p["look"], p["look"])
        bits.append(f"质感: {look_label}")
    if p.get("size"):
        bits.append(f"尺寸: {p['size']}")
    if p.get("frames"):
        bits.append(f"帧数: {p['frames']}")
    if p.get("temporal_align") in ("clock", "redistribute"):
        ta_label = {"redistribute": "注意力重分配", "clock": "时钟对齐"}[p["temporal_align"]]
        bits.append(f"时间对齐: {ta_label}" + ("（带遮罩）" if p.get("temporal_align_mask") else ""))
    if p.get("mode") == "motion" and p.get("face_fix", True) and job_engine(p) == "pose":
        bits.append("人脸精修")
    if p.get("mode") == "swap" and len(p.get("photos", [])) > 1 and p.get("sequential_swap", True) and job_engine(p) in ("c2", "ref2va"):
        bits.append("逐个替换")
    if p.get("phone"):
        bits.append("手机质感 1080p")
    mods = p.get("modules") or []
    if mods:
        bits.append("模块: " + ", ".join(f"{m.get('label') or m.get('id')}×{float(m.get('weight', 0.8)):g}" for m in mods))
    return " · ".join(bits)


def main():
    ensure_dirs()
    load_jobs()
    t = threading.Thread(target=worker_loop, name="tela-webui-worker", daemon=True)
    t.start()
    threading.Thread(target=API.watch, name="api-watch", daemon=True).start()
    srv = ThreadingHTTPServer((HOST, PORT), Handler)
    srv.daemon_threads = True
    print(f"[webui] Tela WebUI listening on http://{HOST}:{PORT}  (output: {OUT_ROOT})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
