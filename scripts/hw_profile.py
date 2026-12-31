"""Pick run settings from the machine: GPU memory, whether a desktop shares the card, and the models on disk.

Every value can be pinned with its environment variable; a pinned value always wins:
  HELA3_VRAM_BUDGET, HELA3_RAM_BUDGET, HELA3_VIDEO_DIT, HELA3_MOTION_MAX_FRAMES, HELA3_DEFAULT_SIZE

Run it to see what this machine gets:  python3 scripts/hw_profile.py [--json]
The numbers behind the rules are in README, section 5.1.
"""
import functools
import json
import os
import subprocess
import sys
from pathlib import Path

INT8 = "minimax_h3_ref2va_pruned_int8_convrot.safetensors"
INT4 = "minimax-h3-ref2va-int4.safetensors"
MOTION_V2 = "minimax_h3_motion_transfer_v2.0_ref2va_fro99.safetensors"
VARS = {"vram_budget": "HELA3_VRAM_BUDGET", "ram_budget": "HELA3_RAM_BUDGET",
        "video_dit": "HELA3_VIDEO_DIT", "motion_max_frames": "HELA3_MOTION_MAX_FRAMES",
        "default_size": "HELA3_DEFAULT_SIZE"}


@functools.lru_cache(maxsize=1)
def gpu():
    """{'name', 'total' (GiB), 'desktop'} of the card Tela will use, or None when there is none."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total,display_active",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
        rows = [[c.strip() for c in line.split(",")] for line in out.stdout.splitlines() if line.count(",") == 3]
        wanted = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
        row = next((r for r in rows if r[0] == wanted), rows[0])
        return {"name": row[1].replace("NVIDIA ", ""), "total": float(row[2]) / 1024, "desktop": row[3] == "Enabled"}
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def vram_budget(card):
    """20 GB and up: Tela sizes itself to the free memory. Smaller cards get a fixed budget that leaves room for
    the desktop and other programs; every route was run at 6, 9 and 13 GB."""
    if card is None:
        return "6gb"
    if card["total"] >= 20:
        return "auto"
    return f"{max(5, int(card['total'] + 0.5 - (6 if card['desktop'] else 3)))}gb"


@functools.lru_cache(maxsize=1)
def host_ram_gib():
    """Physical host RAM in GiB, from /proc/meminfo or sysconf."""
    try:
        for line in Path("/proc/meminfo").read_text(encoding="ascii").splitlines():
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) / (1024 * 1024)
    except (OSError, ValueError, IndexError):
        pass
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / (1024 ** 3)
    except (ValueError, OSError, AttributeError):
        return 0.0


def ram_budget(total=None):
    """Host-RAM ceiling passed to Tela as --ram-budget (empty = Tela's automatic physical-RAM sizing).

    Tela reserves 1/8 of the ceiling (up to 4 GiB) for the OS. On a 30-32 GB desktop that leaves a 3.8 GiB reserve,
    and long 0.92mp clips can fail the decode-time host-memory check when browsers/other apps use RAM. Capping desktop
    hosts at 16 GB (or 12 GB on 12-24 GB machines) halves the reserve while Tela's own docs validate 16 GB / 8 GB caps
    with a 6 GB VRAM budget. Big servers (48 GB+) keep automatic sizing."""
    total = host_ram_gib() if total is None else total
    if not total:
        return ""
    if total >= 48:
        return ""
    if total >= 24:
        return "16gb"
    if total >= 12:
        return "12gb"
    return "8gb"


def video_dit(card, models):
    """INT8 is what the current engines were tuned on and it also fits a 6 GB budget. INT4 stays for machines
    that only have that file, and for small cards without the Motion Transfer LoRA (the older route is made for it)."""
    has8, has4 = ((models / "diffusion_models" / f).exists() for f in (INT8, INT4))
    if not has4:
        return "int8"
    if not has8:
        return "int4"
    big = card is not None and card["total"] >= 20
    return "int8" if big or (models / "loras" / MOTION_V2).exists() else "int4"


def motion_max_frames(card):
    """Longest single pass of the older skeleton route (ControlNet cannot split a clip by itself)."""
    total = card["total"] if card else 0
    return 141 if total >= 44 else 73 if total >= 30 else 39


def whole_clips(card=None):
    """Whether the web page starts at full-length clips: about 2 minutes for 12 s on a big card, 15 or more on 12 GB."""
    card = card or gpu()
    return card is not None and card["total"] >= 20


def settings(models):
    card, models = gpu(), Path(models)
    auto = {"vram_budget": vram_budget(card), "ram_budget": ram_budget(),
            "video_dit": video_dit(card, models), "motion_max_frames": str(motion_max_frames(card)),
            "default_size": "0.92mp"}
    return {k: os.environ.get(VARS[k]) or v for k, v in auto.items()}


def describe(models):
    card, s = gpu(), settings(models)
    where = f"{card['name']} {card['total']:.0f} GB" if card else "没有检测到 NVIDIA 显卡"
    new = s["video_dit"] == "int8" and (Path(models) / "loras" / MOTION_V2).exists()
    pinned = [v for v in VARS.values() if os.environ.get(v)]
    rb = s.get("ram_budget") or ""
    ram = f" · 内存预算 {rb}" if rb and rb.lower() != "auto" else ""
    return (f"{where} · 显存预算 {s['vram_budget']}{ram} · 底模 {s['video_dit'].upper()} · "
            + ("新方案" if new else "旧方案（下载 best 组后自动换成新方案）")
            + (f" · 手动指定了 {'、'.join(pinned)}" if pinned else ""))


if __name__ == "__main__":
    root = Path(os.environ.get("TELA_MODELS") or "~/.tela/models").expanduser()
    print(json.dumps({"gpu": gpu(), **settings(root)}, ensure_ascii=False) if "--json" in sys.argv else describe(root))
