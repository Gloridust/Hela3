#!/usr/bin/env python3
"""Hela3 command line helper: install / download / services / doctor.

Run `hela3 <command> --help` or `hela3.py <command> --help`.
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
import download_models as dm  # noqa: E402
sys.path.insert(1, str(REPO / "scripts"))
import hw_profile  # noqa: E402
import prompt_expand  # noqa: E402

SERVE_URL = os.environ.get("TELA_SERVE_URL", "http://127.0.0.1:8770")
WEBUI_URL = os.environ.get("TELA_WEBUI_URL", "http://127.0.0.1:8771/")


def user_env():
    env = os.environ.copy()
    env.setdefault("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")
    env.setdefault("DBUS_SESSION_BUS_ADDRESS", f"unix:path={env['XDG_RUNTIME_DIR']}/bus")
    return env


def systemctl(*args, check=False, capture=True):
    cmd = ["systemctl", "--user", *args]
    try:
        r = subprocess.run(cmd, env=user_env(), text=True,
                           capture_output=capture, timeout=20)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except FileNotFoundError:
        return 127, "systemctl not found"
    except subprocess.TimeoutExpired:
        return 124, "systemctl timeout"


def unit_name(which):
    if which in ("serve", "tela-serve", "tela-serve.service"):
        return "tela-serve.service"
    if which in ("webui", "web", "tela-webui", "tela-webui.service"):
        return "tela-webui.service"
    sys.exit(f"unknown service '{which}' (use serve or webui)")


def cmd_install(args):
    if not args:
        rc = subprocess.run(["bash", str(REPO / "install.sh")]).returncode
    else:
        rc = subprocess.run(["bash", str(REPO / "install.sh"), *args]).returncode
    return rc


def cmd_download(args):
    os.execv(sys.executable, [sys.executable, str(REPO / "download_models.py"), *args])


def show_status(quiet=False):
    print(f"Hela3 repo: {REPO}")
    print(f"Tela serve: {SERVE_URL}   WebUI: {WEBUI_URL}")
    for svc in ("tela-serve.service", "tela-webui.service"):
        _, active = systemctl("is-active", svc)
        _, enabled = systemctl("is-enabled", svc)
        print(f"  {svc:22s} active={active.strip() or '?':10s} enabled={enabled.strip() or '?'}")
    ok, path, ver = dm.engine_installed(dm.load_manifest()["tela"]["version"])
    print(f"  Tela engine: {path if ok else 'NOT INSTALLED'}" + (f"  ({ver})" if ver else ""))
    # HTTP probes: any HTTP response (including 404/405 on "/") means the server is listening
    for label, url in (("serve", SERVE_URL), ("webui", WEBUI_URL)):
        try:
            req = urllib.request.Request(url, method="GET")
            with urllib.request.urlopen(req, timeout=2) as r:
                code = getattr(r, "status", 200)
            print(f"  HTTP {label:6s}: {code} at {url}")
        except urllib.error.HTTPError as e:
            print(f"  HTTP {label:6s}: {e.code} at {url} (listening)")
        except Exception:
            print(f"  HTTP {label:6s}: unreachable ({url})")
    return 0


def cmd_status(args):
    return show_status()


def cmd_service(args, action):
    names = args.names or ["serve", "webui"]
    if "all" in names:
        names = ["serve", "webui"]
    units = [unit_name(n) for n in names]
    if action in ("start", "stop", "restart"):
        rc, out = systemctl(action, *units)
        print(out.strip())
        return rc
    if action == "logs":
        unit = units[0]
        extra = args.extra or []
        cmd = ["journalctl", "--user", "-u", unit, "-n", "150", "--no-pager", *extra]
        os.execvp(cmd[0], cmd)
    return 0


def cmd_webui(args):
    rc1, out1 = systemctl("start", "tela-serve.service")
    rc2, out2 = systemctl("start", "tela-webui.service")
    if rc2 != 0:
        print(out2.strip(), file=sys.stderr)
        return rc2
    # wait briefly for port
    time.sleep(0.5)
    print(f"Tela WebUI: {WEBUI_URL}")
    if not args.no_open:
        try:
            subprocess.Popen(["xdg-open", WEBUI_URL], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except FileNotFoundError:
            pass
    return 0


def group_counts(manifest, roots):
    entries = manifest["models"]
    out = {}
    for g in ("best", "core", "image", "styles", "motion", "optional"):
        es = [e for e in entries if g in e["groups"]]
        if g == "image":
            es = [e for e in entries if "image" in e["groups"]]
        present = 0
        size = 0
        for e in es:
            dest = dm.entry_dest(e, roots)
            st, _, _ = dm.status_of(e, dest)
            if st == "present":
                present += 1
            else:
                size += e["size"]
            if g == "core":
                size = 0  # displayed separately
        out[g] = (present, len(es), sum(e["size"] for e in es))
    return out


def cmd_doctor(args):
    manifest = dm.load_manifest()
    comfy_env = os.environ.get("COMFYUI_MODELS")
    if not comfy_env:
        comfy_dir = os.environ.get("COMFYUI_DIR")
        comfy_env = str(Path(comfy_dir).expanduser() / "models") if comfy_dir else "~/Documents/Github/ComfyUI/models"
    roots = {
        "tela": Path(os.environ.get("TELA_MODELS") or "~/.tela/models").expanduser(),
        "comfyui": Path(comfy_env).expanduser(),
    }
    issues = []
    print("== Hela3 doctor ==")
    print(f"repo: {REPO}")
    print(f"tela models: {roots['tela']}")
    print(f"comfyui models: {roots['comfyui']}")
    free = shutil.disk_usage(Path.home()).free
    print(f"disk free: {dm.human(free)}")

    print(f"machine: {hw_profile.describe(roots['tela'])}")

    # tools
    for tool in ("ffmpeg", "ffprobe", "curl"):
        p = shutil.which(tool)
        print(f"  {tool:8s}: {p or 'MISSING'}")
        if not p:
            issues.append(f"{tool} missing")

    if shutil.which("ffmpeg"):
        codecs = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True, timeout=20).stdout
        if "libx264" not in codecs:
            issues.append("this ffmpeg has no libx264 encoder; install the full package (Ubuntu: sudo apt install ffmpeg)")

    # language model for the prompts
    writer = prompt_expand.writer()
    print(f"prompt model: {writer or 'MISSING'}")
    if not writer:
        issues.append("no language model for the prompts: text and reference generation work but look plainer; run: hela3 llm")
    elif writer.lower() != prompt_expand.RECOMMENDED and not os.environ.get("HELA3_LLM_URL"):
        print(f"  note: the defaults were tuned with {prompt_expand.RECOMMENDED} (hela3 llm --force)")

    # engine
    ok, tpath, ver = dm.engine_installed(manifest["tela"]["version"])
    print(f"Tela engine: {tpath + ' (' + ver + ')' if ok else 'MISSING'}")
    if not ok:
        issues.append("Tela engine missing (bash scripts/install_tela.sh)")
    else:
        r = subprocess.run([tpath, "doctor"], text=True, capture_output=True, timeout=60)
        print(r.stdout.rstrip())
        if r.stderr.strip():
            print(r.stderr.rstrip(), file=sys.stderr)

    # wrappers
    for name in ("tela-motion", "tela-video", "tela-image", "tela-module", "hela3"):
        p = Path.home() / ".local/bin" / name
        if not p.exists():
            issues.append(f"wrapper missing: {p} (run bash install.sh)")
        print(f"  wrapper {name:12s}: {'ok' if p.exists() else 'MISSING'} ({p})")

    # mask python & bundled models
    mask_py = os.environ.get("TELA_MASK_PYTHON")
    if not mask_py:
        for cand in (Path.home() / ".local/share/hela3/venv/bin/python",
                     Path.home() / "tools/replica-eval/.venv/bin/python"):
            if cand.exists():
                mask_py = str(cand)
                break
    print(f"mask python: {mask_py or 'MISSING'}")
    if mask_py and Path(mask_py).exists():
        r = subprocess.run([mask_py, "-c", "import cv2, mediapipe, numpy; print('imports ok')"],
                           text=True, capture_output=True, timeout=60)
        if r.returncode == 0:
            print("  mediapipe/opencv imports: ok")
        else:
            print("  mediapipe/opencv imports: FAILED")
            issues.append("mask venv cannot import cv2/mediapipe (reinstall requirements-mask.txt)")
    else:
        issues.append("mask python venv missing (run install.sh or set TELA_MASK_PYTHON)")
    bundled_ok = True
    for b in manifest.get("bundled", []):
        p = REPO / b["path"]
        okb = p.exists() and p.stat().st_size == b["size"]
        bundled_ok &= okb
    print(f"bundled mediapipe models: {'ok' if bundled_ok else 'MISSING'}")
    if not bundled_ok:
        issues.append("bundled mediapipe models missing from repo")

    # model summaries
    counts = group_counts(manifest, roots)
    print("models:")
    for g in ("best", "core", "image", "styles", "motion", "optional"):
        present, total, bytes_ = counts[g]
        print(f"  {g:8s}: {present}/{total} present  ({dm.human(bytes_)})")
    core_present, core_total, core_bytes = counts["core"]
    best_present, best_total, _ = counts["best"]
    best_done = best_present == best_total
    if not best_done:
        issues.append(f"default models missing ({best_present}/{best_total}); run: hela3 download best --yes")
    if core_present < core_total and not best_done:
        issues.append(f"core models missing ({core_present}/{core_total}); run: hela3 download core --yes")
    motion_present, motion_total, _ = counts["motion"]
    old_route = "旧方案" in hw_profile.describe(roots["tela"])
    if motion_present < motion_total and old_route:
        issues.append(f"motion models missing ({motion_present}/{motion_total}); run: hela3 download motion --yes")
    comfy_dir = roots["comfyui"].parent
    for label, path in (
        ("ComfyUI h3_tools", comfy_dir / "custom_nodes/h3_tools"),
        ("ComfyUI user/h3/build.py", comfy_dir / "user/h3/build.py"),
        ("ComfyUI VideoHelperSuite", comfy_dir / "custom_nodes/ComfyUI-VideoHelperSuite"),
    ):
        if not path.exists() and old_route:
            print(f"  {label:28s}: MISSING ({path})")
            issues.append(f"{label} missing ({path}); motion mode needs an existing ComfyUI (see scripts/setup_comfyui_motion.sh)")

    # services
    for svc in ("tela-serve.service", "tela-webui.service"):
        _, act = systemctl("is-active", svc)
        _, en = systemctl("is-enabled", svc)
        print(f"  {svc:22s}: active={act.strip() or '?'} enabled={en.strip() or '?'}")
        if act.strip() != "active":
            issues.append(f"{svc} not active (systemctl --user start {svc})")

    print("\n== summary ==")
    if issues:
        print("issues:")
        for i in issues:
            print(f"  - {i}")
        return 1
    print("all checks passed")
    return 0


def cmd_llm(args):
    """Install the language model that writes the prompts; without it results are visibly plainer."""
    model = dm.load_manifest()["ollama"]
    if prompt_expand.writer() and not args.force:
        print(f"already usable: {prompt_expand.writer()}")
        return 0
    if not shutil.which("ollama"):
        print("Ollama is not installed. Install it first (needs sudo), then run `hela3 llm` again:\n"
              "  curl -fsSL https://ollama.com/install.sh | sh")
        return 1
    print(f"ollama pull {model['model']}  (about {model['size'] / 1e9:.1f} GB)")
    for _ in range(10):  # the registry drops connections on some networks; finished parts are kept
        if subprocess.run(["ollama", "pull", model["model"]]).returncode == 0:
            print("ready")
            return 0
        time.sleep(5)
    print("download failed; run `hela3 llm` again to continue", file=sys.stderr)
    return 1


def cmd_update(args):
    print(f"updating {REPO} ...")
    r = subprocess.run(["git", "-C", str(REPO), "pull", "--ff-only"], text=True)
    if r.returncode != 0:
        print("git pull failed (working tree dirty or no remote?)", file=sys.stderr)
        return r.returncode
    if args.no_install:
        print("skipped install.sh (--no-install)")
        return 0
    return subprocess.run(["bash", str(REPO / "install.sh")]).returncode


def cmd_version(args):
    tela = dm.load_manifest()["tela"]["version"]
    try:
        rev = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        rev = "unknown"
    print(f"Hela3 {rev}  (Tela engine target {tela})")
    return 0


def main():
    # `install` and `download` are thin pass-throughs; dispatch before argparse
    # so that child options starting with '-' (--dry-run, --id, --help, ...) work.
    if len(sys.argv) > 1 and sys.argv[1] in ("install", "download"):
        cmd = sys.argv[1]
        rest = sys.argv[2:]
        if rest and rest[0] == "--":
            rest = rest[1:]
        sys.exit(cmd_install(rest) if cmd == "install" else cmd_download(rest))

    ap = argparse.ArgumentParser(prog="hela3", description="Hela3 — local Tela MiniMax-H3 package helper")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("doctor", help="check engine, models, venv, wrappers, services")
    p.set_defaults(func=cmd_doctor)

    p = sub.add_parser("llm", help="install the language model that writes the prompts")
    p.add_argument("--force", action="store_true", help="pull the recommended model even if another one is usable")
    p.set_defaults(func=cmd_llm)

    p = sub.add_parser("status", help="show service / HTTP status")
    p.set_defaults(func=cmd_status)

    for action in ("start", "stop", "restart"):
        p = sub.add_parser(action, help=f"{action} user services (serve/webui/all)")
        p.add_argument("names", nargs="*", help="serve | webui | all (default: all)")
        p.set_defaults(func=lambda a, act=action: cmd_service(a, act))

    p = sub.add_parser("logs", help="show journal logs (serve|webui [-f])")
    p.add_argument("names", nargs="*", help="serve or webui")
    p.add_argument("extra", nargs=argparse.REMAINDER)
    p.set_defaults(func=lambda a: cmd_service(a, "logs"))

    p = sub.add_parser("webui", help="start services and open WebUI in browser")
    p.add_argument("--no-open", action="store_true")
    p.set_defaults(func=cmd_webui)

    p = sub.add_parser("update", help="git pull and re-run install.sh")
    p.add_argument("--no-install", action="store_true")
    p.set_defaults(func=cmd_update)

    p = sub.add_parser("version", help="show Hela3 / Tela engine version target")
    p.set_defaults(func=cmd_version)

    args = ap.parse_args()
    sys.exit(args.func(args))


if __name__ == "__main__":
    main()
