#!/usr/bin/env python3
"""Hela3 one-click model / component downloader.

Reads manifest.json (same directory) and downloads only the selected groups from
Hugging Face (or a mirror via HF_ENDPOINT) into TELA_MODELS.
Files already present with the right size are skipped; partial downloads resume;
full SHA-256 is verified after every download (and on existing files with --verify).

Examples:
  python3 download_models.py --list
  python3 download_models.py core styles --yes
  python3 download_models.py --group image --dry-run
  python3 download_models.py all
  python3 download_models.py --check
  python3 download_models.py --id realism-people-lora --verify
  HF_ENDPOINT=https://hf-mirror.com python3 download_models.py core --yes
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
MANIFEST_PATH = HERE / "manifest.json"
UA = "Mozilla/5.0 (X11; Linux x86_64) Hela3/1.0"
TELA_BIN_DEFAULT = Path.home() / ".local/bin/tela"


def human(n):
    n = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024 or unit == "TB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1024.0
    return f"{n:.1f} TB"


def load_manifest():
    if not MANIFEST_PATH.exists():
        sys.exit(f"manifest not found: {MANIFEST_PATH}")
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def resolve_roots(args):
    tela = Path(args.dest_tela or os.environ.get("TELA_MODELS") or "~/.tela/models").expanduser().resolve()
    comfy_env = os.environ.get("COMFYUI_MODELS")
    if not comfy_env:
        comfy_dir = os.environ.get("COMFYUI_DIR")
        comfy_env = str(Path(comfy_dir).expanduser() / "models") if comfy_dir else "~/Documents/Github/ComfyUI/models"
    comfy = Path(args.dest_comfyui or comfy_env).expanduser().resolve()
    return {"tela": tela, "comfyui": comfy}


def entry_dest(entry, roots):
    root = roots[entry["root"]]
    return root / entry["dest"]


def file_sha256(path, progress_label=None):
    h = hashlib.sha256()
    total = path.stat().st_size
    done = 0
    last = time.time()
    with open(path, "rb") as f:
        for buf in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(buf)
            done += len(buf)
            if progress_label and time.time() - last > 2:
                last = time.time()
                pct = 100.0 * done / total if total else 100.0
                print(f"\r  verifying {progress_label}: {pct:5.1f}%", end="", flush=True)
    if progress_label:
        print(f"\r  verifying {progress_label}: 100.0%", flush=True)
    return h.hexdigest()


def status_of(entry, path, verify=False):
    if not path.exists():
        pp = Path(str(path) + ".part")
        if pp.exists() and pp.stat().st_size > 0:
            return "partial", pp.stat().st_size, ""
        return "missing", 0, ""
    size = path.stat().st_size
    if size != int(entry["size"]):
        return "size-mismatch", size, f"expected {entry['size']} bytes, got {size}"
    if verify:
        got = file_sha256(path, entry["id"])
        if got != entry["sha256"].lower():
            return "sha-mismatch", size, f"expected {entry['sha256'][:12]}..., got {got[:12]}..."
    return "present", size, ""


def resolve_url(entry, endpoint):
    if endpoint == "modelscope":  # same files (checked by SHA-256) for entries marked "modelscope"
        path = urllib.parse.quote(entry["path"], safe="/")
        return f"https://modelscope.cn/models/{entry['repo']}/resolve/master/{path}"
    base = endpoint.rstrip("/")
    rev = entry.get("rev") or "main"
    path = urllib.parse.quote(entry["path"], safe="/")
    repo = entry["repo"]
    return f"{base}/{repo}/resolve/{rev}/{path}"


def download_file(entry, dest, endpoint, token, verify_existing=False):
    url = resolve_url(entry, endpoint)
    expected_size = int(entry["size"])
    expected_sha = entry["sha256"].lower()
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = Path(str(dest) + ".part")

    if dest.exists():
        size = dest.stat().st_size
        if size == expected_size:
            if verify_existing:
                got = file_sha256(dest, entry["id"])
                if got == expected_sha:
                    print(f"[skip] {entry['id']}: present + sha256 ok ({dest})")
                    return True
                print(f"[bad ] {entry['id']}: sha256 mismatch at {dest}; re-downloading", flush=True)
                dest.unlink()
            else:
                print(f"[skip] {entry['id']}: present, size ok ({dest})  [use --verify for sha256]")
                return True
        else:
            print(f"[bad ] {entry['id']}: size {size} != {expected_size}; re-downloading", flush=True)
            dest.unlink()

    last_err = None
    for attempt in range(1, 4):
        part = Path(str(dest) + ".part")
        have = part.stat().st_size if part.exists() else 0
        headers = {"User-Agent": UA}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        if have > 0:
            headers["Range"] = f"bytes={have}-"
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=90) as resp:
                status = getattr(resp, "status", 200)
                mode = "wb"
                if have > 0 and status == 206:
                    content_range = resp.headers.get("Content-Range", "")
                    if not content_range.startswith(f"bytes {have}-"):
                        print(f"[warn] {entry['id']}: unexpected Content-Range {content_range!r}; restarting")
                        have = 0
                        mode = "wb"
                    else:
                        mode = "ab"
                        print(f"[resume] {entry['id']}: {human(have)} already downloaded")
                elif have > 0:
                    print(f"[warn] {entry['id']}: server ignored Range (HTTP {status}); restarting from 0")
                    have = 0
                    mode = "wb"
                total = expected_size
                done = have
                t0 = time.time()
                last = t0
                with open(part, mode) as f:
                    while True:
                        chunk = resp.read(4 * 1024 * 1024)
                        if not chunk:
                            break
                        f.write(chunk)
                        done += len(chunk)
                        now = time.time()
                        if now - last >= 1.0 or done >= total:
                            last = now
                            pct = 100.0 * done / total if total else 0.0
                            speed = (done - have) / max(now - t0, 1e-6)
                            filled = int(30 * pct / 100.0)
                            bar = "#" * filled + "-" * (30 - filled)
                            sys.stdout.write(
                                f"\r[{bar}] {pct:5.1f}%  {human(done)} / {human(total)}  {human(speed)}/s   {entry['id']}   "
                            )
                            sys.stdout.flush()
            if part.exists() and part.stat().st_size > 0:
                sys.stdout.write("\n")
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError) as e:
            last_err = e
            sys.stdout.write("\n")
            print(f"[retry {attempt}/3] {entry['id']}: {e}", file=sys.stderr, flush=True)
            if isinstance(e, urllib.error.HTTPError) and e.code in (401, 403, 404):
                # 403/401 might be gated repo needing HF_TOKEN; still show hint
                print(f"       URL: {url}", file=sys.stderr)
                if e.code in (401, 403):
                    print("       hint: this repo may be gated; set HF_TOKEN=... (accept license on Hugging Face first)", file=sys.stderr)
                return False
            time.sleep(2.0 * attempt)
            continue

        if not part.exists():
            print(f"[fail] {entry['id']}: no file written", file=sys.stderr)
            return False
        got_size = part.stat().st_size
        if got_size != expected_size:
            last_err = RuntimeError(f"size mismatch: expected {expected_size}, got {got_size}")
            print(f"[retry {attempt}/3] {entry['id']}: {last_err}", file=sys.stderr, flush=True)
            # keep .part so next attempt can resume if truncated by network
            if got_size > expected_size:
                part.unlink()
            time.sleep(1.0)
            continue
        print(f"  downloaded {entry['id']} ({human(expected_size)}); verifying sha256...", flush=True)
        got_sha = file_sha256(part, entry["id"])
        if got_sha != expected_sha:
            last_err = RuntimeError(f"sha256 mismatch: expected {expected_sha}, got {got_sha}")
            print(f"[retry {attempt}/3] {entry['id']}: {last_err}", file=sys.stderr, flush=True)
            part.unlink()
            continue
        part.replace(dest)
        print(f"[ok  ] {entry['id']} -> {dest}")
        return True

    print(f"[fail] {entry['id']}: {last_err or 'download failed'}", file=sys.stderr)
    return False


def engine_installed(version="v0.6.3+hela3.1"):
    tela_bin = os.environ.get("TELA_BIN")
    candidates = [Path(tela_bin)] if tela_bin else []
    candidates += [TELA_BIN_DEFAULT, Path("/usr/local/bin/tela")]
    for p in candidates:
        if p.exists() and os.access(p, os.X_OK):
            try:
                out = subprocess.run([str(p), "--version"], capture_output=True, text=True, timeout=10).stdout
                if version.lstrip("v") in out:
                    return True, str(p), out.strip()
            except Exception:
                pass
    return False, "", ""


def handle_engine(args, do_install=True, dry_run=False):
    version = load_manifest()["tela"]["version"]
    ok, path, out = engine_installed(version)
    if ok:
        print(f"[engine] Tela {version} already installed at {path}")
        return True
    if dry_run:
        print(f"[engine] would run: bash {HERE / 'scripts/install_tela.sh'} --version {version}")
        return True
    if not do_install:
        print(f"[engine] Tela {version} not found (run scripts/install_tela.sh)")
        return False
    script = HERE / "scripts/install_tela.sh"
    if not script.exists():
        print(f"[engine] install script missing: {script}", file=sys.stderr)
        return False
    print(f"[engine] installing Tela {version} via {script} ...", flush=True)
    rc = subprocess.run(["bash", str(script), "--version", version]).returncode
    return rc == 0


def select_entries(manifest, args, groups):
    entries = manifest["models"]
    if args.id:
        wanted = []
        for item in args.id:
            wanted += [x.strip() for x in item.split(",") if x.strip()]
        by_id = {e["id"]: e for e in entries}
        unknown = [x for x in wanted if x not in by_id]
        if unknown:
            sys.exit(f"unknown --id: {', '.join(unknown)}\nuse --list to see ids")
        selected = [by_id[x] for x in wanted]
        selected_groups = set()
    else:
        selected_groups = set(groups)
        if "all" in selected_groups:
            selected_groups |= {"core", "image", "styles", "optional", "video", "motion"}
        valid = {"all", "engine"} | {g for e in entries for g in e["groups"]}
        unknown = [g for g in selected_groups if g not in valid]
        if unknown:
            sys.exit(f"unknown group(s): {', '.join(unknown)}\nuse --list to see groups")
        m_groups = selected_groups - {"engine", "all"}
        # core already contains image/text/shared items; selecting image alone works because entries carry the image tag
        selected = [e for e in entries if set(e["groups"]) & m_groups]
    return selected, selected_groups


def print_list(manifest, roots, selected_groups, args):
    print(f"Hela3 manifest — Tela {manifest['tela']['version']}")
    print("\nGroups:")
    for g, desc in manifest.get("groups", {}).items():
        print(f"  {g:8s} {desc}")
    print("\nModels:")
    print(f"  {'id':22s} {'size':>10s} {'group':22s} destination   (direct links: docs/models.md)")
    for e in manifest["models"]:
        dest = entry_dest(e, roots)
        st, _, _ = status_of(e, dest) if args.check else ("", 0, "")
        mark = {"present": "✓ ", "missing": "  ", "partial": "… ", "size-mismatch": "! ", "sha-mismatch": "! "}.get(st, "  ")
        print(f"  {mark}{e['id']:22s} {human(e['size']):>10s} {','.join(e['groups']):22s} {dest}")
    ok, path, out = engine_installed(manifest["tela"]["version"])
    print(f"\nEngine: {'✓ ' + path if ok else 'missing (scripts/install_tela.sh)'}")
    print("\nBundled small models (in repo, no download):")
    for b in manifest.get("bundled", []):
        p = HERE / b["path"]
        print(f"  {'✓ ' if p.exists() and p.stat().st_size == b['size'] else '! '}{b['id']:18s} {human(b['size']):>10s} {p.name}")


def markdown(manifest):
    """docs/models.md: every large file with its direct link, for people who download by hand."""
    def gb(n):  # decimal, as Hugging Face shows it
        return f"{n / 1e9:.1f} GB" if n >= 1e9 else f"{n / 1e6:.0f} MB" if n >= 1e6 else f"{n / 1e3:.0f} KB"

    links = {e["id"]: resolve_url(e, "https://huggingface.co") for e in manifest["models"]}
    engine = manifest["tela"]
    out = ["# 模型和组件下载链接", "",
           "由 `python3 download_models.py --markdown > docs/models.md` 从 `manifest.json` 生成，请不要手改。", "",
           "一般不用手动下载：`python3 download_models.py <组名> --yes` 会断点续传、核对校验值，并放到正确的目录。",
           "手动下载时，把文件放到「存放位置」，文件名要和表里一致。`TELA` 指 `~/.tela/models`，`COMFYUI` 指 ComfyUI 的 `models/`。",
           "国内可以把链接里的 `huggingface.co` 换成 `hf-mirror.com`；标 ✓ 的在 ModelScope 也有同一份文件。", "",
           "## 随仓库附带，不用下载", "", "| 文件 | 大小 | 来源 |", "|---|---:|---|"]
    out += [f"| `{b['path']}` | {gb(b['size'])} | [{b['source']}]({b['url']}) |" for b in manifest["bundled"]]
    out += ["", "ComfyUI 工作流、自写节点、预设、服务模板也都在仓库里，见 [comfyui.md](comfyui.md)。", "",
            "## 程序", "", "| 组件 | 大小 | 链接 |", "|---|---:|---|"]
    out += [f"| Tela {engine['version']}（{name}） | {gb(a['size'])} | [{a['asset']}]({a['url']}) |" for name, a in engine["linux_x86_64"].items()]
    llm, comfy = manifest["ollama"], manifest["comfyui"]
    out += [f"| 扩写提示词的语言模型 `{llm['model']}` | {gb(llm['size'])} | [Ollama]({llm['url']})，`ollama pull {llm['model']}` |",
            f"| ComfyUI（只有 ComfyUI 工作流需要） | – | [{comfy['commit'][:10]}]({comfy['repo'].removesuffix('.git')}/tree/{comfy['commit']}) |"]
    out += [f"| ComfyUI 节点 {n['name']} | – | [{n['commit'][:10]}]({n['repo'].removesuffix('.git')}/tree/{n['commit']}) |" for n in comfy["nodes"]]
    shown = set()
    for group in ("best", "upscale", "core", "image", "styles", "motion", "v2", "optional", "comfyui", "scail2", "qwen-image", "lab"):
        members = [e for e in manifest["models"] if group in e["groups"]]
        fresh = [e for e in members if e["id"] not in shown]
        out += ["", f"## {group}", "", manifest["groups"][group] + "。" + (f"共 {gb(sum(e['size'] for e in members))}。")]
        again = [f"`{e['id']}`" for e in members if e["id"] in shown]
        if again:
            out += ["", "前面已经列过：" + "、".join(again) + "。"]
        if fresh:
            out += ["", "| id | 下载 | 大小 | 存放位置 | ModelScope | 许可 |", "|---|---|---:|---|:-:|---|"]
            out += [f"| `{e['id']}` | [{Path(e['path']).name}]({links[e['id']]}) | {gb(e['size'])} | `{e['root'].upper()}/{e['dest']}` | "
                    f"{'[✓](' + resolve_url(e, 'modelscope') + ')' if e.get('modelscope') else ''} | {e['license']} |" for e in fresh]
        shown |= {e["id"] for e in members}
    out += ["", "## 可选模块（Sentinel7/h3）", "", "第三方 LoRA，用 `tela-module list` 查看、`tela-module download <id>` 下载；其中多数是成人向，默认拒绝。清单在 `scripts/extended_modules.json`。"]
    return "\n".join(out) + "\n"


def maybe_confirm(missing_bytes, missing_count, yes):
    if yes or missing_count == 0:
        return True
    if not sys.stdin.isatty():
        print("Refusing to download without --yes in non-interactive mode.", file=sys.stderr)
        return False
    try:
        ans = input(f"Download {missing_count} file(s), total {human(missing_bytes)}? [y/N] ").strip().lower()
    except EOFError:
        return False
    return ans in ("y", "yes")


def main():
    ap = argparse.ArgumentParser(
        description="Hela3 one-click model downloader (Hugging Face / mirror).",
        epilog="Model weights are NOT in git. Use --list to see groups and destinations.",
    )
    ap.add_argument("groups", nargs="*", help="see --list (default: best)")
    ap.add_argument("--group", action="append", default=[], help="same as positional group (repeatable; comma allowed)")
    ap.add_argument("--id", action="append", default=[], help="download only specific model id(s) (repeatable; comma allowed)")
    ap.add_argument("--list", action="store_true", help="list groups / models / destinations and exit")
    ap.add_argument("--markdown", action="store_true", help="print docs/models.md (direct links to every file) and exit")
    ap.add_argument("--check", action="store_true", help="check what is present (with --verify: full sha256) and exit")
    ap.add_argument("--verify", action="store_true", help="verify SHA-256 of existing files too")
    ap.add_argument("--dry-run", action="store_true", help="show plan without downloading")
    ap.add_argument("--yes", "-y", action="store_true", help="do not prompt for confirmation")
    ap.add_argument("--dest-tela", default=None, help="Tela models dir (default: $TELA_MODELS or ~/.tela/models)")
    ap.add_argument("--dest-comfyui", default=None, help="ComfyUI models dir (default: $COMFYUI_MODELS or ~/Documents/Github/ComfyUI/models)")
    ap.add_argument("--hf-endpoint", default=None, help="Hugging Face endpoint, or 'modelscope' for entries marked modelscope in manifest.json (default: $HF_ENDPOINT or https://huggingface.co)")
    ap.add_argument("--token", default=None, help="Hugging Face token (default: $HF_TOKEN; needed for gated repos)")
    ap.add_argument("--no-engine", action="store_true", help="do not install the Tela engine even if 'engine'/'all' selected")
    args = ap.parse_args()

    manifest = load_manifest()
    if args.markdown:
        print(markdown(manifest), end="")
        return 0
    roots = resolve_roots(args)
    endpoint = args.hf_endpoint or os.environ.get("HF_ENDPOINT") or "https://huggingface.co"
    token = args.token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

    groups = list(args.groups)
    for g in args.group:
        groups += [x.strip() for x in g.split(",") if x.strip()]
    if not groups and not args.id:
        groups = ["best"]
    selected, selected_groups = select_entries(manifest, args, groups)
    if endpoint == "modelscope":
        absent = [e["id"] for e in selected if not e.get("modelscope")]
        if absent:
            sys.exit(f"not on ModelScope: {', '.join(absent)}")
        token = None  # a Hugging Face token must not be sent there

    if args.list:
        print_list(manifest, roots, selected_groups, args)
        return 0

    if args.check:
        missing_bytes = 0
        missing = 0
        bad = 0
        for e in selected:
            dest = entry_dest(e, roots)
            st, size, detail = status_of(e, dest, verify=args.verify)
            total = e["size"]
            marker = {"present": "OK  ", "missing": "MISS", "partial": "PART", "size-mismatch": "BAD ", "sha-mismatch": "BAD "}.get(st, st)
            print(f"[{marker}] {e['id']:22s} {human(size):>10s} / {human(total):>10s}  {dest}  {detail}")
            if st != "present":
                missing += 1
                if st in ("size-mismatch", "sha-mismatch"):
                    bad += 1
                    missing_bytes += total
                else:
                    missing_bytes += max(0, total - (size if st == "partial" else 0))
        if "engine" in selected_groups or "all" in selected_groups:
            ok, path, out = engine_installed(manifest["tela"]["version"])
            print(f"[{'OK  ' if ok else 'MISS'}] tela-engine {manifest['tela']['version']}  {path or '(not installed)'}")
            if not ok:
                missing += 1
        print(f"\n{len(selected) - missing} present, {missing} missing/incomplete" + (f", {bad} bad" if bad else "") + f"; {human(missing_bytes)} to download")
        print(f"Tela models: {roots['tela']}\nComfyUI models: {roots['comfyui']}  (endpoint: {endpoint})")
        return 0 if missing == 0 else 1

    # collect statuses & total
    todo = []
    missing_bytes = 0
    present_n = 0
    for e in selected:
        dest = entry_dest(e, roots)
        st, size, detail = status_of(e, dest, verify=args.verify)
        if st == "present":
            print(f"[skip] {e['id']}: {dest} ({human(e['size'])})")
            present_n += 1
        else:
            if st in ("size-mismatch", "sha-mismatch"):
                print(f"[warn] {e['id']}: {st} ({detail})")
            elif st == "partial":
                print(f"[part] {e['id']}: {human(size)} partial in .part")
            todo.append(e)
            missing_bytes += e["size"] - (size if st == "partial" else 0)

    do_engine = ("engine" in selected_groups or "all" in selected_groups) and not args.no_engine
    if do_engine:
        ok, path, _ = engine_installed(manifest["tela"]["version"])
        if ok:
            print(f"[skip] tela-engine {manifest['tela']['version']}: {path}")
        else:
            print(f"[todo] tela-engine {manifest['tela']['version']} (~{human(manifest['tela']['linux_x86_64']['cu128']['size'])})")

    print(f"\nPlan: {present_n} already present, {len(todo)} model file(s) to download"
          + (f", {human(missing_bytes)}" if todo else "")
          + (f"; plus Tela engine" if do_engine and not ok else ""))
    print(f"Tela models: {roots['tela']}")
    print(f"ComfyUI models: {roots['comfyui']}")
    print(f"Source endpoint: {endpoint}")

    if args.dry_run:
        for e in todo:
            print(f"  would download {e['id']:22s} {human(e['size']):>10s} -> {entry_dest(e, roots)}")
            print(f"    {resolve_url(e, endpoint)}")
        if do_engine and not ok:
            print(f"  would install tela-engine via scripts/install_tela.sh")
        return 0

    if todo and not maybe_confirm(missing_bytes, len(todo), args.yes):
        print("Aborted (nothing downloaded).", file=sys.stderr)
        return 130

    failed = []
    for i, e in enumerate(todo, 1):
        print(f"\n[{i}/{len(todo)}] {e['id']} — {e['title']} ({human(e['size'])})", flush=True)
        ok = download_file(e, entry_dest(e, roots), endpoint, token, verify_existing=args.verify)
        if not ok:
            failed.append(e["id"])

    engine_ok = True
    if do_engine:
        engine_ok = handle_engine(args, do_install=True, dry_run=False)

    if failed:
        print(f"\nFailed: {', '.join(failed)}", file=sys.stderr)
        print("Re-run the same command to resume; check network / HF_ENDPOINT / HF_TOKEN.", file=sys.stderr)
        return 1
    if not engine_ok:
        print("\nModel download finished, but Tela engine install failed.", file=sys.stderr)
        return 1
    print("\nDone. Models are ready.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
