#!/usr/bin/env python3
"""Optional LoRA modules for Tela MiniMax-H3 (catalog from Sentinel7/h3 on HuggingFace).

Modules are NOT bundled. The catalog (extended_modules.json) lists name, size,
category, tags, trigger words and a recommended weight. Files are downloaded on
demand into ~/.tela/models/loras/sentinel7/ and passed to `tela render --lora`
as absolute paths.

CLI: ~/.local/bin/tela-module list|info|download|remove|path ...
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CATALOG = HERE / "extended_modules.json"
MODELS = Path(os.environ.get("TELA_MODELS", os.path.expanduser("~/.tela/models"))).expanduser()
CACHE = Path(os.environ.get("TELA_MODULE_DIR", os.path.expanduser("~/.tela/models/loras/sentinel7"))).expanduser()
UA = "Mozilla/5.0 (X11; Linux x86_64) tela-modules/1.0"


def load_catalog():
    if not CATALOG.exists():
        raise RuntimeError(f"catalog missing: {CATALOG} (run sync_modules.py)")
    return json.loads(CATALOG.read_text(encoding="utf-8"))


def modules():
    return load_catalog().get("modules", [])


def human_size(n):
    n = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if abs(n) < 1024 or unit == "GB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1024.0
    return f"{n:.1f} GB"


def local_path(mod):
    return CACHE / f"{mod['id']}__{mod['slug']}.safetensors"


def part_path(mod):
    return Path(str(local_path(mod)) + ".part")


def downloaded_size(mod):
    p = local_path(mod)
    try:
        return p.stat().st_size
    except OSError:
        p = part_path(mod)
        try:
            return int(p.stat().st_size) if p.exists() else -1
        except OSError:
            return -1


def is_downloaded(mod):
    p = local_path(mod)
    try:
        return p.exists() and p.stat().st_size == int(mod["size"])
    except OSError:
        return False


def download_progress(mod):
    """Return (bytes, is_partial) or (-1, False) if nothing local."""
    p = local_path(mod)
    if p.exists():
        return p.stat().st_size, False
    pp = part_path(mod)
    if pp.exists():
        return pp.stat().st_size, True
    return -1, False


def find_module(query):
    q = str(query).strip()
    if not q:
        raise KeyError("empty module id")
    mods = modules()
    # exact id / filename / path / slug
    for m in mods:
        if q == str(m["id"]) or q == m["name"] or q == m["path"] or q == m.get("slug"):
            return m
    if q.endswith(".safetensors") and "/" in q:
        for m in mods:
            if m["path"] == q:
                return m
    ql = q.lower()
    hits = [m for m in mods if ql in m["label"].lower() or ql in m["title"].lower()
            or ql in m["name"].lower() or ql in m.get("slug", "").lower()]
    if len(hits) == 1:
        return hits[0]
    if not hits:
        raise KeyError(f"module not found: {q}")
    ids = ", ".join(f"{m['id']} ({m['label']})" for m in hits[:8])
    raise KeyError(f"module '{q}' is ambiguous: {ids}")


def check_disk(mod, margin=1024 ** 3):
    CACHE.mkdir(parents=True, exist_ok=True)
    dest = local_path(mod)
    have = 0
    if dest.exists():
        have = dest.stat().st_size
    elif part_path(mod).exists():
        have = part_path(mod).stat().st_size
    need = max(0, int(mod["size"]) - have) + margin
    free = shutil.disk_usage(CACHE).free
    if free < need:
        raise RuntimeError(
            f"磁盘空间不足：需要约 {human_size(need)}（含 1 GB 余量），当前可用 {human_size(free)}"
        )


def download(mod, progress_cb=None, quiet=False):
    """Download one module with curl (resumable). Returns local path."""
    dest = local_path(mod)
    if is_downloaded(mod):
        return dest
    check_disk(mod)
    CACHE.mkdir(parents=True, exist_ok=True)
    part = part_path(mod)
    expected = int(mod["size"])
    # Drop stale oversized/empty partial files
    if part.exists() and part.stat().st_size > expected:
        part.unlink()
    url = mod["url"]
    cmd = ["curl", "-fL", "--retry", "5", "--retry-delay", "2", "--connect-timeout", "20",
           "-C", "-", "-A", UA, "-o", str(part), url]
    if not quiet:
        print(f"[module] downloading {mod['id']} {mod['label']} ({human_size(expected)}) -> {dest.name}", flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    last_report = 0.0
    while proc.poll() is None:
        sz = part.stat().st_size if part.exists() else 0
        now = time.time()
        if progress_cb:
            progress_cb(sz, expected)
        elif not quiet and now - last_report > 2.0:
            last_report = now
            pct = min(99, int(sz * 100 / max(1, expected)))
            print(f"[module] {mod['id']} {pct}%  {human_size(sz)} / {human_size(expected)}", flush=True)
        time.sleep(0.5)
    rc = proc.returncode
    err = proc.stderr.read() if proc.stderr else ""
    if progress_cb:
        sz = part.stat().st_size if part.exists() else 0
        progress_cb(sz, expected)
    if rc != 0:
        detail = (err or "").strip().splitlines()[-1:] or ["curl failed"]
        raise RuntimeError(f"download failed for {mod['id']} (curl rc={rc}): {detail[0]}")
    if not part.exists():
        raise RuntimeError(f"download finished but file missing: {part}")
    got = part.stat().st_size
    if got != expected:
        raise RuntimeError(f"size mismatch for {mod['id']}: got {got}, expected {expected}")
    part.replace(dest)
    if not quiet:
        print(f"[module] ready: {dest}", flush=True)
    return dest


def ensure(mod, progress_cb=None, quiet=False):
    return download(mod, progress_cb=progress_cb, quiet=quiet)


def remove(mod):
    removed = []
    for p in (local_path(mod), part_path(mod)):
        if p.exists():
            p.unlink()
            removed.append(p.name)
    return removed


def resolve_spec(spec, allow_nsfw=False, quiet=False, dry_run=False):
    """Parse ID[:WEIGHT[:SCOPE]] into (mod, weight, scope, path_or_none)."""
    parts = str(spec).split(":")
    ident = parts[0]
    mod = find_module(ident)
    weight = mod.get("weight", 0.8)
    scope = "branch"
    if len(parts) >= 2 and parts[1] != "":
        try:
            weight = float(parts[1])
        except ValueError:
            raise ValueError(f"invalid module weight in '{spec}'")
    if len(parts) >= 3 and parts[2]:
        if parts[2] not in ("branch", "fold", "ref"):
            raise ValueError(f"invalid scope '{parts[2]}' (branch|fold|ref)")
        scope = parts[2]
    if mod.get("nsfw") and not allow_nsfw:
        raise PermissionError(
            f"module {mod['id']} ({mod['label']}) is marked adult; pass --allow-nsfw to confirm"
        )
    path = None
    if is_downloaded(mod):
        path = local_path(mod)
    elif not dry_run:
        path = download(mod, quiet=quiet)
    return mod, float(weight), scope, path


# ---------------------------------------------------------------- CLI

def cmd_list(args):
    mods = modules()
    if args.downloaded:
        mods = [m for m in mods if is_downloaded(m)]
    if args.search:
        q = args.search.lower()
        mods = [m for m in mods if q in (m["label"] + " " + m["name"] + " " + " ".join(m.get("tags", []))).lower()]
    if args.nsfw:
        mods = [m for m in mods if m.get("nsfw")]
    elif not args.all and not args.downloaded and not args.search:
        mods = [m for m in mods if not m.get("nsfw")]
    if args.json:
        out = []
        for m in mods:
            x = dict(m)
            x["downloaded"] = is_downloaded(m)
            x["local_path"] = str(local_path(m))
            out.append(x)
        print(json.dumps(out, ensure_ascii=False, indent=1))
        return
    if not mods:
        print("no modules matched")
        return
    for m in mods:
        mark = "✓" if is_downloaded(m) else " "
        part_sz = 0 if is_downloaded(m) else downloaded_size(m)
        dl = f" ({int(part_sz*100/m['size'])}% partial)" if part_sz and part_sz > 0 else ""
        tag = " [NSFW]" if m.get("nsfw") else ""
        trig = m.get("trigger") or ""
        if len(trig) > 60:
            trig = trig[:57] + "…"
        print(f"{mark} {str(m['id']):>8}  {human_size(m['size']):>8}{dl}  [{m['category']}]{tag} {m['label']}")
        if args.verbose:
            print(f"      file={m['name']}  weight={m.get('weight')}  trigger={trig!r}")
    safe_n = sum(1 for m in modules() if not m.get("nsfw"))
    nsfw_n = len(modules()) - safe_n
    if not args.all and not args.nsfw and not args.downloaded and not args.search:
        print(f"\n(safe modules: {safe_n}; {nsfw_n} adult modules hidden — use --all, --nsfw or --search; see `tela-module info <id>`)")
    elif args.all or args.nsfw:
        print(f"\n({len(mods)} shown; all files total {human_size(load_catalog().get('total_bytes', 0))})")


def cmd_info(args):
    m = find_module(args.id)
    print(f"id:          {m['id']}")
    print(f"label:       {m['label']}")
    print(f"title:       {m['title']}")
    print(f"file:        {m['name']}")
    print(f"path:        {m['path']}")
    print(f"size:        {human_size(m['size'])} ({m['size']} bytes)")
    print(f"category:    {m['category']}" + ("  [NSFW]" if m.get("nsfw") else ""))
    print(f"weight:      {m.get('weight')}")
    print(f"trigger:     {m.get('trigger') or '(none)'}  (auto={m.get('auto_trigger')})")
    print(f"tags:        {', '.join(m.get('tags', []))}")
    print(f"downloaded:  {is_downloaded(m)}  {local_path(m)}")
    print(f"url:         {m['url']}")


def cmd_download(args):
    mods = []
    for ident in args.ids:
        mods.append(find_module(ident))
    if args.all_safe:
        mods += [m for m in modules() if not m.get("nsfw") and not is_downloaded(m)]
    seen = set()
    for m in mods:
        if m["id"] in seen:
            continue
        seen.add(m["id"])
        if m.get("nsfw") and not args.nsfw_ack:
            print(f"skip {m['id']} ({m['label']}): adult module, pass --nsfw to confirm", file=sys.stderr)
            continue
        if is_downloaded(m):
            print(f"[ok] {m['id']} already downloaded: {local_path(m)}")
            continue
        try:
            download(m, quiet=args.quiet)
        except Exception as e:  # noqa: BLE001
            print(f"[error] {m['id']}: {e}", file=sys.stderr)
            return 1
    return 0


def cmd_remove(args):
    for ident in args.ids:
        m = find_module(ident)
        removed = remove(m)
        print(f"{m['id']}: removed {', '.join(removed) if removed else '(nothing)'}")


def cmd_path(args):
    m = find_module(args.id)
    if not is_downloaded(m) and not args.no_download:
        if m.get("nsfw") and not args.allow_nsfw:
            print("adult module: pass --allow-nsfw to download", file=sys.stderr)
            return 2
        download(m)
    print(local_path(m))
    return 0


def main():
    ap = argparse.ArgumentParser(description="Optional LoRA modules for Tela MiniMax-H3 (Sentinel7/h3 on HuggingFace)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("list", help="list catalog")
    p.add_argument("--all", action="store_true", help="include adult modules")
    p.add_argument("--nsfw", action="store_true", help="only adult modules")
    p.add_argument("--downloaded", action="store_true", help="only downloaded modules")
    p.add_argument("--search", "-s", help="substring filter")
    p.add_argument("--json", action="store_true")
    p.add_argument("--verbose", "-v", action="store_true")
    p.set_defaults(func=cmd_list)

    p = sub.add_parser("info", help="show module details")
    p.add_argument("id")
    p.set_defaults(func=cmd_info)

    p = sub.add_parser("download", help="download module(s) on demand")
    p.add_argument("ids", nargs="*")
    p.add_argument("--all-safe", action="store_true", help="download all 12 vetted non-adult modules")
    p.add_argument("--nsfw", dest="nsfw_ack", action="store_true", help="confirm adult module download")
    p.add_argument("--quiet", "-q", action="store_true")
    p.set_defaults(func=cmd_download)

    p = sub.add_parser("remove", help="delete downloaded module file(s)")
    p.add_argument("ids", nargs="+")
    p.set_defaults(func=cmd_remove)

    p = sub.add_parser("path", help="print (and download) local path")
    p.add_argument("id")
    p.add_argument("--no-download", action="store_true")
    p.add_argument("--allow-nsfw", action="store_true")
    p.set_defaults(func=cmd_path)

    args = ap.parse_args()
    try:
        rc = args.func(args)
        sys.exit(rc or 0)
    except Exception as e:  # noqa: BLE001
        print(f"error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
