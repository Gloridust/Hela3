#!/usr/bin/env python3
"""Build the optional LoRA module catalog for Sentinel7/h3 (MiniMax-H3).

Reads the HuggingFace repo tree, pulls each LoRA's README (cached), extracts
title / tags / trigger words / recommended weight, marks adult entries, and
writes extended_modules.json next to this script.

  python3 ~/tools/tela/sync_modules.py            # use cached READMEs if present
  python3 ~/tools/tela/sync_modules.py --refresh  # re-fetch tree + READMEs
"""
import argparse
import concurrent.futures
import json
import os
import re
import sys
import time
import urllib.request

REPO = "Sentinel7/h3"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "extended_modules.json")
TREE_URL = f"https://huggingface.co/api/models/{REPO}/tree/main?recursive=true"
RESOLVE = f"https://huggingface.co/{REPO}/resolve/main"
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) tela-modules/1.0"}

NSFW_RE = re.compile(
    r"porn|nsfw|nude|naked|sex|boob|breast|\btit|titjob|titfuck|pussy|cock\b|penis|\bdick\b|\bcum\b|cumshot|"
    r"blowjob|deepthroat|facefuck|\boral\b|vaginal|\banal\b|ahegao|hentai|dildo|futa|masturb|orgasm|squirt|"
    r"creampie|\bfacial\b|doggy|cowgirl|missionary|spooning|tentacle|strapon|cameltoe|panties|bikini|"
    r"swimsuit|lingerie|nipple|pokies|flat chested|\bass\b|butt|twerk|bounce|paizuri|footjob|handjob|"
    r"fingering|\bvag\b|gynecology|riding|naughty|sexgod|erotic|lewd|\btied\b|bondage|spank|\bslap\b|"
    r"massage|sagging|kuroinu|dr34m|milk|sperm|jizz|erection|orgy|threesome|lesbian|gay\b|trans\b|"
    r"she.?male|bounce|boob|bbw|milf|twink|incest|rape|slave|petplay|feet|foot|armpit|lewd",
    re.I,
)

# Curated human-readable group + Chinese label for well-known relevant modules.
SAFE_LABELS = {
    "3412620": ("换人 / 换头", "BFS 角色替换 v1.1（Ref2VA，推荐优先试）"),
    "3401556": ("换人 / 换头", "BFS 角色替换 v1.0（Ref2VA r64）"),
    "3352167": ("换人 / 换头", "BFS Face/Head Swap（旧版）"),
    "3228867": ("动作增强", "H3 Motion Booster V2（Ref2VA 版，触发词 dynv2）"),
    "3246346": ("动作增强", "Ref2VA Motion V2（原生 Ref2VA 动作增强）"),
    "3299686": ("动作增强", "H3 Motion Booster Anime（2D 动画动作）"),
    "3270361": ("画风 / 质感", "Bobby's General Purpose H-LoRA（Anime 通用）"),
    "3383271": ("特效 / 其他", "Timefreeze（时间静止特效）"),
    "3264304": ("动作 / 舞蹈", "Zero-Two Dance（舞蹈动作）"),
    "3257629": ("动作 / 舞蹈", "Hip Gyration（转胯舞蹈）"),
    "3264303": ("动作 / 舞蹈", "Hip Sway Dance（摆胯舞蹈）"),
    "3428248": ("动作 / 舞蹈", "Side Splits Start（一字马起始动作，FL2VA）"),
}
# Default-deny: the repo is tagged not-for-all-audiences, so only explicitly
# vetted, non-explicit modules are shown without the NSFW gate.
SAFE_IDS = set(SAFE_LABELS.keys())


def fetch(url, timeout=30, attempts=3):
    last = None
    for i in range(attempts):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(1 + i * 1.5)
    raise last


def extract_meta(md):
    tags = []
    m = re.search(r"^---\s*\n(.*?)\n---", md, re.S)
    if m:
        for line in m.group(1).splitlines():
            if line.startswith("tags:"):
                continue
            s = line.strip()
            if s.startswith("- "):
                tags.append(s[2:].strip().strip('"').strip("'"))
    title = ""
    m = re.search(r"^#\s+(.+)$", md, re.M)
    if m:
        title = m.group(1).strip()
    trigger = ""
    m = re.search(r"\*\*Trigger Words?\*\*\s*:?\s*(.+?)(?:\n\s*\n|\n\*\*|\Z)", md, re.S | re.I)
    if m:
        trigger = re.sub(r"\s+", " ", m.group(1)).strip().strip("*` ")
        if trigger.lower() in ("none", "null", "n/a", "-"):
            trigger = ""
    weight = 0.8
    for pat in (
        r"recommended\s+(?:weight|strength)[^\d]{0,20}(\d(?:\.\d+)?)\s*[–\-~to]+\s*(\d(?:\.\d+)?)",
        r"(?:weight|strength)[^\d\n]{0,18}(\d(?:\.\d+)?)\s*[–\-~to]+\s*(\d(?:\.\d+)?)",
        r"recommended\s+(?:weight|strength)[^\d]{0,20}(\d(?:\.\d+)?)",
        r"start\s+at\s+(\d(?:\.\d+)?)",
    ):
        m = re.search(pat, md, re.I)
        if m:
            nums = [float(x) for x in m.groups() if x is not None]
            if len(nums) == 2 and 0 < nums[0] <= nums[1] <= 2:
                weight = round((nums[0] + nums[1]) / 2, 2)
            elif nums and 0 < nums[0] <= 2:
                weight = nums[0]
            break
    return title, tags, trigger, weight


def slug(s):
    s = re.sub(r"\.safetensors$", "", s)
    s = re.sub(r"[^A-Za-z0-9]+", "-", s).strip("-").lower()
    return s[:64] or "module"


def is_nsfw(title, tags, trigger):
    blob = " ".join([title] + tags + [trigger])
    return bool(NSFW_RE.search(blob))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="re-fetch tree and READMEs (ignore cache)")
    ap.add_argument("--cache", default="/tmp/h3-readmes")
    args = ap.parse_args()
    tree_cache = "/tmp/h3-tree.json"
    if args.refresh or not os.path.exists(tree_cache):
        print("fetching tree ...", flush=True)
        raw = fetch(TREE_URL, timeout=60)
        open(tree_cache, "wb").write(raw)
    tree = json.load(open(tree_cache))
    files = [x for x in tree if x.get("type") == "file" and x["path"].endswith(".safetensors")]
    os.makedirs(args.cache, exist_ok=True)

    def get_readme(x):
        d = os.path.dirname(x["path"])
        key = x["path"].replace("/", "__") + ".md"
        cache_file = os.path.join(args.cache, key)
        if os.path.exists(cache_file) and not args.refresh:
            return open(cache_file, "r", encoding="utf-8", errors="replace").read()
        try:
            data = fetch(f"{RESOLVE}/{d}/README.md", timeout=25).decode("utf-8", "replace")
            open(cache_file, "w", encoding="utf-8").write(data)
            return data
        except Exception as e:  # noqa: BLE001
            print(f"warn: README failed for {d}: {e}", file=sys.stderr)
            return ""

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        readmes = list(ex.map(get_readme, files))

    items = []
    seen_ids = {}
    for x, md in zip(files, readmes):
        parts = x["path"].split("/")
        hf_id = parts[0] if len(parts) > 1 else ""
        fname = parts[-1]
        title, tags, trigger, weight = extract_meta(md)
        ver_id = parts[1] if len(parts) > 2 and parts[1].isdigit() else ""
        nsfw = ver_id not in SAFE_IDS
        friendly = (SAFE_LABELS.get(ver_id) or ("", ""))[1]
        cat = (SAFE_LABELS.get(ver_id) or ("", ""))[0]
        if not cat:
            t = (title + " " + " ".join(tags) + " " + fname).lower()
            if any(k in t for k in ("face swap", "head swap", "character swap", "swap subject")):
                cat = "换人 / 换头"
            elif any(k in t for k in ("dance", "pose", "motion", "twerk", "cowgirl", "doggy", "missionary")):
                cat = "动作 / 舞蹈"
            elif any(k in t for k in ("style", "realism", "aesthetic", "amateur", "pov")):
                cat = "画风 / 质感"
            else:
                cat = "其他" if not nsfw else "成人向"
        if nsfw:
            cat = "成人向"
        # stable id: model numeric id, fallback slug
        mid = ver_id or slug(fname)
        base = mid
        n = 2
        while mid in seen_ids:
            mid = f"{base}-{n}"
            n += 1
        seen_ids[mid] = True
        auto_trigger = bool(trigger and len(trigger) <= 40 and re.fullmatch(r"[A-Za-z0-9_\- .,]+", trigger))
        items.append({
            "id": mid,
            "name": fname,
            "title": title or friendly or fname,
            "label": friendly or title or fname,
            "category": cat,
            "nsfw": bool(nsfw),
            "tags": tags,
            "trigger": trigger,
            "auto_trigger": auto_trigger,
            "weight": weight,
            "size": int(x["size"]),
            "path": x["path"],
            "url": f"{RESOLVE}/{x['path']}",
            "slug": slug(fname),
        })
    items.sort(key=lambda i: (i["nsfw"], i["category"], i["label"]))
    meta = {
        "repo": REPO,
        "source": f"https://huggingface.co/{REPO}",
        "note": "Optional third-party LoRAs. Not bundled; downloaded on demand into ~/.tela/models/loras/sentinel7/.",
        "total_bytes": sum(i["size"] for i in items),
        "count": len(items),
        "modules": items,
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    safe = [i for i in items if not i["nsfw"]]
    print(f"wrote {OUT}: {len(items)} modules, {meta['total_bytes']/1e9:.2f} GB total, {len(safe)} non-NSFW")
    for i in safe:
        print(f"  {i['id']:>8}  {i['size']/1e6:7.1f} MB  [{i['category']}] {i['label']}  weight={i['weight']} trigger={i['trigger'][:45]!r}")


if __name__ == "__main__":
    main()
