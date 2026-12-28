#!/usr/bin/env python3
"""Run the same material through several tela-motion setups and lay the results side by side.

  ab_compare.py motion --photo person.png --video dance.mp4 --frames 124 --out DIR
  ab_compare.py swap   --photo person.png --video dance.mp4 --details "young woman, ..." --out DIR
  ab_compare.py refine --photo person.png --stage1 DIR/swap/base.mp4 --out DIR
  ab_compare.py motion ... --only pose,ref          # a subset
  ab_compare.py motion ... --list                   # print the commands, run nothing

Finished variants are skipped on a rerun (delete the mp4 to redo one). A failed variant is recorded and
does not stop the others. Writes results.json, results.md and compare.mp4 (labelled, side by side).
Render time and peak VRAM cover the whole process, including loading the weights.
"""
import argparse
import json
import os
import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
MOTION = [sys.executable, str(HERE / "tela_motion.py")]

SINGULARITY = "Minimax-h3_Singularity_ref2va_v3_pruned_int8.safetensors"

# name -> (label on the video, extra tela-motion arguments)
SUITES = {
    "motion": {
        "standard": ("default + 2x", ["--look", "real", "--upscale", "relayvsr"]),
        "fast": ("0.50 MP + 2x", ["--look", "real", "--upscale", "relayvsr", "--size", "0.50mp"]),
        "pose": ("now: skeleton + ControlNet", ["--motion-engine", "pose", "--look", "real"]),
        "pose-facefix": ("now + face fix", ["--motion-engine", "pose", "--look", "real", "--face-fix"]),
        "ref": ("ref: no skeleton", ["--motion-engine", "ref"]),
        "ref-v2": ("ref + Motion Transfer v2.0", ["--motion-engine", "ref-v2", "--lora-mode", "fold"]),
        "ref-v2-plain": ("Motion Transfer v2.0, clip background greyed", ["--motion-engine", "ref-v2", "--plain-motion"]),
        "ref-look": ("ref + realism LoRA", ["--motion-engine", "ref", "--look", "real"]),
        "ref-fold": ("ref, LoRAs folded", ["--motion-engine", "ref", "--lora-mode", "fold"]),
        "ref-pin": ("ref + first frame", ["--motion-engine", "ref", "--pin-first-frame"]),
        "ref-codec": ("ref + CodecOPSD", ["--motion-engine", "ref", "--codec-prune"]),
        "ref-sing": ("ref + Singularity V3", ["--motion-engine", "ref", "--base-model", SINGULARITY]),
        "lora": ("Motion Transfer LoRA", ["--motion-engine", "lora"]),
    },
    "swap": {
        "standard": ("default + 2x", ["--look", "real", "--upscale", "relayvsr"]),
        "fast": ("0.50 MP + 2x", ["--look", "real", "--upscale", "relayvsr", "--size", "0.50mp"]),
        "base": ("now: look in pass 1", ["--swap-engine", "ref2va", "--look", "real"]),
        "natural": ("no look LoRA", ["--swap-engine", "ref2va", "--look", "natural"]),
        "codec": ("no look + CodecOPSD", ["--swap-engine", "ref2va", "--look", "natural", "--codec-prune"]),
        "bfs": ("BFS v1.1 guide latents", ["--swap-engine", "bfs"]),
        "viggle": ("Viggle + swap LoRA", ["--swap-engine", "viggle"]),
        "figure": ("grey figure + repaint", ["--swap-engine", "figure"]),
        "refmod2": ("no look + identity x2", ["--swap-engine", "ref2va", "--look", "natural", "--identity-copies", "2"]),
        "base-cut": ("look in pass 1, photo cut out", ["--swap-engine", "ref2va", "--look", "real", "--photo-cutout"]),
        "natural-cut": ("no look, photo cut out", ["--swap-engine", "ref2va", "--look", "natural", "--photo-cutout"]),
        "bfs-cut": ("BFS, photo cut out", ["--swap-engine", "bfs", "--photo-cutout"]),
        "mt2": ("Motion Transfer v2.0, photo cut out", ["--swap-engine", "mt2", "--photo-cutout", "--lora-mode", "fold"]),
        "bfs-look": ("BFS cut out + realism LoRA", ["--swap-engine", "bfs", "--photo-cutout", "--look", "real"]),
        "bfs-fold": ("BFS cut out, LoRAs folded", ["--swap-engine", "bfs", "--photo-cutout", "--lora-mode", "fold"]),
        "viggle-cut": ("Viggle, photo cut out", ["--swap-engine", "viggle", "--photo-cutout"]),
        "figure-cut": ("grey figure, photo cut out", ["--swap-engine", "figure", "--photo-cutout"]),
        "sing": ("Singularity V3, no look", ["--swap-engine", "ref2va", "--look", "natural", "--base-model", SINGULARITY]),
        "viggle-only": ("Viggle alone", ["--swap-engine", "viggle", "--character-swap", "0"]),
    },
    "face": {
        "standard": ("default + 2x", ["--look", "real", "--upscale", "relayvsr"]),
        "repaint": ("repaint 0.8", ["--face-engine", "repaint"]),
        "repaint-1": ("repaint 1.0", ["--face-engine", "repaint", "--face-denoise", "1.0"]),
        "lora": ("FaceSwap LoRA", ["--face-engine", "lora"]),
        "lora-mask": ("FaceSwap LoRA, masked", ["--face-engine", "lora-mask"]),
        "head": ("Head Swap LoRA", ["--face-engine", "head"]),
        "keep": ("Head Swap, original hair first", ["--face-engine", "head-keep"]),
        "keep2": ("Head Swap, original hair first + photo", ["--face-engine", "head-keep2"]),
        "guide": ("Head Swap, face-only prompt", ["--face-engine", "face-guide"]),
        "guide-nohair": ("Head Swap, face-only prompt, photo hair hidden", ["--face-engine", "face-guide", "--face-only-photo"]),
        "head-mask": ("Head Swap LoRA, masked", ["--face-engine", "head-mask"]),
        "head-mask-nohair": ("Head Swap, masked, photo hair hidden", ["--face-engine", "head-mask", "--face-only-photo"]),
        "head-nohair": ("Head Swap, photo hair hidden", ["--face-engine", "head", "--face-only-photo"]),
    },
    # Speed settings, all on the BFS swap.
    "speed": {
        "now": ("as is", []),
        "fold": ("LoRAs folded", ["--lora-mode", "fold"]),
        "fold-k15": ("folded, Spark 15%", ["--lora-mode", "fold", "--tela-arg=--spark-topk", "--tela-arg=0.15"]),
        "fold-k10": ("folded, Spark 10%", ["--lora-mode", "fold", "--tela-arg=--spark-topk", "--tela-arg=0.10"]),
        "fold-w1": ("folded, 1 dense step", ["--lora-mode", "fold", "--tela-arg=--spark-warmup", "--tela-arg=0.1"]),
        "fold-w1-k15": ("folded, 1 dense step, Spark 15%", ["--lora-mode", "fold", "--tela-arg=--spark-warmup", "--tela-arg=0.1",
                                                            "--tela-arg=--spark-topk", "--tela-arg=0.15"]),
        "fold-small": ("folded, 0.50 MP", ["--lora-mode", "fold", "--size", "0.50mp"]),
        "fold-8step": ("folded, Pika 8 steps", ["--lora-mode", "fold", "--preset", "pika8"]),
    },
    # Ways to enlarge the same clip (--stage1).
    "upscale": {
        "relayvsr": ("RelayVSR x2", ["--mode", "upscale", "--upscale", "relayvsr"]),
        "seedvr2": ("SeedVR2 3B x2", ["--mode", "upscale", "--upscale", "seedvr2"]),
        "refvsr": ("TaoMate-RefVSR x2", ["--mode", "upscale", "--upscale", "refvsr"]),
        "redraw": ("second pass 1.5 MP", ["--mode", "swap", "--two-pass", "--refine-denoise", "0.22", "--lora-mode", "fold"]),
        "redraw-relay": ("0.92 MP redraw + RelayVSR", ["--mode", "swap", "--two-pass", "--refine-denoise", "0.22",
                                                       "--refine-size", "0.92mp", "--lora-mode", "fold", "--upscale", "relayvsr"]),
    },
    # Every variant refines the same stage-1 clip, so only the refine settings differ.
    "refine": {
        "d28": ("now: denoise 0.28", ["--refine-denoise", "0.28"]),
        "d22": ("denoise 0.22", ["--refine-denoise", "0.22"]),
        "d22-real": ("0.22 + realism 0.35", ["--refine-denoise", "0.22", "--look", "real", "--look-stage", "refine"]),
        "refvsr": ("TaoMate-RefVSR x2", ["--refine-mode", "refvsr"]),
        "d18-real": ("0.18 + realism 0.35", ["--refine-denoise", "0.18", "--look", "real", "--look-stage", "refine"]),
    },
}
# Mode switches every variant of a suite shares.
SUITE_ARGS = {"motion": ["--mode", "motion"], "swap": ["--mode", "swap"], "face": ["--mode", "face"], "refine": ["--mode", "swap", "--two-pass"],
              "speed": ["--mode", "swap", "--swap-engine", "bfs", "--photo-cutout"], "upscale": []}


class VramPeak:
    """Sample total GPU memory use while a variant runs."""

    def __init__(self):
        self.peak = 0
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.loop, daemon=True)

    def loop(self):
        while not self.stop.wait(0.5):
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=5).stdout
                self.peak = max(self.peak, int(out.split()[0]))
            except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
                pass

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()


def probe(path):
    raw = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
                          "stream=width,height,nb_read_packets", "-of", "csv=p=0", str(path)],
                         capture_output=True, text=True, check=True).stdout.strip().split(",")
    audio = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index",
                            "-of", "csv=p=0", str(path)], capture_output=True, text=True).stdout.strip()
    return {"w": int(raw[0]), "h": int(raw[1]), "frames": int(raw[2]), "audio": bool(audio)}


def find_font():
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if os.path.exists(p):
            return p
    out = subprocess.run(["fc-match", "-f", "%{file}", "sans"], capture_output=True, text=True).stdout.strip() \
        if any(os.access(os.path.join(d, "fc-match"), os.X_OK) for d in os.environ.get("PATH", "").split(os.pathsep)) else ""
    return out or None


def compare(clips, out, height):
    """clips: [(label, path)]. Two rows once there are more than four, audio from the first clip that has it."""
    font = find_font()
    inputs, parts = [], []
    cols = len(clips) if len(clips) <= 4 else (len(clips) + 1) // 2
    cell_w = max(round(probe(p)["w"] / probe(p)["h"] * height / 2) * 2 for _, p in clips)
    for i, (label, path) in enumerate(clips):
        inputs += ["-i", str(path)]
        chain = (f"[{i}:v]fps=24,scale={cell_w}:{height}:force_original_aspect_ratio=decrease,"
                 f"pad={cell_w}:{height}:(ow-iw)/2:(oh-ih)/2,setsar=1")
        if font:
            text = label.replace("\\", "").replace("'", "").replace(":", "\\:").replace("%", "")
            chain += (f",drawtext=fontfile={font}:text='{text}':x=8:y=8:fontsize={max(14, height // 34)}:"
                      "fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=5")
        parts.append(chain + f"[v{i}]")
    if len(clips) == 1:
        parts.append("[v0]null[out]")
    else:
        layout = "|".join(f"{(i % cols) * cell_w}_{(i // cols) * height}" for i in range(len(clips)))
        parts.append("".join(f"[v{i}]" for i in range(len(clips))) +
                     f"xstack=inputs={len(clips)}:layout={layout}:fill=black:shortest=1[out]")
    audio = next((i for i, (_, p) in enumerate(clips) if probe(p)["audio"]), None)
    cmd = ["ffmpeg", "-v", "error", "-y"] + inputs + ["-filter_complex", ";".join(parts), "-map", "[out]"]
    if audio is not None:
        cmd += ["-map", f"{audio}:a", "-c:a", "aac", "-shortest"]
    cmd += ["-c:v", "libx264", "-crf", "17", "-preset", "medium", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)]
    return subprocess.run(cmd).returncode


def write_report(folder, suite, results, setup):
    (folder / "results.json").write_text(json.dumps({"suite": suite, "setup": setup, "results": results},
                                                    ensure_ascii=False, indent=1), encoding="utf-8")
    lines = [f"# {suite}", "", "| 方案 | 说明 | 耗时 | 峰值显存 | 输出 | 结果 |", "|---|---|---:|---:|---|---|"]
    for name, r in results.items():
        size = f"{r['w']}×{r['h']} / {r['frames']} 帧" + ("" if r.get("audio") else "，无声音") if r.get("ok") else "-"
        lines.append(f"| {name} | {r['label']} | {r['seconds']:.0f} 秒 | {r['peak_mib'] / 1024:.1f} GiB | {size} | "
                     f"{'成功' if r.get('ok') else '失败，见 ' + name + '.log'} |")
    (folder / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("suite", choices=list(SUITES))
    ap.add_argument("--photo", required=True)
    ap.add_argument("--video", help="motion / source video (motion, swap)")
    ap.add_argument("--stage1", help="refine: the clip every variant refines")
    ap.add_argument("--scene-photo", help="motion: separate scene picture for the ref and lora variants")
    ap.add_argument("--pose-video", help="motion: skeleton video for the pose variants, so ComfyUI need not run")
    ap.add_argument("--details", help="description of the person in --photo")
    ap.add_argument("--hint", help="swap: which character to replace")
    ap.add_argument("--frames", type=int, default=124)
    ap.add_argument("--size", default="0.70mp", help="same output size for every variant (refine: 1.5mp unless given)")
    ap.add_argument("--seed", type=int, default=1489)
    ap.add_argument("--only", help="comma separated variant names")
    ap.add_argument("--out", required=True, help="results go to <out>/<suite>/")
    ap.add_argument("--height", type=int, default=720, help="cell height of the comparison video")
    ap.add_argument("--list", action="store_true", help="print the commands without running anything")
    args = ap.parse_args()

    variants = SUITES[args.suite]
    names = [x.strip() for x in args.only.split(",")] if args.only else list(variants)
    unknown = [n for n in names if n not in variants]
    if unknown:
        ap.error(f"unknown variant {', '.join(unknown)} (choose from {', '.join(variants)})")
    source = args.stage1 if args.suite in ("refine", "upscale") else args.video
    if not source:
        ap.error("--stage1 is required" if args.suite in ("refine", "upscale") else "--video is required")

    folder = Path(args.out).expanduser().resolve() / args.suite
    folder.mkdir(parents=True, exist_ok=True)
    results = {}
    if (folder / "results.json").exists():
        results = json.loads((folder / "results.json").read_text(encoding="utf-8")).get("results", {})

    for name in names:
        label, extra = variants[name]
        out = folder / f"{name}.mp4"
        cmd = MOTION + SUITE_ARGS[args.suite] + ["--photo", args.photo, "--seed", str(args.seed), "--out", str(out)]
        if args.suite == "upscale" and "upscale" in extra:
            cmd += ["--video", args.stage1]
        elif args.suite in ("refine", "upscale"):
            cmd += ["--stage1-video", args.stage1]
            if args.size != "0.70mp":
                cmd += ["--refine-size", args.size]
        else:
            cmd += ["--video", args.video, "--frames", str(args.frames)]
            if args.suite != "face":
                cmd += ["--size", args.size]
        # A variant differs from the others only by what it lists, so switch the tool's own finish defaults off.
        cmd += [x for flag, off in (("--look", "natural"), ("--upscale", "none")) if flag not in extra for x in (flag, off)]
        cmd += extra
        alt = ("--motion-engine" in extra or "--swap-engine" in extra) and not {"pose", "ref2va"} & set(extra)
        if args.scene_photo and "--motion-engine" in extra and "pose" not in extra:
            cmd += ["--scene-photo", args.scene_photo]
        if args.pose_video and name.startswith("pose"):
            cmd += ["--pose-video", args.pose_video]
        if args.details and (alt or args.suite in ("face", "speed")):
            cmd += ["--subject-details", args.details]
        if args.hint and args.suite not in ("motion", "face"):
            cmd += ["--hint", args.hint]
        if args.list:
            print(f"# {name}: {label}\n{shlex.join(cmd)}")
            continue
        if out.exists() and results.get(name, {}).get("ok"):
            print(f"[ab] {name}: already done, skipped", flush=True)
            continue
        print(f"[ab] {name}: {label}", flush=True)
        out.unlink(missing_ok=True)
        started = time.time()
        with VramPeak() as vram, open(folder / f"{name}.log", "w", encoding="utf-8") as log:
            rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
        r = {"label": label, "seconds": round(time.time() - started, 1), "peak_mib": vram.peak,
             "rc": rc, "ok": rc == 0 and out.exists(), "cmd": cmd}
        if r["ok"]:
            r.update(probe(out))
        results[name] = r
        write_report(folder, args.suite, results, {k: v for k, v in vars(args).items() if k != "list"})
        print(f"[ab] {name}: {'ok' if r['ok'] else 'FAILED'} {r['seconds']:.0f}s peak {vram.peak} MiB", flush=True)
    if args.list:
        return

    clips = [("source", source)] + [(results[n]["label"], folder / f"{n}.mp4") for n in variants
                                    if results.get(n, {}).get("ok") and (folder / f"{n}.mp4").exists()]
    if len(clips) > 1:
        if compare(clips, folder / "compare.mp4", args.height) != 0:
            sys.exit("comparison video failed")
        print(f"[ab] {folder / 'compare.mp4'}")
    print((folder / "results.md").read_text(encoding="utf-8") if (folder / "results.md").exists() else "")
    if any(not results.get(n, {}).get("ok") for n in names):
        sys.exit(1)


if __name__ == "__main__":
    main()
