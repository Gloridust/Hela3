"""python3 -m unittest discover -s tests   (no GPU, no network, no third-party packages)"""
import importlib
import json
import os
import subprocess
import sys
import tempfile
import types
import time
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO / "scripts"), str(REPO / "autodl/remote")]
PROFILE_KEYS = ("HELA3_VRAM_BUDGET", "HELA3_RAM_BUDGET", "HELA3_VIDEO_DIT", "HELA3_MOTION_MAX_FRAMES", "HELA3_DEFAULT_SIZE", "HELA3_SERVE")


def load(name, **env):
    """Import a script as if on an RTX 3060 without models, unless the test says otherwise."""
    clean = {k: v for k, v in os.environ.items() if k not in PROFILE_KEYS}
    with mock.patch.dict(os.environ, {**clean, "TELA_MODELS": "/nonexistent", "HELA3_RAM_BUDGET": "16gb", **env}, clear=True):
        hw = importlib.import_module("hw_profile")
        with mock.patch.object(hw, "gpu", lambda: card(12, True)), mock.patch.object(hw, "host_ram_gib", lambda: 30.6875):
            sys.modules.pop(name, None)
            return importlib.import_module(name)


def card(total, desktop=False):
    return {"name": "test", "total": total, "desktop": desktop}


class MotionProfile(unittest.TestCase):
    def test_defaults_are_the_3060_values(self):
        m = load("tela_motion", HELA3_VIDEO_DIT="int4")
        self.assertEqual((m.DEFAULT_VRAM_BUDGET, m.CKPT_VIDEO, m.QUANT_VIDEO, m.MOTION_MAX_FRAMES),
                         ("6gb", m.CKPT_INT4, "dit=w4a8", 39))
        self.assertEqual(m.DEFAULT_RAM_BUDGET, "16gb")
        self.assertEqual(m.motion_chunk_spans(39), [(0, 39)])
        self.assertEqual(m.motion_chunk_spans(56), [(0, 39), (34, 22)])
        self.assertEqual(m.motion_chunk_spans(73), [(0, 39), (34, 39)])
        self.assertEqual(m.motion_chunk_spans(90), [(0, 39), (34, 39), (68, 22)])

    def test_spans_cover_every_frame_at_any_limit(self):
        m = load("tela_motion")
        for limit in (22, 39, 73, 141, 651):
            for frames in range(22, 652, 17):
                spans = m.motion_chunk_spans(frames, limit)
                self.assertEqual(spans[0][0], 0)
                self.assertEqual(sum(spans[-1]), frames)
                for start, length in spans:
                    self.assertLessEqual(length, limit)
                    self.assertEqual((length - 5) % 17, 0)
                for (s0, n0), (s1, _) in zip(spans, spans[1:]):
                    self.assertEqual(s1, s0 + n0 - 5)

    def test_user_prompt_replaces_template_unless_merge_is_requested(self):
        m = load("tela_motion")
        template = "subject_definitions:\n<Subject 1>...\n\ndetailed_description:\nold text\n\noverall_soundscape: quiet\n\nnon_diegetic_music: N/A"
        self.assertEqual(m.effective_prompt(template, "看向镜头并微笑"), "看向镜头并微笑")
        self.assertEqual(m.effective_prompt(template, "   "), template)
        merged = m.effective_prompt(template, "看向镜头并微笑", merge=True)
        self.assertIn("old text", merged)
        self.assertIn("看向镜头并微笑", merged)
        self.assertIn("Additional user adjustments", merged)
        self.assertLess(merged.index("Additional user adjustments"), merged.index("overall_soundscape:"))
        self.assertEqual(m.merge_prompt(template, ""), template)

    def test_profile_overrides_and_bad_values(self):
        m = load("tela_motion", HELA3_VRAM_BUDGET="auto", HELA3_VIDEO_DIT="int8", HELA3_MOTION_MAX_FRAMES="73")
        self.assertEqual((m.DEFAULT_VRAM_BUDGET, m.CKPT_VIDEO, m.MOTION_MAX_FRAMES), ("auto", m.CKPT_INT8, 73))
        self.assertEqual(m.motion_chunk_spans(73), [(0, 73)])
        for bad in ("40", "5", "x", "668"):
            with self.assertRaises(SystemExit):
                m.motion_max_frames(bad)


class HardwareProfile(unittest.TestCase):
    def test_common_cards(self):
        hw = importlib.import_module("hw_profile")
        for total, desktop, budget, frames in (
                (8, True, "5gb", 39), (11.99, True, "6gb", 39), (12, False, "9gb", 39), (15.99, True, "10gb", 39),
                (16, False, "13gb", 39), (24, True, "auto", 39), (31.84, False, "auto", 73), (47.99, False, "auto", 141),
                (95.6, False, "auto", 141)):
            c = card(total, desktop)
            self.assertEqual((hw.vram_budget(c), hw.motion_max_frames(c)), (budget, frames), c)
        self.assertEqual((hw.vram_budget(None), hw.motion_max_frames(None)), ("6gb", 39))
        self.assertEqual(hw.settings("/nonexistent")["default_size"], "0.92mp")
        self.assertEqual(hw.ram_budget(8), "8gb")
        self.assertEqual(hw.ram_budget(16), "12gb")
        self.assertEqual(hw.ram_budget(30.6875), "16gb")
        self.assertEqual(hw.ram_budget(48), "")
        with mock.patch.object(hw, "host_ram_gib", lambda: 30.6875):
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("HELA3_RAM_BUDGET", None)
                self.assertEqual(hw.settings("/nonexistent")["ram_budget"], "16gb")
        with mock.patch.dict(os.environ, {"HELA3_RAM_BUDGET": "auto"}):
            self.assertEqual(hw.settings("/nonexistent")["ram_budget"], "auto")
            self.assertEqual(hw.describe("/nonexistent").count("内存预算"), 0)
        with mock.patch.dict(os.environ, {"HELA3_RAM_BUDGET": "16gb"}):
            self.assertIn("内存预算 16gb", hw.describe("/nonexistent"))

    def test_precision_follows_the_files(self):
        hw = importlib.import_module("hw_profile")
        int8, int4, lora = f"diffusion_models/{hw.INT8}", f"diffusion_models/{hw.INT4}", f"loras/{hw.MOTION_V2}"
        for files, small, big in (((int8, lora), "int8", "int8"), ((int4,), "int4", "int4"), ((), "int8", "int8"),
                                  ((int8, int4), "int4", "int8"), ((int8, int4, lora), "int8", "int8")):
            with tempfile.TemporaryDirectory() as d:
                for f in files:
                    (Path(d) / f).parent.mkdir(exist_ok=True)
                    (Path(d) / f).touch()
                self.assertEqual((hw.video_dit(card(12), Path(d)), hw.video_dit(card(96), Path(d))), (small, big), files)

    def test_reads_nvidia_smi_and_honours_pins(self):
        hw = importlib.import_module("hw_profile")
        text = "0, NVIDIA RTX PRO 6000 Blackwell Server Edition, 97887, Disabled\n1, NVIDIA GeForce RTX 3060, 12288, Enabled\n"
        reply = subprocess.CompletedProcess([], 0, text, "")
        for visible, budget in (("", "auto"), ("1", "6gb")):
            hw.gpu.cache_clear()
            self.addCleanup(hw.gpu.cache_clear)
            with mock.patch.object(hw.subprocess, "run", return_value=reply), \
                    mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": visible}):
                self.assertEqual(hw.settings("/nonexistent")["vram_budget"], budget)
                with mock.patch.dict(os.environ, {"HELA3_VRAM_BUDGET": "8gb"}):
                    self.assertEqual(hw.settings("/nonexistent")["vram_budget"], "8gb")
        hw.gpu.cache_clear()
        with mock.patch.object(hw.subprocess, "run", side_effect=FileNotFoundError):
            self.assertIsNone(hw.gpu())


class Profiles(unittest.TestCase):
    def test_model_ids_exist_in_the_manifest(self):
        known = {m["id"] for m in json.loads((REPO / "manifest.json").read_text())["models"]}
        for profile in (REPO / "autodl/profiles").glob("*.env"):
            out = subprocess.run(["bash", "-c", '. "$1"; echo $HELA3_MODELS_VIDEO $HELA3_MODELS_IMAGE '
                                  "$HELA3_MODELS_MOTION $HELA3_MODELS_TWOPASS", "_", str(profile)],
                                 capture_output=True, text=True, check=True).stdout.split()
            self.assertTrue(out)
            self.assertLessEqual(set(out), known, profile.name)


class IdleShutdown(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        base = Path(self.tmp.name)
        (base / "run").mkdir()
        self.env = {"HELA3_BASE": str(base), "TELA_WEBUI_STATE": str(base / "state"),
                    "TELA_OUTPUT_DIR": str(base / "out"), "HELA3_SHUTDOWN_CMD": "/bin/false"}
        self.busy = load("busy", **self.env)
        self.idle = load("idle_shutdown", **self.env)
        patches = [mock.patch.object(self.busy, "process_reasons", return_value=[]),
                   mock.patch.object(self.busy, "get_json", side_effect=OSError),
                   mock.patch.object(self.busy, "gpu_utilization", return_value=0)]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def test_every_kind_of_work_counts_as_busy(self):
        idle = {"jobs": {"running": 0, "queued": 0}, "active_requests": 0, "module_downloads": 0}
        self.assertEqual(self.busy.reasons(idle), [])
        for change in ({"jobs": {"running": 1, "queued": 0}}, {"jobs": {"running": 0, "queued": 2}},
                       {"active_requests": 1}, {"module_downloads": 1}):
            self.assertTrue(self.busy.reasons({**idle, **change}), change)

    def test_process_patterns(self):
        def label(cmd):
            return [name for pattern, name in self.busy.PROCESS_PATTERNS if pattern.search(cmd)]
        for cmd in ("/x/engine/bin/tela render --size 1mp", "python3 /x/scripts/tela_motion.py --mode swap",
                    "python3 /x/download_models.py --id a", "/x/tools/bin/ffmpeg -i a", "tar -C /x/outputs -cf - .",
                    "rsync --server --sender -logDtpre.iLsfxCIvu . /x/outputs/"):
            self.assertEqual(len(label(cmd)), 1, cmd)
        for cmd in ("python3 /x/scripts/webui.py", "sshd: root@notty", "tail -f /x/ffmpeg.log", "/x/tela --version"):
            self.assertEqual(label(cmd), [], cmd)

    def test_keep_period(self):
        self.busy.KEEP_FILE.write_text(str(time.time() + 60))
        self.assertTrue(self.idle.activity(10)[0])
        self.busy.KEEP_FILE.write_text(str(time.time() - 1))
        self.assertFalse(self.idle.activity(10)[0])

    def test_truncated_output_blocks_only_while_recent(self):
        out = Path(self.env["TELA_OUTPUT_DIR"]) / "webui/j1"
        out.mkdir(parents=True)
        (out / "a.mp4").write_text("abc")
        self.idle.STATE_DIR.mkdir()
        job = {"id": "j1", "status": "done", "outputs": [{"name": "a.mp4", "size": 99}]}
        for age, blocked in ((60, True), (7200, False)):
            job["finished_at"] = datetime.fromtimestamp(time.time() - age).astimezone().isoformat()
            (self.idle.STATE_DIR / "jobs.json").write_text(json.dumps([job]))
            self.assertEqual(bool(self.idle.outputs_problem()), blocked)

    def test_failed_shutdown_reopens_the_webui(self):
        self.assertFalse(self.idle.power_off(10, dry_run=False, settle=0))
        self.assertFalse(self.idle.DRAIN_FILE.exists())


class ModelSources(unittest.TestCase):
    def test_modelscope_only_serves_marked_entries(self):
        sys.path.insert(0, str(REPO))
        d = importlib.import_module("download_models")
        by_id = {e["id"]: e for e in d.load_manifest()["models"]}
        self.assertEqual(d.resolve_url(by_id["sdpose-wholebody"], "modelscope").split("/resolve/")[0],
                         "https://modelscope.cn/models/Comfy-Org/SDPose")
        r = subprocess.run([sys.executable, str(REPO / "download_models.py"), "--id", "image-int4", "--dry-run",
                            "--hf-endpoint", "modelscope"], capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("image-int4", r.stderr)


class EngineVariant(unittest.TestCase):
    """No-GPU boot: nvidia-smi does not run, the kernel driver version decides."""

    def variant(self, version_text):
        with tempfile.TemporaryDirectory() as t:
            nvrm = Path(t, "version")
            nvrm.write_text(version_text)
            env = {"HELA3_BASE": f"{t}/base", "HELA3_NVRM": str(nvrm), "PATH": "/usr/bin:/bin", "HOME": t,
                   "HELA3_PYTHON": sys.executable}
            fake = Path(t, "bin")
            fake.mkdir()
            Path(fake, "nvidia-smi").write_text("#!/bin/sh\nexit 126\n")
            Path(fake, "nvidia-smi").chmod(0o755)
            env["PATH"] = f"{fake}:{env['PATH']}"
            out = subprocess.run(["bash", str(REPO / "autodl/remote/ctl.sh"), "needs"], env=env,
                                 capture_output=True, text=True, check=True).stdout
            return out.split()[1]

    def test_variant_from_kernel_driver(self):
        line = "NVRM version: NVIDIA UNIX Open Kernel Module for x86_64  {}  Release Build\nGCC version: gcc 11.4.0\n"
        self.assertEqual(self.variant(line.format("595.71.05")), "cu134")
        self.assertEqual(self.variant(line.format("570.124.04")), "cu128")
        self.assertEqual(self.variant(""), "cu128")


class AutoEngine(unittest.TestCase):
    def pick(self, mode, int8, lora=True, plain=True, c2=True, pika=True, char=True):
        engines = load("tela_engines")
        with tempfile.TemporaryDirectory() as d:
            if lora:
                (Path(d) / "loras").mkdir()
                (Path(d) / "loras" / engines.LORA_MOTION_V2).touch()
            if c2:
                for f, ok in (("diffusion_models/" + engines.CKPT_SINGULARITY, True), ("loras/" + engines.LORA_PIKA6, pika),
                              ("loras/" + engines.LORA_CHAR_SWAP, char)):
                    if ok:
                        (Path(d) / f).parent.mkdir(parents=True, exist_ok=True)
                        (Path(d) / f).touch()
            return engines.resolve_auto(mode, "auto", "auto", models=Path(d), int8=int8, plain=plain)

    def test_int8_machines_get_the_new_engines(self):
        self.assertEqual(self.pick("motion", True), ("ref-v2", "ref2va"))
        self.assertEqual(self.pick("swap", True), ("pose", "c2"))
        self.assertEqual(self.pick("motion", True, lora=False), ("ref", "ref2va"))

    def test_c2_needs_all_three_models(self):
        for case in ({"c2": False}, {"pika": False}, {"char": False}):
            self.assertEqual(self.pick("swap", True, **case), ("pose", "mt2"), case)
        self.assertEqual(self.pick("swap", True, c2=False, lora=False), ("pose", "ref2va"))
        self.assertEqual(self.pick("swap", True, lora=False), ("pose", "c2"))

    def test_everything_else_keeps_the_old_route(self):
        for case in ({"int8": False}, {"int8": True, "plain": False}):
            self.assertEqual(self.pick("motion", **case), ("pose", "ref2va"))
            self.assertEqual(self.pick("swap", **case), ("pose", "ref2va"))
        self.assertEqual(self.pick("swap", True, lora=False, c2=False), ("pose", "ref2va"))


class C2Engine(unittest.TestCase):
    def args(self, **given):
        return types.SimpleNamespace(**{"spark": "on", "vram_budget": "6gb", "preview": "off", "ram_budget": None,
                                        "subject_details": "", "scene_details": None, "seed": 1489, "tela_arg": [],
                                        "character_swap": None, **given})

    def test_build_uses_singularity_pika_and_character_swap(self):
        engines = load("tela_engines")
        a = self.args()
        cmd, prompt = engines.build("c2", a, tela="tela", video="v.mp4", photo="p.png", scene=None, frames=73,
                                    size=(480, 832), guide=None, has_audio=True, hint="the woman", base_loras=["--lora", "pika.safetensors:1.0:branch"],
                                    style=[], char_swap_lora="char.safetensors", ckpt="sing.safetensors", ckpt_quant="dit=int8")
        self.assertEqual((cmd[cmd.index("--checkpoint") + 1], cmd[cmd.index("--quant") + 1]), ("sing.safetensors", "dit=int8"))
        self.assertEqual(cmd[cmd.index("--spark") + 1], "on")
        self.assertIn("char.safetensors:1.0:branch", cmd)
        self.assertEqual(cmd[cmd.index("--shift") + 1], "12/3")
        self.assertEqual([cmd[i + 1] for i, x in enumerate(cmd) if x == "--ref"], ["p.png:0.92mp", "v.mp4"])
        for flag in ("--window-frames", "--window-blend", "--extend", "--first-frame", "--photo-cutout", "--canvas"):
            self.assertNotIn(flag, cmd)
        self.assertEqual(prompt, "")
        off = engines.build("c2", self.args(character_swap=0), tela="tela", video="v.mp4", photo="p.png", scene=None,
                            frames=73, size=(480, 832), guide=None, has_audio=False, hint="", base_loras=[], style=[],
                            char_swap_lora="char.safetensors", ckpt="sing.safetensors", ckpt_quant="dit=int8")[0]
        self.assertNotIn("char.safetensors", off)
        half = engines.build("c2", self.args(character_swap=0.7), tela="tela", video="v.mp4", photo="p.png", scene=None,
                             frames=73, size=(480, 832), guide=None, has_audio=False, hint="", base_loras=[], style=[],
                             char_swap_lora="char.safetensors", ckpt="sing.safetensors", ckpt_quant="dit=int8")[0]
        self.assertIn("char.safetensors:0.7:branch", half)

    def test_cli_default_swap_is_c2(self):
        with tempfile.TemporaryDirectory() as d:
            engines = load("tela_engines")
            for f in ("diffusion_models/" + engines.CKPT_SINGULARITY, "loras/" + engines.LORA_PIKA6,
                      "loras/" + engines.LORA_CHAR_SWAP, "loras/" + engines.LORA_MOTION_V2,
                      "loras/" + engines.LORA_REALISM):
                (Path(d) / f).parent.mkdir(parents=True, exist_ok=True)
                (Path(d) / f).touch()
            clip, photo = f"{d}/v.mp4", f"{d}/p.png"
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=128x224:r=24:d=0.4",
                            "-f", "lavfi", "-i", "sine=d=0.4", "-shortest",
                            "-pix_fmt", "yuv420p", "-frames:v", "9", clip], check=True)
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=red:s=64x64",
                            "-frames:v", "1", photo], check=True)
            env = {**os.environ, "TELA_MODELS": d}
            out = f"{d}/o.mp4"
            done = subprocess.run([sys.executable, str(REPO / "scripts/tela_motion.py"), "--mode", "swap",
                                   "--photo", photo, "--video", clip, "--frames", "5", "--size", "0.5mp",
                                   "--look", "natural", "--dry-run", "--out", out], capture_output=True, text=True, env=env)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertIn("--checkpoint " + engines.CKPT_SINGULARITY, done.stdout)
            self.assertIn("--quant dit=int8", done.stdout)
            self.assertIn("--shift 12/3", done.stdout)
            self.assertIn(engines.LORA_PIKA6 + ":1.0:fold", done.stdout)
            self.assertIn(engines.LORA_CHAR_SWAP + ":1.0:fold", done.stdout)
            self.assertIn("--audio forced", done.stdout)
            self.assertNotIn("--window-frames", done.stdout)
            self.assertNotIn("--photo-cutout", done.stdout)
            prompt = Path(d) / "o.prompt.txt"
            self.assertIn("Replace the matched character in <Video 1> with <Subject 1>", prompt.read_text())
            # explicit C2 without any models fails with a clear download hint
            missing = subprocess.run([sys.executable, str(REPO / "scripts/tela_motion.py"), "--mode", "swap",
                                      "--swap-engine", "c2", "--photo", photo, "--video", clip, "--frames", "5",
                                      "--dry-run", "--out", out], capture_output=True, text=True,
                                     env={**os.environ, "TELA_MODELS": "/nonexistent"})
            self.assertNotEqual(missing.returncode, 0)
            self.assertIn("best --yes", missing.stderr)


class LongClips(unittest.TestCase):
    def test_one_window_covers_clips_up_to_14_seconds(self):
        engines = load("tela_engines")
        args = types.SimpleNamespace(spark="on", vram_budget="6gb", preview="off", ram_budget=None, subject_details="", scene_details=None,
                                     seed=1, tela_arg=[])
        def build(engine, frames=243):
            return engines.build(engine, args, tela="tela", video="v.mp4", photo="p.png", scene=None, frames=frames,
                                 size=(704, 960), guide=None, has_audio=False, hint="", base_loras=[], style=[],
                                 char_swap_lora="c", ckpt="m", ckpt_quant="dit=int8")[0]
        for engine in ("ref-v2", "mt2"):
            cmd = build(engine)
            self.assertEqual(cmd[cmd.index("--window-frames") + 1], "243")
            self.assertNotIn("--window-blend", cmd)
            cmd = build(engine, 481)
            self.assertEqual(cmd[cmd.index("--window-frames"):][:4], ["--window-frames", str(load("tela_engines").SINGLE_PASS_FRAMES), "--window-blend", "pin:22"])
        args.tela_arg = ["--window-frames", "141"]
        self.assertNotIn("--window-frames", build("ref-v2"))


class DefaultFinish(unittest.TestCase):
    def finish(self, *files, mode="swap", **given):
        engines = load("tela_engines")
        args = types.SimpleNamespace(**{"look": None, "upscale": None, "realism": None, "tiktok": None, "handheld": None,
                                        "two_pass": False, "mode": mode, **given})
        with tempfile.TemporaryDirectory() as d:
            for f in files:
                (Path(d) / f).parent.mkdir(exist_ok=True)
                (Path(d) / f).touch()
            engines.default_finish(args, Path(d))
        return args.look, args.upscale

    def test_best_finish_when_models_are_there(self):
        engines = load("tela_engines")
        full = ("loras/" + engines.LORA_REALISM, *engines.UPSCALER_FILES["relayvsr"])
        for mode in ("motion", "swap", "face"):
            self.assertEqual(self.finish(*full, mode=mode), ("real", "none"))
            self.assertEqual(self.finish(*full, mode=mode, upscale="auto"), ("real", "relayvsr"))
        self.assertEqual(self.finish(*full, mode="upscale"), ("real", "relayvsr"))
        self.assertEqual(self.finish(*full, look="natural", upscale="none"), ("natural", "none"))
        self.assertEqual(self.finish(*full, realism=0.3), ("natural", "none"))
        self.assertEqual(self.finish(*full, two_pass=True, upscale="auto"), ("real", "none"))
        self.assertEqual(self.finish(*full[:2], upscale="auto"), ("real", "none"))  # upscaler without its VAE
        self.assertEqual(self.finish(), ("natural", "none"))


class WebuiCommand(unittest.TestCase):
    def cmd(self, **params):
        webui = load("webui")
        p = {"mode": "swap", "photos": [{"path": "a.png"}], "video": {"path": "v.mp4"}, **params}
        return webui.build_motion_cmd({"params": p}, Path("out.mp4"))

    def test_switched_off_means_off(self):
        cmd = self.cmd(look="natural", upscale="")
        self.assertEqual(cmd[cmd.index("--look") + 1], "natural")
        self.assertEqual(cmd[cmd.index("--upscale") + 1], "none")

    def submit(self, body, v2=True):
        """Post a job to a real server on a free port; returns what would have been queued."""
        import http.server
        import threading
        import urllib.request
        with tempfile.TemporaryDirectory() as d:
            engines = load("tela_engines")
            video_model = load("tela_video")
            for f in ("loras/" + engines.LORA_HEAD_SWAP, "loras/" + video_model.PIKA, "diffusion_models/" + video_model.hw_profile.INT8, *(["loras/" + engines.LORA_MOTION_V2] if v2 else []),
                      *engines.UPSCALER_FILES["relayvsr"]):
                (Path(d) / f).parent.mkdir(exist_ok=True)
                (Path(d) / f).touch()
            for name in ("tela_image", "tela_video"):  # they read the model folder when imported
                load(name, TELA_MODELS=d)
            webui = load("webui", TELA_WEBUI_STATE=d, TELA_OUTPUT_DIR=d, TELA_MODELS=d)
            webui.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
            queued = []
            with mock.patch.dict(os.environ, {"TELA_MODELS": d}), \
                    mock.patch.object(webui, "enqueue_job", lambda p: queued.append(p) or {"id": "x"}), \
                    mock.patch.object(webui, "check_drain", lambda: None):
                server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), webui.Handler)
                threading.Thread(target=server.serve_forever, daemon=True).start()

                def post(path, data):
                    with urllib.request.urlopen(f"http://127.0.0.1:{server.server_port}{path}", data=data) as r:
                        return json.load(r)
                try:
                    photo = post("/api/upload?kind=photo&name=me.png", b"x")
                    video = post("/api/upload?kind=video", b"x")
                    body = {"photos": [{"upload_id": photo["id"]}], "video_upload_id": video["id"], **body}
                    if body.pop("_mask", False):
                        ta_mask = post("/api/upload?kind=photo&name=mask.png", b"x")
                        body["temporal_align_mask_upload_id"] = ta_mask["id"]
                    body["refs"] = [photo["id"]] * body.pop("n_refs", 0)
                    post("/api/jobs", json.dumps(body).encode())
                finally:
                    server.shutdown()
                    server.server_close()
        return queued[0]

    def test_api_needs_only_the_material(self):
        for mode in ("motion", "swap", "face"):
            for extra in ({}, dict.fromkeys(("look", "size", "seed", "phone", "upscale", "engine", "preset", "frames"))):
                p = self.submit({"mode": mode, **extra})
                self.assertEqual({k: p[k] for k in ("look", "upscale", "engine", "size", "phone", "preset", "frames", "seed")},
                                 {"look": "real", "upscale": "", "engine": "auto", "size": "0.92mp", "phone": True,
                                  "preset": "", "frames": None, "seed": 1489})
                self.assertEqual((p["photos"][0]["name"], p["video"]["name"]), ("me.png", "upload.mp4"))
        self.assertEqual([self.submit({"mode": "swap", "upscale": u})["upscale"] for u in ("none", "relayvsr")], ["", "relayvsr"])

    def test_custom_prompt_replaces_motion_template_by_default(self):
        full = "motion_transfer:\nsubject_definitions:\n<Subject 1> is the person in <Picture 1>.\nsummary: x"
        for text in ("去掉上衣，裸露跳舞", full):
            p = self.submit({"mode": "motion", "prompt": text})
            self.assertEqual((p["prompt"], p["replace_prompt"], p["merge_prompt"]), (text, True, False))
            self.assertIn("替换内置模板", p["prompt_note"])
            self.assertNotIn("作为附加修改叠加", p["prompt_note"])
            cmd = self.cmd(prompt=text)
            self.assertIn("--prompt", cmd)
            self.assertNotIn("--merge-prompt", cmd)
            self.assertNotIn("--replace-prompt", cmd)
        p = self.submit({"mode": "motion", "prompt": "看向镜头并微笑", "merge_prompt": True})
        self.assertEqual((p["prompt"], p["replace_prompt"], p["merge_prompt"]), ("看向镜头并微笑", False, True))
        self.assertIn("叠加", p["prompt_note"])
        self.assertIn("内置模板", p["prompt_note"])
        cmd = self.cmd(prompt="看向镜头并微笑", merge_prompt=True)
        self.assertIn("--merge-prompt", cmd)
        self.assertNotIn("--replace-prompt", cmd)

    def test_webui_short_prompt_asks_to_merge(self):
        page = (REPO / "scripts/webui.html").read_text(encoding="utf-8")
        self.assertIn("merge_prompt: !useTemplate && !!videoPrompt.trim()", page)

    def test_prompt_template_endpoint(self):
        webui = load("webui")
        engines = load("tela_engines")
        with tempfile.TemporaryDirectory() as d:
            v2 = Path(d) / "loras" / engines.LORA_MOTION_V2
            v2.parent.mkdir(parents=True)
            v2.touch()
            with mock.patch.object(webui.hw_profile, "settings", return_value={"video_dit": "int8"}), \
                    mock.patch.object(webui, "models_dir", return_value=Path(d)):
                motion = webui.prompt_template_payload({"kind": "processing", "mode": "motion", "has_audio": True})
                swap = webui.prompt_template_payload({"kind": "processing", "mode": "swap", "has_audio": False, "hints": ["the man"]})
                group = webui.prompt_template_payload({"kind": "processing", "mode": "swap", "has_audio": True,
                                                       "hints": ["the man", "the woman"], "sequential_swap": False})
        self.assertEqual(motion["engine"], "ref-v2")
        self.assertIn("Face, hair, body build and clothing are those of <Picture 1>", motion["template"])
        self.assertIn("overall_soundscape", motion["template"])
        self.assertIn("Replace the man in <Video 1>", swap["template"])
        self.assertIn("Replace every matched character in <Video 1> with the matching subject", group["template"])
        self.assertIn("<Subject 1> replaces the man", group["template"])
        self.assertIn("<Subject 2> replaces the woman", group["template"])
        face = webui.prompt_template_payload({"kind": "processing", "mode": "face"})
        self.assertIn("head_swap:", face["template"])
        self.assertEqual(webui.prompt_template_payload({"kind": "processing", "mode": "upscale"})["template"], "")
        v2v = webui.prompt_template_payload({"kind": "create", "mode": "v2v", "request": "去掉上衣", "photos": 0, "video_use": "edit"})
        self.assertIn("去掉上衣", v2v["template"])
        self.assertIn("[video editing]", v2v["template"])
        i2v = webui.prompt_template_payload({"kind": "create", "mode": "i2v", "request": "她笑了", "photos": 1, "seconds": 5})
        self.assertTrue(i2v["template"].startswith("For the target video"))
        page = (REPO / "scripts/webui.html").read_text(encoding="utf-8")
        for needle in ('id="promptTemplate"', 'id="createTemplate"', 'value="real"', "/api/prompt-template"):
            self.assertIn(needle, page)

    def test_motion_without_its_model_is_refused(self):
        import urllib.error
        with self.assertRaises(urllib.error.HTTPError) as e:
            self.submit({"mode": "motion"}, v2=False)
        self.assertEqual(e.exception.code, 400)
        self.assertIn("best", e.exception.read().decode())
        self.assertEqual(self.submit({"mode": "motion", "engine": "classic"}, v2=False)["engine"], "classic")

    def test_first_come_first_served(self):
        webui = load("webui")
        jobs = [{"id": i, "status": st} for i, st in ((4, "queued"), (3, "queued"), (2, "running"), (1, "done"))]
        with mock.patch.object(webui, "JOBS", jobs):
            self.assertEqual(webui.next_queued()["id"], 3)

    def test_classic_swap_names_the_old_engine(self):
        cmd = self.cmd(engine="classic")
        self.assertEqual(cmd[cmd.index("--swap-engine") + 1], "ref2va")

    def test_webui_default_swap_is_c2_without_photo_cutout(self):
        engines = load("tela_engines")
        with tempfile.TemporaryDirectory() as d:
            for f in ("diffusion_models/" + engines.CKPT_SINGULARITY, "loras/" + engines.LORA_PIKA6,
                      "loras/" + engines.LORA_CHAR_SWAP, "loras/" + engines.LORA_MOTION_V2):
                (Path(d) / f).parent.mkdir(parents=True, exist_ok=True)
                (Path(d) / f).touch()
            webui = load("webui", TELA_MODELS=d)
            with mock.patch.object(webui, "models_dir", return_value=Path(d)), \
                    mock.patch.object(webui.hw_profile, "settings", return_value={"video_dit": "int8"}):
                self.assertEqual(webui.job_engine({"mode": "swap"}), "c2")
                self.assertEqual(webui.job_engine({"mode": "swap", "engine": "classic"}), "ref2va")
                cmd = webui.build_motion_cmd({"params": {"mode": "swap", "photos": [{"path": "a.png"}],
                                                        "video": {"path": "v.mp4"}}}, Path("out.mp4"))
                self.assertEqual(cmd[cmd.index("--swap-engine") + 1], "c2")
                self.assertNotIn("--photo-cutout", cmd)
                self.assertNotIn("--sequential-swap", cmd)
                two = [{"path": "a.png"}, {"path": "b.png"}]
                multi = webui.build_motion_cmd({"params": {"mode": "swap", "photos": two, "video": {"path": "v.mp4"},
                                                           "sequential_swap": True}}, Path("out.mp4"))
                self.assertEqual((multi[multi.index("--swap-engine") + 1], "--sequential-swap" in multi), ("c2", True))
                single = webui.job_engine({"mode": "swap", "photos": two, "sequential_swap": False})
                self.assertEqual(single, "ref2va")

    def test_prompt_template_shows_default_c2(self):
        webui = load("webui")
        engines = load("tela_engines")
        with tempfile.TemporaryDirectory() as d:
            for f in ("diffusion_models/" + engines.CKPT_SINGULARITY, "loras/" + engines.LORA_PIKA6,
                      "loras/" + engines.LORA_CHAR_SWAP, "loras/" + engines.LORA_MOTION_V2):
                (Path(d) / f).parent.mkdir(parents=True, exist_ok=True)
                (Path(d) / f).touch()
            with mock.patch.object(webui.hw_profile, "settings", return_value={"video_dit": "int8"}), \
                    mock.patch.object(webui, "models_dir", return_value=Path(d)):
                single = webui.prompt_template_payload({"kind": "processing", "mode": "swap", "has_audio": False,
                                                        "hints": ["the man"]})
                multi = webui.prompt_template_payload({"kind": "processing", "mode": "swap", "has_audio": True,
                                                       "hints": ["the man", "the woman"], "sequential_swap": True})
        self.assertEqual(single["engine"], "c2")
        self.assertIn("Replace the matched character in <Video 1> with <Subject 1>", single["template"])
        self.assertIn("Replace the matched character in <Video 1> with <Subject 1>", multi["template"])
        self.assertNotIn("<Subject 2>", multi["template"])

    def test_temporal_align_command(self):
        self.assertNotIn("--temporal-align", self.cmd())
        cmd = self.cmd(temporal_align="redistribute", temporal_align_mass=0.7, temporal_align_window=0.3,
                       temporal_align_mask={"path": "m.png"}, temporal_align_mask_feather=4,
                       temporal_align_mask_invert=True)
        self.assertEqual(cmd[cmd.index("--temporal-align") + 1], "redistribute")
        self.assertEqual(cmd[cmd.index("--temporal-align-mass") + 1], "0.7")
        self.assertEqual(cmd[cmd.index("--temporal-align-window") + 1], "0.3")
        self.assertEqual(cmd[cmd.index("--temporal-align-mask") + 1], "m.png:invert:feather=4")
        clock = self.cmd(temporal_align="clock")
        self.assertEqual(clock[clock.index("--temporal-align") + 1], "clock")
        self.assertNotIn("--temporal-align-mask", clock)

    def test_temporal_align_api(self):
        import urllib.error
        p = self.submit({"mode": "motion", "temporal_align": "redistribute", "temporal_align_mass": 0.7,
                         "temporal_align_strength": 2, "temporal_align_window": 0.3})
        self.assertEqual((p["temporal_align"], p["temporal_align_mass"], p["temporal_align_strength"],
                          p["temporal_align_window"], p["temporal_align_mask"]),
                         ("redistribute", 0.7, 2.0, 0.3, None))
        self.assertIn("时间对齐", load("webui").job_summary({"params": p}))
        masked = self.submit({"mode": "swap", "temporal_align": "redistribute", "temporal_align_inside_mass": 0.3,
                              "temporal_align_mask_upload_id": None, "_mask": True, "temporal_align_mask_grow": 6})
        self.assertTrue(masked["temporal_align_mask"]["path"].endswith("mask.png"))
        self.assertEqual((masked["temporal_align_mask_grow"], masked["temporal_align_mask_feather"]), (6, None))
        clock = self.submit({"mode": "swap", "temporal_align": "clock"})
        self.assertEqual(clock["temporal_align"], "clock")
        for bad in ({"mode": "motion", "temporal_align": "redistribute", "temporal_align_inside_mass": 0.3},
                    {"mode": "motion", "temporal_align": "clock", "temporal_align_mass": 0.5},
                    {"mode": "motion", "temporal_align": "redistribute", "temporal_align_mass": 5},
                    {"mode": "face", "temporal_align": "redistribute"},
                    {"mode": "face", "temporal_align": "clock"},
                    {"mode": "motion", "engine": "classic", "temporal_align": "redistribute"}):
            with self.assertRaises(urllib.error.HTTPError, msg=bad) as e:
                self.submit(bad)
            self.assertEqual(e.exception.code, 400)
            e.exception.close()
        page = (REPO / "scripts/webui.html").read_text(encoding="utf-8")
        for needle in ('id="temporalAlign"', 'id="taMass"', 'id="taMaskInput"', 'temporal_align_inside_mass',
                       'function temporalPayload()', '...temporalPayload()'):
            self.assertIn(needle, page)


class TemporalAlign(unittest.TestCase):
    def test_spec_validation(self):
        m = load("tela_motion")
        ns = types.SimpleNamespace
        base = ns(temporal_align="off", temporal_align_mask=None, temporal_align_mass=None,
                  temporal_align_strength=None, temporal_align_cap=None, temporal_align_window=None,
                  temporal_align_inside_mass=None)
        self.assertEqual(m.temporal_align_spec(base), (None, None))
        clock = ns(**{**vars(base), "temporal_align": "clock"})
        self.assertEqual(m.temporal_align_spec(clock), ("clock", None))
        for bad in (ns(**{**vars(base), "temporal_align": "off", "temporal_align_mass": 0.5}),
                    ns(**{**vars(base), "temporal_align": "clock", "temporal_align_mass": 0.5}),
                    ns(**{**vars(base), "temporal_align": "redistribute", "temporal_align_inside_mass": 0.3}),
                    ns(**{**vars(base), "temporal_align": "redistribute", "temporal_align_mass": 4.5}),
                    ns(**{**vars(base), "temporal_align": "redistribute", "temporal_align_strength": float("nan")})):
            with self.assertRaises(SystemExit, msg=str(vars(bad))):
                m.temporal_align_spec(bad)
        with tempfile.TemporaryDirectory() as d:
            mask = Path(d) / "mask.png"
            mask.write_bytes(b"x")
            full = ns(temporal_align="redistribute", temporal_align_mask=f"{mask}:invert:grow=4:feather=8",
                      temporal_align_mass=0.8, temporal_align_strength=2, temporal_align_cap=10,
                      temporal_align_window=0.2, temporal_align_inside_mass=0.35)
            spec, mask_arg = m.temporal_align_spec(full)
            self.assertEqual(spec, "redistribute:mass=0.8:strength=2:cap=10:window=0.2:inside-mass=0.35")
            self.assertEqual(mask_arg, f"{mask.resolve()}:invert:grow=4:feather=8")
            with self.assertRaises(SystemExit):
                m.temporal_align_spec(ns(**{**vars(base), "temporal_align": "redistribute",
                                             "temporal_align_mask": f"{Path(d) / 'nope.png'}"}))
            with self.assertRaises(SystemExit):
                m.temporal_align_spec(ns(**{**vars(base), "temporal_align": "redistribute",
                                             "temporal_align_mask": f"{mask}:bad=1"}))

    def test_cli_dry_run_passes_flags(self):
        with tempfile.TemporaryDirectory() as d:
            clip, photo, mask = f"{d}/v.mp4", f"{d}/p.png", f"{d}/m.png"
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=128x224:r=24:d=0.4",
                            "-f", "lavfi", "-i", "sine=d=0.4", "-shortest",
                            "-pix_fmt", "yuv420p", "-frames:v", "9", clip], check=True)
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=red:s=64x64",
                            "-frames:v", "1", photo], check=True)
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=white:s=64x64",
                            "-frames:v", "1", mask], check=True)
            env = {**os.environ, "TELA_MODELS": "/nonexistent"}
            base = [sys.executable, str(REPO / "scripts/tela_motion.py"), "--mode", "swap", "--swap-engine", "ref2va",
                    "--photo", photo, "--video", clip, "--frames", "5", "--size", "0.5mp", "--dry-run", "--out", f"{d}/o.mp4"]
            done = subprocess.run([*base, "--temporal-align", "redistribute", "--temporal-align-mass", "0.7",
                                   "--temporal-align-inside-mass", "0.35", "--temporal-align-mask", f"{mask}:feather=4"],
                                  capture_output=True, text=True, env=env)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertIn("--temporal-align redistribute:mass=0.7:inside-mass=0.35", done.stdout)
            self.assertIn(f"--temporal-align-mask {Path(mask).resolve()}:feather=4", done.stdout)
            refused = subprocess.run([sys.executable, str(REPO / "scripts/tela_motion.py"), "--mode", "motion",
                                      "--motion-engine", "pose", "--photo", photo, "--video", clip, "--frames", "5",
                                      "--temporal-align", "redistribute", "--dry-run", "--out", f"{d}/o.mp4"],
                                     capture_output=True, text=True, env=env)
            self.assertNotEqual(refused.returncode, 0)
            self.assertIn("--temporal-align only supports", refused.stderr)
            viggle = subprocess.run([sys.executable, str(REPO / "scripts/tela_motion.py"), "--mode", "swap",
                                     "--swap-engine", "viggle", "--photo", photo, "--video", clip, "--frames", "5",
                                     "--temporal-align", "redistribute", "--dry-run", "--out", f"{d}/o.mp4"],
                                    capture_output=True, text=True, env=env)
            self.assertNotEqual(viggle.returncode, 0)
            self.assertIn("--temporal-align only supports", viggle.stderr)


class Create(unittest.TestCase):
    """Pictures and videos made from a sentence and reference pictures."""
    submit = WebuiCommand.submit

    def test_api_needs_only_a_sentence(self):
        p = self.submit({"kind": "image", "prompt": "一只猫"})
        self.assertEqual({k: p[k] for k in ("preset", "quality", "aspect", "look", "expand", "size")},
                         {"preset": "t2i", "quality": "hd", "aspect": "auto", "look": "auto", "expand": True, "size": ""})
        self.assertEqual(self.submit({"kind": "image", "prompt": "x", "n_refs": 3})["preset"], "free")
        p = self.submit({"mode": "i2v", "prompt": "她笑了"})
        self.assertEqual((p["seconds"], p["upscale"], p["silent"], p["phone"], p["video"]), (5, "", False, False, None))

    def test_wrong_material_is_refused(self):
        import urllib.error
        for body in ({"kind": "image", "n_refs": 1, "preset": "outfit"}, {"kind": "image"}, {"mode": "t2v", "prompt": "x"},
                     {"mode": "i2v"}, {"mode": "r2v", "prompt": "x", "seconds": 60}, {"kind": "image", "prompt": "x", "size": "100x100"}):
            with self.assertRaises(urllib.error.HTTPError, msg=body) as e:
                self.submit(body)
            self.assertEqual(e.exception.code, 400)
            e.exception.close()

    def test_commands_parse(self):
        webui = load("webui")
        base = {"prompt": "-x y", "aspect": "3:4", "look": "auto", "seed": 1, "expand": True}
        cmd = webui.build_create_cmd({"params": {**base, "mode": "r2v", "photos": [{"path": "a.png"}] * 2, "seconds": 5.0, "upscale": ""}}, "o.mp4")
        self.assertEqual((cmd.count("--image"), cmd[cmd.index("--upscale") + 1], cmd[cmd.index("--seconds") + 1]), (2, "none", "5"))
        self.assertEqual(cmd[cmd.index("--ram-budget") + 1], "16gb")
        cmd = webui.build_image_cmd({"params": {**base, "preset": "outfit", "refs": [{"path": "a.png"}] * 2}}, "o.png")
        self.assertEqual((cmd.count("--ref"), cmd[cmd.index("--quality") + 1]), (2, "hd"))
        self.assertEqual(cmd[cmd.index("--ram-budget") + 1], "16gb")
        auto = load("webui", HELA3_RAM_BUDGET="auto").build_motion_cmd(
            {"params": {"mode": "motion", "photos": [{"path": "p.png"}], "video": {"path": "v.mp4"}}}, "o.mp4")
        self.assertEqual(auto[auto.index("--ram-budget") + 1], "auto")

    def test_create_modes_take_modules_and_show_them(self):
        webui = load("webui")
        base = {"prompt": "-x y", "aspect": "auto", "look": "auto", "seed": 1, "expand": True}
        mod = {"id": "3516839", "label": "HMNSFW", "weight": 0.8, "nsfw": True}
        for mode, extra in (("t2v", {}), ("i2v", {"photos": [{"path": "a.png"}]}), ("r2v", {"photos": [{"path": "a.png"}]}),
                            ("v2v", {"video": {"path": "v.mp4"}, "video_use": "edit", "sound": "auto"})):
            params = {**base, "mode": mode, "photos": [], "modules": [mod], "module_triggers": True, **extra}
            cmd = webui.build_create_cmd({"params": params}, Path("o.mp4"))
            self.assertEqual(cmd[cmd.index("--module") + 1], "3516839:0.8")
            self.assertIn("--allow-nsfw", cmd)
            self.assertNotIn("--no-module-triggers", cmd)
            self.assertIn("HMNSFW", webui.job_summary({"params": params}))
            params["module_triggers"] = False
            self.assertIn("--no-module-triggers", webui.build_create_cmd({"params": params}, Path("o.mp4")))
        with mock.patch.object(webui.tela_modules, "is_downloaded", return_value=True), \
             mock.patch.object(webui.tela_video, "ready", return_value=True), \
             mock.patch.object(webui, "enqueue_job", side_effect=lambda job: job):
            job = webui.create_video_job({"prompt": "x", "modules": [{"id": "3516839", "weight": 0.8}],
                                          "accept_nsfw_modules": True}, "t2v")
            with self.assertRaises(webui.BadRequest):
                webui.create_video_job({"prompt": "x", "modules": [{"id": "3516839"}]}, "t2v")
        self.assertEqual((job["modules"][0]["id"], job["modules"][0]["weight"], job["modules"][0]["nsfw"], job["module_triggers"]),
                         ("3516839", 0.8, True, True))

    def test_sizes(self):
        image, video = load("tela_image"), load("tela_video")
        for ratio in (*image.prompt_expand.RATIOS, 0.4, 2.9):
            for area in (900_000, *image.QUALITY.values()):
                w, h = image.dimensions(ratio, area)
                self.assertFalse(w % 32 or h % 32 or max(w, h) > image.MAX_SIDE or w * h > area * 1.04, (ratio, area, w, h))
        for seconds in (2, 3, 5, 10, video.MAX_SECONDS):
            self.assertEqual((video.frames_for(seconds) - 5) % 17, 0)
            self.assertLess(abs(video.frames_for(seconds) / 24 - seconds), 0.5)


class CreateVideoModules(unittest.TestCase):
    def test_cli_accepts_adult_module_only_when_confirmed(self):
        with tempfile.TemporaryDirectory() as d:
            base = [sys.executable, str(REPO / "scripts/tela_video.py"), "测试", "--mode", "t2v", "--expand", "off",
                    "--dry-run", "--out", f"{d}/o.mp4"]
            done = subprocess.run([*base, "--module", "3516839", "--allow-nsfw"], capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertIn("3516839__hmnsfw-v4-minimax-h3.safetensors:0.8:", done.stdout)
            refused = subprocess.run([*base, "--module", "3516839"], capture_output=True, text=True)
            self.assertNotEqual(refused.returncode, 0)
            self.assertIn("allow-nsfw", refused.stderr)
            trig = subprocess.run([*base, "--module", "3257629"], capture_output=True, text=True)
            self.assertEqual(trig.returncode, 0, trig.stderr)
            self.assertIn("gyrating her hips, 测试", Path(f"{d}/o.prompt.txt").read_text())

    def test_phone_only_finish_does_not_need_upscaler(self):
        with tempfile.TemporaryDirectory() as d:
            clip = f"{d}/a.mp4"
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=320x480:r=24:d=0.5",
                            "-pix_fmt", "yuv420p", clip], check=True)
            base = [sys.executable, str(REPO / "scripts/tela_motion.py"), "--mode", "upscale", "--video", clip,
                    "--upscale", "none", "--out", f"{d}/big.mp4", "--dry-run"]
            done = subprocess.run([*base, "--phone"], capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertIn("[phone]", done.stdout)
            refused = subprocess.run(base, capture_output=True, text=True)
            self.assertNotEqual(refused.returncode, 0)
            self.assertIn("needs an upscaler", refused.stderr)

    def test_webui_has_adult_checkbox_for_create_modes(self):
        page = (REPO / "scripts/webui.html").read_text(encoding="utf-8")
        self.assertIn('id="adultBox"', page)
        self.assertLess(page.index('id="adultBox"'), page.index('class="submit-wrap"'))
        self.assertGreater(page.index('id="adultBox"'), page.index('id="advBox"') + page[page.index('id="advBox"'):].index('</details>'))
        self.assertIn("modules: Array.from(state.selectedModules.entries())", page[page.index('function createPayload'):page.index('async function submitJob')])


class ReferenceVideo(unittest.TestCase):
    answer = ("TASK: EDIT\nSOURCE: an older woman in a grey sweater stands behind a flower stall\nVIDEO_KEEP: the woman, her movements and the street\n"
              "SUMMARY: The sunflowers are pink roses from the first frame.\nSHOT: " + "She lifts the bouquet and smiles at the camera. " * 1
              + " ".join(f"word{i}" for i in range(40)) + ".\nSOUNDSCAPE: a busy street\nMUSIC: N/A\nASPECT_RATIO: 3:4")

    def test_prompt_says_edit_or_borrow(self):
        parse = load("prompt_expand").parse
        edit = parse("v2v", self.answer, 0)[0]
        self.assertIn("[video editing] The target video is an edited version of <Video 1>.", edit)
        self.assertIn("The original soundtrack of <Video 1> plays unchanged.", edit)
        self.assertIn("a busy street", parse("v2v", self.answer, 0, keep_sound=False)[0])
        for new in (parse("v2v", self.answer.replace("EDIT", "NEW", 1), 0)[0], parse("v2v", self.answer, 0, use="new")[0]):
            self.assertIn("[reference generation]", new)
            self.assertIn("a busy street", new)
        with_picture = parse("v2v", self.answer + "\nPICTURE 1: a green corduroy jacket with a badge\nKEEP 1: colour and badge", 1)[0]
        self.assertIn("[video editing + reference generation]", with_picture)
        self.assertIn("<Subject 1> is the green corduroy jacket", with_picture)

    def test_an_edit_is_never_longer_than_its_video(self):
        with tempfile.TemporaryDirectory() as d:
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=320x480:r=30:d=9", "-pix_fmt", "yuv420p", f"{d}/a.mp4"], check=True)
            done = subprocess.run([sys.executable, str(REPO / "scripts/tela_video.py"), "x", "--video", f"{d}/a.mp4", "--expand", "off", "--dry-run", "--out", f"{d}/o.mp4"],
                                  capture_output=True, text=True)
            self.assertIn("--frames 209 ", done.stdout, done.stderr)
            self.assertIn("--audio generate", done.stdout)  # no sound to keep


class WebDefaults(unittest.TestCase):
    def test_clip_length_follows_the_card(self):
        hw = importlib.import_module("hw_profile")
        self.assertEqual([hw.whole_clips(card(n, False)) for n in (8, 12, 16, 24, 32, 96)], [False] * 3 + [True] * 3)
        page = (REPO / "scripts/webui.html").read_text(encoding="utf-8")
        self.assertIn("__HELA3_WHOLE_CLIPS__", page)


class FaceTrack(unittest.TestCase):
    def test_no_face_is_pasted_on_a_head_that_looks_away(self):
        try:
            import cv2  # noqa: F401  (only in the mask environment)
        except ImportError:
            self.skipTest("needs opencv")
        seen = load("face_track").visibility([100] * 9, [1, 1, 1, -0.9, -1, -1, 0, None, 1])
        self.assertEqual((seen[0], seen[4], seen[-1]), (1.0, 0.0, 1.0))
        self.assertEqual(load("face_track").visibility([100] * 5 + [0] * 5)[-1], 0.0)

    def test_both_helpers_read_a_clip(self):
        """person_only.py and face_track.py share their workers; both have to get through a real clip (here one without a person)."""
        try:
            import cv2  # noqa: F401
            import mediapipe  # noqa: F401
        except ImportError:
            self.skipTest("needs opencv and mediapipe")
        scripts, model = REPO / "scripts", str(REPO / "scripts/models/selfie_multi.tflite")
        with tempfile.TemporaryDirectory() as d:
            clip = f"{d}/clip.mp4"
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=320x480:r=24:d=0.5", "-pix_fmt", "yuv420p", clip], check=True)
            for cmd in (["person_only.py", clip, f"{d}/out.mp4", "--frames", "9"], ["face_track.py", "cut", clip, d, "--frames", "9", "--model", model]):
                done = subprocess.run([sys.executable, str(scripts / cmd[0]), *cmd[1:]], capture_output=True, text=True)
                self.assertIn(done.returncode, (0, 2), done.stderr[-2000:])


class PromptExpansion(unittest.TestCase):
    answer = {"PICTURE 1": "A woman with round glasses", "KEEP 1": "face and hair must stay the same", "PICTURE 2": "the green jacket with a fox patch.",
              "KEEP 2": "color", "TARGET": "The target image shows " + "word " * 40, "FINISH": "Soft light.", "SUMMARY": "She walks.",
              "SHOT": "[Shot 1] " + "word " * 40 + "end. She stops. She stops.", "SOUNDSCAPE": "Wind.", "ASPECT_RATIO": "3:4"}

    @staticmethod
    def lines(d):
        return "Here it is:\n" + "\n".join(f"**{k}:** {v}" if "KEEP" in k else f"{k}: {v}" for k, v in d.items())

    def test_every_picture_gets_its_label(self):
        pe = load("prompt_expand")
        for kind in ("edit", "r2v"):
            prompt, ratio = pe.parse(kind, self.lines(self.answer), 2)
            for part in ("woman with round glasses in <Picture 1>", "<Subject 2>", "jacket with a fox patch in <Picture 2>"):
                self.assertIn(part, prompt)
            self.assertEqual(ratio, "3:4")
            self.assertNotIn("must stay", prompt)
        self.assertEqual((prompt.count("[Shot 1] word"), prompt.count("She stops.")), (1, 1))
        self.assertTrue(prompt.endswith("non_diegetic_music:\nN/A"))
        for bad in ({k: v for k, v in self.answer.items() if k != "PICTURE 2"}, {**self.answer, "SHOT": "too short"},
                    {**self.answer, "SUMMARY": "<Subject 5> walks"}):
            with self.assertRaises(ValueError):
                pe.parse("r2v", self.lines(bad), 2)

    def test_works_without_a_language_model(self):
        pe = load("prompt_expand")
        with mock.patch.object(pe, "ask", side_effect=OSError("down")), mock.patch("builtins.print"):
            for kind, n in (("t2i", 0), ("edit", 2), ("t2v", 0), ("i2v", 1), ("r2v", 3)):
                r = pe.expand(kind, "她穿着图2的外套", ["x.png"] * n)
                self.assertEqual(r["by"], "template")
                if kind in ("edit", "r2v"):
                    self.assertTrue(all(f"<Picture {i + 1}>" in r["prompt"] for i in range(n)))
            self.assertTrue(pe.expand("i2v", "x", ["x.png"])["prompt"].startswith("For the target video"))

    def test_language_model_stays_loaded_only_on_large_cards(self):
        pe = load("prompt_expand")
        for total, unloads in ((12, True), (32, True), (96, False)):
            calls = []
            with mock.patch.object(pe.hw_profile, "gpu", lambda: {"name": "x", "total": total, "desktop": False}), \
                    mock.patch.object(pe.urllib.request, "urlopen", lambda *a, **k: __import__("io").StringIO('{"models": [{"name": "m"}]}')), \
                    mock.patch.object(pe, "_post", lambda url, body, t: calls.append(body)), mock.patch.dict(pe.LOADED, {"name": "m"}):
                pe.release()
            self.assertEqual(bool(calls), unloads)

    def test_photo_description(self):
        pe = load("prompt_expand")
        good = "**PERSON:** A woman with short black hair and thin glasses, wearing a white shirt.\nPLACE: a plain grey wall in soft light."
        for answer, expected in ((good, True), ("A woman stands there.", False)):
            with mock.patch.object(pe, "chat", lambda *a: (answer, "m")), mock.patch.object(pe, "picture", lambda p: ""), \
                    mock.patch.object(pe, "release", lambda: None):
                got = pe.describe("x.png")
            self.assertEqual(bool(got), expected)
        with mock.patch.object(pe, "chat", lambda *a: (good, "m")), mock.patch.object(pe, "picture", lambda p: ""), \
                mock.patch.object(pe, "release", lambda: None):
            who, where = pe.describe("x.png")
        prompt = load("tela_engines").motion_v2_prompt(True, False, who, "", where)
        group = load("tela_engines").group_swap_prompt(True, ["the man", "the woman"], [who, None])
        self.assertIn("<Subject 1> is the woman with short black hair", group)
        self.assertIn("<Subject 2> is the person or character, shown in <Picture 2>.", group)
        self.assertIn("<Subject 1> is the woman with short black hair", prompt)
        self.assertIn("colors and light: plain grey wall in soft light.", prompt)

    def test_motion_prompts_keep_eyes_alive(self):
        te = load("tela_engines")
        for prompt in (te.motion_v2_prompt(True, False, "a person"), te.motion_v2_prompt(True, True, "a person"),
                       te.motion_lora_prompt(True, False, "a person"), te.motion_lora_prompt(True, True, "a person")):
            self.assertIn("natural blinking", prompt.lower())

    def test_recommended_model_goes_first(self):
        pe = load("prompt_expand")
        tags = {"models": [{"name": n, "size": s} for n, s in (("big-vl:13b", 9e9), ("ornith-1.5:9B", 6.6e9), ("huge:35b", 23e9))]}
        with mock.patch.object(pe.urllib.request, "urlopen", lambda *a, **k: mock.MagicMock(__enter__=lambda s: __import__("io").BytesIO(json.dumps(tags).encode()))), \
                mock.patch.object(pe, "_post", lambda *a, **k: {"capabilities": ["completion", "vision"]}):
            self.assertEqual(pe.ollama_model(True), "ornith-1.5:9B")

    def test_finished_prompts_are_left_alone(self):
        pe = load("prompt_expand")
        with mock.patch.object(pe, "ask", side_effect=AssertionError):
            text = "subject_definitions:\n<Subject 1> is ..."
            self.assertEqual(pe.expand("r2v", text, ["x.png"]), {"prompt": text, "aspect_ratio": None, "by": "user"})
            self.assertEqual(pe.expand("t2i", "一只猫", mode="off")["prompt"], "一只猫")

    def test_spoken_words_always_survive(self):
        pe = load("prompt_expand")
        line = "<d>[Chinese] 今天天气真好。</d>"
        request = "她对着镜头说：“今天天气真好。”"
        for end in ("", "She says LINE1.", "She (S1) says: “LINE1” and LINE1 again."):
            prompt, _ = pe.parse("t2v", self.lines({"SHOT": "word " * 40 + end}), 0, request)
            self.assertEqual((prompt.count(line), prompt.count("天气真好"), prompt.count("LINE")), (1, 1, 0), prompt)
            self.assertNotRegex(prompt, "[“”\"]")
        two = pe.parse("t2v", self.lines({"SHOT": "word " * 40 + "He says LINE1. She says LINE2."}), 0, "他说：“走了”，她喊：“早点回来！”")[0]
        self.assertIn("He says: <d>[Chinese] 走了</d>. She says: <d>[Chinese] 早点回来！</d>.", two)
        self.assertIn(line, pe.template("t2v", request, 0))
        self.assertEqual(pe.spoken("招牌上写着“慢半拍”"), [])

    def test_drawn_styles_skip_the_photo_lora(self):
        pe = load("prompt_expand")
        self.assertFalse(pe.wants_photo_look("水彩插画风格的猫"))
        self.assertTrue(pe.wants_photo_look("街上的猫"))


if __name__ == "__main__":
    unittest.main()
