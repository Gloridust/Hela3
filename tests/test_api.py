"""The OpenAI and Ark (Seedance) APIs, against a real server whose generation step is replaced by ffmpeg test pictures."""
import base64
import http.server
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_autodl import load  # noqa: E402

PNG = "color=c=blue:s=300x400"


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *map(str, args)], check=True)


class Server(unittest.TestCase):
    key = ""

    @classmethod
    def setUpClass(cls):
        cls.dir = Path(tempfile.mkdtemp())
        engines, video = load("tela_engines"), load("tela_video")
        for f in ("loras/" + engines.LORA_HEAD_SWAP, "loras/" + engines.LORA_MOTION_V2, "loras/" + video.PIKA, "diffusion_models/" + video.hw_profile.INT8,
                  *engines.UPSCALER_FILES["relayvsr"]):
            (cls.dir / f).parent.mkdir(exist_ok=True)
            (cls.dir / f).touch()
        for name in ("tela_image", "tela_video"):
            load(name, TELA_MODELS=str(cls.dir))
        load("api_compat", HELA3_API_KEY=cls.key)
        cls.web = load("webui", TELA_WEBUI_STATE=str(cls.dir), TELA_OUTPUT_DIR=str(cls.dir), TELA_MODELS=str(cls.dir), HELA3_API_KEY=cls.key)
        cls.web.ensure_dirs()
        cls.gate = threading.Event()  # jobs wait here, so a test can look at a running one
        cls.gate.set()
        cls.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), cls.web.Handler)
        cls.srv.daemon_threads = True
        cls.base = f"http://127.0.0.1:{cls.srv.server_port}"
        cls.quiet = [mock.patch.object(cls.web, "run_job", cls.fake_run), mock.patch.object(cls.web.Handler, "log_message", lambda *a: None)]
        for q in cls.quiet:
            q.start()
        for target in (cls.srv.serve_forever, cls.web.worker_loop, cls.web.API.watch):
            threading.Thread(target=target, daemon=True).start()
        cls.photo, cls.clip = cls.dir / "me.png", cls.dir / "dance.mp4"
        ffmpeg("-f", "lavfi", "-i", PNG, "-frames:v", 1, cls.photo)
        ffmpeg("-f", "lavfi", "-i", "testsrc2=s=320x568:r=24:d=4", "-f", "lavfi", "-i", "sine=d=4", "-shortest", cls.clip)

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()
        for q in cls.quiet:
            q.stop()
        shutil.rmtree(cls.dir, ignore_errors=True)

    @classmethod
    def fake_run(cls, job_id):
        """What the engine would leave behind, then the real finishing step."""
        web, job = cls.web, cls.web.find_job(job_id)
        p, out = job["params"], cls.web.OUT_ROOT / job_id
        out.mkdir(parents=True, exist_ok=True)
        web.update_job(job_id, status="running", started_at=time.time(), stage="生成视频中")
        while not cls.gate.wait(0.05):
            if job.get("cancel_requested"):
                return web.update_job(job_id, status="cancelled", finished_at=web.now_iso())
        if p.get("prompt") == "fail":
            return web.update_job(job_id, status="error", error="tela-video 退出码 1", log="x\nCUDA out of memory\n", finished_at=web.now_iso())
        if p["kind"] == "image":
            path = out / "image.png"
            ffmpeg("-f", "lavfi", "-i", "testsrc2=s=1536x2048", "-frames:v", 1, path)
        else:
            path = out / "v.mp4"
            ffmpeg("-f", "lavfi", "-i", "testsrc2=s=736x1280:r=24:d=1", "-f", "lavfi", "-i", "sine=d=1", "-shortest", path)
        path, last = web.finish_output(path, p.get("want") or {})
        outputs = [{"name": f.name, "label": "", "size": f.stat().st_size} for f in (path, last) if f]
        web.update_job(job_id, status="done", stage="完成", outputs=outputs, finished_at=web.now_iso())

    def call(self, path, body=None, method=None, headers=None, raw=False):
        """JSON request; returns (status, answer)."""
        data = json.dumps(body).encode() if isinstance(body, dict) else body
        head = {"Content-Type": "application/json", **({"Authorization": "Bearer " + self.key} if self.key else {}), **(headers or {})}
        req = urllib.request.Request(path if path.startswith("http") else self.base + path, data, head, method=method)
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                got = r.read()
                return r.status, got if raw else json.loads(got)
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read())

    def form(self, path, fields):
        body = b""
        for name, value in fields:
            extra = f'; filename="{Path(value).name}"' if isinstance(value, Path) else ""
            body += f'--XX\r\nContent-Disposition: form-data; name="{name}"{extra}\r\n\r\n'.encode() + (value.read_bytes() if extra else value.encode()) + b"\r\n"
        return self.call(path, body + b"--XX--\r\n", headers={"Content-Type": "multipart/form-data; boundary=XX"})

    def data_url(self, path=None, mime="image/png"):
        return f"data:{mime};base64," + base64.b64encode((path or self.photo).read_bytes()).decode()

    def params(self, ident):
        return self.web.find_job(ident.split("_", 1)[-1].removeprefix("cgt-"))["params"]

    def until(self, path, *states):
        for _ in range(800):
            answer = self.call(path)[1]
            if answer["status"] in states:
                return answer
            time.sleep(0.05)
        self.fail(answer)

    def shape(self, url):
        status, data = self.call(url, raw=True)
        self.assertEqual(status, 200)
        f = self.dir / "got.bin"
        f.write_bytes(data)
        out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,width,height", "-of", "csv=p=0", str(f)], capture_output=True, text=True).stdout
        return out.split()


class OpenAI(Server):
    def test_text_to_video(self):
        status, v = self.call("/v1/videos", {"model": "sora-2", "prompt": "一只猫", "seconds": "4", "size": "720x1280"})
        self.assertEqual((status, v["object"], v["model"], v["seconds"], v["size"]), (200, "video", "sora-2", "4", "720x1280"))
        p = self.params(v["id"])
        self.assertEqual((p["mode"], p["seconds"], p["upscale"], p["aspect"]), ("t2v", 4, "", "9:16"))
        v = self.until("/v1/videos/" + v["id"], "completed")
        self.assertEqual((v["progress"], v["size"], v["error"]), (100, "720x1280", None))
        self.assertEqual(self.shape(f"/v1/videos/{v['id']}/content"), ["video,720,1280", "audio"])
        self.assertEqual(self.shape(f"/v1/videos/{v['id']}/content?variant=thumbnail"), ["video,360,640"])
        self.assertEqual(self.call(f"/v1/videos/{v['id']}", method="DELETE")[1]["deleted"], True)
        self.assertEqual(self.call("/v1/videos/" + v["id"])[0], 404)

    def test_upscaling_only_for_larger_sizes(self):
        p = self.params(self.call("/v1/videos", {"prompt": "x"})[1]["id"])
        self.assertEqual((p["upscale"], p["size"], p["want"], p["seconds"]), ("", "", {}, 5))
        p = self.params(self.call("/v1/videos", {"prompt": "x", "size": "1080x1920"})[1]["id"])
        self.assertEqual((p["upscale"], p["want"]), ("relayvsr", {"w": 1080, "h": 1920}))

    def test_every_video_function(self):
        for model, mode, photos in (("hela3-motion", "motion", 1), ("hela3-swap", "swap", 2), ("hela3-face", "face", 1), ("hela3-upscale", "upscale", 0)):
            status, v = self.form("/v1/videos", [("model", model), ("prompt", "跳舞"), ("seconds", "2"), ("video", self.clip)] + [("input_reference[]", self.photo)] * photos)
            self.assertEqual(status, 200, v)
            p = self.params(v["id"])
            self.assertEqual((p["mode"], len(p["photos"]), p["frames"], p["prompt"], p["phone"]), (mode, photos, 56, "跳舞", False))
            self.assertEqual((p["replace_prompt"], p["merge_prompt"]), (True, False))
            self.assertIn("替换内置模板", v["notes"][0])

    def test_pictures(self):
        first = self.form("/v1/videos", [("prompt", "x"), ("input_reference", self.photo)])[1]
        self.assertEqual(self.params(first["id"])["mode"], "i2v")
        refs = self.call("/v1/videos", {"prompt": "x", "input_reference": [{"image_url": self.data_url()}] * 3})[1]
        self.assertEqual((self.params(refs["id"])["mode"], len(self.params(refs["id"])["photos"])), ("r2v", 3))
        fid = self.form("/v1/files", [("purpose", "vision"), ("file", self.photo)])[1]["id"]
        one = self.call("/v1/videos", {"prompt": "x", "input_reference": {"file_id": fid}, "hela3": {"mode": "r2v"}})[1]
        self.assertEqual(self.params(one["id"])["mode"], "r2v")

    def test_result_as_input_and_remix(self):
        v = self.until("/v1/videos/" + self.call("/v1/videos", {"prompt": "x"})[1]["id"], "completed")
        big = self.call("/v1/videos/edits", {"model": "hela3-upscale", "prompt": "", "video": {"id": v["id"]}})[1]
        self.assertEqual(self.params(big["id"])["mode"], "upscale")
        again = self.call(f"/v1/videos/{v['id']}/remix", {"prompt": "晚上"})[1]
        self.assertEqual((again["remixed_from_video_id"], self.params(again["id"])["seed"]), (v["id"], v["seed"]))

    def test_failure_and_cancel(self):
        v = self.until("/v1/videos/" + self.call("/v1/videos", {"prompt": "fail"})[1]["id"], "failed")
        self.assertIn("out of memory", v["error"]["message"])
        self.gate.clear()
        try:
            v = self.until("/v1/videos/" + self.call("/v1/videos", {"prompt": "slow"})[1]["id"], "in_progress")
            self.assertGreater(v["progress"], 0)
            self.assertEqual(self.call(f"/v1/videos/{v['id']}/content")[0], 409)
            self.call("/v1/videos/" + v["id"], method="DELETE")
            self.assertEqual(self.until("/v1/videos/" + v["id"], "failed")["error"]["code"], "cancelled")
        finally:
            self.gate.set()

    def test_list(self):
        ids = [self.call("/v1/videos", {"prompt": "x"})[1]["id"] for _ in range(3)]
        page = self.call("/v1/videos?limit=2")[1]
        self.assertEqual([v["id"] for v in page["data"]], ids[:0:-1])
        self.assertTrue(page["has_more"])
        self.assertEqual(self.call(f"/v1/videos?limit=1&after={page['last_id']}")[1]["data"][0]["id"], ids[0])

    def test_images(self):
        r = self.call("/v1/images/generations", {"model": "gpt-image-2.6-flare", "prompt": "猫", "size": "1024x1536", "n": 2, "output_format": "jpeg"})[1]
        self.assertEqual(len(r["data"]), 2)
        self.assertTrue(base64.b64decode(r["data"][0]["b64_json"]).startswith(b"\xff\xd8"))
        r = self.call("/v1/images/generations", {"prompt": "猫", "output_format": "webp", "response_format": "url"})
        if self.web.webp_writer():
            self.assertTrue(self.call(r[1]["data"][0]["url"], raw=True)[1].startswith(b"RIFF"))
        else:  # refused before anything is rendered
            self.assertEqual(r[0], 400)
        r = self.form("/v1/images/edits", [("model", "hela3-image-outfit"), ("prompt", ""), ("response_format", "url"), ("image[]", self.photo), ("image[]", self.photo)])[1]
        self.assertEqual(self.shape(r["data"][0]["url"]), ["video,1536,2048"])
        job = self.web.JOBS[0]["params"]
        self.assertEqual((job["preset"], job["quality"], len(job["refs"])), ("outfit", "hd", 2))

    def test_client_that_hangs_up_frees_the_queue(self):
        import socket
        self.gate.clear()
        try:
            s = socket.create_connection(("127.0.0.1", self.srv.server_port))
            body = b'{"prompt":"bye"}'
            s.sendall(b"POST /v1/images/generations HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n" % len(body) + body)
            for _ in range(100):
                job = next((j for j in self.web.JOBS if j["params"].get("prompt") == "bye"), None)
                if job:
                    break
                time.sleep(0.05)
            s.close()
            for _ in range(100):
                if job["status"] == "cancelled":
                    break
                time.sleep(0.05)
            self.assertEqual(job["status"], "cancelled")
        finally:
            self.gate.set()

    def test_refusals(self):
        for body, code in (({"model": "gpt-9", "prompt": "x"}, 404), ({"model": "hela3-image", "prompt": "x"}, 404), ({"prompt": ""}, 400), ({"prompt": "x", "size": "big"}, 400),
                           ({"prompt": "x", "seconds": "60"}, 400), ({"model": "hela3-motion", "prompt": "x"}, 400), ({"prompt": "x", "input_reference": {"image_url": "data:image/png;base64,aGVsbG8gd29ybGQgaGVsbG8="}}, 400),
                           ({"prompt": "x", "input_reference": {"image_url": "file:///etc/passwd"}}, 400), ({"prompt": "", "video": {"url": self.data_url(self.clip, "video/mp4")}}, 400),
                           ({"prompt": "x", "hela3": {"modules": [1]}}, 400)):
            status, answer = self.call("/v1/videos", body)
            self.assertEqual(status, code, (body, answer))
            self.assertEqual(set(answer["error"]), {"message", "type", "param", "code"})
        self.assertEqual(self.call("/v1/chat/completions", {})[0], 404)
        self.assertEqual(self.call("/v1/images/generations", {"prompt": "x", "mask": "y"})[0], 400)

    def test_other_web_pages_are_kept_out(self):
        self.assertEqual(self.call("/v1/videos", {"prompt": "x"}, headers={"Origin": "https://evil.example"})[0], 403)
        self.assertEqual(self.call("/v1/models", headers={"Host": "evil.example"})[0], 403)
        self.assertEqual(self.call("/v1/videos", b'{"prompt":"x"}', headers={"Content-Type": "text/plain"})[0], 400)
        self.assertEqual(self.call("/v1/models", headers={"Origin": self.base})[0], 200)


class Ark(Server):
    tasks = "/api/v3/contents/generations/tasks"

    def create(self, content, **more):
        return self.call(self.tasks, {"model": "doubao-seedance-2-0-260128", "content": content, **more})

    def test_resolution_follows_the_official_spelling(self):
        for given, want, upscale in ((None, 720, ""), ("720P", 720, ""), ("1080p", 1080, "relayvsr"), ("4K", 2160, "relayvsr")):
            t = self.create([{"type": "text", "text": "x"}], ratio="Adaptive", **({"resolution": given} if given else {}))[1]
            p = self.params(t["id"])
            self.assertEqual((p["want"].get("short"), p["upscale"], p["api"]["resolution"]), (want, upscale, (given or "720p").lower()))
        self.assertEqual(self.create([{"type": "text", "text": "x"}], resolution="2k")[0], 400)
        self.assertEqual(self.create([{"type": "text", "text": "x"}], output_format="mov")[0], 400)

    def test_text_with_flags(self):
        status, t = self.create([{"type": "text", "text": "小猫打哈欠 --rs 720p --rt 16:9 --dur 4 --wm true"}], return_last_frame=True, seed=7)
        self.assertEqual((status, list(t)), (200, ["id"]))
        p = self.params(t["id"])
        self.assertEqual((p["prompt"], p["seconds"], p["seed"], p["upscale"], p["want"]), ("小猫打哈欠", 4, 7, "", {"w": 1280, "h": 720, "last_frame": True}))
        t = self.until(f"{self.tasks}/{t['id']}", "succeeded")
        self.assertEqual((t["resolution"], t["ratio"], t["seed"], t["error"], t["model"]), ("720p", "16:9", 7, None, "doubao-seedance-2-0-260128"))
        self.assertEqual(self.shape(t["content"]["video_url"]), ["video,1280,720", "audio"])
        self.assertEqual(self.shape(t["content"]["last_frame_url"]), ["video,1280,720"])
        self.assertEqual(self.call(f"{self.tasks}/{t['id']}", method="DELETE"), (200, {}))
        self.assertEqual(self.call(f"{self.tasks}/{t['id']}")[0], 404)

    def test_roles(self):
        pic, clip = {"type": "image_url", "image_url": {"url": self.data_url()}}, {"type": "video_url", "video_url": {"url": self.data_url(self.clip, "video/mp4")}, "role": "reference_video"}
        text = {"type": "text", "text": "x"}
        for content, model, mode, n in (([text, pic], None, "i2v", 1), ([text, {**pic, "role": "first_frame"}, {**pic, "role": "last_frame"}], None, "i2v", 2),
                                        ([text] + [{**pic, "role": "reference_image"}] * 3, None, "r2v", 3), ([{**pic, "role": "reference_image"}, clip], "hela3-motion", "motion", 1),
                                        ([{**pic, "role": "reference_image"}] * 2 + [clip], "hela3-swap", "swap", 2), ([pic, clip], "hela3-face", "face", 1), ([clip], "hela3-upscale", "upscale", 0)):
            status, t = self.create(content, **({"model": model} if model else {}))
            self.assertEqual(status, 200, t)
            p = self.params(t["id"])
            self.assertEqual((p["mode"], len(p["photos"])), (mode, n))
        for content, extra, use in (([text, clip], {}, "auto"), ([text, {**pic, "role": "reference_image"}, clip], {"hela3": {"video_use": "edit", "sound": "none"}}, "edit")):
            status, t = self.create(content, **extra)
            self.assertEqual(status, 200, t)
            p = self.params(t["id"])
            self.assertEqual((p["mode"], len(p["photos"]), p["video_use"], bool(p["video"]["path"]), p["seconds"]), ("v2v", len(content) - 2, use, True, None))
        for content in ([text, pic, {**pic, "role": "reference_image"}], [text, {**pic, "role": "last_frame"}], [clip], [], [text, {"type": "audio_url", "audio_url": {"url": "x"}}]):
            status, answer = self.create(content)
            self.assertEqual((status, answer["error"]["code"]), (400, "InvalidParameter"), content)

    def test_no_sound(self):
        t = self.create([{"type": "text", "text": "x"}], generate_audio=False)[1]
        self.assertTrue(self.params(t["id"])["silent"])
        t = self.create([{"type": "video_url", "video_url": {"url": self.data_url(self.clip, "video/mp4")}}], model="hela3-upscale", generate_audio=False)[1]
        self.assertEqual(self.shape(self.until(f"{self.tasks}/{t['id']}", "succeeded")["content"]["video_url"]), ["video,736,1280"])

    def test_list_and_callback(self):
        got = []

        class Hook(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                got.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                self.send_response(200)
                self.end_headers()

            def log_message(self, *a):
                pass
        hook = http.server.HTTPServer(("127.0.0.1", 0), Hook)
        threading.Thread(target=hook.serve_forever, daemon=True).start()
        t = self.create([{"type": "text", "text": "x"}], callback_url=f"http://127.0.0.1:{hook.server_port}/")[1]
        for _ in range(100):
            if got and got[-1]["status"] == "succeeded":
                break
            time.sleep(0.05)
        hook.shutdown()
        hook.server_close()
        self.assertEqual((got[-1]["id"], got[-1]["status"]), (t["id"], "succeeded"))
        listed = self.call(f"{self.tasks}?filter.status=succeeded&filter.task_ids={t['id']}")[1]
        self.assertEqual((listed["total"], listed["items"][0]["id"]), (1, t["id"]))

    def test_images(self):
        r = self.call("/api/v3/images/generations", {"model": "doubao-seedream-5-5-261028", "prompt": "猫", "size": "1K", "watermark": False, "image": self.data_url()})[1]
        self.assertEqual((r["data"][0]["size"], r["usage"]["generated_images"]), ("886x1182", 1))
        self.assertEqual(self.shape(r["data"][0]["url"]), ["video,886,1182"])


class WithKey(Server):
    key = "secret-key"

    def test_key(self):
        self.assertEqual(self.call("/v1/models", headers={"Authorization": "Bearer nope"})[0], 401)
        self.assertEqual(self.call("/v1/models", headers={"Host": "api.example.com", "Origin": "https://app.example.com"})[0], 200)
        r = self.call("/v1/images/generations", {"prompt": "x", "response_format": "url"})[1]["data"][0]["url"]
        none = {"Authorization": ""}
        self.assertEqual(self.call(r, headers=none, raw=True)[0], 200)
        self.assertEqual(self.call(r[:-1] + ("0" if r[-1] != "0" else "1"), headers=none)[0], 403)


del Server  # only a base class

if __name__ == "__main__":
    unittest.main()
