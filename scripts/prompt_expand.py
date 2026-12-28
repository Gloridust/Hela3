#!/usr/bin/env python3
"""Turn a short request in any language into the long English prompt the H3 models expect.

H3 and H3-Image were trained on detailed, structured captions; a one-line prompt gives stiff, plain results.
A language model writes the caption (and looks at the reference pictures). Without one, a built-in template is used.

Which language model: $HELA3_LLM_URL (OpenAI-compatible, e.g. http://127.0.0.1:8000/v1) with $HELA3_LLM_MODEL and
optionally $HELA3_LLM_KEY; otherwise a local Ollama. HELA3_LLM=off switches it off.
"""
import argparse
import base64
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

RATIOS = ("1:1", "5:4", "4:3", "3:2", "16:9", "21:9", "4:5", "3:4", "2:3", "9:16")
KINDS = ("t2i", "edit", "t2v", "i2v", "r2v")
OLLAMA = os.environ.get("OLLAMA_HOST") or "127.0.0.1:11434"
OLLAMA = OLLAMA if OLLAMA.startswith("http") else "http://" + OLLAMA.replace("0.0.0.0", "127.0.0.1")

LOADED = {}  # the Ollama model this process used

PHOTO = "natural unretouched skin with visible pores, real fabric and material texture, believable natural light, no plastic sheen"

COMMON = f"""Rules for every answer:
- The request may be in any language. Answer in English. Keep every fact the user gave: subject, number, age, colour, action, place, style, words to be shown.
- Fill in what is missing with concrete, visible, physically plausible detail that fits the request. Never contradict it: rain means no sunshine.
- Unless the user asks for another style (anime, 3D, painting, ...), it is a real photograph or live-action footage: {PHOTO}. If the user asks for another style, follow that style and leave the photographic wording out.
- Never invent text, captions, signs, logos, watermarks or brand names. Text the user asks for goes in double quotes, unchanged.
- Never add speech the user did not ask for. Never guess names or ethnicity.
- aspect_ratio is one of {', '.join(RATIOS)}: vertical for one standing person, a tall object or a phone video, horizontal for landscapes, groups and movement to the side, otherwise 4:5, 1:1 or 4:3.
- Answer with one JSON object with exactly these keys:"""

SUBJECTS = """- subjects: a list with one entry for every attached picture, in order. picture: its number. what: 12-30 words, a noun phrase that starts with "the" and names 4-7 distinctive visible features of the person, garment, object or place that the request takes from this picture (colour, material, shape, hair, glasses, marks, patches). keep: 6-20 words, the features that must stay the same; for a person: identity, facial features, hairstyle, glasses and marks, skin tone and body proportions."""

LABELS = "Call them <Subject 1> (from picture 1), <Subject 2> (from picture 2) and so on every time you mention them."

T2I = ("""You write prompts for a text-to-image model that needs a detailed description of the finished picture.""", """- prompt: one paragraph of 150-260 words: kind of picture and camera angle; main subject with appearance, clothing, pose, hands and gaze; what stands in the foreground, middle and background and where (left, right, upper, lower); materials and surface detail; light source, direction and colour; lens and depth of field; mood.""")

EDIT = ("You turn a short request plus reference pictures into a description for a reference-based image model. Look at every picture closely.", SUBJECTS + """
- target: 60-120 words that start with "The target image shows": who does what, where, wearing or holding what; framing (say how much of the person is visible), pose, hands and gaze. """ + LABELS + """ If the request edits one picture (other clothes, another background, one object changed), say that framing, pose, hands, expression and everything the request does not name stay identical to that picture.
- finish: 40-90 words: lens, light source and direction, contact and shadows, skin, fabric and material texture. When the place changes, the light on the person matches the new place.""")

SHOT = """- shot: 150-260 words: style and framing first, then subject appearance and position, place, light, then the action in the order it happens from the first to the last second. About one simple action per 2 seconds. Every movement has a cause, weight and contact. The camera as a plain sentence with type, amplitude and speed, e.g. "The camera pushes in with small amplitude at slow speed." One continuous shot, unless the user asks for cuts; a later shot starts with "[Shot 2] At 00:03.500, the camera cuts to". Speech only if the user gives the words: The young woman with a soft voice (S1) says: <d>[Chinese] exact words</d>
- soundscape: 1-3 sentences about ambience and physical sounds.
- music: 1-2 sentences about instruments and tempo, or N/A when music is not wanted or does not fit."""

T2V = ("You write prompts for a text-to-video model with sound.", SHOT)
I2V = ("You write prompts for an image-to-video model with sound. The attached picture is the first frame of the video. Look at it closely.", SHOT + """
- In shot, begin with what the picture shows (style, subject, clothing, composition, place), call it <Picture 1>, and say that appearance, clothing, objects and place stay unchanged; then describe what happens next. Do not describe anything as already different from the picture. A second attached picture is the last frame, <Picture 2>: describe the continuous way from the first to the last.""")
R2V = ("You turn a short request plus reference pictures into a description for a reference-to-video model with sound. Look at every picture closely.",
       SUBJECTS + "\n- summary: one or two sentences: who does what, where, wearing or holding what. " + LABELS + "\n" + SHOT + "\n- In shot use the same labels.")

SYSTEM = {"t2i": T2I, "edit": EDIT, "t2v": T2V, "i2v": I2V, "r2v": R2V}
KEYS = {"t2i": ("prompt",), "edit": ("target", "finish"), "t2v": ("shot", "soundscape", "music"),
        "i2v": ("shot", "soundscape", "music"), "r2v": ("summary", "shot", "soundscape", "music")}
FINISHED = ("integrated_multimodal_description:", "subject_definitions:", "is <subject 1>", "detailed_description:")


def is_finished(text):
    """Already a full prompt: written by hand or by an earlier expansion."""
    low = text.lower()
    return any(m in low for m in FINISHED) or (len(text.split()) >= 110 and text.isascii())


def wants_photo_look(text):
    """False when the request names a style that a photographic LoRA would fight."""
    return not re.search(r"anime|manga|cartoon|illustration|painting|watercolou?r|sketch|pixel art|3d (cg|render|cartoon)|claymation|"
                         r"low.?poly|comic|vector|logo|icon|动漫|动画|二次元|漫画|卡通|插画|水彩|油画|国画|素描|像素|黏土|粘土|3d|图标|手绘",
                         text, re.I)


def _post(url, body, timeout, headers=None):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json", **(headers or {})})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def ollama_model(images):
    """$HELA3_LLM_MODEL, or the installed chat model of a size that fits next to the desktop (prefers one that can see)."""
    with urllib.request.urlopen(OLLAMA + "/api/tags", timeout=3) as r:
        models = [m for m in json.load(r).get("models", []) if "embed" not in m["name"]]
    want = os.environ.get("HELA3_LLM_MODEL")
    if want:
        return next((m["name"] for m in models if m["name"] in (want, want + ":latest")), None)
    fits = sorted((m for m in models if 2.5e9 <= m["size"] <= 13e9), key=lambda m: -m["size"])
    for m in fits:
        caps = _post(OLLAMA + "/api/show", {"model": m["name"]}, 5).get("capabilities", [])
        if "completion" in caps and ("vision" in caps or not images):
            return m["name"]
    return None


def picture(path, side=768):
    return base64.b64encode(subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-vf", f"scale='min({side},iw)':'min({side},ih)':force_original_aspect_ratio=decrease",
         "-frames:v", "1", "-q:v", "3", "-f", "image2pipe", "-c:v", "mjpeg", "-"], capture_output=True, check=True).stdout).decode()


def schema(kind, n):
    text = {"type": "string"}
    props = {k: text for k in KEYS[kind]}
    if kind in ("edit", "r2v"):
        subject = {"type": "object", "properties": {"picture": {"type": "integer"}, "what": text, "keep": text}, "required": ["picture", "what", "keep"]}
        props = {"subjects": {"type": "array", "items": subject, "minItems": n, "maxItems": n}, **props}
    props["aspect_ratio"] = {"type": "string", "enum": list(RATIOS)}
    return {"type": "object", "properties": props, "required": list(props)}


def ask(kind, request, images, seconds, aspect, timeout=180):
    """One call to the language model; returns (answer text, model name) or None when there is none."""
    system = SYSTEM[kind][0] + "\n\n" + COMMON + "\n" + SYSTEM[kind][1] + "\n- aspect_ratio: \"W:H\""
    note = [f"There are {len(images)} attached pictures: " + ", ".join(f"<Picture {i + 1}>" for i in range(len(images))) + "."] if images else []
    if kind in ("t2v", "i2v", "r2v"):
        note.append(f"Video duration: {seconds:g} seconds.")
    if aspect:
        note.append(f"The user chose the aspect ratio {aspect}; compose for it and return it.")
    user = "\n".join(note + [f"Request: {request}"])
    pics = [picture(p) for p in images]
    url = os.environ.get("HELA3_LLM_URL")
    if url:
        key = os.environ.get("HELA3_LLM_KEY")
        content = [{"type": "text", "text": user}] + [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + p}} for p in pics]
        model = os.environ.get("HELA3_LLM_MODEL") or "default"
        r = _post(url.rstrip("/") + "/chat/completions",
                  {"model": model, "temperature": 0.5, "max_tokens": 2500,
                   "messages": [{"role": "system", "content": system}, {"role": "user", "content": content if pics else user}]},
                  timeout, {"Authorization": "Bearer " + key} if key else None)
        return r["choices"][0]["message"]["content"], model
    model = ollama_model(bool(images))
    if not model:
        return None
    LOADED["name"] = model
    r = _post(OLLAMA + "/api/chat",
              {"model": model, "stream": False, "think": False, "keep_alive": 60,
               "options": {"num_ctx": 8192, "temperature": 0.5, "num_predict": 1600},
               "format": schema(kind, len(images)),
               "messages": [{"role": "system", "content": system},
                            {"role": "user", "content": user, **({"images": pics} if pics else {})}]}, timeout)
    return r["message"]["content"], model


def parse(kind, text, n_images):
    """The JSON answer assembled into (prompt, ratio); raises ValueError when something the model needs is missing."""
    m = re.search(r"\{.*\}", re.sub(r"<think>.*?</think>", "", text, flags=re.S), re.S)
    data = json.loads(m.group(0), strict=False) if m else {}
    f = {k: " ".join(str(data.get(k) or "").split()) for k in KEYS[kind]}
    main = {"t2i": "prompt", "edit": "target"}.get(kind, "shot")
    if len(f[main].split()) < 35:
        raise ValueError("the description is too short")
    subjects = []
    if kind in ("edit", "r2v"):
        for i, sub in enumerate(data.get("subjects") or []):
            what, keep = (" ".join(str(sub.get(k) or "").split()).strip(" .,") for k in ("what", "keep"))
            if len(what.split()) < 3:
                raise ValueError(f"picture {i + 1} is not described")
            subjects.append((re.sub(r"^(The|A|An|a|an) ", "the ", what), keep or "color, shape, material and details"))
        if len(subjects) != n_images:
            raise ValueError(f"{len(subjects)} of {n_images} pictures described")
    names = [int(k) for v in f.values() for k in re.findall(r"<(?:Picture|Subject) (\d+)>", v)]
    if any(not 1 <= k <= n_images for k in names):
        raise ValueError("a picture is named that does not exist")
    shot = "[Shot 1] " + re.sub(r"^\[Shot 1\]\s*", "", f.get("shot", ""))
    if kind == "t2i":
        prompt = f["prompt"]
    elif kind == "edit":
        prompt = " ".join([f"{w[0].upper() + w[1:]} in <Picture {i + 1}> is <Subject {i + 1}>." for i, (w, _) in enumerate(subjects)] + [f["target"]]
                          + [f"<Subject {i + 1}> is fully preserved: {k} remain exactly the same." for i, (_, k) in enumerate(subjects)] + [f["finish"]])
    elif kind == "r2v":
        prompt = ("subject_definitions:\n" + "\n".join(f"<Subject {i + 1}> is {w} in <Picture {i + 1}>." for i, (w, _) in enumerate(subjects))
                  + f"\n\nsummary:\n[reference generation] {f['summary']}\n\nretention_analysis:\n"
                  + "\n".join(f"<Subject {i + 1}> (appears in [Shot 1]): fully_preserved - {k} stay the same in every frame." for i, (_, k) in enumerate(subjects))
                  + f"\n\ndetailed_description:\n{shot}\n\noverall_soundscape:\n{f['soundscape'] or 'N/A'}\n\nnon_diegetic_music:\n{f['music'] or 'N/A'}")
    else:
        prompt = f"integrated_multimodal_description: {shot}\n\noverall_soundscape: {f['soundscape'] or 'N/A'}\n\nnon_diegetic_music: {f['music'] or 'N/A'}"
    ratio = data.get("aspect_ratio")
    return prompt, ratio if ratio in RATIOS else None


def release():
    """Hand the language model's graphics memory back before rendering starts."""
    if not os.environ.get("HELA3_LLM_URL"):
        try:
            for m in json.load(urllib.request.urlopen(OLLAMA + "/api/ps", timeout=3)).get("models", []):
                if m["name"] == LOADED.get("name"):
                    _post(OLLAMA + "/api/generate", {"model": m["name"], "keep_alive": 0}, 20)
        except (OSError, ValueError):
            pass


def template(kind, request, n_images):
    """What we can do without a language model: the right structure around the user's own words."""
    request = re.sub(r"(?:\bpicture|图片?)\s*([1-9])", r"<Picture \1>", request.strip().rstrip(".。") + ".", flags=re.I).replace("<<Picture", "<Picture").replace(">>", ">")
    look = PHOTO if wants_photo_look(request) else "consistent style, clean detail"
    pics = [f"<Picture {i + 1}>" for i in range(n_images)]
    if kind == "t2i":
        return f"{request} Highly detailed, clear main subject, considered composition with foreground and background, {look}. No text or watermark."
    if kind == "edit":
        return (" ".join(f"The main subject of {p} is <Subject {i + 1}>." for i, p in enumerate(pics)) + f" The target image shows: {request} "
                + "Every person keeps exactly the same identity, facial features, hairstyle, glasses and marks, skin tone and body proportions; "
                  "every garment, object and place keeps its color, material, shape and details. Only what the request names changes; everything "
                  f"else stays identical to <Picture 1>. Natural contact and shadows, one light direction, {look}.")
    if kind in ("t2v", "i2v"):
        start = "The scene continues from <Picture 1>, keeping its people, clothing, objects, place and light unchanged. " if kind == "i2v" else ""
        return (f"integrated_multimodal_description: [Shot 1] {start}{request} One continuous shot with smooth, physically believable movement, {look}.\n\n"
                "overall_soundscape: Natural ambience and physical sounds that match the action.\n\nnon_diegetic_music: N/A")
    return ("subject_definitions:\n" + "\n".join(f"<Subject {i + 1}> is the main subject of {p}." for i, p in enumerate(pics))
            + f"\n\nsummary:\n[reference generation] {request}\n\nretention_analysis:\n"
            + "\n".join(f"<Subject {i + 1}> (appears in [Shot 1]): fully_preserved - identity, shape, color, material and details stay the same in every frame."
                        for i in range(n_images))
            + f"\n\ndetailed_description:\n[Shot 1] {request} One continuous shot with smooth, physically believable movement, {look}.\n\n"
              "overall_soundscape:\nNatural ambience and physical sounds that match the action.\n\nnon_diegetic_music:\nN/A")


def frame_line(seconds, last):
    """First line the model expects when pictures are exact frames (official prompt guide)."""
    if last:
        return ("How the reference pictures align with the target video — Picture 1 (from Shot 1) aligns with the 0.00-second mark of the target "
                f"video; Picture 2 (from Shot 1) aligns with the {seconds:.2f}-second mark of the target video.\n\n")
    return "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.\n\n"


def expand(kind, request, images=(), seconds=5.0, aspect=None, mode="auto"):
    """-> {"prompt", "aspect_ratio" (or None), "by": "user" | "template" | model name}. mode: auto | off (use the text as it is)."""
    images, request = list(images), request.strip()
    done = {"prompt": request, "aspect_ratio": None, "by": "user"}
    if mode != "off" and not is_finished(request):
        done = {"prompt": template(kind, request, len(images)), "aspect_ratio": None, "by": "template"}
        if (os.environ.get("HELA3_LLM") or "").lower() != "off":
            for attempt in (1, 2):
                try:
                    started = time.time()
                    answer = ask(kind, request, images, seconds, aspect)
                    if answer is None:
                        break
                    prompt, ratio = parse(kind, answer[0], len(images))
                    done = {"prompt": prompt, "aspect_ratio": ratio, "by": answer[1]}
                    print(f"[time] prompt {time.time() - started:.1f}s", flush=True)
                    break
                except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as e:
                    print(f"[prompt] 第 {attempt} 次自动扩写没成功：{e}", flush=True)
                    if isinstance(e, urllib.error.URLError) and not isinstance(e, urllib.error.HTTPError):
                        break  # nothing is listening
            release()
            if done["by"] == "template":
                print("[prompt] 没有可用的语言模型，改用内置模板，效果会差一些。推荐：ollama pull qwen3.5:9b", flush=True)
    if kind == "i2v" and not re.match(r"(For the target video|How the reference pictures)", done["prompt"]):
        done["prompt"] = frame_line(seconds, len(images) > 1) + done["prompt"]
    return done


def main():
    ap = argparse.ArgumentParser(description="Expand a short request into an H3 prompt")
    ap.add_argument("kind", choices=KINDS)
    ap.add_argument("request")
    ap.add_argument("--image", action="append", default=[])
    ap.add_argument("--seconds", type=float, default=5)
    ap.add_argument("--aspect", choices=RATIOS)
    a = ap.parse_args()
    r = expand(a.kind, a.request, a.image, a.seconds, a.aspect)
    print(f"[prompt] by {r['by']}, aspect {r['aspect_ratio']}\n{r['prompt']}")


if __name__ == "__main__":
    sys.exit(main())
