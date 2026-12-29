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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hw_profile  # noqa: E402

RATIOS = ("1:1", "5:4", "4:3", "3:2", "16:9", "21:9", "4:5", "3:4", "2:3", "9:16")
KINDS = ("t2i", "edit", "t2v", "i2v", "r2v", "v2v")
OLLAMA = os.environ.get("OLLAMA_HOST") or "127.0.0.1:11434"
OLLAMA = OLLAMA if OLLAMA.startswith("http") else "http://" + OLLAMA.replace("0.0.0.0", "127.0.0.1")

LOADED = {}  # the Ollama model this process used

PHOTO = "natural unretouched skin with visible pores, real fabric and material texture, believable natural light, no plastic sheen"

COMMON = f"""Rules for every answer:
- The request may be in any language. Answer in English only, except for words that are shown or spoken. Keep every fact the user gave: subject, number, age, colour, action, place, style, words to be shown.
- Fill in what is missing with concrete, visible, physically plausible detail that fits the request. Never contradict it: rain means no sunshine.
- Unless the user asks for another style (anime, 3D, painting, ...), it is a real photograph or live-action footage: {PHOTO}. If the user asks for another style, follow that style and leave the photographic wording out.
- Clothes and accessories taken from a picture are already worn or held from the start; nobody puts them on, unless the request says so.
- Never invent text, captions, signs, logos, watermarks or brand names. Text the user asks for goes in double quotes, unchanged.
- Never add people, animals or speech that the request does not mention. Never guess names or ethnicity. Never repeat a sentence.
- aspect_ratio is one of {', '.join(RATIOS)}: vertical for one standing person, a tall object or a phone video, horizontal for landscapes, groups and movement to the side, otherwise 4:5, 1:1 or 4:3.
- Answer in plain text with exactly the following lines and nothing else. Every line starts with its label in capitals and a colon:"""

SUBJECTS = "%PICTURES%"  # filled in with one PICTURE and one KEEP line per attached picture


def spoken(request):
    """Lines of dialogue in the request, in the form the model expects: 她说：“你好” -> <d>[Chinese] 你好</d>"""
    said = re.findall(r"(?:[说喊问讲唱道]|台词|\b(?:says?|said|asks?|shouts?|sings?))\s*[:：,，]?\s*[\"“「『](.+?)[\"”」』]", request, re.I)
    return [f"<d>[{'Japanese' if re.search('[ぁ-ヿ]', t) else 'Chinese' if re.search('[一-鿿]', t) else 'English'}] {t}</d>" for t in said]


def with_speech(shot, request):
    """Put the spoken words back for LINE1, LINE2, ... Written in quotation marks they would be drawn into the picture as subtitles."""
    for k, line in enumerate(spoken(request), 1):
        first, *more = re.split(rf"[:,]?\s*[\"“'(\[]*\bLINE\s?{k}\b[\"”')\]]*", shot)
        shot = f"{first}: {line}" + "it".join(more) if more else (
            f"{shot} Looking up, the {'main person' if k == 1 else 'other person'} says in a natural, clear voice (S{min(k, 2)}): {line}")
    return shot


def subject_lines(n):
    return "\n".join(
        f"PICTURE {i}: the ... (12-30 words: 4-7 distinctive visible features of the person, garment, object or place that is taken from "
        f"attached picture {i}: colour, material, shape, hair, glasses, marks, patches)\n"
        f"KEEP {i}: ... (6-20 words: what of it must stay the same; for a person: identity, facial features, hairstyle, glasses and marks, "
        "skin tone, body proportions)" for i in range(1, n + 1))


LABELS = "Call them <Subject 1> (from picture 1), <Subject 2> (from picture 2) and so on every time you mention them."

T2I = ("""You write prompts for a text-to-image model that needs a detailed description of the finished picture.""", """PROMPT: one paragraph of 150-260 words: kind of picture and camera angle; main subject with appearance, clothing, pose, hands and gaze; what stands in the foreground, middle and background and where (left, right, upper, lower); materials and surface detail; light source, direction and colour; lens and depth of field; mood.""")

EDIT = ("You turn a short request plus reference pictures into a description for a reference-based image model. Look at every picture closely.", SUBJECTS + """
TARGET: 60-120 words that start with "The target image shows": who does what, where, wearing or holding what; framing (say how much of the person is visible), pose, hands and gaze. """ + LABELS + """ If the request edits one picture (other clothes, another background, one object changed), say that framing, pose, hands, expression and everything the request does not name stay identical to that picture.
FINISH: 40-90 words: lens, light source and direction, contact and shadows, skin, fabric and material texture. Do not describe the people, clothes and objects a second time. When the place changes, the light on the person matches the new place.""")

SHOT = """SHOT: 150-260 words: style and framing first, then subject appearance and position, place, light, then the action in the order it happens from the first to the last second. About one simple action per 2 seconds. Every movement has a cause, weight and contact. The camera as a plain sentence with type, amplitude and speed, e.g. "The camera pushes in with small amplitude at slow speed." One continuous shot, unless the user asks for cuts; a later shot starts with "[Shot 2] At 00:03.500, the camera cuts to".
SOUNDSCAPE: at most 40 words about ambience and physical sounds, no voices.
MUSIC: at most 25 words about instruments and tempo, or N/A when music is not wanted or does not fit."""

T2V = ("You write prompts for a text-to-video model with sound.", SHOT)
I2V = ("You write prompts for an image-to-video model with sound. The attached picture is the first frame of the video. Look at it closely.", SHOT + """
- In SHOT, begin with what the picture shows (style, subject, clothing, composition, place), call it <Picture 1>, and say that appearance, clothing, objects and place stay unchanged; then describe what happens next. Do not describe anything as already different from the picture. A second attached picture is the last frame, <Picture 2>: describe the continuous way from the first to the last.""")
R2V = ("You turn a short request plus reference pictures into a description for a reference-to-video model with sound. Look at every picture closely.",
       SUBJECTS + "\nSUMMARY: one or two sentences: who does what, where, wearing or holding what. " + LABELS + "\n" + SHOT + "\n- In SHOT use the same labels.")

V2V = ("""You turn a request about a source video, sometimes with reference pictures, into a description for a video model with sound that sees the same material.
The first attached image is a sheet with frames of the source video <Video 1> in time order, read left to right, then top to bottom. It is one continuous video: never mention the sheet, a grid or panels. Look closely at who moves how.""",
       """TASK: EDIT or NEW. EDIT: the result is still this video and only something in it changes (other background, clothes, object, weather, light, style, something added or removed). NEW: a different video that only borrows something from this one (movement, camera, composition, rhythm, mood). When unclear: EDIT.
SOURCE: 25-60 words: what <Video 1> shows: people with hair and clothing, place, light, framing and camera movement.
VIDEO_KEEP: 10-35 words: for EDIT everything of <Video 1> that stays as it is; for NEW only what is borrowed from it.
""" + SUBJECTS + """
SUMMARY: one or two sentences saying what is different from <Video 1> (EDIT) or what the new video shows (NEW), with the concrete look of everything new. """
       + LABELS.replace("Call them", "Call things taken from pictures") + "\n" + SHOT + """
- SHOT describes the finished video, not the source and not the act of changing it: nothing transforms on screen, the change is there from the first frame. For EDIT follow the frames: the same people, poses, gestures, turns, framing and camera at the same moments. Never describe what was replaced or removed. For NEW do not bring in people, clothes or places of <Video 1> that the request does not ask for.""")

SYSTEM = {"t2i": T2I, "edit": EDIT, "t2v": T2V, "i2v": I2V, "r2v": R2V, "v2v": V2V}
KEYS = {"t2i": ("prompt",), "edit": ("target", "finish"), "t2v": ("shot", "soundscape", "music"),
        "i2v": ("shot", "soundscape", "music"), "r2v": ("summary", "shot", "soundscape", "music"),
        "v2v": ("task", "source", "video_keep", "summary", "shot", "soundscape", "music")}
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


RECOMMENDED = "ornith-1.5:9b"  # what the defaults were tuned with; other models work, with other results


def ollama_model(images):
    """$HELA3_LLM_MODEL, else the recommended model, else the largest installed one that fits next to the desktop and can see."""
    with urllib.request.urlopen(OLLAMA + "/api/tags", timeout=3) as r:
        models = [m for m in json.load(r).get("models", []) if "embed" not in m["name"]]
    want = os.environ.get("HELA3_LLM_MODEL")
    if want:
        return next((m["name"] for m in models if m["name"] in (want, want + ":latest")), None)
    fits = sorted((m for m in models if 2.5e9 <= m["size"] <= 13e9), key=lambda m: (m["name"].lower() != RECOMMENDED, -m["size"]))
    for m in fits:
        caps = _post(OLLAMA + "/api/show", {"model": m["name"]}, 5).get("capabilities", [])
        if "completion" in caps and ("vision" in caps or not images):
            return m["name"]
    return None


def writer():
    """Name of the language model that will expand requests, or None when only the built-in template is left."""
    if (os.environ.get("HELA3_LLM") or "").lower() == "off":
        return None
    if os.environ.get("HELA3_LLM_URL"):
        return os.environ.get("HELA3_LLM_MODEL") or "default"
    try:
        return ollama_model(True)
    except (OSError, ValueError, KeyError):
        return None


def picture(path, side=768):
    return base64.b64encode(subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-vf", f"scale='min({side},iw)':'min({side},ih)':force_original_aspect_ratio=decrease",
         "-frames:v", "1", "-q:v", "3", "-f", "image2pipe", "-c:v", "mjpeg", "-"], capture_output=True, check=True).stdout).decode()


def frame_sheet(video, seconds, count=8):
    """Evenly spaced frames of the first seconds of a clip on one picture, for the language model."""
    return base64.b64encode(subprocess.run(
        ["ffmpeg", "-v", "error", "-t", f"{seconds:.3f}", "-i", str(video), "-vf",
         f"fps={count / seconds:.5f}:round=up,scale=384:384:force_original_aspect_ratio=decrease,tile={(count + 1) // 2}x2:padding=6:color=white",
         "-frames:v", "1", "-q:v", "3", "-f", "image2pipe", "-c:v", "mjpeg", "-"], capture_output=True, check=True).stdout).decode()


def ask(kind, request, images, seconds, aspect, timeout=180, video=None, use="auto"):
    """One call to the language model; returns (answer text, model name) or None when there is none."""
    system = SYSTEM[kind][0] + "\n\n" + COMMON + "\n" + SYSTEM[kind][1].replace(SUBJECTS, subject_lines(len(images))) + "\nASPECT_RATIO: W:H"
    note = [f"There are {len(images)} attached pictures: " + ", ".join(f"<Picture {i + 1}>" for i in range(len(images))) + "."] if images else []
    if video:
        note.insert(0, "The first attached image is the frame sheet of <Video 1>." + (" The attached pictures after it are the numbered ones." if images else ""))
        if use != "auto":
            note.append(f"TASK is {use.upper()}.")
    if kind in ("t2v", "i2v", "r2v", "v2v"):
        note.append(f"Video duration: {seconds:g} seconds.")
        lines = spoken(request)
        for k, line in enumerate(lines, 1):
            words = line[line.index("]") + 2:-4]
            request = re.sub("[\"“「『]" + re.escape(words) + "[\"”」』]", f"LINE{k}", request, count=1)
            note.append(f"LINE{k} stands for these spoken words: {words}")
        if lines:
            note.append("In SHOT, write each LINE label exactly once where it is spoken, never the words themselves, in this form: "
                        "The <who> with a <kind of> voice (S1) says LINE1. A second speaker is (S2).")
    if aspect:
        note.append(f"The user chose the aspect ratio {aspect}; compose for it and return it.")
    user = "\n".join(note + [f"Request: {request}"])
    pics = ([frame_sheet(video, seconds)] if video else []) + [picture(p) for p in images]
    return chat(system, user, pics, timeout, 1400, 0.5)


def chat(system, user, pics, timeout, limit, temperature):
    """(answer, model name) from the configured service or local Ollama; None when there is no usable model."""
    url = os.environ.get("HELA3_LLM_URL")
    if url:
        key = os.environ.get("HELA3_LLM_KEY")
        content = [{"type": "text", "text": user}] + [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + p}} for p in pics]
        model = os.environ.get("HELA3_LLM_MODEL") or "default"
        r = _post(url.rstrip("/") + "/chat/completions",
                  {"model": model, "temperature": temperature, "max_tokens": 2500,
                   "messages": [{"role": "system", "content": system}, {"role": "user", "content": content if pics else user}]},
                  timeout, {"Authorization": "Bearer " + key} if key else None)
        return r["choices"][0]["message"]["content"], model
    model = ollama_model(bool(pics))
    if not model:
        return None
    LOADED["name"] = model
    r = _post(OLLAMA + "/api/chat",
              {"model": model, "stream": False, "think": False, "keep_alive": "2h" if roomy() else 60,
               "options": {"num_ctx": 8192, "temperature": temperature, "num_predict": limit},
               "messages": [{"role": "system", "content": system},
                            {"role": "user", "content": user, **({"images": pics} if pics else {})}]}, timeout)
    return r["message"]["content"], model


DESCRIBE = ("You describe one photo so that a video model can redraw the person and the place. Answer in English with exactly two lines, facts "
            "only, nothing about pose, expression, gaze, camera, mood or quality, no guesses about parts outside the picture:\n"
            "PERSON: one noun phrase of 25 to 45 words for the person (or the animal or character): apparent age group, gender presentation, hair colour, length and style, glasses, "
            "jewellery or marks if present, then every visible garment with colour, cut and print\n"
            "PLACE: one noun phrase of 12 to 30 words: the kind of place behind the person, wall, floor, furniture and objects with "
            "their colours, and the light")


def describe(photo, timeout=60, release_after=True):
    """(person, place) as two noun phrases, or None without a language model. Keeps looks and place stable in motion transfer."""
    if (os.environ.get("HELA3_LLM") or "").lower() == "off":
        return None
    try:
        for _ in range(2):
            answer = chat(DESCRIBE, "Describe the attached photo.", [picture(photo)], timeout, 300, 0.2)
            if answer is None:
                return None
            text = re.sub(r"<think>.*?</think>", "", answer[0], flags=re.S)
            found = [re.search(rf"(?im)^[\s*#-]*{k}\**\s*:\**\s*(.+)$", text) for k in ("PERSON", "PLACE")]
            if all(found):
                person, place = (re.sub(r"^(a|an|the) ", "", m[1].strip(" *.<>"), flags=re.I) for m in found)
                if 8 <= len(person.split()) <= 80 and 4 <= len(place.split()) <= 60:
                    return person, place
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as e:
        print(f"[prompt] 没能描述照片：{e}", flush=True)
    finally:
        if release_after:
            release()
    return None


def parse(kind, text, n_images, request="", use="auto", keep_sound=True):
    """The labelled lines assembled into (prompt, ratio); raises ValueError when something the model needs is missing."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    parts = re.split(r"(?m)^[\s*#-]*(PICTURE \d+|KEEP \d+|ASPECT_RATIO|" + "|".join(k.upper() for k in KEYS[kind]) + r")\**\s*:\**", text)
    data = {parts[i].lower(): " ".join(parts[i + 1].split()) for i in range(1, len(parts) - 1, 2)}
    label = r"(?<!<)\b(?:the )?(picture|subject|image) ([1-9])\b"
    f = {k: re.sub(label, lambda m: f"<{'Subject' if m[1].lower() == 'subject' else 'Picture'} {m[2]}>",
                   data.get(k, ""), flags=re.I) for k in KEYS[kind]}
    for k, v in f.items():  # small models sometimes loop
        f[k] = " ".join(dict.fromkeys(re.split(r"(?<=[.!?]) (?=[A-Z<\[])", v)))
        f[k] = re.sub(r"^\d+:\d+[.,:]? ", "", f[k])
    main = {"t2i": "prompt", "edit": "target"}.get(kind, "shot")
    if len(f[main].split()) < 35:
        raise ValueError("the description is too short")
    subjects = []
    if kind in ("edit", "r2v", "v2v"):
        for i in range(1, n_images + 1):
            what, keep = (data.get(f"{k} {i}", "").strip(" .,<>") for k in ("picture", "keep"))
            what = re.sub(r"^(the )?(\.\.\.|…) *", "", what, flags=re.I)
            what = re.sub(r"^(the )?<?subject \d+>?( is|:)? ", "", what, flags=re.I)
            keep = re.sub(r",? *(all )?\b(must|should|to)? *(stay|remain|stays|remains|be kept|are kept|kept)\b.*$", "", keep, flags=re.I).strip(" .,")
            if len(what.split()) < 3:
                raise ValueError(f"picture {i} is not described")
            subjects.append((re.sub(r"^(The|A|An|a|an) ", "the ", what), keep or "color, shape, material and details"))
    names = [int(k) for v in f.values() for k in re.findall(r"<(?:Picture|Subject) (\d+)>", v)]
    if any(not 1 <= k <= n_images for k in names):
        raise ValueError("a picture is named that does not exist")
    shot = "[Shot 1] " + re.sub(r"^\[Shot 1\]\s*", "", with_speech(f.get("shot", ""), request))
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
    elif kind == "v2v":
        if len(f["source"].split()) < 8 or len(f["summary"].split()) < 5:
            raise ValueError("the source video or the change is not described")
        new = use == "new" or (use == "auto" and re.match(r"\W*new\b", f["task"], re.I))
        prompt = video_prompt(f, subjects, shot, new, keep_sound and not new and not spoken(request))
    else:
        prompt = f"integrated_multimodal_description: {shot}\n\noverall_soundscape: {f['soundscape'] or 'N/A'}\n\nnon_diegetic_music: {f['music'] or 'N/A'}"
    ratio = next((r for r in RATIOS if re.search(rf"(?<!\d){r}(?!\d)", data.get("aspect_ratio", ""))), None)
    return prompt, ratio


def video_prompt(f, subjects, shot, new, keep_sound):
    """The six sections for a source video with optional pictures. new: borrow from the video instead of editing it."""
    tags = "reference generation" if new else "video editing + reference generation" if subjects else "video editing"
    source, keep = f["source"].strip(" ."), f["video_keep"].strip(" .") or "people, movement, framing, camera and timing"
    return ("subject_definitions:\n" + "".join(f"<Subject {i + 1}> is {w} in <Picture {i + 1}>.\n" for i, (w, _) in enumerate(subjects))
            + f"<Video 1> is {'a reference video' if new else 'the source video to edit'}: {source}.\n\nsummary:\n[{tags}] "
            + ("" if new else "The target video is an edited version of <Video 1>. ") + f"{f['summary']}\n\nretention_analysis:\n"
            + "".join(f"<Subject {i + 1}> (appears in [Shot 1]): {'fully_preserved' if new else 'attribute_transfer'} - {k} stay the same in every frame.\n"
                      for i, (_, k) in enumerate(subjects))
            + (f"<Video 1>: attribute_transfer - only this is taken from it: {keep}." if new else
               f"<Video 1>: partially_preserved - {keep} stay the same at the same moments; only what the summary names is different.")
            + f"\n\ndetailed_description:\n{shot}\n\noverall_soundscape:\n"
            + ("The original soundtrack of <Video 1> plays unchanged." if keep_sound else f["soundscape"] or "N/A")
            + f"\n\nnon_diegetic_music:\n{'N/A' if keep_sound else f['music'] or 'N/A'}")


def roomy():
    """True when the language model (about 8 GB) can stay loaded beside a render (about 25 GB); saves loading it for every job."""
    card = hw_profile.gpu()
    return card is not None and card["total"] >= 47


def release():
    """Hand the language model's graphics memory back before rendering starts."""
    if not os.environ.get("HELA3_LLM_URL") and not roomy():
        try:
            for m in json.load(urllib.request.urlopen(OLLAMA + "/api/ps", timeout=3)).get("models", []):
                if m["name"] == LOADED.get("name"):
                    _post(OLLAMA + "/api/generate", {"model": m["name"], "keep_alive": 0}, 20)
        except (OSError, ValueError):
            pass


def template(kind, request, n_images, use="auto", keep_sound=True):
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
    talks = bool(spoken(request))
    if kind in ("t2v", "i2v", "r2v", "v2v"):
        for line in spoken(request):
            request = re.sub("[\"“「『]" + re.escape(line[line.index("]") + 2:-4]) + "[\"”」』]", line, request)
    if kind in ("t2v", "i2v"):
        start = "The scene continues from <Picture 1>, keeping its people, clothing, objects, place and light unchanged. " if kind == "i2v" else ""
        return (f"integrated_multimodal_description: [Shot 1] {start}{request} One continuous shot with smooth, physically believable movement, {look}.\n\n"
                "overall_soundscape: Natural ambience and physical sounds that match the action.\n\nnon_diegetic_music: N/A")
    if kind == "v2v":
        parts = {"source": "the attached video", "video_keep": "", "summary": request, "music": "",
                 "soundscape": "Natural ambience and physical sounds that match the action."}
        same = "" if use == "new" else " Everything else, the movement, framing, camera and timing follow <Video 1>."
        return video_prompt(parts, [("the main subject", "identity, shape, color, material and details")] * n_images,
                            f"[Shot 1] {request}{same} {look[0].upper() + look[1:]}.", use == "new", keep_sound and use != "new" and not talks)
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


def expand(kind, request, images=(), seconds=5.0, aspect=None, mode="auto", video=None, use="auto", keep_sound=True):
    """-> {"prompt", "aspect_ratio" (or None), "by": "user" | "template" | model name}. mode: auto | off (use the text as it is).
    For v2v: the source video, use = auto | edit | new, and whether its own sound may stay."""
    images, request = list(images), request.strip()
    done = {"prompt": request, "aspect_ratio": None, "by": "user"}
    if mode != "off" and not is_finished(request):
        done = {"prompt": template(kind, request, len(images), use, keep_sound), "aspect_ratio": None, "by": "template"}
        if (os.environ.get("HELA3_LLM") or "").lower() != "off":
            for attempt in (1, 2):
                try:
                    started = time.time()
                    answer = ask(kind, request, images, seconds, aspect, video=video, use=use)
                    if answer is None:
                        break
                    prompt, ratio = parse(kind, answer[0], len(images), request, use, keep_sound)
                    done = {"prompt": prompt, "aspect_ratio": ratio, "by": answer[1]}
                    print(f"[time] prompt {time.time() - started:.1f}s", flush=True)
                    break
                except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as e:
                    print(f"[prompt] 第 {attempt} 次自动扩写没成功：{e}", flush=True)
                    if isinstance(e, urllib.error.URLError) and not isinstance(e, urllib.error.HTTPError):
                        break  # nothing is listening
            release()
            if done["by"] == "template":
                print("[prompt] 没有可用的语言模型，改用内置模板，效果会差一些。装上推荐的模型：hela3 llm", flush=True)
    if kind == "i2v" and not re.match(r"(For the target video|How the reference pictures)", done["prompt"]):
        done["prompt"] = frame_line(seconds, len(images) > 1) + done["prompt"]
    return done


def main():
    ap = argparse.ArgumentParser(description="Expand a short request into an H3 prompt")
    ap.add_argument("kind", choices=KINDS)
    ap.add_argument("request")
    ap.add_argument("--image", action="append", default=[])
    ap.add_argument("--video", help="source video (kind v2v)")
    ap.add_argument("--seconds", type=float, default=5)
    ap.add_argument("--aspect", choices=RATIOS)
    a = ap.parse_args()
    r = expand(a.kind, a.request, a.image, a.seconds, a.aspect, video=a.video)
    print(f"[prompt] by {r['by']}, aspect {r['aspect_ratio']}\n{r['prompt']}")


if __name__ == "__main__":
    sys.exit(main())
