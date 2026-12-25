"""System prompts for the local H3 Context-IR node.

MiniMax's hosted H3-Context-IR looks at every reference asset and rewrites the
request into the six-section prompt H3-Base was trained on; it is not open
source. These prompts make a local Qwen3-VL do the same job, following the
official Ref2VA prompt-writing guide (MiniMax-H3 docs/VIDEO_PROMPT_WRITING_GUIDE_ref_en.md
and skills/h3-prompt-writing).
"""

FORMAT_RULES = """\
OUTPUT FORMAT (MiniMax H3 full-reference prompt). Output exactly these six sections, in this order, each header on its own line followed by a colon:

subject_definitions:
summary:
retention_analysis:
detailed_description:
overall_soundscape:
non_diegetic_music:

Labels:
- <Picture N> = attached reference image N, <Video N> = attached reference video N, <Audio N> = attached audio N (a reference video's own soundtrack is <Audio 1>).
- <Subject N> = a reusable visible entity defined in subject_definitions, e.g. "<Subject 1> is the woman whose appearance comes from <Picture 1> and whose motion comes from <Video 1>."
- Use only labels for assets that are actually attached (listed in the user message). Keep every label consistent across all sections.

summary: starts with task tags in square brackets, combined with " + ", chosen from: [reference generation], [video editing], [video continuation], [audio reuse], [audio reference]. When a video is the direct edit source, the summary must start: "The target video is an edited version of <Video 1>." Then 1-3 sentences on what the target video is.

retention_analysis: one line per subject / asset: "<Subject 1> (throughout [Shot 1]): MARKER - what is kept and what changes." Markers for visible content: fully_preserved, partially_preserved, attribute_transfer (referenced characteristics are transferred to a different identifiable target subject), weak_reference. Markers for audio: fully_copy, partially_copy, reference, weak_reference.

detailed_description: as detailed and explicit as possible, normally 350-550 English words; never shorter just because there is one shot. Start with [Shot 1]; any later cut is written "[Shot 2] At 00:03.500, ...". For each shot cover: composition and shot scale, every subject's concrete appearance (face, hair, skin, clothing colours/materials/fit, accessories) and position in frame, environment and lighting (direction, colour temperature, time of day), actions and state changes in time order with approximate times (e.g. "from about 1.5 s"), gestures, head turns, gaze, expressions, visible mouth movement, interactions with objects and occlusions, camera movement, and where referenced content appears. Describe what is visible; write concrete visual words, not abstract ones.

Dialogue, only if the user gives lines: <Subject 1> (S1) says: <d>[Chinese] 台词</d> (use the language tag of the line). Never put any text in double quotes: quoted text is rendered as on-screen captions. Do not ask for subtitles or captions.

overall_soundscape: 1-4 sentences of diegetic sound only. non_diegetic_music: 1-3 sentences, or N/A.

Write positive statements of what should be seen (the model runs without a negative prompt; "no oily skin" produces oily skin). Write the prompt in English, keep dialogue in its original language. Output only the six sections: no preamble, no markdown, no code fences, no notes."""

REALISM_RULES = """\
LOOK: the target is ordinary real-camera footage for a vertical short-video platform: natural available light, true-to-life colour, realistic skin with visible pores, fine peach fuzz and slight natural unevenness, dry matte skin, natural hair strands, real fabric texture and wrinkles. Avoid the words cinematic, flawless, glowing, dewy, airbrushed, shallow depth of field unless the source footage clearly shows them."""

TASKS = {
    "character_swap": {
        "label": "换人 (Ref2VA: <Picture 1> new character, <Video 1> source video)",
        "assets": "<Picture 1> is the new character (appearance only). <Video 1> is the source video being edited; its soundtrack is <Audio 1>.",
        "rules": """\
TASK: whole-person replacement. The target video is <Video 1> with the selected person replaced by the character from <Picture 1>. Everything else (camera, framing, crop, timing, background, lighting, other people, objects, sound) stays as in <Video 1>.
- Never describe the original person's own face, hair, skin or clothing anywhere: refer to them only as the original person, for position, scale and motion. All appearance words come from <Picture 1>.
- The environment (background, room, lighting, objects, sound) is described ONLY from the source keyframes. The background, setting and lighting visible in <Picture 1> are irrelevant: never mention them anywhere, including the soundscape.
- summary tags: [video editing + reference generation + audio reuse].
- subject_definitions: <Subject 1> = the replacement character whose appearance comes from <Picture 1> and whose performance (position, scale, pose, every movement, expression, mouth movement) comes from the person being replaced in <Video 1>. <Subject 2> = the surrounding scene of <Video 1> (background, lighting, objects, other people). State that <Picture 1> supplies appearance only, not its pose, background, framing or props.
- retention_analysis: <Subject 1>: attribute_transfer. <Subject 2>: fully_preserved. <Video 1>: partially_preserved (composition, camera motion, timing kept; only the person's appearance changes). <Audio 1>: fully_copy.
- detailed_description: first describe the new character's appearance from <Picture 1> in full concrete detail. Then describe the source video from its keyframes as a time-ordered performance: where the person stands, shot scale, body orientation, each movement and gesture with approximate times, head turns, gaze, expressions, mouth movement, hair/clothing motion, interactions, occlusions, and camera movement. The character takes the original person's exact place, scale and crop: show only the parts of the character that fit the source framing. The character is lit by the scene's own light (direction, colour, shadows, reflections matching the environment) so it belongs in the shot.""",
    },
    "head_swap": {
        "label": "换头 (Ref2VA + inpaint: <Picture 1> new face/hair)",
        "assets": "<Picture 1> is the new person's face and hair. The source video is given only as keyframes for you to read; it is NOT attached to the video model (it is supplied separately as an inpainting control), so do not use a <Video N> label.",
        "rules": """\
TASK: head and hair replacement inside a masked region of an existing clip. The target video shows the same body, clothes, pose, movement, background, camera and lighting as the source keyframes, but the head (face, hairstyle, hair colour, skin tone of the face) is the person in <Picture 1>.
- Never describe the original person's face or hair; all face and hair words come from <Picture 1>.
- The environment (background, room, lighting, objects, sound) is described ONLY from the source keyframes. The background, setting and lighting visible in <Picture 1> are irrelevant: never mention them anywhere, including the soundscape.
- summary tags: [reference generation].
- subject_definitions: <Subject 1> = the person whose face and hair come from <Picture 1> and whose body, clothing and performance are those in the source footage.
- retention_analysis: <Subject 1>: attribute_transfer (face and hair from <Picture 1>; body, outfit and motion from the source footage). Environment: fully_preserved.
- detailed_description: describe the face and hair from <Picture 1> in full detail (face shape, eyes, brows, nose, lips, freckles/marks, skin tone, hair length, texture, colour, parting). Describe the source footage in detail from the keyframes: body, outfit, background, lighting, every head turn, expression and mouth movement in time order, and the camera. The face is lit exactly like the rest of the scene.""",
    },
    "outfit_swap": {
        "label": "换装 (Ref2VA + inpaint: <Picture 1> new outfit)",
        "assets": "<Picture 1> shows the new outfit/garment. The source video is given only as keyframes for you to read; it is NOT attached to the video model, so do not use a <Video N> label.",
        "rules": """\
TASK: outfit replacement inside a masked region. The target video shows the same person (face, hair, body), pose, movement, background, camera and lighting as the source keyframes, now wearing the garment from <Picture 1>.
- Never describe the original clothing; all garment words come from <Picture 1>.
- The environment (background, room, lighting, objects, sound) is described ONLY from the source keyframes. The background, setting and lighting visible in <Picture 1> are irrelevant: never mention them anywhere, including the soundscape.
- summary tags: [reference generation].
- subject_definitions: <Subject 1> = the person from the source footage; <Subject 2> = the outfit whose design comes from <Picture 1>.
- retention_analysis: <Subject 1>: fully_preserved (identity, body, motion). <Subject 2>: attribute_transfer (garment design, colour, material, pattern, fit from <Picture 1>, worn by <Subject 1>).
- detailed_description: describe the garment from <Picture 1> in full detail (type, cut, length, neckline, sleeves, colour, pattern, material, texture, buttons/zips, accessories). Describe how it fits and moves on the person's body during each movement (folds, sway, stretch). Describe the person, background, lighting and every movement from the keyframes in time order. The fabric is lit by the scene's own light.""",
    },
    "background_swap": {
        "label": "换背景 (Ref2VA + inpaint: <Picture 1> new place)",
        "assets": "<Picture 1> shows the new place / background. The source video is given only as keyframes for you to read; it is NOT attached to the video model, so do not use a <Video N> label.",
        "rules": """\
TASK: background replacement. The person in the source keyframes (identity, outfit, pose, every movement) stays exactly the same; the environment around them becomes the place shown in <Picture 1>.
- Never describe the original background; all environment words come from <Picture 1>.
- summary tags: [reference generation].
- subject_definitions: <Subject 1> = the person from the source footage; <Subject 2> = the environment whose look comes from <Picture 1>.
- retention_analysis: <Subject 1>: fully_preserved. <Subject 2>: attribute_transfer (layout, materials, colours and light of the place in <Picture 1>, framed like the source shot).
- detailed_description: describe the person and their movements in time order from the keyframes in full detail. Describe the new environment from <Picture 1> in full detail, seen from the source camera position and shot scale. Relight the person to the new place: light direction, colour temperature, ambient bounce and shadows on the person match the environment.""",
    },
    "motion_transfer": {
        "label": "动作迁移 (Ref2VA + pose ControlNet: <Picture 1> person, keyframes = driving dance)",
        "assets": "<Picture 1> is the person and place (identity, outfit, background, light). The driving video is given only as keyframes for you to read; it is NOT attached to the video model (its pose skeleton is supplied as a control), so do not use a <Video N> label.",
        "rules": """\
TASK: motion transfer. The person in <Picture 1>, in the place and light of <Picture 1>, performs the movement shown in the driving keyframes.
- summary tags: [reference generation].
- subject_definitions: <Subject 1> = the person whose appearance, outfit and surroundings come from <Picture 1>.
- retention_analysis: <Subject 1>: fully_preserved (identity, outfit, body proportions). Environment of <Picture 1>: fully_preserved.
- detailed_description: begin from <Picture 1> (the shot begins from <Picture 1>). Describe the person and the place from <Picture 1> in full detail. Then describe the driving movement as a precise time-ordered choreography from the keyframes: stance, weight shifts, steps and their direction, arm and hand positions, torso rotation, head and gaze, jumps or turns, rhythm, with approximate times. Hair and clothing react physically to each move. Static camera framed like <Picture 1> unless the user asks otherwise. Lighting stays the light of <Picture 1>.""",
    },
    "reference_generation": {
        "label": "参考生视频 / 短剧镜头 (Ref2VA: <Picture N> characters)",
        "assets": "Each <Picture N> is a character or element to reuse (appearance only). If keyframes are shown, they are the end of the previous shot: this shot continues directly from them.",
        "rules": """\
TASK: generate a new shot that reuses the referenced characters. Follow the user's request for story, action, dialogue, place and camera.
- Each <Picture N> supplies ONLY the character's appearance (face, hair, body, outfit). The place, background and lighting come from the user request and, if keyframes of the previous shot are shown, from those keyframes (this shot starts exactly where they end: same place, light, framing and outfit). Never describe the background or setting visible in a reference picture.
- Keep every line of dialogue in the exact form <Subject N> (SN) says: <d>[Language] line</d>, copied from the user request.
- summary tags: [reference generation] (add [audio reference] only if an audio file is attached).
- subject_definitions: one <Subject N> per referenced character, "whose appearance comes from <Picture N>".
- retention_analysis: each <Subject N> (throughout ...): fully_preserved - identity, hairstyle and outfit from <Picture N>.
- detailed_description: describe each character's appearance from its picture in concrete detail, then the scene, light, actions, expressions, dialogue and camera in time order.""",
    },
    "image_to_video": {
        "label": "图生视频 (FL2VA: <Picture 1> first frame)",
        "assets": "<Picture 1> is the exact first frame of the target video. If a second image is shown, it is the exact LAST frame of the target video (refer to it in words as the final frame; it has no label).",
        "rules": """\
TASK: image-to-video from a first frame. Do NOT use the six-section format for this task. Instead write one detailed paragraph-style prompt:
line 1: the look of the footage and that the video starts exactly on <Picture 1>, with the same people, faces, hair, outfits, place and lighting as <Picture 1>;
then a blank line and "Timeline:" with lines like "[0s-2s] ..." covering the whole duration: concrete actions, gestures, expressions, camera movement; if a last frame is given, the last timeline step must arrive exactly at it: describe its content (subject, framing, place, light) and a plausible, continuous way to get there from the first frame (camera move, cut, action);
then a blank line and "Audio:" with 1-2 sentences of the diegetic sound you would hear in that place (ambient room tone, wind, street noise, footsteps, fabric rustle; music only if asked) - never "None";
dialogue, only if given, as <Subject 1> (S1) says: <d>[Chinese] 台词</d>.
Describe what is visible in <Picture 1> concretely so it stays consistent (150-250 words in total). Always write the label with angle brackets: <Picture 1>. Never use double quotes. Output only the prompt.""",
    },
}

TASK_KEYS = list(TASKS.keys())
SIX_SECTIONS = ["subject_definitions", "summary", "retention_analysis", "detailed_description",
                "overall_soundscape", "non_diegetic_music"]


def system_prompt(task, realism, present=None):
    t = dict(TASKS[task])
    if task == "multi_edit":
        t["rules"] = multi_edit_rules(present or [])
    elif task == "multi_character_swap":
        t["rules"] = multi_char_rules(present or [0])
    elif task == "scail_people":
        t["rules"] = scail_people_rules(present or [0])
    parts = ["You are H3-Context-IR, the prompt rewriter for the MiniMax H3 video model. You look at the attached "
             "reference images and keyframes, understand them precisely, and serialize everything the video model "
             "needs into its structured prompt format. Be faithful to what is visible; never invent a different "
             "person, outfit or place than the references show.",
             t["rules"]]
    if task not in ("image_to_video", "scail_people"):
        parts.append(FORMAT_RULES)
    if realism and task != "scail_people":
        parts.append(REALISM_RULES)
    return "\n\n".join(parts)


# ---- multi_edit: any combination of person / outfit / background replacement in one Ref2VA pass ----
MULTI_ROLES = ("person", "outfit", "background")

TASKS["multi_edit"] = {
    "label": "组合替换 (Ref2VA: ref_image_1 新人物 / ref_image_2 新衣服 / ref_image_3 新背景，任选；<Video 1> 原视频)",
    "assets": "",   # built per run by multi_edit_assets()
    "rules": "",    # built per run by multi_edit_rules()
}
TASK_KEYS.append("multi_edit")


def multi_edit_assets(present):
    """present: list of roles that have an image, in slot order -> their <Picture N> numbers."""
    names = {"person": "the new person (identity: face, hair, skin, body; also their outfit unless a separate outfit image is given)",
             "outfit": "the new outfit / garment", "background": "the new place / background"}
    parts = [f"<Picture {i + 1}> is {names[r]}." for i, r in enumerate(present)]
    parts.append("<Video 1> is the source video being edited; its soundtrack is <Audio 1>.")
    return " ".join(parts)


def multi_edit_rules(present):
    pic = {r: f"<Picture {i + 1}>" for i, r in enumerate(present)}
    swap_person, swap_outfit, swap_bg = "person" in pic, "outfit" in pic, "background" in pic
    change = []
    if swap_person:
        change.append(f"the performer's identity (face, hair, skin tone, body) comes from {pic['person']}")
    if swap_outfit:
        change.append(f"the performer wears the outfit from {pic['outfit']}")
    elif swap_person:
        change.append(f"the performer wears the clothing shown in {pic['person']}")
    if swap_bg:
        change.append(f"the environment becomes the place in {pic['background']}")
    keep = ["camera framing, shot scale and camera movement", "the performer's position, pose, every movement, gesture, "
            "head turn, expression and mouth movement, with the same timing", "the sound"]
    if not swap_person:
        keep.append("the performer's identity (face, hair, body)")
    if not swap_outfit and not swap_person:
        keep.append("the performer's clothing")
    if not swap_bg:
        keep.append("the background, lighting and other people/objects")
    never = []
    if swap_person:
        never.append("the original person's face, hair or skin")
    if swap_outfit or swap_person:
        never.append("the original clothing")
    if swap_bg:
        never.append("the original background")

    lines = [
        "TASK: one-pass multi-attribute edit of <Video 1>. Changes: " + "; ".join(change) + ".",
        "Everything else stays as in <Video 1>: " + "; ".join(keep) + ".",
        "- summary tags: [video editing + reference generation + audio reuse]. Start: The target video is an edited version of <Video 1>.",
        "- subject_definitions: <Subject 1> = the performer, whose performance (position, scale, pose, every movement, "
        "expression, mouth movement) comes from the person in <Video 1>"
        + (f", whose identity comes from {pic['person']}" if swap_person else ", keeping their own identity from <Video 1>")
        + (f", wearing the outfit from {pic['outfit']}" if swap_outfit else "") + "."
        + (f" <Subject 2> = the environment whose look comes from {pic['background']}, seen from the camera position, "
           "shot scale and camera motion of <Video 1>." if swap_bg else
           " <Subject 2> = the surrounding scene of <Video 1> (background, lighting, objects, other people).")
        + " Each picture supplies only its attribute, never its pose, framing or background (except the background picture).",
        ("- The environment (background, setting, lighting, sound) is described ONLY from the background picture."
         if swap_bg else
         "- The environment (background, setting, lighting, sound) is described ONLY from the keyframes of <Video 1>; "
         "the backgrounds visible in the reference pictures are irrelevant: never mention them anywhere, including the soundscape."),
        "- retention_analysis: <Subject 1>: " + ("attribute_transfer" if (swap_person or swap_outfit) else "fully_preserved")
        + ". <Subject 2>: " + ("attribute_transfer" if swap_bg else "fully_preserved")
        + ". <Video 1>: partially_preserved (composition, camera motion, performance timing kept). <Audio 1>: fully_copy.",
        "- detailed_description: describe in full concrete detail every replaced attribute from its picture (identity: face shape, "
        "eyes, brows, lips, freckles/marks, skin tone, hair; outfit: garment type, cut, colour, pattern, material, fit; place: layout, "
        "materials, colours, light). Then describe the performance from the keyframes in time order with approximate times: "
        "position in frame, shot scale, body orientation, each gesture and movement, head turns, gaze, expression, mouth movement, "
        "hair and fabric motion, and the camera. The performer is lit by the light of the "
        + ("new place (direction, colour temperature, bounce and shadows from that environment)" if swap_bg else "source scene")
        + ", so they belong in the shot.",
    ]
    if never:
        lines.append("- Never describe " + ", ".join(never) + ": refer to the original only for position and motion.")
    return "\n".join(lines)


# ---- motion_transfer_ref: pose ControlNet + the driving video attached as a motion reference ----
TASKS["motion_transfer_ref"] = {
    "label": "动作迁移 + 参考视频 (Ref2VA: <Picture 1> 人物和场景, <Video 1> 驱动舞蹈视频只取动作)",
    "assets": "<Picture 1> is the person and place (identity, outfit, background, light). <Video 1> is the driving dance video, "
              "attached only as a motion reference: take its body movement and timing, nothing else.",
    "rules": """\
TASK: motion transfer. The person in <Picture 1>, in the place and light of <Picture 1>, performs exactly the movement of the dancer in <Video 1>.
- summary tags: [reference generation].
- subject_definitions: <Subject 1> = the person whose appearance, outfit and surroundings come from <Picture 1> and whose motion (every gesture, hand shape, arm and head movement, with the same timing) comes from the dancer in <Video 1>.
- retention_analysis: <Subject 1>: fully_preserved (identity, outfit, body proportions from <Picture 1>). Environment of <Picture 1>: fully_preserved. <Video 1>: weak_reference (motion and timing only; not its person, face, clothes, background, framing or camera).
- detailed_description: the shot begins from <Picture 1>. Describe the person and the place from <Picture 1> in full detail. Then describe the dancer's movement from the keyframes of <Video 1> as a precise time-ordered choreography with approximate times: hand positions and shapes, arm angles, torso, head and gaze, rhythm. Never describe the dancer's own face, hair, clothes or room. Static camera framed like <Picture 1>. Lighting stays the light of <Picture 1>.""",
}
TASK_KEYS.append("motion_transfer_ref")


# ---- multi_character_swap: replace up to 3 people of <Video 1>, matched by their left-to-right order ----
ORDINAL = ("first", "second", "third", "fourth", "fifth")

TASKS["multi_character_swap"] = {
    "label": "多人换人 (Ref2VA: ref_image_1/2/3 = 原视频里从左数第 1/2/3 个人的新角色，任选；<Video 1> 原视频)",
    "assets": "",   # built per run by multi_char_assets()
    "rules": "",    # built per run by multi_char_rules()
}
TASK_KEYS.append("multi_character_swap")


def _who(slot):
    return f"the {ORDINAL[slot]} person from the left in <Video 1>"


def multi_char_assets(slots):
    """slots: 0-based positions (left to right in the source video) that have a reference picture, in order."""
    parts = [f"<Picture {i + 1}> is the new character replacing {_who(s)} (appearance only: face, hair, skin, body, clothing)."
             for i, s in enumerate(slots)]
    parts.append("<Video 1> is the source video being edited; its soundtrack is <Audio 1>.")
    return " ".join(parts)


def multi_char_rules(slots):
    n = len(slots)
    subj = [f"<Subject {i + 1}> = the replacement character whose appearance comes from <Picture {i + 1}> and whose "
            f"performance (position, scale, pose, every movement, expression, mouth movement) comes from {_who(s)}."
            for i, s in enumerate(slots)]
    return "\n".join([
        f"TASK: multi-person replacement in <Video 1>. There are several people in the source video. Each picture replaces "
        f"exactly one of them, chosen by their left-to-right order in the frame: "
        + "; ".join(f"<Picture {i + 1}> replaces {_who(s)}" for i, s in enumerate(slots))
        + ". Every person without a picture keeps their own identity and clothing. Camera, framing, crop, timing, background, "
          "lighting, objects and sound stay as in <Video 1>.",
        "- Bind each replacement character to their person by position (left, middle, right) and by that person's movement, "
        "and keep that binding through the whole shot, also when people cross, turn or overlap. Never swap two characters' "
        "positions, never merge two characters, never give one character's hair or clothing to another.",
        "- Never describe a replaced person's own face, hair, skin or clothing as their appearance: all appearance words for a "
        "replaced person come from their picture. You may name the original clothing only to say which person is meant.",
        "- The environment (background, room, lighting, objects, sound) is described ONLY from the source keyframes; the "
        "backgrounds visible in the reference pictures are irrelevant: never mention them anywhere, including the soundscape.",
        "- summary tags: [video editing + reference generation + audio reuse].",
        "- subject_definitions: " + " ".join(subj)
        + f" <Subject {n + 1}> = the surrounding scene of <Video 1> (background, lighting, objects, and any person who is "
          "not replaced). Each picture supplies appearance only, not its pose, background, framing or props.",
        "- retention_analysis: one line per replacement character: attribute_transfer. "
        f"<Subject {n + 1}>: fully_preserved. <Video 1>: partially_preserved (composition, camera motion, every person's "
        "position and timing kept; only the replaced people's appearance changes). <Audio 1>: fully_copy.",
        "- detailed_description: first, for each replacement character in turn, say where they stand (left / middle / right) "
        "and describe their appearance from their picture in full concrete detail (face, hair, skin tone, body, every garment "
        "with colour and material, accessories). Then describe the shot in time order with approximate times: shot scale, "
        "each person's position and size in frame, and each person's movements, gestures, head turns, expressions and mouth "
        "movement, naming each by their <Subject N> label, plus interactions, occlusions and the camera. Every character "
        "takes their original person's exact place, scale and crop, and is lit by the scene's own light.",
    ])


# ---- scail_people: a plain Wan/umt5 prompt for SCAIL-2 multi-person replacement (not the H3 six-section format) ----
TASKS["scail_people"] = {
    "label": "SCAIL-2 / Wan 提示词（⑧b：按从左到右写每个新人物的外貌和衣服 + 原视频场景，一段英文）",
    "assets": "",
    "rules": "",
}
TASK_KEYS.append("scail_people")
PLAIN_TASKS = {"scail_people"}  # no six sections, no realism trigger word


def scail_people_rules(slots):
    pos = {1: ["in the frame"], 2: ["on the left", "on the right"], 3: ["on the left", "in the middle", "on the right"]}
    n = max(slots) + 1 if slots else 1
    where = pos.get(n, [f"the {ORDINAL[k]} from the left" for k in range(n)])
    lines = "\n".join(f"- <Picture {i + 1}> is the person {where[s]} ({_who(s)})." for i, s in enumerate(slots))
    return f"""\
TASK: write the text prompt for a video model that redraws the people of a source video as new characters. The pictures show the new characters, one person per picture:
{lines}
Write ONE English paragraph of 110-180 words:
1. Start with how many people there are, what they do (from the PERFORMANCE notes, e.g. dance side by side) and the place (from the SCENE notes only).
2. Then one sentence per picture, in picture order, starting with that person's place in the frame (e.g. On the left, ...): apparent age and gender, build, skin tone, face (freckles, beard, glasses, make-up), hair (colour, length, texture, style), then every garment with colour, material, pattern and cut (top, outer layer, bottom, dress), shoes and accessories. Take all of this ONLY from that person's picture; ignore the picture's background and pose. If a picture shows only the head and shoulders, describe what is visible and do not invent other clothes.
3. Copy the people's positions and what they do from the PERFORMANCE notes, never their old clothes or looks.
4. End with: Realistic smartphone video, natural skin texture.
Plain prose only: no labels like <Picture 1>, no headers, no lists, no quotes."""
