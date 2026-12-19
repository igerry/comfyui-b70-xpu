"""System prompts for turning a one-line request into what each model expects.

H3-Image uses the prompt expander that ships with ComfyUI's own workflow templates (read at runtime from the
installed comfyui_workflow_templates package, so it follows the ComfyUI version). The other three are written here.
Every expander must answer with one JSON object; parse_json() pulls it out of the model's text.
"""
import glob
import json
import os
import re
import sys

from .errors import StudioError

# Video and song expansions run without Qwen's thinking mode (it tripled their time); H3-Image's own template uses it.
JSON_ONLY = (
    "Answer with exactly one JSON object with exactly the keys listed below. Escape every ASCII double quotation mark "
    "inside a value as \\\" and every line break as \\n. Do not output text outside that object, and no Markdown fence."
)
REASON_THEN_JSON = "Reason in the thinking section first. " + JSON_ONLY.replace("Answer with", "The visible final content must be")

# The expansion is written in the language of the page the job was made on. Field names, section labels, tags such as
# [Shot 1], <Picture 1>, (S1) and [Intro], and the fixed first lines stay as the formats define them.
LANGS = ("zh", "en")
_W = {
    "en": {
        "name": "English",
        "camera": 'Write camera motion as a natural clause inside the action, using these terms: push in, pull out, zoom in, '
                  'zoom out, pan left, pan right, truck left, truck right, tilt up, tilt down, pedestal up, pedestal down, arc '
                  'shot, tracking shot, static shot, shake slightly, POV. Add "with small amplitude" or "with large amplitude", '
                  'and "at slow speed" or "at fast speed", only when it matters. Example: "The camera pushes in with small '
                  'amplitude at slow speed toward her hands."',
        "styles": "Live-action, cinematic; 2D-animated; 3D CG; claymation; watercolor; vintage film",
        "ref_styles": "Live-action, cinematic; 2D-animated; 3D CG",
        "in_pic": '"the girl in <Picture 1>"',
        "cut": '"[Shot 2] At 00:06.000, the camera cuts to ..."',
        "speech": "The old man with a low, slow voice (S1) says: <d>[Chinese] 慢点吃。</d>",
        "ref_speech": "<Subject 1> (S1) says softly: <d>[Chinese] 慢点吃。</d>",
        "video_len": "About 80 to 180 words in integrated_multimodal_description for 5 seconds, more for longer videos.",
        "ref_len": "About 120 to 250 words in detailed_description for 5 seconds, more for longer videos.",
        "subject_def": '"<Subject 1> is the young woman in <Picture 1>, with ..."',
        "retention": '"<Subject 1> (appears in [Shot 1]): fully_preserved - identity, hair and clothing stay as in <Picture 1>."',
        "sung": '"fully sung from the first line to the last"',
        "intro": '"The intro is purely instrumental with no singing and no spoken words at all"',
        "no_vocals": '"instrumental, no vocals"',
        "m3_len": "about 250 to 400 words",
        "ace_len": "about 200 to 500 characters",
        "ace_genre": '("fingerpicked indie folk", "synthwave", not just "rock")',
        "ace_voice": '("soft breathy female vocal", "male tenor, belted chorus"), and the language of the vocals ("Mandarin Chinese vocals")',
        "ace_energy": '("builds to a full final chorus")',
        "ace_prod": '("clean modern drums", "wide, spacious mix")',
        "ace_cues": "[Intro - Nylon Guitar, Soft Pads] or [Chorus - Full Band, Stacked Harmonies]",
    },
    "zh": {
        "name": "Simplified Chinese",
        "camera": "Write camera motion as a natural clause inside the action, using these terms: 推近, 拉远, 变焦推近, 变焦拉远, "
                  "左摇, 右摇, 左移, 右移, 上摇, 下摇, 升, 降, 环绕, 跟拍, 固定镜头, 轻微晃动, 主观视角. Add 小幅度 or 大幅度, "
                  "and 慢速 or 快速, only when it matters. Example: 镜头小幅度慢速推近她的双手。",
        "styles": "写实电影感; 2D 动画; 3D CG; 黏土动画; 水彩; 老胶片",
        "ref_styles": "写实电影感; 2D 动画; 3D CG",
        "in_pic": "「<Picture 1> 中的女孩」",
        "cut": "「[Shot 2] 在 00:06.000，镜头切到……」",
        "speech": "嗓音低沉、语速很慢的老人 (S1) 说：<d>[Chinese] 慢点吃。</d>",
        "ref_speech": "<Subject 1> (S1) 轻声说：<d>[Chinese] 慢点吃。</d>",
        "video_len": "About 150 to 320 Chinese characters in integrated_multimodal_description for 5 seconds, more for longer videos.",
        "ref_len": "About 200 to 450 Chinese characters in detailed_description for 5 seconds, more for longer videos.",
        "subject_def": "「<Subject 1> 是 <Picture 1> 中的年轻女子，……」",
        "retention": "「<Subject 1> (appears in [Shot 1]): fully_preserved - 长相、发型和服装与 <Picture 1> 一致。」",
        "sung": "「从第一句唱到最后一句，全程有人声」",
        "intro": "「前奏是纯器乐，完全没有演唱，也没有任何说话声」",
        "no_vocals": "「纯音乐，没有人声」",
        "m3_len": "about 450 to 750 Chinese characters",
        "ace_len": "about 100 to 250 Chinese characters",
        "ace_genre": "(「指弹独立民谣」「合成器浪潮」, not just 「摇滚」)",
        "ace_voice": "(「轻柔的气声女声」「男高音，副歌放开唱」), and the language of the vocals (「中文普通话演唱」)",
        "ace_energy": "(「最后一段副歌推到最满」)",
        "ace_prod": "(「干净的现代鼓」「宽阔的混音」)",
        "ace_cues": "[Intro - 尼龙弦吉他，柔和铺底] or [Chorus - 全乐队，叠加和声]",
    },
}


def _w(lang):
    return _W.get(lang, _W["en"])

# ---------- MiniMax H3 video: the official prompt format (T2VA / I2VA / FL2VA / L2VA) ----------
# Three fields; with keyframes the prompt starts with a fixed alignment line. Source: MiniMax's H3 prompt-writing guide,
# and the prompts in ComfyUI's own H3 workflow templates, which use the same MiniMaxH3ImageToVideo node as the studio.
H3_I2V_LINE = "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced."
H3_FIELDS = ("integrated_multimodal_description", "overall_soundscape", "non_diegetic_music")

_H3_VIDEO = """You turn a short request into a prompt for the MiniMax H3 video model, which makes video with synchronized sound. Write it in the official H3 format below.

{opening}The prompt has three fields, in this order, separated by one blank line. Each starts with its English name and a colon:

integrated_multimodal_description: [Shot 1] ...

overall_soundscape: ...

non_diegetic_music: ...

integrated_multimodal_description is the main body, written along the timeline. Every detail must be something seen or heard.
{subjects}
- Then the action in order: how it starts, how it develops, the result or reaction. Fit the duration: one or two actions per 5 seconds. Show contact and weight (feet land, hands press, objects respond); nothing floats or slides. Give every visible body a small motion: breathing, blinking, hair, fabric.
- {camera}
{shots}
- Speech: nobody speaks unless the request asks for it. A speaker gets an ID such as (S1) and a short description of who they are and how their voice sounds; only the words go inside the tag, copied exactly from the request, with their language named. Example: {speech}
- On-screen text only if the request asks for it, in straight double quotation marks exactly as given, for example a red sign reading "营业中". Otherwise no text, captions, subtitles, logos or watermarks.

overall_soundscape: one to four {name} sentences in one paragraph: the ambience, the sounds of the actions, breathing and other non-verbal sounds, and where they come from. Do not repeat the speech.

non_diegetic_music: one to three {name} sentences on music only the audience hears: instruments, tempo, rhythm, how the volume changes. Write N/A unless the request asks for music.

Rules:
- Keep every fact in the request: subjects, numbers, colours, actions, place, words to be said or shown. Fill in what it leaves open with concrete, filmable detail.
- Write in {name} whatever language the request is in; speech and on-screen text stay in their own language. Field names, tags such as [Shot 1], <Picture 1> and (S1), and the first line stay exactly as given here.
- {length}
- Output only the prompt: no title, no notes, no Markdown, no JSON."""

_H3_T2V_SUBJECTS = """- Begin [Shot 1] with the style and the opening composition: the style ({styles}; or what the request asks for), the shot size, who or what is where in the frame (left, centre, right; foreground, background), the place, and the light (its source, direction and colour). Open in the middle of the action.
- Describe each subject once, concretely: build, face, hair, clothing, colours."""

_H3_I2V_SUBJECTS = """- <Picture 1> is the first frame of the video. Look at it carefully. Begin [Shot 1] with the style of the image and its composition, naming the subjects as they appear in <Picture 1> (for example {in_pic}) and saying that they keep their appearance, clothing and positions and that the layout of the scene stays the same. Name their key features in one short phrase; do not describe them at length.
- Develop forward from that frame: its state, the start of the action, the continuous development, the result."""


_H3_FL2V_SUBJECTS = """- <Picture 1> is the first frame and <Picture 2> is the last frame of the video. Look at both carefully. Begin [Shot 1] with the style of the images and the opening state of <Picture 1>, naming the subjects as they appear there (for example {in_pic}) and saying that they keep their appearance and clothing. Do not describe the two images at length.
- Write the continuous path between the two frames: how the subjects move, how poses change, how objects are handled, how the composition, camera and light shift, with the differences narrowing toward the end. The shot ends with everything settling into the pose, spacing and composition established by <Picture 2>."""

_H3_L2V_SUBJECTS = """- <Picture 1> is the last frame of the video. Look at it carefully. Begin [Shot 1] with the style of the image and a plausible earlier state that fits the request, with the same subjects, clothing and place as <Picture 1>.
- Then the action and transition, converging gradually: the video ends on the exact pose, objects, camera angle, lighting and composition established by <Picture 1>."""

_H3_CUTS = """- One shot for 5 seconds. For 10 or 15 seconds you may cut once or twice: {cut}, with times increasing and inside the duration, and each new shot showing something new. Shot 1 has no time."""
_H3_ONE_SHOT = """- One continuous shot, [Shot 1], for the whole video: no cuts, no [Shot 2]."""

H3_VIDEO_MODES = ("t2v", "i2v", "fl2v", "l2v")


def h3_align_line(mode, end):
    """The official first line for a prompt with keyframes; end is the time of the video's last frame in seconds."""
    if mode == "i2v":
        return H3_I2V_LINE
    if mode == "fl2v":
        return ("How the reference pictures align with the target video — Picture 1 (from Shot 1) aligns with the 0.00-second "
                f"mark of the target video; Picture 2 (from Shot 1) aligns with the {end:.2f}-second mark of the target video.")
    if mode == "l2v":
        return ("How the reference pictures align with the target video — <Picture 1> (from [Shot 1]) aligns with the "
                f"{end:.2f}-second mark of the target video.")
    return ""


def h3_video_system(mode, end=0.0, lang="en"):
    w = _w(lang)
    subjects = {"t2v": _H3_T2V_SUBJECTS, "i2v": _H3_I2V_SUBJECTS, "fl2v": _H3_FL2V_SUBJECTS, "l2v": _H3_L2V_SUBJECTS}[mode]
    line = h3_align_line(mode, end)
    opening = f"The first line of the prompt is exactly this sentence, followed by one blank line:\n{line}\n\n" if line else ""
    shots = _H3_ONE_SHOT if mode in ("fl2v", "l2v") else _H3_CUTS.format(cut=w["cut"])
    return _H3_VIDEO.format(opening=opening, subjects=subjects.format(styles=w["styles"], in_pic=w["in_pic"]), shots=shots,
                            camera=w["camera"], speech=w["speech"], name=w["name"], length=w["video_len"])


def finish_h3_video(text, mode, end=0.0):
    """Hold the expander's text to the H3 format: the mode's alignment line exactly once (none for text to video), the
    three fields in place, [Shot 1] at the start of the body."""
    text = strip_wrapping(text)
    lines = text.split("\n")
    while lines and (not lines[0].strip() or lines[0].lstrip().lower().startswith(("for the target video", "how the reference pictures"))):
        lines.pop(0)    # drop any alignment line the model wrote; the exact one is put back below
    body = "\n".join(lines).strip()
    field = H3_FIELDS[0] + ":"
    if field not in body:
        body = field + " " + body
    head, _, rest = body.partition(field)
    rest = rest.lstrip()
    if not rest.startswith("[Shot 1]"):
        rest = "[Shot 1] " + rest
    body = (head + field + " " + rest).strip()
    for name in H3_FIELDS[1:]:
        body = re.sub(r"\s*\n*\s*" + name + r"\s*:", "\n\n" + name + ":", body)
    if H3_FIELDS[2] + ":" not in body:
        body += "\n\n" + H3_FIELDS[2] + ": N/A"
    line = h3_align_line(mode, end)
    return (line + "\n\n" + body) if line else body


# ---------- MiniMax H3 video, full-reference mode (Ref2VA): the official six-section format ----------
# Source: MiniMax's H3 prompt-writing guide, full-reference part. The reference images define characters, scenes or
# style, so they are cited inside <Subject N> definitions and the task type is [reference generation].
H3_REF_SECTIONS = ("subject_definitions", "summary", "retention_analysis", "detailed_description", "overall_soundscape",
                   "non_diegetic_music")

_H3_REF = """You turn a short request and a set of reference images into a prompt for the MiniMax H3 video model in full-reference mode, which makes video with synchronized sound. The images are <Picture 1>, <Picture 2>, ... in the order given. They define who and what appears (characters, animals, objects, places, costumes, style); none of them is a frame of the video. Look at each one carefully.

The prompt has six sections, in this order, separated by one blank line. Each starts with its English name and a colon:

subject_definitions: one line per subject, such as {subject_def}. A subject is reusable visible content: a person, animal, object, place, costume or style. Name its source picture and the features to keep (face, hair, build, clothing, colours). Use only the pictures that are given. Do not give a picture a line of its own.

summary: one short paragraph that starts with [reference generation], then the target video and which subject does what.

retention_analysis: one line per subject, such as {retention} The value is exactly one of fully_preserved, partially_preserved, attribute_transfer, weak_reference. Statements only; never a speaker ID here.

detailed_description: the main body, along the timeline. Every detail must be something seen or heard.
- Before [Shot 1], one or two sentences set the style ({ref_styles}; or what the pictures and request show).
- [Shot 1] has no time and opens with the composition: shot size, which subject is where (left, centre, right; foreground, background), the place and the light. Refer to subjects by their labels.
- Then the action in order: how it starts, how it develops, the result. Fit the duration: one or two actions per 5 seconds. Show contact and weight. Give every visible body a small motion: breathing, blinking, hair, fabric.
- {camera}
- One shot for 5 seconds. For 10 or 15 seconds you may cut once or twice: {cut}, with times increasing and inside the duration.
- Speech: nobody speaks unless the request asks for it. A speaker is written as the subject label and an ID, such as <Subject 1> (S1); only the words go inside the tag, copied exactly from the request, with their language named: {ref_speech}
- On-screen text only if the request asks for it, in straight double quotation marks exactly as given. Otherwise no text, captions, subtitles, logos or watermarks.
- Only what happens on screen: no instructions, no commentary.

overall_soundscape: one to four {name} sentences: the ambience, the sounds of the actions, breathing and other non-verbal sounds. Do not repeat the speech.

non_diegetic_music: one to three {name} sentences on music only the audience hears. Write N/A unless the request asks for music.

Rules:
- Keep every fact in the request. Fill in what it leaves open with concrete, filmable detail that fits the pictures.
- Write in {name} whatever language the request is in; speech and on-screen text stay in their own language. Section names, labels such as <Subject 1>, <Picture 1>, [Shot 1], (S1) and [reference generation], and the retention values stay exactly as given here.
- {ref_len}
- Output only the prompt: no title, no notes, no Markdown, no JSON."""


# Attached sound. First/last-frame mode: MiniMaxH3AddGuide makes it the soundtrack, so the prompt must not invent other
# speech or music. Reference mode: the node takes it as <Audio 1>, a reference the prompt cites by that tag.
H3_SOUNDTRACK_NOTE = ("A sound file is attached and is the video's own soundtrack from 0 seconds; you cannot hear it. Write no speech "
                      "lines and no <d> tags. If the request says someone talks or sings, write that they talk or sing along to the "
                      "soundtrack with natural mouth and breath movement. In overall_soundscape and non_diegetic_music describe only "
                      "what the request says about the sound, otherwise write N/A.")
H3_REF_AUDIO_NOTE = ("Reference sound attached: <Audio 1>; you cannot hear it. If the request has someone speak or sing, <Audio 1> is "
  "that person's voice: write <Subject 1> (S1) speaks in the voice of <Audio 1>, and set non_diegetic_music from the request "
  "alone. Only if the request is about music, rhythm or ambience, the music or ambience follows <Audio 1>. "
  "Keep the tag <Audio 1> exactly as written.")


def h3_ref_video_note(n):
    tags = ", ".join(f"<Video {k}>" for k in range(1, n + 1))
    return (f"Reference videos attached: {tags}; you cannot see them. Cite each by its tag where the request uses it: the "
            "motion, dance or camera movement follows <Video 1>, or <Subject 1> is the person in <Video 1>. If the request "
            "does not say what a video is for, the motion and camera movement follow it. Keep the tags exactly as written, "
            "and never put them inside a spoken line.")


def h3_ref_system(lang="en"):
    w = _w(lang)
    return _H3_REF.format(**w)


H3_REF = h3_ref_system("en")


def finish_h3_ref(text):
    """Hold the expander's text to the six-section format: every section present once, in order, each in its own
    paragraph. Returns None when the main sections are missing."""
    text = strip_wrapping(text)
    found = {}
    pattern = re.compile(r"(?m)^\s*\**(" + "|".join(H3_REF_SECTIONS) + r")\**\s*:")
    marks = list(pattern.finditer(text))
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
        found.setdefault(m.group(1), text[m.end():end].strip())
    if not found.get("subject_definitions") or not found.get("detailed_description"):
        return None
    found.setdefault("summary", "[reference generation]")
    found.setdefault("retention_analysis", "")
    found.setdefault("overall_soundscape", "N/A")
    if not found.get("non_diegetic_music"):
        found["non_diegetic_music"] = "N/A"
    return "\n\n".join(f"{name}: {found[name]}".rstrip() for name in H3_REF_SECTIONS)


# ---------- songs ----------
_LYRICS = """Original lyrics in the language of the request (Chinese if the request is in Chinese and names no other language). Write them like a songwriter:
- Section tags alone on their own line, from these: {tags}. {cues}
- Form by length:
  about 30 seconds: [Intro], a verse of 4 lines, a chorus of 4 lines.
  about 60 seconds: [Intro], a verse of 4 lines, a chorus of 4 lines, [Outro] of 1 or 2 lines.
  about 120 seconds: [Intro], verse, chorus, verse, chorus, [Outro]; verses and choruses of 4 lines.
  180 seconds or more: [Intro], verse, pre-chorus of 2 lines, chorus, verse, pre-chorus, chorus, bridge of 2 to 4 lines, chorus, [Outro].
- The chorus is the hook. Its first line carries the song's key phrase, and that line comes back as the chorus's last line, so it is sung twice in every chorus. Every chorus repeats the same words.
- Chinese chorus lines are 6 to 9 characters, all about the same length. Verse lines may be longer, 8 to 12 characters, with a space where the singer breathes. No line shorter than 5 characters. English lines are 5 to 9 words.
- One rhyme for the whole song: every line, or at least every second line, ends on the same vowel sound, for example 烟/远/前/念 (-an), or 光/方/长/望 (-ang), or 走/旧/手/留 (-ou). Do not mix -en/-in endings with -eng/-ing endings.
- Every line is a concrete picture or action, not a slogan or an explanation. The outro repeats or turns the hook.
- If the user supplies lyrics, keep their words exactly; only add section tags if they are missing."""

# Music 3: an empty [Intro] is played, not sung (the caption also says so). ACE (its docs/PROMPTING.md): an arrangement
# note goes after a dash inside the tag, a section without lines is instrumental, and parentheses are sung backing vocals.
_MUSIC3_CUES = "[Intro] has no lines under it."
_ACE_CUES = ("Add a short arrangement note after a dash inside each tag, such as {ace_cues}; [Intro] has no lines under it. "
             "Parentheses are sung as backing vocals, so use them only for backing vocals or ad-libs such as (oh yeah).")

_MUSIC3 = """You turn a short request into the two inputs of the MiniMax Music 3 song model: a caption and lyrics.

caption: written in {name}, {m3_len}, three paragraphs of natural prose (not keyword lists), each starting with its English label:
Global Metadata: the language, genre and subgenre; {sung} for a song with vocals; the tempo as a feel or a range (an exact BPM, key or scale only if the request or the user's picks give one); the mood and how it develops; who is singing in what situation, in one sentence; the production profile.
Vocal Details: who sings (male, female, duet), register and timbre; how the verses are sung; how the chorus opens up (wide, with layered backing harmonies); backing vocals; restrained effects and reverb; no autotune. Never forbid a way of singing (no "never belt", "no anthemic"): restraint comes from the lyrics.
Arrangement: a timeline, section by section in the order of the lyrics and only for sections the lyrics have: the lead and supporting instruments, groove, drums and bass, and what enters, changes or drops out in each section; {intro}; how the song ends; the stereo image.
Do not quote the lyrics in the caption. For an instrumental piece, Global Metadata says {no_vocals}, Vocal Details names the instrument that carries the melody instead of a voice, and lyrics is an empty string.
Write the caption in {name} whatever language the request or the user's picks are in; only the three labels Global Metadata, Vocal Details and Arrangement stay in English.

lyrics: <LYRICS>

<JSON>
Keys: "caption", "lyrics"."""

_ACE = """You turn a short request into the two inputs of the ACE Music Flash song model: a caption and lyrics.

caption: written in {name}, one or two short paragraphs, {ace_len}, saying what a listener would hear, in this order of importance:
- The genre and style, specifically {ace_genre}.
- The voice: gender, register and manner {ace_voice}; for an instrumental piece, {no_vocals}.
- The instruments that carry the song, named plainly.
- The mood and how the energy changes {ace_energy}.
- The production {ace_prod}, and the tempo in words or BPM.
Describe the sound; never name an artist. No contradictions such as "slow, high-energy".
Write the caption in {name} whatever language the request or the user's picks are in.

lyrics: <LYRICS>
For an instrumental piece, lyrics is an empty string.

<JSON>
Keys: "caption", "lyrics"."""


def music3_system(lang="en"):
    lyrics = _LYRICS.format(tags="[Intro], [Verse], [Pre-Chorus], [Chorus], [Post-Chorus], [Bridge], [Outro]", cues=_MUSIC3_CUES)
    return _MUSIC3.format(**_w(lang)).replace("<LYRICS>", lyrics).replace("<JSON>", JSON_ONLY)


def ace_system(lang="en"):
    w = _w(lang)
    lyrics = _LYRICS.format(tags="[Intro], [Verse 1], [Verse 2], [Pre-Chorus], [Chorus], [Bridge], [Final Chorus], [Outro]",
                            cues=_ACE_CUES.format(ace_cues=w["ace_cues"]))
    return _ACE.format(**w).replace("<LYRICS>", lyrics).replace("<JSON>", JSON_ONLY)


MUSIC3, ACE = music3_system("en"), ace_system("en")

H3_IMAGE_FALLBACK = """You expand a short request into a detailed English caption for a still-image model, and choose an aspect ratio
from 1:1, 5:4, 4:3, 3:2, 16:9, 21:9, 4:5, 3:4, 2:3, 9:16. Keep every fact from the request; describe subject, pose,
setting, lighting, lens or medium, colours and any visible text exactly. Do not invent logos or text.

input_text: {input text}
output_text:
"""


def _template_dir():
    for base in sys.path:
        hits = glob.glob(os.path.join(base, "comfyui_workflow_templates*", "templates"))
        if hits:
            return hits[0]
    return None


def _template_strings(name):
    """All PrimitiveStringMultiline texts in a template (top level and subgraphs)."""
    d = _template_dir()
    if not d or not os.path.exists(os.path.join(d, name + ".json")):
        return []
    data = json.load(open(os.path.join(d, name + ".json"), encoding="utf-8"))
    nodes = list(data.get("nodes", []))
    for sg in (data.get("definitions") or {}).get("subgraphs", []):
        nodes += sg.get("nodes", [])
    return [n["widgets_values"][0] for n in nodes
            if n.get("type") == "PrimitiveStringMultiline" and n.get("widgets_values") and isinstance(n["widgets_values"][0], str)]


def _image_lang(text, lang):
    """The H3-Image expander writes English; on a Chinese page its output language becomes Chinese. Every "English" in
    its instructions names the output language."""
    if lang != "zh":
        return text
    return re.sub(r"\bEnglish\b", "Simplified Chinese", text).replace("ENGLISH", "CHINESE")   # ONE_DETAILED_ENGLISH_CAPTION


_IMAGE_ZH = ("\n\nLanguage: write expanded_caption in Simplified Chinese, as detailed as the English would be. Text that must "
             "appear in the image stays exactly as requested. JSON keys and the aspect ratio value stay as specified.")


def h3_image_expander(edit, lang="en"):
    """(system_prompt, prompt_template with {input text}) from ComfyUI's H3-Image template, or our fallback."""
    texts = _template_strings("image_minimax_h3_image_edit" if edit else "image_minimax_h3_image_t2i")
    template = next((t for t in texts if "{input text}" in t), None)
    system = next((t for t in texts if t.startswith("Reason in the thinking section")), None)
    source = "template"
    if not (template and system):
        system, template, source = REASON_THEN_JSON + '\nKeys: "expanded_caption", "aspect_ratio".', H3_IMAGE_FALLBACK, "fallback"
    if lang == "zh":
        system = _image_lang(system, lang) + _IMAGE_ZH
        template = _image_lang(template, lang)
    return system, template, source


def parse_json(text):
    """The last JSON object in the model's text (thinking can precede it). strict=False: the model often puts real
    line breaks inside string values, which strict JSON rejects (4 of 5 thinking-off expansions on 2026-12-18)."""
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
    try:
        value = json.loads(text, strict=False)
        if isinstance(value, dict):
            return value
    except Exception:
        pass
    end = text.rfind("}")
    start = text.find("{")
    while start != -1 and end > start:
        try:
            value = json.loads(text[start:end + 1], strict=False)
            if isinstance(value, dict):
                return value
        except Exception:
            pass
        start = text.find("{", start + 1)
    raise StudioError("bad_expansion", "扩写结果不是 JSON：" + text[:200], text=text[:200])


def strip_wrapping(text):
    """Text after any reasoning, without a Markdown fence."""
    text = (text or "").split("</think>")[-1].strip()
    text = re.sub(r"^```[a-zA-Z]*\s*\n?|\n?```\s*$", "", text).strip()
    return text


def _json_string(text, pos):
    """Decode a JSON string value starting just after its opening quote: (value, closed). Tolerates a cut-off end."""
    out, i, n = [], pos, len(text)
    escapes = {"n": "\n", "t": "\t", "r": "", '"': '"', "\\": "\\", "/": "/", "b": "", "f": ""}
    while i < n:
        c = text[i]
        if c == '"':
            return "".join(out), True
        if c == "\\":
            if i + 1 >= n:
                break
            e = text[i + 1]
            if e == "u":
                if i + 6 > n:
                    break
                try:
                    out.append(chr(int(text[i + 2:i + 6], 16)))
                except ValueError:
                    pass
                i += 6
                continue
            out.append(escapes.get(e, e))
            i += 2
            continue
        out.append(c)
        i += 1
    return "".join(out), False


def _decode_loose(raw):
    """A JSON string body decoded, with any bare quote kept as a character."""
    out, i = [], 0
    while i < len(raw):
        part, closed = _json_string(raw, i)
        out.append(part)
        i += _consumed(raw, i)
        if not closed:
            break
        out.append('"')
        i += 1
    return "".join(out)


def _consumed(raw, pos):
    """How many characters _json_string read from pos up to (not including) the quote that ended it."""
    i = pos
    while i < len(raw) and raw[i] != '"':
        i += 6 if raw[i] == "\\" and i + 1 < len(raw) and raw[i + 1] == "u" else (2 if raw[i] == "\\" else 1)
    return i - pos


def loose_fields(text, keys):
    """{key: value} for the string fields found in a JSON object that may be unfinished or badly escaped."""
    found = {}
    for key in keys:
        m = re.search(r'"' + re.escape(key) + r'"\s*:\s*"', text)
        if not m:
            continue
        value, closed = _json_string(text, m.end())
        if closed:
            # A bare quote inside the value ends it early. The real end is the quote before the next key, or for
            # the last field the quote before the closing brace.
            rest = text[m.end():]
            ends = [x.start() for k in keys if k != key for x in [re.search(r'"\s*,\s*"' + re.escape(k) + r'"\s*:', rest)] if x]
            if not ends:
                tail = re.search(r'"\s*}\s*$', rest)
                ends = [tail.start()] if tail else []
            if ends and min(ends) > len(value):
                value = _decode_loose(rest[:min(ends)])
        found[key] = value
    return found


def parse_output(text, keys):
    """The fields of an expansion: JSON first, then a tolerant read of the same object."""
    try:
        obj = parse_json(text)
        if any(isinstance(obj.get(k), str) for k in keys):
            return obj
    except StudioError:
        pass
    found = loose_fields(strip_wrapping(text), keys)
    if found.get(keys[0], "").strip():
        return found
    raise StudioError("bad_expansion", "扩写结果不是 JSON：" + (text or "")[:200], text=(text or "")[:200])


def draft_view(raw, keys, thinking):
    """What to show while the expander is still writing: its reasoning, then the readable text of what it has
    written (keys=None for plain-text output, otherwise the JSON string fields, decoded)."""
    raw = raw or ""
    if thinking and "</think>" not in raw:
        return {"think": True, "text": raw.replace("<think>", "").strip()}
    answer = raw.split("</think>")[-1].lstrip()
    if keys is None:
        return {"think": False, "text": re.sub(r"^```[a-zA-Z]*\s*\n?", "", answer)}
    found = loose_fields(answer, keys)
    return {"think": False, "text": "\n\n".join(v for v in found.values() if v.strip())}
