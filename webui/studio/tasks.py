"""The five things the studio can make, each as: required weights, a prompt-expansion graph, a generation graph.

Graphs follow ComfyUI's own workflow templates for these models (video_minimax_h3_t2v / _i2v with the turbo LoRA
switched on, plus the same node's last_frame input; image_minimax_h3_image_t2i / _edit; audio_minimax_music_3;
audio_ace_music_flash) and use core ComfyUI nodes only, except the reference-video task: it runs ref2va with the
larryvrh turbo LoRA v4 through that LoRA's own nodes (custom node pack ComfyUI-MiniMax-H3-Turbo).
"""
import random

from . import prompts
from .errors import StudioError

EXPANDER = "qwen35_9b"
EXPANDER_MODEL = "Qwen3.5 9B"

# Video resolutions: the short side of the finished video. H3 works in 32-pixel steps, so the video is generated at the
# next multiple of 32 up and centre-cropped to the standard size (720p 9:16: generated 736x1280, delivered 720x1280).
VIDEO_P = {"480p": 480, "720p": 720, "768p": 768, "1080p": 1080}
# Image resolutions: the long side. Every listed aspect gives exact multiples of 64 at these sizes (2K 9:16 = 1152x2048).
IMAGE_K = {"1K": 1024, "2K": 2048, "4K": 4096}
# Longest video per resolution where it is lower than the longest offered (15 s = 362 frames, the top of H3's trained range).
VIDEO_MAX_SECONDS = {"1080p": 10}

ASPECTS = {"16:9": 16 / 9, "9:16": 9 / 16, "1:1": 1.0, "4:3": 4 / 3, "3:4": 3 / 4, "3:2": 3 / 2, "2:3": 2 / 3,
           "5:4": 5 / 4, "4:5": 4 / 5, "21:9": 21 / 9}


def _even(x):
    return max(2, int(round(x / 2)) * 2)


def _up32(x):
    return -(-int(x) // 32) * 32


def video_size(short, ratio):
    """Finished (width, height) with the given short side and width/height ratio (clamped to 9:16 .. 16:9)."""
    ratio = min(max(ratio, 9 / 16), 16 / 9)
    return (_even(short * ratio), short) if ratio >= 1 else (short, _even(short / ratio))


def image_size(long_side, ratio):
    """(width, height) with the given long side; the short side in 32-pixel steps (exact for the listed aspects)."""
    ratio = min(max(ratio, 1 / 4), 4)
    if ratio >= 1:
        return long_side, max(32, round(long_side / ratio / 32) * 32)
    return max(32, round(long_side * ratio / 32) * 32), long_side


def h3_frames(seconds):
    """ComfyUI template's rule: 24 fps, frame count of the form 17k + 5."""
    n = max(5, round(seconds * 24))
    return n + (5 - n % 17) % 17


def new_seed():
    return random.randint(1, 2**48)


def expansion_graph(names, system_prompt, user_prompt, seed, images=(), max_length=8192, thinking=False):
    """TextGenerateV2 on Qwen3.5 9B, text shown by PreviewAny (node 9) so it lands in /history."""
    g = {
        "1": {"class_type": "CLIPLoader", "inputs": {"clip_name": names[EXPANDER], "type": "minimax", "device": "default"}},
        "2": {"class_type": "TextGenerateV2", "inputs": {
            "clip": ["1", 0], "prompt": user_prompt, "max_length": max_length,
            "sampling_mode": "on", "sampling_mode.temperature": 1.0, "sampling_mode.top_k": 20, "sampling_mode.top_p": 0.95,
            "sampling_mode.min_p": 0.0, "sampling_mode.repetition_penalty": 1.0, "sampling_mode.presence_penalty": 0.0,
            "sampling_mode.seed": seed % 2**32, "thinking": thinking, "use_default_template": True, "mtp": "auto",
            "system_prompt": system_prompt}},
        "9": {"class_type": "PreviewAny", "inputs": {"source": ["2", 0]}},
    }
    for i, image in enumerate(images, start=1):
        g[f"3{i}"] = {"class_type": "LoadImage", "inputs": {"image": image}}
        g[f"4{i}"] = {"class_type": "ImageScaleToTotalPixels", "inputs": {"image": [f"3{i}", 0], "upscale_method": "area", "megapixels": 1.0, "resolution_steps": 32}}
        g["2"]["inputs"][f"images.image{i}"] = [f"4{i}", 0]
    return g, "9"


class Task:
    key = ""
    title = ""
    model = ""           # model name shown on the page
    kind = ""            # video | image | audio
    weights = []
    nodes = []           # node types beyond core ComfyUI that the generation graph needs
    max_images = 0
    experimental = False
    think = False        # Qwen3.5 thinking mode for the expansion; only H3-Image's template asks for it
    output_keys = None   # JSON string fields the expander answers with; None = plain text
    draft_keys = None    # the fields shown while it writes (default: all of output_keys)

    def expand(self, job, names, images):
        raise NotImplementedError

    def apply_raw(self, job, raw):
        """Turn the expander's text into job["final"]."""
        self.apply(job, prompts.parse_output(raw, self.output_keys))

    def apply(self, job, obj):
        raise NotImplementedError

    def draft(self, raw):
        """The expander's unfinished text, readable, for the page to show while it writes."""
        return prompts.draft_view(raw, self.draft_keys or self.output_keys, self.think)

    def plain(self, job):
        """Model inputs when the user skips expansion: their text as-is."""
        raise NotImplementedError

    def graph(self, job, names, images):
        raise NotImplementedError


class Video(Task):
    key, title, kind = "video", "视频（MiniMax H3）", "video"
    model = "MiniMax H3"
    weights = ["h3_fl2va", "h3_turbo_lora", "h3_te", "h3_video_vae", "h3_audio_vae"]
    max_images = 2       # first frame, last frame

    @staticmethod
    def mode(job):
        """t2v without images; one image is the first frame (i2v) or the last (l2v) by the "frame" option; two are both."""
        n = len(job.get("images") or [])
        if n >= 2:
            return "fl2v"
        if n == 1:
            return "l2v" if job["options"].get("frame") == "last" else "i2v"
        return "t2v"

    @staticmethod
    def end_time(job):
        """Time of the video's last frame, for the alignment line of a prompt with a last frame."""
        return (h3_frames(job["options"]["seconds"]) - 1) / 24

    def expand(self, job, names, images):
        o, mode = job["options"], self.mode(job)
        lines = [f"Request: {job['text']}", f"Duration: {o['seconds']} seconds"]
        if mode == "i2v":
            lines.append("<Picture 1> is attached: it is the first frame, and the video keeps its aspect ratio.")
        elif mode == "l2v":
            lines.append("<Picture 1> is attached: it is the last frame, and the video keeps its aspect ratio.")
        elif mode == "fl2v":
            lines.append("<Picture 1> and <Picture 2> are attached: the first frame and the last frame. The video keeps the aspect ratio of <Picture 1>.")
        else:
            shape = {"9:16": "vertical", "16:9": "horizontal", "1:1": "square"}.get(o["aspect"], "")
            lines.append(f"Aspect ratio: {o['aspect']}" + (f" ({shape})" if shape else ""))
        return expansion_graph(names, prompts.h3_video_system(mode, self.end_time(job), job.get("lang", "en")), "\n".join(lines), job["seed"],
                               images=images[:2], thinking=self.think)

    def apply_raw(self, job, raw):
        if len(prompts.strip_wrapping(raw)) < 40:
            raise StudioError("bad_expansion", "扩写结果太短：" + (raw or "")[:200], text=(raw or "")[:200])
        job["final"] = {"prompt": prompts.finish_h3_video(raw, self.mode(job), self.end_time(job))}

    def plain(self, job):
        job["final"] = {"prompt": job["text"]}

    def graph(self, job, names, images):
        o, f = job["options"], job["final"]
        short = VIDEO_P.get(o.get("resolution"), VIDEO_P["480p"])
        if images:
            iw, ih = job["image_sizes"][0]
            w, h = video_size(short, iw / ih)
        else:
            w, h = video_size(short, ASPECTS.get(o["aspect"], 9 / 16))
        gw, gh = _up32(w), _up32(h)
        g = {
            "1": {"class_type": "UNETLoader", "inputs": {"unet_name": names["h3_fl2va"], "weight_dtype": "default"}},
            "2": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["1", 0], "lora_name": names["h3_turbo_lora"], "strength_model": 1.0}},
            "3": {"class_type": "CLIPLoader", "inputs": {"clip_name": names["h3_te"], "type": "minimax", "device": "default"}},
            "4": {"class_type": "VAELoader", "inputs": {"vae_name": names["h3_video_vae"]}},
            "5": {"class_type": "VAELoader", "inputs": {"vae_name": names["h3_audio_vae"]}},
            "6": {"class_type": "MiniMaxH3ImageToVideo", "inputs": {"clip": ["3", 0], "vae": ["4", 0], "prompt": f["prompt"],
                                                                   "length": h3_frames(o["seconds"])}},
            "7": {"class_type": "BasicGuider", "inputs": {"model": ["2", 0], "conditioning": ["6", 0]}},
            "8": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "res_multistep"}},
            "9": {"class_type": "BasicScheduler", "inputs": {"model": ["2", 0], "scheduler": "simple", "steps": 6, "denoise": 1.0}},
            "10": {"class_type": "RandomNoise", "inputs": {"noise_seed": job["seed"]}},
            "11": {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["10", 0], "guider": ["7", 0], "sampler": ["8", 0],
                                                                    "sigmas": ["9", 0], "latent_image": ["6", 1]}},
            "12": {"class_type": "VAEDecode", "inputs": {"samples": ["11", 0], "vae": ["4", 0]}},
            "13": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["11", 0], "vae": ["5", 0]}},
            "16": {"class_type": "ImageCrop", "inputs": {"image": ["12", 0], "width": w, "height": h,
                                                         "x": (gw - w) // 2, "y": (gh - h) // 2}},
            "14": {"class_type": "CreateVideo", "inputs": {"images": ["16", 0], "audio": ["13", 0], "fps": 24.0}},
            "15": {"class_type": "SaveVideo", "inputs": {"video": ["14", 0], "filename_prefix": "studio/video", "format": "auto", "codec": "auto"}},
        }
        g["6"]["inputs"].update(width=gw, height=gh)
        mode = self.mode(job)
        frames = {"i2v": ["first_frame"], "l2v": ["last_frame"], "fl2v": ["first_frame", "last_frame"]}.get(mode, [])
        for i, (image, slot) in enumerate(zip(images, frames)):
            g[f"2{2 * i}"] = {"class_type": "LoadImage", "inputs": {"image": image}}
            g[f"2{2 * i + 1}"] = {"class_type": "ImageScale", "inputs": {"image": [f"2{2 * i}", 0], "upscale_method": "lanczos",
                                                                         "width": gw, "height": gh, "crop": "center"}}
            g["6"]["inputs"][slot] = [f"2{2 * i + 1}", 0]
        return g, "15"


class VideoRef(Video):
    """Full-reference mode (Ref2VA): up to 9 pictures define who and what appears. ref2va with the larryvrh turbo LoRA
    v4 (step 600, EMA) at strength 1.0, 6 steps, through that LoRA's own two nodes (ComfyUI-MiniMax-H3-Turbo): its
    loader also re-injects the LoRA's time conditioning into a pruned base, which the core LoRA loader does not."""
    key, title, kind = "video_ref", "视频 · 参考（MiniMax H3 Ref2VA）", "video"
    model = "MiniMax H3 Ref2VA"
    weights = ["h3_ref2va", "h3_turbo_v4", "h3_te", "h3_video_vae", "h3_audio_vae"]
    nodes = ["MiniMaxH3TurboLoRA", "MiniMaxH3TurboSampler"]
    max_images = 9

    def expand(self, job, names, images):
        o = job["options"]
        shape = {"9:16": "vertical", "16:9": "horizontal", "1:1": "square"}.get(o["aspect"], "")
        lines = [f"Request: {job['text']}", f"Duration: {o['seconds']} seconds",
                 f"Aspect ratio: {o['aspect']}" + (f" ({shape})" if shape else "")]
        images = images[:self.max_images]
        if images:
            lines.append(f"Reference pictures attached: {', '.join(f'<Picture {i}>' for i in range(1, len(images) + 1))}.")
        return expansion_graph(names, prompts.h3_ref_system(job.get("lang", "en")), "\n".join(lines), job["seed"], images=images[:self.max_images],
                               thinking=self.think)

    def apply_raw(self, job, raw):
        prompt = prompts.finish_h3_ref(raw)
        if not prompt:
            raise StudioError("bad_expansion", "扩写结果缺段：" + (raw or "")[:200], text=(raw or "")[:200])
        job["final"] = {"prompt": prompt}

    def graph(self, job, names, images):
        o, f = job["options"], job["final"]
        w, h = video_size(VIDEO_P.get(o.get("resolution"), VIDEO_P["480p"]), ASPECTS.get(o["aspect"], 9 / 16))
        gw, gh = _up32(w), _up32(h)
        g = {
            "1": {"class_type": "UNETLoader", "inputs": {"unet_name": names["h3_ref2va"], "weight_dtype": "default"}},
            "2": {"class_type": "MiniMaxH3TurboLoRA", "inputs": {"model": ["1", 0], "lora_name": names["h3_turbo_v4"],
                                                                "strength": 1.0, "low_vram": False}},
            "3": {"class_type": "CLIPLoader", "inputs": {"clip_name": names["h3_te"], "type": "minimax", "device": "default"}},
            "4": {"class_type": "VAELoader", "inputs": {"vae_name": names["h3_video_vae"]}},
            "5": {"class_type": "VAELoader", "inputs": {"vae_name": names["h3_audio_vae"]}},
            "6": {"class_type": "MiniMaxH3ReferenceToVideo", "inputs": {
                "clip": ["3", 0], "vae": ["4", 0], "audio_vae": ["5", 0], "prompt": f["prompt"], "width": gw, "height": gh,
                "length": h3_frames(o["seconds"]), "ref_image_size": "match"}},
            "7": {"class_type": "BasicGuider", "inputs": {"model": ["2", 0], "conditioning": ["6", 0]}},
            "8": {"class_type": "MiniMaxH3TurboSampler", "inputs": {}},
            "9": {"class_type": "BasicScheduler", "inputs": {"model": ["2", 0], "scheduler": "simple", "steps": 6, "denoise": 1.0}},
            "10": {"class_type": "RandomNoise", "inputs": {"noise_seed": job["seed"]}},
            "11": {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["10", 0], "guider": ["7", 0], "sampler": ["8", 0],
                                                                    "sigmas": ["9", 0], "latent_image": ["6", 1]}},
            "12": {"class_type": "VAEDecode", "inputs": {"samples": ["11", 0], "vae": ["4", 0]}},
            "13": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["11", 0], "vae": ["5", 0]}},
            "16": {"class_type": "ImageCrop", "inputs": {"image": ["12", 0], "width": w, "height": h,
                                                         "x": (gw - w) // 2, "y": (gh - h) // 2}},
            "14": {"class_type": "CreateVideo", "inputs": {"images": ["16", 0], "audio": ["13", 0], "fps": 24.0}},
            "15": {"class_type": "SaveVideo", "inputs": {"video": ["14", 0], "filename_prefix": "studio/video_ref", "format": "auto", "codec": "auto"}},
        }
        for i, image in enumerate(images[:self.max_images], start=1):
            g[f"4{i}"] = {"class_type": "LoadImage", "inputs": {"image": image}}
            g["6"]["inputs"][f"ref_images.ref_image_{i}"] = [f"4{i}", 0]
        return g, "15"


class Image(Task):
    key, title, kind = "image", "图片（MiniMax H3-Image）", "image"
    model = "MiniMax H3-Image"
    weights = ["h3i_dit", "h3_te", "h3i_vae"]
    think = True
    max_images = 3
    output_keys = ("expanded_caption", "aspect_ratio")
    draft_keys = ("expanded_caption",)

    def expand(self, job, names, images):
        system, template, _ = prompts.h3_image_expander(edit=bool(images), lang=job.get("lang", "en"))
        text = job["text"]
        if images and "<Picture" not in text:
            text = "Edit <Picture 1>: " + text
        return expansion_graph(names, system, template.replace("{input text}", text), job["seed"], images=images[:3], thinking=self.think)

    def apply(self, job, obj):
        caption = str(obj.get("expanded_caption") or obj.get("caption") or "").strip()
        job["final"] = {"prompt": caption or job["text"]}
        if job["options"].get("aspect") == "auto" and obj.get("aspect_ratio") in ASPECTS:
            job["final"]["aspect"] = obj["aspect_ratio"]

    def plain(self, job):
        job["final"] = {"prompt": job["text"]}

    def graph(self, job, names, images):
        o, f = job["options"], job["final"]
        long_side = IMAGE_K.get(o.get("resolution"), IMAGE_K["2K"])
        if images:
            iw, ih = job["image_sizes"][0]
            w, h = image_size(long_side, iw / ih)
        else:
            aspect = f.get("aspect") or (o["aspect"] if o.get("aspect") in ASPECTS else "1:1")
            w, h = image_size(long_side, ASPECTS[aspect])
        g = {
            "1": {"class_type": "UNETLoader", "inputs": {"unet_name": names["h3i_dit"], "weight_dtype": "default"}},
            "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": names["h3_te"], "type": "minimax", "device": "default"}},
            "3": {"class_type": "VAELoader", "inputs": {"vae_name": names["h3i_vae"]}},
            "5": {"class_type": "MiniMaxH3ImageConditioning", "inputs": {"clip": ["2", 0], "vae": ["3", 0], "prompt": f["prompt"],
                                                                         "width": w, "height": h}},
            "6": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["5", 0]}},
            "7": {"class_type": "KSampler", "inputs": {"model": ["1", 0], "positive": ["5", 0], "negative": ["6", 0], "latent_image": ["5", 1],
                                                      "seed": job["seed"], "steps": 6, "cfg": 1.0, "sampler_name": "euler",
                                                      "scheduler": "simple", "denoise": 1.0}},
            "8": {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["3", 0]}},
            "9": {"class_type": "SaveImage", "inputs": {"images": ["8", 0], "filename_prefix": "studio/image"}},
        }
        for i, image in enumerate(images[:3], start=1):
            g[f"2{i}"] = {"class_type": "LoadImage", "inputs": {"image": image}}
            # reference 1 is framed to the output size; the others go in at about 1 MP, as in the template
            g[f"3{i}"] = ({"class_type": "ImageScale", "inputs": {"image": [f"2{i}", 0], "upscale_method": "lanczos",
                                                                  "width": w, "height": h, "crop": "center"}} if i == 1 else
                          {"class_type": "ImageScaleToTotalPixels", "inputs": {"image": [f"2{i}", 0], "upscale_method": "lanczos",
                                                                               "megapixels": 1.0, "resolution_steps": 32}})
            g["5"]["inputs"][f"images.image_{i}"] = [f"3{i}", 0]
        return g, "9"


# Song presets: the page shows them as choices, the expander gets them in English. "auto" leaves the choice to the expander.
SONG_CHOICES = {
    "genre": {"pop": "pop", "ballad": "slow ballad", "folk": "acoustic folk", "rock": "rock", "chinese": "Chinese-style (guofeng) pop",
              "rnb": "R&B", "hiphop": "hip-hop / rap", "electronic": "electronic dance", "jazz": "jazz", "lofi": "lo-fi",
              "anime": "anime opening (J-pop)", "children": "children's song"},
    "mood": {"happy": "happy, upbeat", "warm": "warm, tender", "sad": "sad, melancholic", "epic": "epic, uplifting",
             "calm": "calm, relaxing", "romantic": "romantic", "energetic": "energetic, driving"},
    "vocal": {"male": "male lead vocal", "female": "female lead vocal", "duet": "male and female duet", "choir": "choir"},
    "tempo": {"slow": "slow tempo (around 70 BPM)", "mid": "medium tempo (around 100 BPM)", "fast": "fast tempo (around 130 BPM)"},
}
INSTRUMENTS = {"piano": "piano", "acoustic_guitar": "acoustic guitar", "electric_guitar": "electric guitar", "strings": "string section",
               "synth": "synthesizers", "drums": "drum kit", "bass": "bass", "guzheng": "guzheng", "erhu": "erhu", "dizi": "dizi (bamboo flute)",
               "pipa": "pipa", "sax": "saxophone", "violin": "violin", "ukulele": "ukulele"}
MAX_INSTRUMENTS = 4


def song_picks(o):
    labels = {"genre": "Genre", "mood": "Mood", "vocal": "Vocals", "tempo": "Tempo"}
    out = [f"{labels[k]}: {SONG_CHOICES[k][o[k]]}" for k in labels
           if o.get(k) in SONG_CHOICES[k] and not (k == "vocal" and o.get("instrumental"))]
    inst = [INSTRUMENTS[i] for i in o.get("instruments") or [] if i in INSTRUMENTS]
    if inst:
        out.append("Featured instruments: " + ", ".join(inst))
    return out


class _Song(Task):
    kind = "audio"
    system = staticmethod(lambda lang: "")
    output_keys = ("caption", "lyrics")

    def expand(self, job, names, images):
        o = job["options"]
        lines = [f"Request: {job['text']}", f"Length: about {o['seconds']} seconds"]
        if o.get("instrumental"):
            lines.append("Instrumental piece: no vocals.")
        picks = song_picks(o)
        if picks:
            lines.append("The user picked these; the caption must follow them exactly:\n" + "\n".join(picks))
        if job.get("lyrics"):
            lines.append("The user supplied these lyrics; keep the words exactly:\n" + job["lyrics"])
        return expansion_graph(names, self.system(job.get("lang", "en")), "\n".join(lines), job["seed"], thinking=self.think)

    def apply(self, job, obj):
        lyrics = job.get("lyrics") or str(obj.get("lyrics") or "")
        if job["options"].get("instrumental"):
            lyrics = self.instrumental_lyrics
        job["final"] = {"caption": str(obj.get("caption") or job["text"]).strip(), "lyrics": lyrics.strip()}

    def plain(self, job):
        lyrics = self.instrumental_lyrics if job["options"].get("instrumental") else (job.get("lyrics") or "")
        caption = "\n".join([job["text"], *song_picks(job["options"])])
        job["final"] = {"caption": caption, "lyrics": lyrics}


class Music3(_Song):
    key, title = "music3", "歌曲（MiniMax Music 3）"
    model = "MiniMax Music 3"
    weights = ["m3_dit", "m3_te", "m3_vae"]
    system = staticmethod(prompts.music3_system)
    instrumental_lyrics = "[Intro]\n(instrumental)"   # Music 3 needs lyrics; this placeholder gives an instrumental

    def graph(self, job, names, images):
        o, f = job["options"], job["final"]
        seconds = float(o["seconds"])
        g = {
            "1": {"class_type": "UNETLoader", "inputs": {"unet_name": names["m3_dit"], "weight_dtype": "default"}},
            "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": names["m3_te"], "type": "minimax", "device": "default"}},
            "3": {"class_type": "VAELoader", "inputs": {"vae_name": names["m3_vae"]}},
            "4": {"class_type": "MiniMaxMusic3TextEncode", "inputs": {"clip": ["2", 0], "caption": f["caption"], "lyrics": f["lyrics"],
                                                                     "seed": job["seed"] % 2**32, "max_duration": seconds,
                                                                     "cfg_scale": 1.7, "top_k": 50}},
            "5": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["4", 0]}},
            "6": {"class_type": "EmptyMiniMaxMusic3LatentAudio", "inputs": {"seconds": ["4", 1], "batch_size": 1}},
            "7": {"class_type": "KSampler", "inputs": {"model": ["1", 0], "positive": ["4", 0], "negative": ["5", 0], "latent_image": ["6", 0],
                                                      "seed": job["seed"], "steps": 30, "cfg": 1.7, "sampler_name": "euler",
                                                      "scheduler": "simple", "denoise": 1.0}},
            "8": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["7", 0], "vae": ["3", 0]}},
            "9": {"class_type": "SaveAudio", "inputs": {"audio": ["8", 0], "filename_prefix": "studio/music3"}},
        }
        return g, "9"


class Ace(_Song):
    key, title = "ace", "歌曲（ACE Music V1 Flash）"
    model = "ACE Music V1 Flash"
    weights = ["ace_ckpt"]
    system = staticmethod(prompts.ace_system)
    instrumental_lyrics = "[Instrumental]"

    def graph(self, job, names, images):
        o, f = job["options"], job["final"]
        seconds = float(o["seconds"])
        song_seed = job["seed"] % 2**32
        common = {"caption": f["caption"], "lyrics": f["lyrics"], "duration": seconds, "seed": song_seed}
        g = {
            "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": names["ace_ckpt"]}},
            "6": {"class_type": "AceMusicFlashGenerateABC", "inputs": {
                "clip": ["1", 1], **common, "max_abc_tokens": 8192, "plan_mode": "generate", "plan_mode.plan_temperature": 1.0,
                "plan_mode.plan_top_k": 30, "plan_mode.plan_top_p": 0.9, "plan_mode.plan_repetition_penalty": 1.0,
                "plan_mode.plan_penalty_window": 0, "abc_temperature": 0.7, "abc_top_k": 30, "abc_top_p": 0.9,
                "abc_repetition_penalty": 1.005, "abc_penalty_window": 100, "loop_depth": 2}},
            "7": {"class_type": "TextEncodeAceMusicFlash", "inputs": {
                "clip": ["1", 1], **common, "use_abc": False, "plan_mode": "use supplied plan", "plan_mode.plan": ["6", 1],
                "abc": ["6", 0], "music_temperature": 1.0, "music_top_k": 100, "music_top_p": 0.95, "music_repetition_penalty": 1.2,
                "music_penalty_window": 50, "abc_temperature": 0.7, "abc_top_k": 30, "abc_top_p": 0.9,
                "abc_repetition_penalty": 1.005, "abc_penalty_window": 100, "loop_depth": 2}},
            "8": {"class_type": "EmptyAceMusicFlashLatentAudio", "inputs": {"seconds": ["7", 1], "batch_size": 1}},
            "9": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["7", 0]}},
            "10": {"class_type": "KSampler", "inputs": {"model": ["1", 0], "positive": ["7", 0], "negative": ["9", 0], "latent_image": ["8", 0],
                                                       "seed": job["seed"], "steps": 15, "cfg": 1.0, "sampler_name": "ab3",
                                                       "scheduler": "simple", "denoise": 1.0}},
            "11": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["10", 0], "vae": ["1", 2]}},
            "13": {"class_type": "SaveAudio", "inputs": {"audio": ["11", 0], "filename_prefix": "studio/ace"}},
        }
        return g, "13"


TASKS = {t.key: t for t in (Video(), VideoRef(), Image(), Music3(), Ace())}

# Options the page may send, with their allowed values; the first value is the default.
OPTIONS = {
    "video": {"seconds": [5, 10, 15], "aspect": ["9:16", "16:9", "1:1"], "resolution": ["480p", "720p", "768p", "1080p"],
              "frame": ["first", "last"]},
    "video_ref": {"seconds": [5, 10, 15], "aspect": ["9:16", "16:9", "1:1"], "resolution": ["480p", "720p", "768p", "1080p"]},
    "image": {"aspect": ["auto", "1:1", "3:4", "4:3", "9:16", "16:9"], "resolution": ["1K", "2K", "4K"]},
    "music3": {"seconds": [60, 120, 180, 240], "instrumental": [False, True]},
    "ace": {"seconds": [30, 60, 120, 180], "instrumental": [False, True]},
}
for _k in ("music3", "ace"):
    OPTIONS[_k].update({name: ["auto", *SONG_CHOICES[name]] for name in ("genre", "mood", "vocal", "tempo")})
# Multi-select options: allowed values; the default is none.
MULTI = {"music3": {"instruments": list(INSTRUMENTS)}, "ace": {"instruments": list(INSTRUMENTS)}}


# Defaults where the first choice in OPTIONS is not the default.
DEFAULTS = {"image": {"resolution": "2K"}, "music3": {"seconds": 120}, "ace": {"seconds": 120}}


def default_option(task_key, name):
    return DEFAULTS.get(task_key, {}).get(name, OPTIONS[task_key][name][0])


def clean_options(task_key, raw):
    out = {}
    for name, allowed in OPTIONS[task_key].items():
        value = (raw or {}).get(name)
        out[name] = value if value in allowed else default_option(task_key, name)
    for name, allowed in MULTI.get(task_key, {}).items():
        value = (raw or {}).get(name)
        picked = [v for v in value if v in allowed] if isinstance(value, list) else []
        out[name] = list(dict.fromkeys(picked))[:MAX_INSTRUMENTS]
    if task_key in ("video", "video_ref"):
        cap = VIDEO_MAX_SECONDS.get(out["resolution"])
        if cap and out["seconds"] > cap:
            out["seconds"] = cap
    return out
