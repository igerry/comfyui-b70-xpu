# Wusong Studio (武松工坊)

[中文](README.zh-CN.md)

A one-page front end for ComfyUI, for people who don't want to touch a workflow. Pick what to make, give a
sentence (and a picture, if you have one), press Generate. The page builds the ComfyUI workflow, runs it, and
shows the result. Each tab names the model behind it, and so does every result.

| Tab | Model | You give | You get |
|---|---|---|---|
| Video | MiniMax H3 (turbo LoRA, 6 steps) | a sentence, optionally a first frame, a last frame, or both, and a sound file as the soundtrack | a 5, 10 or 15 s video with sound, or as long as the sound; 480p to 1080p (1080p up to 10 s) |
| Video · Reference | MiniMax H3 Ref2VA (turbo LoRA v4, 6 steps) | a sentence, up to 9 reference images (people, places, style), optionally one reference video (motion, camera) and one sound (a voice, music) | the same as Video |
| Image | MiniMax H3-Image | a sentence, optionally up to 3 reference images to edit | an image, 1K, 2K or 4K on the long side |
| Song | MiniMax Music 3 | a sentence, optionally your own lyrics and picked genre, mood, voice, tempo, instruments | a 60–240 s song or instrumental |
| Song (ACE) | ACE Music V1 Flash | the same as Song | a 30–180 s song or instrumental, plus the score (ABC) and arrangement plan (YAML) the model wrote first, as downloads |

**Prompt writing.** A one-line request is a poor prompt for these models: H3 wants a sectioned shot description,
Music 3 wants a structured style caption plus tagged lyrics. With "AI prompt expansion" on, the studio first
runs Qwen3.5 9B through ComfyUI's `TextGenerateV2` node to expand the request into that form (for H3-Image it uses
the expander prompt shipped with ComfyUI's own H3-Image templates). The expanded prompt is shown on each result and
can be edited and re-run.

**Sizes come out exact.** Video sizes are the standard ones: the short side is 480, 720, 768 or 1080 pixels and the
long side follows the aspect (720p 9:16 is 720×1280, 480p is 480×854). H3 works in 32-pixel steps, so the studio
generates at the next multiple of 32 up and centre-crops the difference, at most 16 pixels a side (720×1280 is
generated at 736×1280). 1080p is slow: on the B70 a 5 s video took 706 s and a 10 s video 2534 s to generate (single
runs, text to video), against 84 s and 152 s at 480p. With a first or last frame, the long side follows the (first) image's shape (clamped to between 9:16
and 16:9) and the image is scaled and centre-cropped to the generated size. Images are sized by the long side
(1024, 2048 or 4096); every listed aspect divides exactly (2K 9:16 is 1152×2048). An edit takes the shape of the
first reference image.

**Model download.** The model library lists the files each tab needs, marks which ComfyUI already sees, and
downloads the missing ones from Hugging Face or ModelScope (same repositories and paths on both). Downloads resume
after an interruption and are checked against the size and sha256 in [`studio/manifest.json`](studio/manifest.json)
before they are put in place.

## Requirements

- A ComfyUI recent enough to have the MiniMax H3, H3-Image, Music 3, ACE Music V1 Flash and `TextGenerateV2` nodes
  (developed against ComfyUI 0.49.0).
- For the Video · Reference tab only: the custom node pack
  [ComfyUI-MiniMax-H3-Turbo](https://github.com/larryvrh/ComfyUI-MiniMax-H3-Turbo). Its turbo LoRA v4 needs that
  pack's own loader and sampler; the core LoRA loader does not apply it fully. Without the pack the tab says which
  nodes are missing and does not start jobs. Every other tab uses core nodes only.
- Python with `aiohttp` and Pillow. ComfyUI's own environment already has both, so the simplest is to run the
  studio with ComfyUI's Python.
- `ffmpeg` and `ffprobe` on the PATH, for reference videos (re-encoded to 24 fps, at most 15 s, short side at most
  720; under 2 s is refused) and for a video as long as its sound.

## Run

```bash
cd webui
/path/to/comfyui-venv/bin/python -m studio \
    --comfy http://127.0.0.1:8188 \
    --models-dir /path/to/ComfyUI/models
```

Then open `http://<this machine>:8288/`.

| Option | Environment variable | Default | |
|---|---|---|---|
| `--comfy` | `STUDIO_COMFY` | `http://127.0.0.1:8188` | ComfyUI address |
| `--comfy-ui` | `STUDIO_COMFY_UI` | the `--comfy` address | where the page's "ComfyUI 工作流" link points |
| `--host` | `STUDIO_HOST` | `0.0.0.0` | listen address |
| `--port` | `STUDIO_PORT` | `8288` | listen port |
| `--models-dir` | `STUDIO_MODELS_DIR` | none | ComfyUI's `models` directory; without it the page can't download |
| `--data-dir` | `STUDIO_DATA_DIR` | `~/.local/share/b70-studio` | where the job list is kept |
| `--title` | `STUDIO_TITLE` | `武松工坊` | page title |

`HF_ENDPOINT` and `MODELSCOPE_ENDPOINT` override the download hosts (for a mirror). A Hugging Face token in
`~/.cache/huggingface/token` is sent to Hugging Face if present; none of the listed repositories needs one.

## Things to know

- **No login.** Anyone who can reach the port can start jobs and downloads. Run it on a home or office network
  only, or put it behind something that authenticates.
- Jobs run one at a time, in the order submitted. Results stay in ComfyUI's `output/studio/` folder.
- Cancel interrupts ComfyUI and the next job starts. On Intel Arc the OmniXPU node's `xpu_interrupt_lookahead` makes
  that take seconds: without it ComfyUI notices the interrupt only at the end of a sampling step (H3 720p: 21 s from
  cancel to stopped, 1.7 s with it).
- Everything the page does goes through ComfyUI's HTTP API; nothing here loads a model itself. ComfyUI's own page
  keeps working alongside it.
- Downloading everything is about 126 GB; the Video tab alone is about 53 GB, and Video · Reference adds about 22 GB.
- The rail links to ComfyUI's own page, for anyone who wants to try workflows. A loopback host in the link is
  replaced by the host the page was opened from, so with the default `--comfy` the link works from other machines
  as long as ComfyUI listens on the network (`--listen 0.0.0.0`). Use `--comfy-ui` when ComfyUI is reached under
  another address.
- Chinese and English. The page follows the browser's languages (Chinese if any is listed) until the 中 / EN button
  at the bottom of the rail is used; `?lang=zh` or `?lang=en` in the address does the same.
- Light and dark themes. The default, automatic, turns dark at sunset and light at sunrise, computed in the browser
  for the main city of the browser's time zone. The 定位 link uses the browser's location instead; browsers only
  allow that on https or localhost. Adding `?theme=light`, `?theme=dark` or `?theme=auto` to the address also sets it.
- Each tab has its own address (`#video`, `#image`, `#music3`, `#ace`); `#models` opens the model library.
- ACE Music V1 Flash on Intel Arc needs the OmniXPU node's `xpu_sdpa_tiny_kv` fix. Without it, torch 2.14.1's XPU
  attention sometimes returns NaN when a long query meets a very short key/value set, which ACE's refiner does. Every
  210 s song came out as noise in our tests (6 of 6); with the fix, 12 of 12 songs were fine and generation time did
  not change. The tab offers up to 180 s, the longest tested is 210 s.
