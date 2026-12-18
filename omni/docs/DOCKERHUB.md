# comfyui-b70-xpu

**Current ComfyUI on an Intel Arc Pro B70, with the fast paths actually in use, and a one-page studio on top.**

ComfyUI 0.49.0 on `torch 2.14.1+xpu`, built from Intel's
[`intel/llm-scaler-omni:0.2.0-b3`](https://hub.docker.com/r/intel/llm-scaler-omni): the XPU
acceleration stack ported to the comfy-kitchen and comfy-aimdo versions ComfyUI 0.49 needs, repaired
where the upgrade silently broke it, and extended with kernels and fixes of our own. **Wusong Studio**
(武松工坊) runs next to ComfyUI: one sentence in Chinese or English becomes a video, an image or a song.
Same mount points and run commands as Intel's image.

Source, documentation and all measurements: **[github.com/igerry/comfyui-b70-xpu](https://github.com/igerry/comfyui-b70-xpu)**
· [中文说明](https://github.com/igerry/comfyui-b70-xpu/blob/main/README.zh-CN.md)

## Quick start

Requirements: Linux, an Intel Arc B-series GPU with working drivers, Docker.

```bash
# 1. Pull (10.7 GB in 32 layers, 4.2 GB to download)
docker pull gerrywang/comfyui-b70-xpu:0.2.0-b1

# 2. Validate: kernels load, runtime providers are in place, GPU is visible, INT8 is native
docker run --rm --device=/dev/dri gerrywang/comfyui-b70-xpu:0.2.0-b1 \
    /llm/entrypoints/validate_comfyui_image.sh

# 3. Run
docker run -itd --name comfyui \
    --device=/dev/dri --network=host --shm-size=16g --memory=96g \
    -v /path/to/comfyui_models:/models/host:ro \
    -v /path/to/comfyui_input:/data/input \
    -v /path/to/comfyui_output:/data/output \
    -v /path/to/comfyui_user:/data/user \
    gerrywang/comfyui-b70-xpu:0.2.0-b1
```

Open `http://<host>:8288` for Wusong Studio, `http://<host>:8188` for ComfyUI.

**Set `--memory` to the RAM ComfyUI may count on**: the machine's RAM, or the LXC container's
memory size when Docker runs inside LXC. Pinned memory uses up to 90% of it, and Docker nested in
LXC reports the physical host's RAM. With less than about 64 GB, add `-e OMNIXPU_PIN_MEMORY=0`.
The 0.2.0-b1 runs used `--memory=256g`; smaller machines were not tested with this release.

All of our runs added `--privileged` (the test host is an LXC container and needs it). Without it
the image is untested.

Model files are not included. Mount your ComfyUI model directory at `/models/host`, or download
the files from the studio's *Models* page (mount the directory without `:ro` for that).

Wusong Studio has no login: anyone who can reach port 8288 can start jobs and downloads.

## Results

One Arc Pro B70 (32 GB, 230 W), against Intel's published `0.2.0-b3` on the same card, both with
DynamicVRAM. Medians of three rounds, seconds per job, server-side, bare-metal install the image is
built from. "New prompt" is what a real job costs: with only a new seed, ComfyUI's node cache skips
the text encoder and the model swaps.

| Job | Intel 0.2.0-b3 | This image |
|---|---|---|
| MiniMax H3, image to video 480×864, 124 frames, new prompt | 69.9 | **67.8** |
| MiniMax H3, the same with the INT8 video VAE | 67.0 | **64.7** |
| MiniMax Music 3, 2 min, INT8 DiT, new seed ¹ | 79.1 | **57.3** |
| MiniMax Music 3, 2 min, INT8 DiT, new song ¹ | 133.4 | **99.8** |
| Qwen-Image 2.1, INT8, 2048² | 72.3 | **67.9** |
| MiniMax H3-Image, 16 MP | 52.1 | **49.4** |
| FLUX 3 Klein, 1024², same prompt | 6.8 | **4.9** |
| ACE Music V1 Flash, 60 s, new song | does not run | 174.4 |

Not faster: Krea-2 bf16 with a new prompt, Qwen-Image 2.1 bf16, Viggle Turbo, FLUX 3 with a new
prompt (ranges overlap). ¹ Measured before a Music 3 fix for DynamicVRAM; after it, a new seed took
51.7 s. Every table, the in-container runs and the method:
[BENCHMARKS.md](https://github.com/igerry/comfyui-b70-xpu/blob/main/omni/docs/BENCHMARKS.md).

## Which weights to use on a B70

| Model | Use |
|---|---|
| MiniMax H3 | INT8 main model, INT8 video VAE |
| MiniMax H3-Image | INT8 (pruned), H3's INT8 text encoder |
| MiniMax Music 3 | INT8 DiT, bf16 text encoder |
| ACE Music V1 Flash | INT8 |
| Krea-2 Turbo | INT8 |
| Qwen-Image 2.1, original 25 steps | INT8 |
| Qwen-Image 2.1 + Viggle Turbo | bf16 (on INT8 faces turn grey and soft) |
| FLUX 3 Klein | INT8 |

## What is in the image

- ComfyUI `v0.49.0` in `/llm/ComfyUI`, with `ComfyUI-OmniXPU` and `ComfyUI-MiniMax-H3-Turbo`
- Wusong Studio in `/llm/webui` (port 8288)
- Python 3.13 venv with `torch 2.14.1+xpu`
- `omni_xpu_kernel 0.2.0b4+torch214.bmg`, built from the repository above
- `comfy-kitchen 0.2.44` and `comfy-aimdo 0.6.2` with XPU runtime providers (the aimdo part is GPL-3.0)
- From Intel's image: Ubuntu 24.04 and the Intel GPU user-space drivers. Intel's ComfyUI 0.45, its
  Python environment and the oneAPI toolkit are removed.

The Viggle Turbo node for Qwen-Image 2.1 is not included; mount `viggle_turbo.py` into
`/llm/ComfyUI/custom_nodes/`. Mount other custom nodes one by one into
`/llm/ComfyUI/custom_nodes/<name>`.

## Switches

| Variable | Default | What it does |
|---|---|---|
| `B70_DYNAMIC_VRAM` | 1 | DynamicVRAM with the AIMDO XPU allocator (plus `--async-offload 2 --force-non-blocking`, needed by ACE) |
| `B70_STUDIO`, `STUDIO_PORT` | 1, 8288 | Wusong Studio |
| `COMFYUI_PORT` | 8188 | ComfyUI's port |
| `OMNIXPU_PIN_MEMORY` | 1 | Pinned host memory |
| `OMNIXPU_BLOCK_FUSED`, `OMNIXPU_ADALN_FUSED` | 0 | H3 in-layer fusions: under 1 s faster per video, but the same seed no longer reproduces |
| `OMNIXPU_DEBUG` | 0 | Trace every kernel route and fallback |

## Scope and limits

- Tested on one Arc Pro B70. The kernels are compiled for `bmg` (B580 and B60 share the target but
  were not run).
- Tested with seven models: MiniMax H3, H3-Image, Music 3, ACE Music V1 Flash, Krea-2 Turbo,
  Qwen-Image 2.1, FLUX 3 Klein.
- Compared against Intel's published `0.2.0-b3` image.

## Tags

- `0.2.0-b1`: built from `intel/llm-scaler-omni:0.2.0-b3`, git tag
  [`omni-0.2.0-b1`](https://github.com/igerry/comfyui-b70-xpu/releases/tag/omni-0.2.0-b1)
- `0.1.0-b1`: ComfyUI 0.39 / torch 2.13, built from `intel/llm-scaler-omni:0.2.0-b1`, git tag
  [`omni-0.1.0-b1`](https://github.com/igerry/comfyui-b70-xpu/releases/tag/omni-0.1.0-b1)

## License

Apache-2.0, except the comfy-aimdo XPU provider (GPL-3.0, like comfy-aimdo). ComfyUI itself is
GPL-3.0. Independent project, not affiliated with or endorsed by Intel, Comfy Org or the model
vendors. The image keeps the operating system and Intel GPU drivers of Intel's image under the
terms that apply to them.
