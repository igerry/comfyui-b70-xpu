# ComfyUI usage

## Model placement

The image reads models from `/models/host` through `/llm/configs/comfyui_host_models.yaml`, using
the standard ComfyUI sub-directories (`diffusion_models/`, `text_encoders/`, `vae/`, `loras/`,
`checkpoints/`, …). Nothing is downloaded at startup. Wusong Studio's *Models* page can download the
files its tabs need from Hugging Face or ModelScope (mount `/models/host` writable for that); the
list, with sizes and sha256, is [`webui/studio/manifest.json`](../../webui/studio/manifest.json).

File names below are the ones used by the benchmark scripts and the studio. A file may sit in a
sub-directory of its folder (the H3 benchmark expects the text encoder under `MiniMax-H3/`; the
studio matches by file name in any sub-directory).

| Model | `diffusion_models/` (or `checkpoints/`) | `text_encoders/` | `vae/` | `loras/` |
|---|---|---|---|---|
| MiniMax H3 (text / image to video) | `minimax_h3_fl2va_pruned_int8_convrot` | `qwen3vl_32b_minimax_h3_int8_convrot` | `minimax_h3_video_vae_int8_convrot` (or `_fp16`), `minimax_h3_audio_vae_fp32` | benchmark: `minimax_h3_turbo_v4_step600_ema_pruned_comfyui`; studio Video tab: `minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16` |
| MiniMax H3 Ref2VA (studio Video · Reference) | `minimax_h3_ref2va_pruned_int8_convrot` | as H3 | as H3 | `minimax_h3_turbo_v4_step600_ema` (larryvrh/MiniMax-H3-Turbo-Lora; needs the H3-Turbo node pack) |
| MiniMax H3-Image | `minimax_h3_image_pruned_int8_convrot` | as H3 | `minimax_h3_image_vae_fp16` | |
| MiniMax Music 3 | `minimax_music3_dit_fp16` or `_int8_convrot` | benchmark: `minimax_music3_text_encoder_pruned_bf16`; studio: `_pruned_int8_convrot` | `minimax_music3_dav` | |
| ACE Music V1 Flash | `checkpoints/ace_music_v1_flash_int8_convrot` (one file: model, text encoder, VAE) | | | |
| Krea-2 Turbo | `krea2_turbo_bf16` or `krea2_turbo_int8_convrot` | `qwen3vl_4b_bf16` | `qwen_image_vae` | |
| Qwen-Image 2.1 | `qwen_image_2.1_bf16` or `_int8_convrot` | `qwen3vl_8b_bf16` or `_int8_convrot` | `qwen_image_2.1_vae_bf16` | Viggle Turbo: `Qwen-Image-2.1-viggle-turbo-v0.3-6step-lora-r256` |
| FLUX 3 Klein | `flux3-image-klein-int8-convrot` | `qwen3vl_4b_int8_convrot` | `flux2-vae` | |
| Qwen3.5 9B (the studio's prompt writer) | | `qwen3.5_9b_w4a8_gptq` | | |

All names end in `.safetensors`. Which weights to use on a B70, and how long each takes, is in the
top-level README ("Supported models"). The FLUX 3 Klein model repository on Hugging Face is gated:
accept the licence and log in before downloading it.

## Workflows

Use ComfyUI's Template Browser for the official workflows. The scripts in `benchmarks/` submit the
same graphs through the API and are a compact reference for the wiring (core nodes only, except
Viggle Turbo):

| Script | Graph |
|---|---|
| `h3_bench.py` | H3 image-to-video with a Turbo LoRA, 6 steps |
| `img_bench.py` | Krea-2 Turbo text-to-image |
| `q21_bench.py` | Qwen-Image 2.1, original 25 steps and Viggle Turbo 6 steps |
| `music3_bench.py` | Music 3, the official template flattened |
| `newmodels_bench.py` | H3-Image, FLUX 3 Klein and ACE Music V1 Flash, wired like their official templates (reads prompts and lyrics from the template package, so run it with ComfyUI's Python) |
| `suite.sh` | All of the above against one server: first run, resident runs, a run with a new prompt per model. `NM=0` skips the three newer models |

Inside the image: `docker exec <container> bash /llm/benchmarks/suite.sh <tag> http://127.0.0.1:8188`.
The H3 runs need a first-frame image named `cat.jpeg` (or `H3_IMAGE=<name>`) in the input directory.

## Optional nodes

Installed in the image: `ComfyUI-OmniXPU` and
[`ComfyUI-MiniMax-H3-Turbo`](https://github.com/Larryvrh/ComfyUI-MiniMax-H3-Turbo) (Apache-2.0,
pinned at `4274783`), whose own loader and sampler the studio's Video · Reference tab uses for the
turbo LoRA v4.

Not installed: Viggle's single-file node `viggle_turbo.py`, needed for Viggle Turbo on Qwen-Image
2.1. Mount it, and other nodes, one by one:

```bash
-v /path/to/viggle_turbo.py:/llm/ComfyUI/custom_nodes/viggle_turbo.py:ro
-v /path/to/ComfyUI-VideoHelperSuite:/llm/ComfyUI/custom_nodes/ComfyUI-VideoHelperSuite
```

and install their requirements into the image's venv (`docker exec <container> pip install -r ...`).
Do not mount over the whole `custom_nodes` directory.

## Runtime switches

Environment variables, read at startup. `0` disables.

**Start script** (`/llm/entrypoints/start_comfyui.sh`, the image's default command):

| Variable | Default | What it does |
|---|---|---|
| `B70_DYNAMIC_VRAM` | 1 | DynamicVRAM as in Intel's image: the AIMDO XPU allocator is preloaded (`LD_PRELOAD`, `AIMDO_XPU_ALLOCATOR_MODE=native_hook`, `LD_LIBRARY_PATH` set to the venv's Intel runtime) and ComfyUI gets `--enable-dynamic-vram --reserve-vram <B70_RESERVE_VRAM_GB>`, plus `--async-offload 2 --force-non-blocking` (without them ACE Music V1 Flash stops with `Writable weights require prefetch`) |
| `B70_RESERVE_VRAM_GB` | 4 | `--reserve-vram` with DynamicVRAM |
| `B70_STUDIO` | 1 | Start Wusong Studio next to ComfyUI |
| `STUDIO_PORT` | 8288 | Wusong Studio's port |
| `COMFYUI_PORT` | 8188 | ComfyUI's port |

**ComfyUI-OmniXPU, this project's fixes** (`fixes/`):

| Variable | Default | What it does |
|---|---|---|
| `OMNIXPU_PIN_MEMORY` | 1 | Pinned host memory on XPU (takes over from Intel's pageable RAM staging) |
| `OMNIXPU_INT8_COMPUTE` | 1 | Tell ComfyUI that XPU computes INT8 natively |
| `OMNIXPU_SDPA_TINY_KV` | 1 | Half-precision SDPA with fewer than 128 keys and at least 1024 queries runs in fp32 (torch 2.14.1 on XPU returns NaN there now and then; ACE Music V1 Flash) |
| `OMNIXPU_BLOCK_FUSED` | **0** (image default) | H3: producer fusion of a whole DiT block |
| `OMNIXPU_ADALN_FUSED` | **0** (image default) | H3: RMSNorm + AdaLN fusion |
| `OMNIXPU_MUSIC3_BATCH` / `OMNIXPU_MUSIC3_BATCH_MAX` | 1 / 32 | Music 3: batch equal-length windows / windows per call |
| `OMNIXPU_MUSIC3_ROPE` | 1 | Music 3: dense partial RoPE |
| `OMNIXPU_MUSIC3_GLU` / `OMNIXPU_MUSIC3_GLU_SPLIT` | 1 / 16 | Music 3: GLU folded into the INT8 down-projection / threads per row |

**ComfyUI-OmniXPU, shared with Intel's node** (`config.py`; the full list is in the node's own README):

| Variable | Default | What it does |
|---|---|---|
| `OMNIXPU_ENABLE` | 1 | Master switch for the node, including the runtime-provider routing |
| `OMNIXPU_PROVIDER_BOOTSTRAP` | `auto` | Route `comfy_kitchen` / `comfy_aimdo` to the XPU runtime providers: `auto`, `off` or `required` |
| `OMNIXPU_ATTENTION` | 1 | Attention routing to the XPU kernels |
| `OMNIXPU_H3_TE_INT8_CR` | **1** (image default; node default 0) | INT8 ConvRot path for H3's text encoder |
| `OMNIXPU_INT8_FFN` | 1 | Fused INT8 FFN routes |
| `OMNIXPU_XPU_RAM_STAGING` | 1 | Intel's RAM staging adapter |
| `OMNIXPU_DEBUG` | 0 | Trace every kernel route and fallback |

**omni_xpu_kernel:**

| Variable | Default | What it does |
|---|---|---|
| `OMNIXPU_CONVROT_FUSED` / `OMNIXPU_CONVROT_SPLIT` | 1 / 16 | Fused rotate + quantise kernel / threads per row |
| `OMNI_H3_RMS_ROPE_SG` | 1 | RoPE subgroup kernel (0 = Intel's original) |

`OMNIXPU_BLOCK_FUSED`, `OMNIXPU_ADALN_FUSED` and `OMNIXPU_H3_TE_INT8_CR` are set by the image
(`ENV`), not by the node: with a bare-metal install export them yourself. With both H3 fusions on,
H3 is under 1 s faster per video and the same seed no longer reproduces the same video.

## Checking the fast paths on a running server

```bash
docker logs <container> 2>&1 | grep -E "OmniXPU|Native ops|runtime provider|DynamicVRAM|async weight"
python3 /llm/benchmarks/xpu_status.py          # providers, attention / INT8 routing and fix counters
```

1. `[OmniXPU] omni_xpu_kernel 0.2.0b4+torch214.bmg - available: sdp, norm, rotary, linear_fp8, int8, layout`
2. `Native ops:` lists `int8_tensorwise` and `convrot_w4a4`. Under `emulated ops` they mean INT8
   weights are being de-quantised and computed in floating point.
3. No line containing `runtime provider rejected`: it means stock comfy-kitchen is in use, without
   the XPU kernels (the provider's files are checked against the hashes in its `provider.json`).
4. `[OmniXPU] XPU pinned host memory enabled (limit … MB)`.
5. With DynamicVRAM (the default): `DynamicVRAM support detected and enabled`,
   `comfy-aimdo XPU native allocator hook enabled` and `Using async weight offloading with 2 streams`.
