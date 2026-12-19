<div align="center">

# comfyui-b70-xpu

**Current ComfyUI on an Intel Arc Pro B70, with the fast paths actually in use, and a one-page studio on top.**

[![Release](https://img.shields.io/badge/release-0.2.0--b1-2f81f7)](https://github.com/igerry/comfyui-b70-xpu/releases/tag/omni-0.2.0-b1)
[![Docker](https://img.shields.io/badge/docker-gerrywang%2Fcomfyui--b70--xpu-2496ED?logo=docker&logoColor=white)](https://hub.docker.com/r/gerrywang/comfyui-b70-xpu/tags)
[![Image size](https://img.shields.io/badge/image-10.7%20GB-informational)](omni/docs/IMAGE_BUILD.md)
[![ComfyUI](https://img.shields.io/badge/ComfyUI-0.49.0-8A2BE2)](https://github.com/comfyanonymous/ComfyUI)
[![PyTorch](https://img.shields.io/badge/torch-2.14.1%2Bxpu-EE4C2C?logo=pytorch&logoColor=white)](https://download.pytorch.org/whl/xpu)
[![GPU](https://img.shields.io/badge/GPU-Intel%20Arc%20Pro%20B70-0071C5?logo=intel&logoColor=white)](#scope-and-limits)
[![License](https://img.shields.io/badge/license-Apache--2.0-green)](LICENSE)

**English** · [简体中文](README.zh-CN.md)

[Quick start](#quick-start) · [Wusong Studio](#wusong-studio) · [Results](#results) · [INT8](#built-for-int8) · [Models](#supported-models) · [What's inside](#whats-inside) · [Docs](#documentation)

</div>

---

Intel's ComfyUI image for Arc cards ([`intel/llm-scaler-omni`](https://github.com/intel/llm-scaler)) is fast. Its
latest release, `0.2.0-b3`, runs ComfyUI 0.45 on torch 2.14.0. This project starts from that image and moves the
stack to **ComfyUI 0.49.0 on torch 2.14.1**: it ports the XPU backends to the comfy-kitchen and comfy-aimdo versions
0.49 requires, repairs what the upgrade silently broke, and adds kernels and fixes of its own. On top sits
**Wusong Studio**, a web page where one sentence becomes a video, an image or a song. It ships as a
**10.7 GB Docker image** built from Intel's, with the same mount points and run commands.

Measured on one Arc Pro B70 (32 GB) with seven models: **MiniMax H3**, **MiniMax H3-Image**, **MiniMax Music 3**,
**ACE Music V1 Flash**, **Krea-2 Turbo**, **Qwen-Image 2.1** and **FLUX 3 Klein**.

## Highlights

| | |
|---|---|
| ⚡ **Faster than Intel's 0.2.0-b3 on most jobs** | H3 video with a new prompt −3%; Music 3 −11 to −28%; Qwen-Image 2.1 at 2048² −6%; FLUX 3 −28%. Where it is not faster, it says so below |
| 🧩 **A model Intel's image cannot run** | ACE Music V1 Flash needs ComfyUI 0.49; on b3 the workflow stops at a missing node |
| 🎨 **Wusong Studio** | One sentence in Chinese or English, the right prompt format for each model written for you, model downloads from the page |
| 🔢 **Built for INT8** | INT8 is the B70's fast format (207–238 TOPS against 129–133 TFLOPS in bf16). Every model runs its official INT8 ConvRot weights natively: 20–25% faster than float on Krea-2, Qwen-Image 2.1 and Music 3; [how](#built-for-int8) |
| ✅ **A validator that checks the real thing** | `validate_comfyui_image.sh` loads the kernels, the runtime providers and the GPU path instead of trusting a green startup log |

## Results

Same card, same workflows, three rounds per stack with a fresh server each round (H3-Image, FLUX 3 and ACE in a
separate set of alternating rounds). Both stacks with DynamicVRAM, as Intel's image starts it.

<p align="center">
  <img src="omni/assets/results-vs-b3.svg" alt="Intel's 0.2.0-b3 vs. this repo: seconds per job on one Arc Pro B70" width="860">
</p>

¹ Measured before the Music 3 fix for DynamicVRAM (`fixes/music3_glu_fused.py` now takes its weights the way
ComfyUI's own INT8 layer does); after it, a new seed took 51.7 s in a separate check. ² With the INT8 ConvRot text
encoder on (`OMNIXPU_H3_TE_INT8_CR=1`, as in Intel's image and ours), two rounds. ³ Without DynamicVRAM, six runs;
on b3 the workflow fails with `Node 'AceMusicFlashGenerateABC' not found`.

> [!NOTE]
> **"New prompt" is what a real job costs.** ComfyUI caches node outputs by input, so re-running with only a new
> seed skips the text encoder and the model swaps around it. Times are server-side (`execution_start` →
> `execution_success`). The numbers above are from the bare-metal install the image is built from. Every table,
> the test machine and the method: **[BENCHMARKS.md](omni/docs/BENCHMARKS.md)**.

**The Docker image, verified:** the validator passes all 41 checks; inside the image the full suite (42 jobs) succeeded, single run each, and Wusong Studio finished 9 jobs across its five tabs. With the container capped at 64 GB: again 42 of 42 and 9 of 9, no swap, no OOM kill. Numbers: [BENCHMARKS.md](omni/docs/BENCHMARKS.md#the-docker-image-verified).

## Built for INT8

On the B70, INT8 is the fast format. Measured on this card, an INT8 ConvRot GEMM runs at 207–238 TOPS where the
same shapes in bf16 reach 129–133 TFLOPS; FP8 weights run at bf16 speed, because the card has no FP8 matrix engine.
Every model here has official INT8 ConvRot weights, and this stack is built to keep them on the fast path:

- **ComfyUI is told the truth.** ComfyUI 0.49 still reports XPU as unable to compute in INT8, so INT8 weights would
  be de-quantised and run in floating point. The OmniXPU fix makes `int8_tensorwise` and `convrot_w4a4` native.
- **Rotate and quantise in one pass.** The ConvRot activation quantiser uses a vectorised Hadamard butterfly:
  0.58 ms instead of 1.21 ms (K = 5376) and 1.43 ms instead of 4.19 ms (K = 14336) against Intel's version.
- **The work around the GEMM is fused.** oneDNN INT8 GEMMs with post-ops; Music 3's GLU folded into the INT8
  down-projection; 3-D activations flattened so they reach the fused kernel (bit-identical, up to 30% faster per GEMM).
- **The big text encoders too.** H3's 32B text encoder runs its linears on the INT8 ConvRot path
  (`OMNIXPU_H3_TE_INT8_CR=1`), and the INT8 video VAE now pays off at 480p.

<p align="center">
  <img src="omni/assets/results-int8-020.svg" alt="Float weights vs. INT8 ConvRot weights on this stack" width="860">
</p>

¹ Before the Music 3 fix for DynamicVRAM; after it, INT8 with a new seed took 51.7 s.
Which file to use for each model: [Supported models](#supported-models).

## Quick start

**Requirements:** Linux, an Intel Arc B-series GPU with working drivers, Docker, and **at least 64 GB of RAM**.
**32 GB machines: do not download it.** One H3 video job alone loads a 27.1 GB text encoder and a 21.0 GB model;
H3-Image uses the same text encoder. Tested at 64 GB (the container capped with `--memory=64g`): everything ran, and H3 with a new prompt took 65.3 s (64.6 s at 256 GB). Model swaps get slower as the file cache shrinks: H3-Image with a new prompt took 29.2 s at 64 GB against about 17 s at 256 GB. Single runs.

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

Open `http://<host>:8288` for Wusong Studio, `http://<host>:8188` for ComfyUI. Mount points and flags are the ones
Intel documents for its image.

> [!IMPORTANT]
> **Set `--memory` to the RAM ComfyUI may count on**: the machine's RAM, or the LXC container's
> memory size when Docker runs inside LXC. Pinned memory uses up to 90% of it. Nested in LXC,
> Docker reports the physical host's RAM: on the test machine the budget came out as 917 GB
> instead of 80 GB until `--memory=96g` was passed.

<details>
<summary><b>More run options</b></summary>

- **DynamicVRAM** is on by default, as in Intel's image (`--enable-dynamic-vram --reserve-vram 4` with the AIMDO XPU
  allocator), plus `--async-offload 2 --force-non-blocking`, without which ACE Music V1 Flash stops with
  `Writable weights require prefetch`. `-e B70_DYNAMIC_VRAM=0` turns it off; model swaps are then slower
  (H3 with a new prompt 77.2 s instead of 67.8 s, Krea-2 bf16 18.6 s instead of 12.2 s), while jobs that keep one
  model loaded can be a little faster (Music 3 INT8 new song 86.8 s against 99.8 s, the latter before the fix in
  note ¹).
- **`--privileged`**: all of our runs added it (the test host is an LXC container and needs it).
  Without it the image is untested, pinned memory in particular.
- **Less than about 64 GB of RAM**: add `-e OMNIXPU_PIN_MEMORY=0`. With DynamicVRAM on, pinned memory made no
  measurable difference (H3 with a new prompt 67.8 vs. 67.9 s).
- **Viggle Turbo for Qwen-Image 2.1** needs Viggle's single-file node, which is not in the image: mount it at
  `/llm/ComfyUI/custom_nodes/viggle_turbo.py` ([COMFYUI.md](omni/docs/COMFYUI.md)).
- **Custom nodes**: mount them one by one into `/llm/ComfyUI/custom_nodes/<name>` (do not mount
  over the whole directory, it holds `ComfyUI-OmniXPU` and `ComfyUI-MiniMax-H3-Turbo`) and install their
  requirements with `docker exec comfyui pip install ...`.
- **Arguments**: a command after the image name replaces the default one.
  `/llm/entrypoints/start_comfyui.sh --lowvram` passes `--lowvram` to `main.py`;
  `python main.py ...` works as with Intel's image.
- **Symlinked model directories**: also mount the link targets at the same absolute path.

</details>

<details>
<summary><b>Build it yourself</b></summary>

```bash
git clone https://github.com/igerry/comfyui-b70-xpu.git
cd comfyui-b70-xpu/omni
bash build.sh                 # -> comfyui-b70-xpu:0.2.0-b1-comfyui-bmg
```

Needs BuildKit, Intel's base image (19.7 GB), about 30 GB of free disk beyond it and internet access: the build clones
ComfyUI, comfy-kitchen, comfy-aimdo and the H3-Turbo node pack at pinned revisions and applies the patches in
`omni/patches/`. On the test machine the whole build took 18 minutes (kernels compiled with 16 jobs).
Stages, variables and a bare-metal install without Docker: [IMAGE_BUILD.md](omni/docs/IMAGE_BUILD.md).

</details>

<details>
<summary><b>Check that the fast paths are in use</b></summary>

```bash
docker logs comfyui 2>&1 | grep -E "OmniXPU|Native ops|runtime provider"
```

1. `[OmniXPU] omni_xpu_kernel 0.2.0b4+torch214.bmg - available: sdp, norm, rotary, linear_fp8, int8, layout`
2. `Native ops: ...` lists `int8_tensorwise` and `convrot_w4a4`. Under `emulated ops` they mean
   INT8 weights are being de-quantised and computed in floating point.
3. No line saying `runtime provider rejected`: that one means stock comfy-kitchen is in use, without the XPU kernels.
4. After a workflow, `python3 omni/benchmarks/xpu_status.py` prints the routing counters.

</details>

## Wusong Studio

From `0.2.0-b1` on, the image also runs **Wusong Studio (武松工坊)**, a one-page web front end for
people who do not want to wire ComfyUI workflows. Write one sentence, add a picture if you have one,
press the button; the studio builds the workflow, runs it on the same ComfyUI and shows the result.
It starts with the container. Open **`http://<host>:8288`** (ComfyUI itself stays on 8188).

<p align="center">
  <img src="webui/assets/studio-works.en.jpg" alt="Wusong Studio: the Works page with videos, images and songs made in the container test" width="860">
</p>

| Tab | Model | You give | You get |
|---|---|---|---|
| Video | MiniMax H3 (turbo LoRA, 6 steps) | a sentence, optionally a first frame, a last frame, or both, and a sound file as the soundtrack | a 5, 10 or 15 s video with sound, or as long as the sound; 480p to 1080p (1080p up to 10 s) |
| Video · Reference | MiniMax H3 Ref2VA (turbo LoRA v4, 6 steps) | a sentence, up to 9 reference images (people, places, style), optionally one reference video (motion, camera) and one sound (a voice, music) | the same |
| Image | MiniMax H3-Image | a sentence, optionally up to 3 images to edit | an image, 1K, 2K or 4K on the long side |
| Song | MiniMax Music 3 | a sentence, optionally your own lyrics, genre, mood, voice, tempo, instruments | a 60–240 s song or instrumental |
| Song · ACE | ACE Music V1 Flash | the same as Song | a 30–180 s song or instrumental, with the score (ABC) and arrangement plan the model wrote first |

**First use**

1. **Models.** The *Models* page (sidebar, or `http://<host>:8288/#models`) lists the files each tab
   needs, marks the ones ComfyUI already sees, and downloads the rest from Hugging Face or
   ModelScope, resuming broken transfers and checking size and sha256. For downloads, mount the
   model directory writable (drop `:ro` from the run command). Everything is about 126 GB; the
   Video tab alone about 53 GB. Prompt expansion needs Qwen3.5 9B (7.3 GB, also listed there);
   without it the studio sends your sentence as it is.
2. **Make something.** Pick a tab, describe what you want in Chinese or English, choose length,
   size or format, and press *Make video* / *Make image* / *Make song*. The time estimate next to
   the button starts from times measured on a B70 and then follows your own recent jobs of the same kind.
3. **Prompt expansion.** With *AI prompt expansion* on (the default), Qwen3.5 9B, run inside
   ComfyUI, first rewrites the sentence into the form each model's official prompt guide asks for:
   sectioned shot descriptions for H3, a structured caption and tagged lyrics for the song models.
   It writes in the language of the page. *Prompt guide* next to the text box opens that guide,
   with the official documents served locally (and translated into Chinese for the Chinese page).
4. **Change and run again.** *Works*, the home page, keeps everything you made. Open a work to see
   the exact prompt the model got, edit it and *Run again*, or keep it and take a *New seed*.
   *Make similar* opens the work's tab with its settings and uploads filled in; the seed on a work
   can be reused, or typed in. A job can be cancelled at any time: it stops within a few seconds and
   the next one in the queue starts.

<p align="center">
  <img src="webui/assets/studio-video.en.jpg" alt="The Video tab" width="49%">
  <img src="webui/assets/studio-prompt.en.jpg" alt="A work's prompt, as written by the expander" width="49%">
</p>

Screenshots: the works from the container test of this release, one job per tab.

Chinese and English interface (`?lang=zh` / `?lang=en`), light and dark themes that follow sunset,
and a sidebar link to ComfyUI's own page for people who want to try their own workflows.

> [!WARNING]
> **There is no login.** Anyone who can reach port 8288 can start jobs and downloads. Use it on a
> home or office network, or behind a reverse proxy with authentication.

<details>
<summary><b>Studio options</b></summary>

- `-e B70_STUDIO=0`: do not start the studio. `-e STUDIO_PORT=<port>`: another port.
- Jobs run one at a time in the order they were sent. Files go to `output/studio/` in the output
  mount; the job list is kept in the user mount (`wusong-studio/`).
- The studio only talks to ComfyUI's HTTP API and loads no model itself. It also runs outside the
  image against any ComfyUI 0.49 with these models: options, requirements and details in
  [webui/README.md](webui/README.md).

</details>

## Supported models

Model files are not in the image. Mount your ComfyUI model directory, or download them from the studio's
*Models* page; file names are listed in [COMFYUI.md](omni/docs/COMFYUI.md).

| Model | Weights to use on a B70 | Time | Note |
|---|---|---|---|
| **MiniMax H3**, image to video, 6 steps, 124 frames with audio, 480×864 | INT8 main model, INT8 video VAE | 64.7 s with a new prompt | The INT8 VAE now pays off at 480p too (fp16 VAE: 67.8 s) |
| **MiniMax H3-Image**, 6 steps, 4 MP | INT8 (pruned), H3's INT8 text encoder | 15.9 s with a new prompt | 16 MP: 49.4 s |
| **MiniMax Music 3**, 2 minutes, 30 steps | INT8 DiT, bf16 text encoder | 99.8 s per new song ¹ | |
| **ACE Music V1 Flash**, 60 s, 15 steps | INT8 | 174.4 s per new song | Most of it is token generation (about 16.7 tokens/s) |
| **Krea-2 Turbo**, 8 steps, 1024² | INT8 | 9.8 s first run, 8.3 s after | |
| **Qwen-Image 2.1**, 25 steps, 1280×720 | INT8 | 13.7 s first run, 12.2 s after | |
| **Qwen-Image 2.1 + Viggle Turbo**, 6 steps | bf16 | 5.9 s | On INT8 faces turn grey and soft; node not in the image |
| **FLUX 3 Klein**, 15 steps, 1024² | INT8 | 6.5 s with a new prompt | |

Bare-metal medians from the comparison above (¹ see its note).

## What's inside

```mermaid
flowchart TB
    W["<b>Wusong Studio</b> · port 8288<br/>one-page front end, prompt expansion with Qwen3.5 9B"] --> C
    C["<b>ComfyUI</b> 0.49.0 · port 8188<br/>+ ComfyUI-MiniMax-H3-Turbo"] --> N
    N["<b>ComfyUI-OmniXPU</b><br/>adapters + fixes: pinned memory, INT8 capability, short-KV SDPA,<br/>Music 3, H3; runtime-provider bootstrap"] --> K
    K["<b>comfy-kitchen</b> 0.2.44 + XPU runtime provider<br/><b>comfy-aimdo</b> 0.6.2 + XPU runtime provider (DynamicVRAM)"] --> O
    O["<b>omni_xpu_kernel</b> · built for torch 2.14<br/>SYCL / ESIMD / CUTLASS-SYCL kernels, oneDNN INT8 GEMM"] --> T
    T["<b>torch 2.14.1+xpu</b> · Python 3.13 · Intel runtime 2026.1"] --> G["Intel Arc Pro B70"]
```

| Area | What changed | Measured effect |
|---|---|---|
| **Ported to ComfyUI 0.49** | Our changes moved onto Intel's current `main`; XPU backends carried to comfy-kitchen 0.2.44 and comfy-aimdo 0.6.2 as runtime-provider wheels, the way Intel packages them | Every model in the suite runs; ComfyUI 0.49 adds ACE Music V1 Flash |
| **comfy-kitchen 0.2.44 on XPU** | `sol_attn` gained two arguments the XPU kernel does not take (found by a static check of all 60 dispatched ops: every call would raise `TypeError`); the gated-delta slot count went from 8 to 16, past what the XPU kernel is built for | ACE runs; before, it stopped with `proj buffer shape/device/dtype mismatch` |
| **ACE audio** | Half-precision SDPA with fewer than 128 keys and at least 1024 queries is computed in fp32 (torch 2.14.1 on XPU returns NaN there now and then) | 210 s songs: 6 of 6 broken → 12 of 12 good, same speed |
| **Pinned host memory** | Intel's RAM staging adapter sets the pinned-memory budget with a stand-in that reports success but leaves memory pageable, so ours stepped aside; it now takes over | `XPU pinned host memory enabled` again; not timed separately on 0.49 |
| **INT8 fast path for 3-D inputs** | Activations flattened to 2-D after Intel's exact-shape 3-D routes, inside the kernel package | 3650×12288→3072: 1.86 → 1.31 ms; bit-identical |
| **INT8 ConvRot butterfly** | Vectorised radix-4 Hadamard stage, single pass | Activation quantisation 1.21 → 0.58 ms (K = 5376), 4.19 → 1.43 ms (K = 14336) |
| **Music 3 under DynamicVRAM** | The fused GLU path takes its weights through ComfyUI's cast context instead of requiring them on the GPU | INT8, new seed: 56.9 → 51.7 s, same samples as without DynamicVRAM |
| **H3 text encoder** | INT8 ConvRot text encoder on by default, as in Intel's image | H3-Image with a new prompt 16.9 → 15.9 s |

Carried over from 0.1.0-b1 and described there: the Music 3 window batching, dense RoPE and GLU fold, the H3 kernels
(RMSNorm + AdaLN, RoPE, producer fusions, VAE attention tile) and the two H3 in-layer fusions left off for
same-seed reproducibility. Each row in detail, with microbenchmarks and the things that did **not** help:
**[OPTIMIZATIONS.md](omni/docs/OPTIMIZATIONS.md)**.

## Configuration

Environment variables, read at startup. `0` disables. The full list is in [COMFYUI.md](omni/docs/COMFYUI.md#runtime-switches).

| Variable | Default | What it does |
|---|---|---|
| `B70_DYNAMIC_VRAM` | 1 | DynamicVRAM with the AIMDO XPU allocator, `--reserve-vram` from `B70_RESERVE_VRAM_GB` (4) |
| `B70_STUDIO`, `STUDIO_PORT` | 1, 8288 | Wusong Studio |
| `COMFYUI_PORT` | 8188 | ComfyUI's port |
| `OMNIXPU_PIN_MEMORY` | 1 | Pinned host memory |
| `OMNIXPU_H3_TE_INT8_CR` | 1 | INT8 ConvRot path for H3's text encoder |
| `OMNIXPU_SDPA_TINY_KV` | 1 | fp32 SDPA for short key sequences (the ACE fix) |
| `OMNIXPU_BLOCK_FUSED`, `OMNIXPU_ADALN_FUSED` | **0** | H3 in-layer fusions: under 1 s faster per video, but the same seed no longer reproduces |
| `OMNIXPU_MUSIC3_BATCH`, `_ROPE`, `_GLU` | 1 | The three Music 3 optimizations |
| `OMNIXPU_DEBUG` | 0 | Trace every kernel route and fallback |

## Scope and limits

- Tested on **one** Arc Pro B70. The kernels are compiled for `bmg` (ESIMD for the B70's `bmg-g31`, CUTE for both
  `bmg-g21` and `bmg-g31`); nothing here was run on a B580 or B60.
- Tested with the seven models above. Other models run through the same layers but were not measured. The studio's
  Video · Reference tab (H3 Ref2VA with the H3-Turbo node pack) was run, not benchmarked.
- Compared against Intel's **published** `0.2.0-b3` image. Intel's `main` carries unpublished work beyond it (W4A4
  DPAS, 3-D neighbourhood attention) that we have not built or measured.
- The stack is pinned (ComfyUI v0.49.0, comfy-kitchen 0.2.44, comfy-aimdo 0.6.2, torch 2.14.1). torchaudio is
  2.11.0+xpu, the newest XPU build there is. The upgrade checklist is in
  [IMAGE_BUILD.md](omni/docs/IMAGE_BUILD.md#upgrading-comfyui-later).
- The power limit was left at the rated 230 W. This is a working setup published as-is.

## Documentation

| | |
|---|---|
| [BENCHMARKS.md](omni/docs/BENCHMARKS.md) | Test machine, method, every table, the in-container verification |
| [OPTIMIZATIONS.md](omni/docs/OPTIMIZATIONS.md) | Each change in detail, and what did not help |
| [COMFYUI.md](omni/docs/COMFYUI.md) | Model files, workflows, custom nodes, all runtime switches |
| [IMAGE_BUILD.md](omni/docs/IMAGE_BUILD.md) | Build stages and variables, acceptance, bare-metal install, upgrade checklist |
| [webui/README.md](webui/README.md) | Wusong Studio in detail, and running it outside the image |
| [omni/README.md](omni/README.md) | The image, in the format of Intel's `omni/README.md` |
| [Releases.md](Releases.md) · [release notes](omni/docs/RELEASE_NOTES_0.2.0-b1.md) | Versions and what each contains |

<details>
<summary><b>Repository layout</b> (same shape as <code>intel/llm-scaler</code>)</summary>

```
README.md, README.zh-CN.md   this page
Releases.md                  list of releases
webui/                       Wusong Studio (Python, aiohttp; one HTML page)
omni/
  build.sh                   builds the image (reads omni/VERSION)
  docker/Dockerfile          FROM intel/llm-scaler-omni:0.2.0-b3, final image FROM scratch in capped layers
  entrypoints/               start_comfyui.sh, validate_comfyui_image.sh
  configs/                   comfyui_host_models.yaml (models mounted at /models/host)
  tools/                     validate_comfyui_image.py, split_layers.py
  omni_xpu_kernel/           native kernels, full source with our changes
  ComfyUI-OmniXPU/           ComfyUI node, full source with our adapters and fixes/
  patches/                   comfy-kitchen and comfy-aimdo XPU ports, sycl-tla; vs-intel-0.2.0-b3/ = our delta
  benchmarks/                the scripts behind the tables; kernel/ has microbenchmarks and probes
  assets/                    README charts and the script that draws them
  docs/                      the documents above; history/ = step-by-step patch scripts
```

</details>

## License and credits

Apache-2.0, the licence of `intel/llm-scaler`, except the comfy-aimdo patch, which is GPL-3.0 like comfy-aimdo, and
the Chinese translations of MiniMax's prompt guides in `webui/`, which keep MiniMax's licences. What we changed in
the upstream sources, and what the image contains besides, are listed in [NOTICE.md](NOTICE.md). Version numbers are
our own; each release states which Intel image it is built from.

This work stands on [intel/llm-scaler](https://github.com/intel/llm-scaler) (`omni_xpu_kernel`,
`ComfyUI-OmniXPU`, the Docker image), [intel/sycl-tla](https://github.com/intel/sycl-tla),
[xiangyuT/comfy-kitchen-xpu](https://github.com/xiangyuT/comfy-kitchen-xpu),
[xiangyuT/comfy-aimdo-xpu](https://github.com/xiangyuT/comfy-aimdo-xpu),
[Comfy-Org/comfy-kitchen](https://github.com/Comfy-Org/comfy-kitchen),
[Comfy-Org/comfy-aimdo](https://github.com/Comfy-Org/comfy-aimdo),
[Larryvrh/ComfyUI-MiniMax-H3-Turbo](https://github.com/Larryvrh/ComfyUI-MiniMax-H3-Turbo) and
[ComfyUI](https://github.com/comfyanonymous/ComfyUI). It is an independent project, not
affiliated with or endorsed by any of them.
