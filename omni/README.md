# comfyui-b70-xpu: Omni image for Intel Arc Pro B70

A single-XPU ComfyUI image for Intel Arc B-series (Battlemage) cards, built from
[`intel/llm-scaler-omni:0.2.0-b3`](https://hub.docker.com/r/intel/llm-scaler-omni/tags).
It replaces the ComfyUI 0.45 / torch 2.14.0 stack of that image with ComfyUI 0.49.0 on torch 2.14.1,
a rebuilt `omni_xpu_kernel`, stock comfy-kitchen 0.2.44 and comfy-aimdo 0.6.2 with XPU runtime
providers ported to those versions, an extended `ComfyUI-OmniXPU` integration layer, and Wusong
Studio, a one-page web front end.

What changed and what it is worth: [../README.md](../README.md), [docs/OPTIMIZATIONS.md](docs/OPTIMIZATIONS.md),
[docs/BENCHMARKS.md](docs/BENCHMARKS.md).

> [!IMPORTANT]
> `0.2.0-b1` is published as `gerrywang/comfyui-b70-xpu:0.2.0-b1` (10.7 GB in 32 layers) and as a source build.
> It is tested on one Arc Pro B70 with seven models (MiniMax H3, MiniMax H3-Image, MiniMax Music 3,
> ACE Music V1 Flash, Krea-2 Turbo, Qwen-Image 2.1, FLUX 3 Klein). It does not include the SGLang
> Diffusion, multi-XPU, GGUF or Nunchaku pieces of Intel's image; for those, use Intel's image directly.

## Getting Started with the Docker Image

Pull the published image:

```bash
docker pull gerrywang/comfyui-b70-xpu:0.2.0-b1
```

or build from the `omni` directory:

```bash
cd omni

# Intel Arc B-series / Battlemage
bash build.sh
```

The source-build command assigns this tag to the local image:

```text
comfyui-b70-xpu:<version>-comfyui-bmg
```

The version is defined in [`VERSION`](VERSION). Released versions are listed in
[Releases](../Releases.md). The build also takes `../webui` (Wusong Studio) as a second build context.

### Validate the image

```bash
IMAGE=gerrywang/comfyui-b70-xpu:0.2.0-b1

sudo docker run --rm \
    --device=/dev/dri \
    "$IMAGE" \
    /llm/entrypoints/validate_comfyui_image.sh
```

The check verifies package identity (Python, torch, the native wheel's Torch ABI, comfy-kitchen and
comfy-aimdo with their XPU runtime providers, the ComfyUI revision), the custom nodes and the studio
in place, the runtime-provider bootstrap and the DynamicVRAM allocator preload, the Kitchen XPU
backend, XPU availability, and that ComfyUI treats INT8 as a native XPU format.

### Run ComfyUI and Wusong Studio

Mount the existing ComfyUI model directory rather than copying models into the image:

```bash
IMAGE=gerrywang/comfyui-b70-xpu:0.2.0-b1
CONTAINER_NAME=comfyui
COMFYUI_MODEL_DIR=/path/to/comfyui_models
COMFYUI_INPUT_DIR=/path/to/comfyui_input
COMFYUI_OUTPUT_DIR=/path/to/comfyui_output
COMFYUI_USER_DIR=/path/to/comfyui_user

sudo docker run -itd \
    --device=/dev/dri \
    --network=host \
    --shm-size=16g \
    --memory=96g \
    \
    --name="$CONTAINER_NAME" \
    -v "$COMFYUI_MODEL_DIR":/models/host:ro \
    -v "$COMFYUI_INPUT_DIR":/data/input \
    -v "$COMFYUI_OUTPUT_DIR":/data/output \
    -v "$COMFYUI_USER_DIR":/data/user \
    "$IMAGE"
```

Open `http://<host>:8288` for Wusong Studio and `http://<host>:8188` for ComfyUI. The default
command, `/llm/entrypoints/start_comfyui.sh`:

- starts Wusong Studio in the background on `STUDIO_PORT` (8288), talking to the ComfyUI below
  (`-e B70_STUDIO=0` to leave it out);
- with `B70_DYNAMIC_VRAM=1` (the default), preloads the AIMDO XPU allocator and adds
  `--enable-dynamic-vram --reserve-vram 4 --async-offload 2 --force-non-blocking`;
- starts ComfyUI on `0.0.0.0:${COMFYUI_PORT:-8188}` with `/llm/configs/comfyui_host_models.yaml`
  and the `/data` directories. Extra arguments go to `main.py`.

Without DynamicVRAM, the ComfyUI part is equivalent to:

```bash
sudo docker run -itd ... "$IMAGE" \
    python main.py --listen 0.0.0.0 \
        --extra-model-paths-config /llm/configs/comfyui_host_models.yaml \
        --input-directory /data/input \
        --output-directory /data/output \
        --user-directory /data/user
```

Notes:

- All our runs added `--privileged` (the test host is an LXC container and needs it). Without it the
  image is untested, pinned memory in particular.
- **Inside an LXC container add `--memory=<LXC memory size>`, for example `--memory=96g`.** Docker
  nested in LXC sees the physical host's RAM, so the pinned-memory budget (90% of RAM) is computed
  from the wrong number. ComfyUI honours the cgroup limit set by `--memory`.
- DynamicVRAM is on by default, as in Intel's image. Without it model swaps are slower (H3 480p with a
  new prompt: 77.2 s against 67.8 s, bare metal, 3 runs each). `--async-offload 2 --force-non-blocking`
  is there for ACE Music V1 Flash, which otherwise stops with `Writable weights require prefetch` on XPU.
- With DynamicVRAM on, pinned host memory made no measurable difference (67.8 vs. 67.9 s). On hosts
  with less than about 64 GB, add `-e OMNIXPU_PIN_MEMORY=0`.
- Wusong Studio has no login: run it on a trusted network only. To download models from its page,
  mount the model directory without `:ro`.
- Viggle Turbo for Qwen-Image 2.1 needs Viggle's `viggle_turbo.py`, which is not in the image; mount it
  at `/llm/ComfyUI/custom_nodes/viggle_turbo.py`.
- Keep host models and mutable data outside `/llm/ComfyUI`, as with Intel's image.
- If your model directory contains symlinks, also mount their targets at the same absolute path.

## Image contents

- [ComfyUI](https://github.com/comfyanonymous/ComfyUI) `v0.49.0`
  (`81ede5430d11d1b4020e8bf0d84fbf990896696e`), in `/llm/ComfyUI`;
- Python 3.13 venv `/opt/venv-b70` with `torch 2.14.1+xpu`, `torchvision 0.29.1+xpu`,
  `torchaudio 2.11.0+xpu` (the newest XPU build) and `onednn 2026.0.2`;
- [`omni_xpu_kernel`](omni_xpu_kernel/README.md) `0.2.0b4+torch214.bmg`, built from this repository
  with the 2026.1 compiler;
- official `comfy-kitchen==0.2.44` and `comfy-aimdo==0.6.2`, with the XPU code in
  `comfy-kitchen-xpu-runtime` and `comfy-aimdo-xpu-runtime` wheels built from
  [this patch](patches/comfy-kitchen-0.2.44-xpu.patch) and [this one](patches/comfy-aimdo-0.6.2-xpu.patch)
  (GPL-3.0, like comfy-aimdo); `ComfyUI-OmniXPU` routes the imports to them at startup;
- [ComfyUI-OmniXPU](ComfyUI-OmniXPU/README.md) with the modules in `fixes/`;
- [ComfyUI-MiniMax-H3-Turbo](https://github.com/Larryvrh/ComfyUI-MiniMax-H3-Turbo) at `4274783`
  (used by the studio's Video · Reference tab);
- Wusong Studio in `/llm/webui` ([../webui/README.md](../webui/README.md));
- the benchmark scripts in `/llm/benchmarks`;
- an installed-package snapshot at `/llm/manifests/comfyui-b70-python-freeze.txt`;
- from the base image: Ubuntu 24.04 and the Intel GPU user-space drivers. Intel's ComfyUI 0.45,
  its venv, the oneAPI toolkit and the build checkouts are removed.

The final image is `FROM scratch`, copied in 32 layers of at most 640 MB each; two single libraries
that cannot be split are larger (1269 MB and 914 MB).

## Build and component documentation

- [Benchmarks](docs/BENCHMARKS.md) and [optimizations](docs/OPTIMIZATIONS.md)
- [Image build, acceptance, and bare-metal install](docs/IMAGE_BUILD.md)
- [ComfyUI usage: models, switches, custom nodes](docs/COMFYUI.md)
- [Wusong Studio](../webui/README.md)
- [Omni XPU kernel](omni_xpu_kernel/README.md)
- [ComfyUI-OmniXPU](ComfyUI-OmniXPU/README.md)
- [Benchmark scripts](benchmarks/)
- [Patch history with per-change reasoning](docs/history/README.md)
