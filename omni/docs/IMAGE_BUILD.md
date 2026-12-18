# Image build, acceptance, and installing without Docker

## Building the image

```bash
cd omni
bash build.sh        # comfyui-b70-xpu:<omni/VERSION>-comfyui-bmg
```

`build.sh` mirrors Intel's: every pinned component is an environment variable. The Docker context
is `omni/`; the repository's `webui/` (Wusong Studio) is passed as a second build context named
`webui` (`--build-context webui=../webui`).

| Variable | Default |
|---|---|
| `B70_BASE_IMAGE` | `intel/llm-scaler-omni:0.2.0-b3` |
| `B70_IMAGE_REPOSITORY` | `comfyui-b70-xpu` |
| `OMNI_TORCH_VERSION` / `OMNI_TORCHVISION_VERSION` / `OMNI_TORCHAUDIO_VERSION` | `2.14.1+xpu` / `0.29.1+xpu` / `2.11.0+xpu` |
| `OMNI_ONEDNN_VERSION` | `2026.0.2` (oneDNN 3.11.4; same generation as torch's bundled Intel runtime) |
| `COMFYUI_REPOSITORY` / `COMFYUI_COMMIT` / `COMFYUI_VERSION` | `Comfy-Org/ComfyUI` / `81ede5430d11d1b4020e8bf0d84fbf990896696e` / `0.49.0` (checked against `comfyui_version.py`) |
| `COMFY_KITCHEN_VERSION` | `0.2.44` (the XPU patch is written against exactly this tag) |
| `COMFY_AIMDO_VERSION` | `0.6.2` |
| `B70_WEBUI_DIR` | `../webui` |
| `MAX_JOBS` | 16 |
| `B70_SOURCE_REVISION` / `B70_SOURCE_DIRTY` | detected from git (`omni/` and `webui/`); written into the image's labels and `ENV` |
| `HTTP_PROXY` / `HTTPS_PROXY` / `NO_PROXY` | passed through |

Revisions that are not variables are `ARG`s in `docker/Dockerfile`: the comfy-kitchen and
comfy-aimdo provider revisions, the comfy-aimdo fork base (`xiangyuT/comfy-aimdo-xpu` at `fb657cb`),
the `ComfyUI-MiniMax-H3-Turbo` commit (`4274783`) and the ESIMD device (`bmg-g31`).

Stages of `docker/Dockerfile`:

1. `pybase`: the base image plus Python 3.13 (deadsnakes) and a venv at `/opt/venv-b70` with torch
   2.14.1, torchvision 0.29.1, torchaudio 2.11.0 (installed with `--no-deps`: it is the newest XPU
   build and declares `torch==2.11`) and `onednn` 2026.0.2 (`libdnnl.so.3`; torch does not pull it
   in). The base image exports `PIP_CONSTRAINT`, `PIP_EXTRA_INDEX_URL`, `LD_LIBRARY_PATH` and
   `VIRTUAL_ENV` for its own stack; the `SHELL` of every stage unsets them.
2. `kernel` (not in the final image): `onednn-devel`, the base image's sycl-tla checkout verified at
   `2fc09973` and patched with `patches/sycl-tla-fmha-b70.patch`, then three wheels into `/wheels-b70`:
   - `omni_xpu_kernel`, compiled with the base image's oneAPI **2026.1** compiler (sourced by its
     versioned path), `OMNI_XPU_DEVICE=bmg`, `OMNI_XPU_OCLOC_DEVICE=bmg-g31` for the ESIMD kernels,
     `OMNI_XPU_REQUIRE_CUTE=1`;
   - the comfy-kitchen runtime provider: `v0.2.44` cloned, `patches/comfy-kitchen-0.2.44-xpu.patch`
     applied, packaged by its `packaging/xpu_runtime_provider/build_wheel.py`;
   - the comfy-aimdo runtime provider: the XPU fork at `fb657cb`, `patches/comfy-aimdo-0.6.2-xpu.patch`
     applied, `aimdo_xpu.so` built by `scripts/build-linux-xpu.sh`, packaged the same way.
3. `assemble`: ComfyUI at the pinned commit in `/llm/ComfyUI`; its requirements (without the torch
   lines) under `docker/constraints.txt`, the package list of the measured host; checks that the
   result has `comfy-kitchen==0.2.44`, `comfy-aimdo==0.6.2` and `torch==2.14.1+xpu`; the three wheels
   (`--no-deps`); the two duplicate oneCCL libraries replaced by symlinks; `ComfyUI-OmniXPU`,
   `ComfyUI-MiniMax-H3-Turbo` (cloned at the pinned commit, `.git` removed), the studio in
   `/llm/webui`, entrypoints, configs, tools, benchmarks; a `pip freeze` in `/llm/manifests/`. It
   ends by deleting Intel's stack: `/opt/venv` (its torch 2.14.0 on Python 3.12), `/opt/intel`,
   `/wheels`, `/llm/sycl-tla`, Intel's kitchen and aimdo checkouts and all caches.
4. `split`: `tools/split_layers.py` reads the assembled filesystem through a read-only bind mount
   and copies it into 32 directories of at most 640 MB each, largest items first into the lightest
   directory, descending into directories over 150 MB. A single file larger than the cap gets a
   directory of its own. `/etc/hosts`, `/etc/hostname`, `/etc/resolv.conf` and the mount points
   are left out (Docker provides them); directories that were split are recreated with their mode
   and owner in the first one.
5. `runtime-comfyui`: `FROM scratch` and 32 `COPY`s, one per directory, then `ENV`, labels,
   `EXPOSE 8188 8288` and `CMD /llm/entrypoints/start_comfyui.sh`.

Why this shape: deleting files in a later layer does not shrink an image (a layered build of the
first release was 30.5 GB, the copied one 10.8 GB), and a large layer travels over one connection
and starts again from zero when the transfer breaks. Docker moves layers in parallel, so every
layer is capped.

`ENV` set in the final stage (the image starts from `scratch`, so nothing is inherited):
`PATH` and `VIRTUAL_ENV` (`/opt/venv-b70`), `OMNIXPU_BLOCK_FUSED=0`, `OMNIXPU_ADALN_FUSED=0`,
`OMNIXPU_H3_TE_INT8_CR=1`, and for identification `B70_BASE_IMAGE`, `B70_IMAGE_VERSION`,
`B70_IMAGE_XPU_TARGET`, `B70_COMFYUI_VERSION`, `B70_COMFYUI_REVISION`, `B70_COMFY_KITCHEN_VERSION`,
`B70_COMFY_AIMDO_VERSION`, `B70_SOURCE_REVISION`, `B70_SOURCE_DIRTY`. `LD_LIBRARY_PATH` is not set:
the start script sets it only for the DynamicVRAM preload.

**Measured on the test machine** (32 threads, `MAX_JOBS=16`, base image already pulled, build cache
empty): 18 minutes. Disk use grew by about 30 GB during the build. Result: 10.7 GB in 32 layers;
30 of them between 263 and 466 MB, two above the cap because each holds one file
(`libtriton.so`, 1269 MB, and `libtorch_xpu.so`, 914 MB).

## Acceptance

```bash
docker run --rm --device=/dev/dri <image> /llm/entrypoints/validate_comfyui_image.sh
```

41 checks on the released image, in three groups. `--no-gpu` skips the last group.

1. Identity, without importing torch: Python 3.13, torch 2.14 XPU, `omni_xpu_kernel` built for
   torch 2.14 / `bmg`, comfy-kitchen and comfy-aimdo versions and their matching
   `-xpu-runtime` packages, the ComfyUI revision, `ComfyUI-OmniXPU` and each of its `fixes/`,
   `ComfyUI-MiniMax-H3-Turbo`, Wusong Studio, and no `LD_LIBRARY_PATH` inherited from the base image.
2. Runtime providers: both are found and verified (none `rejected`), the AIMDO allocator preload
   path for DynamicVRAM resolves to a file, the Kitchen provider is active, and the routing did not
   import torch.
3. Kernels and GPU: the `omni_xpu_kernel` modules, the native extension and the CUTE attention
   extension load; the fused INT8 entry points are exported and the INT8 linear flattens >2-D
   inputs; comfy-kitchen's `xpu` backend comes from the provider and reports its capabilities;
   `torch.xpu` sees the card; a bf16 matmul runs; ComfyUI treats XPU INT8 as native.

A green validator is not enough. Then start the image and run at least one job per model inside
it:

```bash
docker exec <container> bash /llm/benchmarks/suite.sh <tag> http://127.0.0.1:8188
```

and compare with [BENCHMARKS.md](BENCHMARKS.md). Every regression found so far had a clean startup log.

# Installing without Docker

This is how the machine behind the README numbers is set up: a Debian host (an unprivileged LXC
container, in fact) with the Intel GPU driver stack, a Python 3.13 venv and ComfyUI as a service.
The Docker image performs the same steps; read `../docker/Dockerfile` next to this page.

## 0. Prerequisites

- Intel Arc B-series GPU with working `level-zero` / `intel-opencl` drivers (`clinfo`, `sycl-ls` see the card).
- Python 3.13, git, `patch`, a C/C++ toolchain.
- About 10 GB of disk for the venvs and sources.

## 1. Runtime venv and ComfyUI

```bash
python3.13 -m venv /opt/b70/venv
/opt/b70/venv/bin/pip install torch==2.14.1+xpu torchvision==0.29.1+xpu \
    --index-url https://download.pytorch.org/whl/xpu
/opt/b70/venv/bin/pip install --no-deps torchaudio==2.11.0+xpu --index-url https://download.pytorch.org/whl/xpu
/opt/b70/venv/bin/pip install onednn==2026.0.2       # libdnnl.so.3 for the native kernels
git clone https://github.com/Comfy-Org/ComfyUI.git /opt/b70/ComfyUI
git -C /opt/b70/ComfyUI checkout 81ede5430d11d1b4020e8bf0d84fbf990896696e
grep -vE '^(torch|torchvision|torchaudio)\s*$' /opt/b70/ComfyUI/requirements.txt > /tmp/req.txt
/opt/b70/venv/bin/pip install -r /tmp/req.txt -c <repo>/omni/docker/constraints.txt
```

torch is the stock wheel from the PyTorch XPU index; nothing in torch is rebuilt. Leaving the torch
lines in the requirements makes pip try to satisfy torchaudio 2.11's `torch==2.11` pin.

## 2. Sources

```bash
mkdir -p /opt/b70/src && cd /opt/b70/src
git clone https://github.com/intel/sycl-tla.git && git -C sycl-tla checkout 2fc09973bfdf15755090fcb0e3b6ad236408a992
(cd sycl-tla && patch -p1 < <repo>/omni/patches/sycl-tla-fmha-b70.patch)
cp -r <repo>/omni/omni_xpu_kernel <repo>/omni/ComfyUI-OmniXPU .
```

## 3. Compiler: same generation as torch's runtime

torch 2.14+xpu installs Intel runtime **2026.1** into the venv. The DPC++ compiler used to build the
kernels must be 2026.1 as well; the oneDNN headers come from `onednn-devel` 2026.0.2 (oneDNN 3.11.4).
A mismatch shows up as a link error or as an undefined symbol at `import torch`.

```bash
curl -fsSL https://apt.repos.intel.com/intel-gpg-keys/GPG-PUB-KEY-INTEL-SW-PRODUCTS.PUB \
  | gpg --dearmor --yes -o /usr/share/keyrings/oneapi-archive-keyring.gpg
echo "deb [signed-by=/usr/share/keyrings/oneapi-archive-keyring.gpg] https://apt.repos.intel.com/oneapi all main" \
  > /etc/apt/sources.list.d/oneAPI.list
apt-get update && apt-get install -y intel-oneapi-compiler-dpcpp-cpp-2026.1
```

`/opt/intel/oneapi/compiler/latest` follows whatever was installed last. Always source the
versioned path, as below.

## 4. Build the three wheels

Use a separate build venv (same Python, same torch) so that `onednn-devel` and the build tools do
not end up in the runtime venv.

```bash
python3.13 -m venv /opt/b70/buildvenv
/opt/b70/buildvenv/bin/pip install torch==2.14.1+xpu --index-url https://download.pytorch.org/whl/xpu
/opt/b70/buildvenv/bin/pip install onednn==2026.0.2 onednn-devel==2026.0.2 "setuptools-scm>=8" setuptools wheel

# no `set -u` in this shell: Intel's env scripts reference unset variables
source /opt/intel/oneapi/compiler/2026.1/env/vars.sh
export LD_LIBRARY_PATH=/opt/b70/buildvenv/lib:$LD_LIBRARY_PATH      # torch's runtime first
export OMNI_BUILD_JOBS=16 OMNI_ONEDNN_VERSION=3.11.4 OMNI_ONEDNN_PIP_VERSION=2026.0.2
export CUTLASS_SYCL_ROOT=/opt/b70/src/sycl-tla OMNI_XPU_REQUIRE_CUTE=1 OMNI_XPU_DEVICE=bmg OMNI_XPU_OCLOC_DEVICE=bmg-g31
cd /opt/b70/src/omni_xpu_kernel && rm -rf build
/opt/b70/buildvenv/bin/python -m pip wheel . --no-build-isolation --no-deps --wheel-dir /opt/b70/dist

# comfy-kitchen runtime provider
git clone --depth 1 --branch v0.2.44 https://github.com/Comfy-Org/comfy-kitchen.git /opt/b70/src/kitchen
cd /opt/b70/src/kitchen && git apply <repo>/omni/patches/comfy-kitchen-0.2.44-xpu.patch
/opt/b70/buildvenv/bin/python -m pip wheel . --no-build-isolation --no-deps --wheel-dir /opt/b70/kitchen-dist
/opt/b70/buildvenv/bin/python packaging/xpu_runtime_provider/build_wheel.py \
  --source-wheel /opt/b70/kitchen-dist/comfy_kitchen-0.2.44-py3-none-any.whl --output-dir /opt/b70/dist \
  --source-revision a03e7d6e3ab24da3622d72d85d3c564a87a0c168 --torch-version 2.14.1+xpu --xpu-target bmg

# comfy-aimdo runtime provider (DynamicVRAM)
git clone https://github.com/xiangyuT/comfy-aimdo-xpu.git /opt/b70/src/aimdo
cd /opt/b70/src/aimdo && git checkout fb657cb96f67dfa3fa4c507b1525b9de81ca22c4
git apply <repo>/omni/patches/comfy-aimdo-0.6.2-xpu.patch
UR_INCLUDE_DIR=/opt/intel/oneapi/compiler/2026.1/include/unified-runtime bash scripts/build-linux-xpu.sh
SETUPTOOLS_SCM_PRETEND_VERSION_FOR_COMFY_AIMDO=0.6.2 \
  /opt/b70/buildvenv/bin/python -m pip wheel . --no-build-isolation --no-deps --wheel-dir /opt/b70/aimdo-dist
/opt/b70/buildvenv/bin/python packaging/xpu_runtime_provider/build_wheel.py \
  --source-wheel /opt/b70/aimdo-dist/comfy_aimdo-0.6.2-*.whl --output-dir /opt/b70/dist \
  --source-revision d38485d6193958f60da0d43a3122933e92a03af3 --torch-version 2.14.1+xpu --xpu-target bmg

/opt/b70/venv/bin/pip install --no-deps /opt/b70/dist/*.whl
```

`OMNI_XPU_DEVICE=bmg` builds the CUTE kernels for both `bmg-g21` (B580) and `bmg-g31` (B70); the
ESIMD kernels follow `OMNI_XPU_OCLOC_DEVICE`, and `-device bmg` alone means `bmg-g21`. Other Intel
GPUs need a different target and are untested here.

The stock `comfy-kitchen==0.2.44` and `comfy-aimdo==0.6.2` installed by the requirements stay in
place. The node routes `comfy_kitchen` (always) and `comfy_aimdo` (with DynamicVRAM) to the provider
packages at startup, after checking each provider file against the hashes in its `provider.json`.
Do not edit files inside an installed provider: a mismatch makes the node fall back to stock
comfy-kitchen, without the XPU kernels (`runtime provider rejected` in the log).

## 5. The nodes

```bash
cp -r /opt/b70/src/ComfyUI-OmniXPU /opt/b70/ComfyUI/custom_nodes/
git clone https://github.com/Larryvrh/ComfyUI-MiniMax-H3-Turbo.git /opt/b70/ComfyUI/custom_nodes/ComfyUI-MiniMax-H3-Turbo
git -C /opt/b70/ComfyUI/custom_nodes/ComfyUI-MiniMax-H3-Turbo checkout 4274783a23afcfdbea3b4876cb79effd6c510785
```

## 6. Run

What the image's start script does, by hand:

```bash
cd /opt/b70/ComfyUI
export OMNIXPU_BLOCK_FUSED=0 OMNIXPU_ADALN_FUSED=0 OMNIXPU_H3_TE_INT8_CR=1
# DynamicVRAM: the preloaded aimdo_xpu.so needs the Intel runtime inside the venv (libsvml, libsycl)
export LD_LIBRARY_PATH=/opt/b70/venv/lib
export LD_PRELOAD=$(/opt/b70/venv/bin/python custom_nodes/ComfyUI-OmniXPU/runtime_bootstrap.py --allocator-preload-path)
export AIMDO_XPU_ALLOCATOR_MODE=native_hook
/opt/b70/venv/bin/python main.py --listen 0.0.0.0 --port 8188 \
    --enable-dynamic-vram --reserve-vram 4 --async-offload 2 --force-non-blocking
```

Without DynamicVRAM, leave out the three `LD_*`/`AIMDO_*` exports and the four flags. Do not source
oneAPI's `setvars.sh` in the shell that runs ComfyUI, and leave `LD_LIBRARY_PATH` unset unless the
preload needs it: the venv carries the matching runtime.

Wusong Studio runs next to it with the same Python: see [webui/README.md](../../webui/README.md).
Then follow "Check that the fast paths are in use" in the README.

## Upgrading ComfyUI later

Upstream moves quickly and the XPU layer hooks into private call sites. After any ComfyUI,
comfy-kitchen or comfy-aimdo upgrade, a startup log full of `applied` lines does **not** mean the
fast paths are in use: on the 0.34 → 0.39 upgrade three things broke silently, and the 0.39 → 0.49
port had its own (items 3, 4 and 6 below; [OPTIMIZATIONS.md](OPTIMIZATIONS.md)). Check, in this order:

1. The log line `Native ops: ...` must contain `int8_tensorwise` and `convrot_w4a4`. If they are
   listed under `emulated ops`, every INT8 layer is being de-quantised and run in floating point.
2. No `runtime provider rejected`; `xpu_status.py` reports the providers as active.
3. `[OmniXPU] XPU pinned host memory enabled`. From ComfyUI 0.43 Intel's RAM staging adapter sets
   a pinned-memory budget with a stand-in that leaves memory pageable; a check for "budget > 0"
   took that for real pinned memory and stepped aside.
4. Compare every operator comfy-kitchen dispatches by keyword (`impl(**kwargs)`) with its XPU
   implementation, including the ones bound to native functions. 0.2.44 added two arguments to
   `sol_attn` that the XPU kernel does not take (every call a `TypeError`), and raised the
   gated-delta slot count past what the XPU kernel is built for (ACE Music V1 Flash failed).
5. Run **every** model once (`omni/benchmarks/suite.sh`). On 0.39 one regression only fired on
   Qwen-Image 2.1; on 0.49 the ACE problems only showed on ACE.
6. Listen to the audio, look at the images. ACE produced constant full-scale audio (mean 0 dB) from
   a NaN in torch 2.14.1's half-precision SDPA with short key sequences, with no error anywhere.
7. Compare times with the previous release, with a new prompt per job (BENCHMARKS.md).

Traps hit while building (each cost a rebuild):

- Copying the repository from macOS with plain `tar` adds `._*` files; the compiler then tries to
  build `._foo.cpp`. Use `COPYFILE_DISABLE=1 tar --no-xattrs --no-mac-metadata`.
- Intel's image already has `/wheels`; ours go to `/wheels-b70`.
- Intel's image has `WORKDIR /llm/entrypoints`; deleting that directory inside a `RUN` breaks git.
- Intel's image exports `PIP_CONSTRAINT`, `PIP_EXTRA_INDEX_URL` and `LD_LIBRARY_PATH` for its own
  stack; they must not reach this one. The final image is `FROM scratch`, so every `ENV` it needs
  is set explicitly.
- Compiler and oneDNN headers must be the same generation as torch's bundled Intel runtime.
  Source the versioned `compiler/<version>/env/vars.sh`, never `latest`.
- Docker nested in LXC sees the physical host's RAM. Run with `--memory=<LXC memory size>` or the
  pinned-memory budget is computed from the wrong number.
- `--ulimit memlock=-1` fails in an unprivileged LXC. All verified runs used `--privileged`.
- On a thin-provisioned build host, repeated builds can exhaust the storage pool while `df` still
  shows free space (`No space left on device`, `Stale file handle`). Prune the build cache and old
  images between builds; the fix is a trim on the hypervisor, not a retry.
