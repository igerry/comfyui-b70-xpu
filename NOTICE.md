# NOTICE

comfyui-b70-xpu
Copyright 2026 Gerry Wang

This repository is licensed under the Apache License 2.0 (`LICENSE`), except where a file or
directory below says otherwise. It is an independent project and is not affiliated with or
endorsed by Intel, Comfy Org, MiniMax, Krea, Alibaba, Black Forest Labs, ACE Studio or Viggle.
Model weights are not included and have their own licences.

## Upstream sources included in modified form

| Path | Upstream | Licence |
|---|---|---|
| `omni/omni_xpu_kernel/` | `omni/omni_xpu_kernel` of [intel/llm-scaler](https://github.com/intel/llm-scaler) `main` at `3f107f5a1ef18596d525ae37357db30ede235179`. Copyright Intel Corporation | Apache-2.0 |
| `omni/ComfyUI-OmniXPU/` | `omni/ComfyUI-OmniXPU` of the same repository and revision. Copyright Intel Corporation | Apache-2.0 |
| `omni/configs/comfyui_host_models.yaml`, `omni/.dockerignore`, the structure of `omni/build.sh` | intel/llm-scaler `main` | Apache-2.0 |
| `omni/patches/comfy-kitchen-0.2.44-xpu.patch` | A patch against [Comfy-Org/comfy-kitchen](https://github.com/Comfy-Org/comfy-kitchen) `v0.2.44`. The `backends/xpu/` files, the runtime-provider packaging and most other hunks originate from [xiangyuT/comfy-kitchen-xpu](https://github.com/xiangyuT/comfy-kitchen-xpu) (`main` at `f0c819df483e7db89da8535b1e0d6e2f80eb91fa`) | Apache-2.0 |
| `omni/patches/comfy-aimdo-0.6.2-xpu.patch` | A patch against [xiangyuT/comfy-aimdo-xpu](https://github.com/xiangyuT/comfy-aimdo-xpu) at `fb657cb96f67dfa3fa4c507b1525b9de81ca22c4` (a fork of [Comfy-Org/comfy-aimdo](https://github.com/Comfy-Org/comfy-aimdo)): upstream `v0.6.2` merged in | **GPL-3.0** (the licence of comfy-aimdo; the patch and the binary built from it in the image are under it) |
| `omni/patches/sycl-tla-fmha-b70.patch` | A patch against [intel/sycl-tla](https://github.com/intel/sycl-tla) at `2fc09973bfdf15755090fcb0e3b6ad236408a992`. Copyright NVIDIA Corporation and Intel Corporation | BSD-3-Clause |
| `webui/studio/guides_zh/*.md` | Chinese translations of MiniMax's prompt guides and model card (MiniMax H3, MiniMax-H3-Image, MiniMax-Music3). The required notices and the licence texts are in `webui/studio/guides_zh/NOTICE` and `webui/studio/guides_zh/LICENSES/` | MiniMax community licences (see there) |

## Statement of changes (Apache-2.0, section 4b)

The files under `omni/omni_xpu_kernel/` and `omni/ComfyUI-OmniXPU/` were changed by this project
between September and December 2026. The complete, file-by-file delta against the sources in
Intel's published image `intel/llm-scaler-omni:0.2.0-b3` (llm-scaler source revision
`e0fc9eb458f3a7346d5f6359c8cc1210b2fdc933`) is in `omni/patches/vs-intel-0.2.0-b3/`. It contains
Intel's own changes between that revision and `3f107f5` as well as this project's:

- `omni_xpu_kernel.diff`: 17 files. Torch 2.14 build (C++20, B70 `bmg-g31` device for ESIMD);
  fused ConvRot quantisation (vectorised butterfly), RMSNorm with modulation, RoPE subgroup kernel,
  producer fusions and the oneDNN INT8 post-op entry in `csrc/`; attention routes and tiles in
  `cute/`; INT8 entry points in `int8/` (including flattening of 3-D activations) and `norm/`.
- `ComfyUI-OmniXPU.diff`: 41 files. Adapter changes in `adapters/`, hooks in `__init__.py`, the
  runtime-provider bootstrap, status counters in `nodes/diagnostics.py`, and modules under `fixes/`
  (XPU pinned memory, XPU INT8 compute, fp32 SDPA for short key/value sequences, a bound on how far
  the host runs ahead of the device so that a cancelled prompt stops within a few ops, Music 3 and
  H3 fusions).

The kitchen and aimdo patches are applied and built into runtime-provider wheels by
`omni/docker/Dockerfile`; their delta against the named upstream revisions is the patch itself.

## Third-party code in the Docker image

The image built from `omni/docker/Dockerfile` starts from Intel's published image and keeps its
operating system and Intel GPU user-space drivers, under the terms that apply to them. It also
contains, unmodified: ComfyUI `v0.49.0` (GPL-3.0), the Python packages listed in
`/llm/manifests/comfyui-b70-python-freeze.txt` (each under its own licence), and
[Larryvrh/ComfyUI-MiniMax-H3-Turbo](https://github.com/Larryvrh/ComfyUI-MiniMax-H3-Turbo) at
`4274783` (Apache-2.0) in `/llm/ComfyUI/custom_nodes/`.
