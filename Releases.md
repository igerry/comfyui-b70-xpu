# List of comfyui-b70-xpu Releases

Version numbers are independent of Intel's `llm-scaler-omni` numbering. Each entry names the Intel
image it is built from.
Each release is a git tag `omni-<version>` and a Docker image `gerrywang/comfyui-b70-xpu:<version>`.

## comfyui-b70-xpu

### Latest Release
* [`gerrywang/comfyui-b70-xpu:0.2.0-b1`](https://hub.docker.com/r/gerrywang/comfyui-b70-xpu/tags) [12/2026]
  (10.7 GB, 4.2 GB to download) —
  git tag [`omni-0.2.0-b1`](https://github.com/igerry/comfyui-b70-xpu/releases/tag/omni-0.2.0-b1),
  [release notes](omni/docs/RELEASE_NOTES_0.2.0-b1.md).
  ComfyUI v0.49.0, torch 2.14.1+xpu, comfy-kitchen 0.2.44 and comfy-aimdo 0.6.2 with XPU runtime providers,
  DynamicVRAM on by default, Wusong Studio (web front end) in the image.
  Re-published on 2026-12-19 under the same tag: cancelled jobs stop within seconds, and Wusong Studio gained sound
  and reference-video inputs for H3, seeds and the ACE score; pull again if you pulled before.
  Source build: `cd omni && bash build.sh` produces `comfyui-b70-xpu:0.2.0-b1-comfyui-bmg`.
  Built from [`intel/llm-scaler-omni:0.2.0-b3`](https://hub.docker.com/r/intel/llm-scaler-omni/tags).

### Previous Releases
* [`gerrywang/comfyui-b70-xpu:0.1.0-b1`](https://hub.docker.com/r/gerrywang/comfyui-b70-xpu/tags) [10/2026]
  (10.8 GB) —
  git tag [`omni-0.1.0-b1`](https://github.com/igerry/comfyui-b70-xpu/releases/tag/omni-0.1.0-b1),
  [release notes](omni/docs/RELEASE_NOTES_0.1.0-b1.md).
  Source build: `cd omni && bash build.sh` produces `comfyui-b70-xpu:0.1.0-b1-comfyui-bmg`.
  Built from [`intel/llm-scaler-omni:0.2.0-b1`](https://hub.docker.com/layers/intel/llm-scaler-omni/0.2.0-b1/images/sha256-b692be544940c3896bdf11fb3d66bbc089f1214a9e4f6749c34de43db8fddf23).
