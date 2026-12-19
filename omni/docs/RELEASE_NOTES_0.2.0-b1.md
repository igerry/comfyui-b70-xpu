## Highlights

### Resources

- **Docker Image**: [gerrywang/comfyui-b70-xpu:0.2.0-b1](https://hub.docker.com/r/gerrywang/comfyui-b70-xpu/tags)
- **Source build**: `cd omni && bash build.sh` → `comfyui-b70-xpu:0.2.0-b1-comfyui-bmg`
- **Base image**: [intel/llm-scaler-omni:0.2.0-b3](https://hub.docker.com/r/intel/llm-scaler-omni/tags)
- **Image size**: 10.7 GB in 32 layers (each at most 640 MB, except two single libraries of 1269 MB and 914 MB); 4.2 GB to download
- **Source**: commit `a8efe55` (the image label `SOURCE_REVISION` reads the same)
- **Re-published on 2026-12-19** under the same tag: a cancelled job now stops within seconds, and Wusong
  Studio gained sound and reference-video inputs for H3, seeds and the ACE score (below). The earlier pushes
  (sources `9105a29` and `5c58e20`) are replaced; `docker pull` again to get the changes.
- **Tested on**: one Intel Arc Pro B70 (32 GB, 230 W); the benchmark suite was run both bare-metal and inside the image

### What’s new

* **ComfyUI 0.49 XPU stack built from the 0.2.0-b3 image**
  * ComfyUI `v0.49.0` (`81ede54`), Python 3.13, `torch 2.14.1+xpu`, `torchaudio 2.11.0+xpu`.
  * `omni_xpu_kernel` `0.2.0b4+torch214.bmg`: our changes carried onto Intel's current `main`,
    built with the 2026.1 compiler (ESIMD for the B70's `bmg-g31`).
  * Stock `comfy-kitchen 0.2.44` and `comfy-aimdo 0.6.2`, with the XPU code ported to those
    versions and shipped as runtime-provider wheels, the way Intel packages them.
  * Intel's ComfyUI 0.45 stack and oneAPI toolkit are removed; the OS and GPU drivers are kept.
  * DynamicVRAM is on by default, as in Intel's image, plus `--async-offload 2 --force-non-blocking`
    (ACE Music V1 Flash needs them). `B70_DYNAMIC_VRAM=0` turns it off.

* **Wusong Studio (武松工坊)**, a one-page web front end on port 8288
  * Five tabs: Video (MiniMax H3: text, first frame, last frame, or both), Video · Reference
    (H3 Ref2VA with the H3-Turbo LoRA), Image (H3-Image, text or edit), Song (Music 3), Song · ACE.
  * One sentence in Chinese or English is expanded by Qwen3.5 9B into the format each model's
    official prompt guide asks for, in the page's language; the guides are served locally, with
    Chinese translations.
  * Model library with downloads from Hugging Face or ModelScope, resumed and checked against sha256.
  * H3 video takes a sound file as its soundtrack, and can run as long as the sound; Video · Reference takes
    up to 9 images, one reference video (motion, camera) and one sound (a voice, music).
  * Every work keeps its seed (reuse it or type one in); *Make similar* reopens a work's tab with its settings
    and uploads; works are paged.
  * ACE songs come with the score (ABC) and the arrangement plan (YAML) the model writes first, as downloads.

* **New model coverage**
  * **ACE Music V1 Flash**: runs (Intel's 0.2.0-b3 stops at a missing node). 60 s song: 174.4 s.
  * **MiniMax H3-Image**: 4 MP with a new prompt 15.9 s (b3 16.5 s); 16 MP 49.4 s (52.1 s).
  * **FLUX 3 Klein**: 1024², 15 steps, 4.9 s with the same prompt (b3 6.8 s).

* **Against Intel's 0.2.0-b3** (bare metal, both with DynamicVRAM, medians of 3)
  * MiniMax H3 480×864, new prompt: 69.9 → 67.8 s; with the INT8 video VAE 67.0 → 64.7 s.
  * MiniMax Music 3, INT8 DiT: new seed 79.1 → 57.3 s, new song 133.4 → 99.8 s (before the fix below).
  * Qwen-Image 2.1 INT8 2048²: 72.3 → 67.9 s.
  * Not faster: Krea-2 bf16 with a new prompt, Qwen-Image 2.1 bf16, Viggle Turbo, FLUX 3 with a new prompt (ranges overlap).

* **Fixes**
  * ACE broken audio: torch 2.14.1's half-precision SDPA on XPU returns NaN now and then with fewer
    than 128 keys; those calls now run in fp32 (`OMNIXPU_SDPA_TINY_KV`). 210 s songs: 6 of 6 broken → 12 of 12 good.
  * comfy-kitchen 0.2.44: `sol_attn` passed two arguments the XPU kernel does not take; the
    gated-delta slot count went past what the XPU kernel is built for (ACE failed).
  * Pinned host memory: Intel's RAM staging adapter switched ours off silently; ours takes over again.
  * INT8 for 3-D inputs restored after Intel's exact-shape routes (bit-identical, up to 30% faster per GEMM).
  * Music 3 under DynamicVRAM fell back to the unfused path; fixed (new seed 56.9 → 51.7 s).
  * H3's INT8 ConvRot text encoder is on by default, as in Intel's image.
  * Wusong Studio: under ComfyUI 0.49 the streamed draft of the prompt expansion did not show (the text
    arrives without a prompt id); it is now routed to the one job running.
  * Wusong Studio: an expansion that comes back without its section labels (1 in 4 reference-video takes)
    is redrawn once with the next seed instead of failing the job.
  * Cancel took up to a whole sampling step: XPU queues the step's kernels ahead and ComfyUI checks the
    interrupt only while queueing (H3 720p: 21.2 s from cancel to stopped). OmniXPU now keeps at most 8 ops
    in flight and checks between them (`OMNIXPU_INTERRUPT_LOOKAHEAD`): 1.7 s, the next queued job starts, no
    restart; same speed and output (bare metal, single runs).
  * Wusong Studio: the 9th reference image, or a 3rd reference video or sound, failed (input names now start at 0).

* **Image**
  * Final image `FROM scratch` in 32 capped layers, so a dropped connection costs one small layer.
  * The README screenshots under `webui/assets` are left out of the image.
  * The validator checks the runtime providers, the DynamicVRAM allocator preload, the custom nodes
    and the studio, besides the kernels and the GPU path (41 checks).

### Known limits

* Tested on one Arc Pro B70 only; kernels are compiled for `bmg`.
* The first job of each model after a reboot is slower while its weights are read from disk (Krea-2 bf16
  about 28 s instead of 19 s). Measured on bare metal and in the image alike; the container adds nothing.
* Needs at least 64 GB of RAM. Tested with `--memory=256g` and `--memory=64g`; at 64 GB everything ran, and
  model swaps that depend on the file cache are slower (H3-Image with a new prompt 29.2 s against about 17 s).
* The Viggle Turbo node is not in the image; mount `viggle_turbo.py`.
* Wusong Studio has no login.
* All container runs used `--privileged`; inside LXC pass `--memory=<LXC memory size>`.
