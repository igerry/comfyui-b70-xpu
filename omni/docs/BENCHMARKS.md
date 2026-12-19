# Benchmarks

All measurements behind the README. Seconds per job unless stated. What each optimization
contributes: [OPTIMIZATIONS.md](OPTIMIZATIONS.md).

- [0.2.0-b1](#020-b1-comfyui-0490-torch-2141-compared-with-intel-020-b3): ComfyUI 0.49.0, torch 2.14.1, compared with Intel `0.2.0-b3`
- [0.1.0-b1](#010-b1-comfyui-0390-torch-2130-compared-with-intel-020-b1): ComfyUI 0.39.0, torch 2.13.0, compared with Intel `0.2.0-b1`

## 0.2.0-b1: ComfyUI 0.49.0, torch 2.14.1, compared with Intel 0.2.0-b3

### Test machine

| | |
|---|---|
| GPU | Intel Arc Pro B70, 32 GB, 230 W power limit (stock) |
| Host | AMD EPYC 7C13 (32 cores visible), 256 GB RAM, Debian 13 in an unprivileged LXC container on Proxmox (kernel 7.0.14) |
| Driver | compute-runtime 26.22.38646.4, Level Zero 1.31.0 (host) |
| This repo, bare metal | ComfyUI v0.49.0 (`81ede54`), torch 2.14.1+xpu, Python 3.13, comfy-kitchen 0.2.44 + XPU runtime provider, comfy-aimdo 0.6.2 + XPU runtime provider, `omni_xpu_kernel 0.2.0b4+torch214.bmg` built from this repo |
| Intel | `intel/llm-scaler-omni:0.2.0-b3` (ComfyUI 0.45, torch 2.14.0, comfy-kitchen 0.2.41, comfy-aimdo 0.6.0), started the way its entrypoint does: DynamicVRAM, `--reserve-vram 4`, `OMNIXPU_H3_TE_INT8_CR=1` |
| Dates | 2026-12-17 (the four original models) and 12-17/18 (H3-Image, FLUX 3, ACE; the ACE fix; the image) |

### How the numbers were measured

- **Compare "new prompt" numbers.** ComfyUI caches node outputs by input, so re-running with only
  a new seed skips the text encoder and the model swaps around it ("new seed" or "resident"). A real
  job has a new prompt. "First" is the first run of a model after another model was on the card.
- Times are server-side, from `/history`: `execution_start` → `execution_success`.
- Each stack was started fresh for every round, three rounds per stack, and the full suite
  (`../benchmarks/suite.sh`) was run in each round. Tables give the **median [min – max] (n runs)**.
  Rows marked *single run* are exactly that.
- The four original models: production stopped, stacks run one after the other per round. The new
  models (H3-Image, FLUX 3, ACE): Intel's image and ours alternating round by round, with the
  production server idle but not stopped.

### Against Intel 0.2.0-b3: the four original models

Columns: **b3** = Intel's published image; **ours** = this repo without DynamicVRAM;
**dv** = this repo with DynamicVRAM, as Intel's image starts it (the default of the 0.2.0-b1 image);
**dvnp** = dv with pinned memory off (`OMNIXPU_PIN_MEMORY=0`).

| | b3 | ours | dv | dvnp |
|---|---|---|---|---|
| H3 480p first | 77.7 [77.1–78.1] (3) | 86.0 [85.4–87.4] (3) | 76.4 [76.4–77.4] (3) | 76.2 [75.6–78.2] (3) |
| H3 480p resident | 58.9 [58.6–59.4] (6) | 56.3 [56.2–56.7] (6) | 56.6 [56.0–56.9] (6) | 56.7 [56.1–57.1] (6) |
| **H3 480p new prompt** | 69.9 [69.5–70.5] (3) | 77.2 [76.6–77.6] (3) | **67.8 [67.2–68.3] (3)** | 67.9 [67.2–68.0] (3) |
| H3 INT8 VAE first | 67.8 [67.6–68.2] (3) | 85.2 [84.8–86.2] (3) | 65.2 [64.5–65.6] (3) | 65.0 [64.6–65.3] (3) |
| H3 INT8 VAE resident | 56.1 [55.9–56.7] (3) | 52.8 [52.8–53.5] (3) | 53.2 [52.8–53.4] (3) | 53.6 [53.2–53.7] (3) |
| **H3 INT8 VAE new prompt** | 67.0 [66.6–67.1] (3) | 81.4 [80.2–81.6] (3) | **64.7 [64.5–64.8] (3)** | 64.4 [64.3–64.9] (3) |
| Krea-2 bf16 first | 19.7 [19.6–20.2] (3) | 26.0 [25.5–26.3] (3) | 19.9 [19.7–20.7] (3) | 20.2 [19.5–21.2] (3) |
| Krea-2 bf16 resident | 10.0 [9.9–11.5] (6) | 10.2 [10.0–10.5] (6) | 10.4 [10.0–11.5] (6) | 10.1 [10.0–11.3] (6) |
| Krea-2 bf16 new prompt | 11.9 [11.9–11.9] (3) | 18.6 [18.5–18.8] (3) | 12.2 [12.0–13.6] (3) | 12.5 [12.0–13.5] (3) |
| Krea-2 INT8 first | 10.8 [9.6–11.1] (3) | 19.4 [18.6–19.7] (3) | 9.8 [9.3–10.6] (3) | 10.6 [9.1–10.6] (3) |
| Krea-2 INT8 resident | 9.0 [8.0–9.0] (6) | 7.6 [7.0–8.4] (6) | 8.3 [7.2–8.6] (6) | 7.3 [7.1–7.4] (6) |
| Qwen-Image 2.1 bf16 720p first | 25.5 [24.9–25.9] (3) | 34.8 [32.3–38.3] (3) | 24.5 [24.2–27.6] (3) | 25.2 [24.6–25.4] (3) |
| Qwen-Image 2.1 bf16 720p resident | 15.3 [14.9–17.8] (3) | 16.3 [16.0–18.3] (3) | 16.3 [14.6–17.1] (3) | 17.7 [14.7–17.8] (3) |
| Qwen-Image 2.1 Viggle 6-step | 5.3 [5.0–7.7] (9) | 5.8 [4.9–9.7] (9) | 5.9 [5.2–8.0] (9) | 5.9 [5.0–8.9] (9) |
| Qwen-Image 2.1 INT8 720p first | 14.1 [14.1–14.1] (3) | 23.5 [23.3–24.3] (3) | 13.7 [13.2–16.5] (3) | 13.6 [13.0–16.3] (3) |
| Qwen-Image 2.1 INT8 720p resident | 11.9 [10.7–14.0] (3) | 9.7 [9.5–9.7] (3) | 12.2 [9.4–12.7] (3) | 11.5 [10.4–12.6] (3) |
| Qwen-Image 2.1 INT8 2048² | 72.3 [70.0–74.6] (6) | 69.0 [64.9–75.0] (6) | 67.9 [66.0–71.3] (6) | 67.0 [64.9–70.7] (6) |
| Music 3 fp16 first | 121.4 [121.3–121.7] (3) | 111.9 [111.7–112.3] (3) | 102.2 [102.2–102.4] (3) | 102.1 [101.9–102.4] (3) |
| Music 3 fp16 new seed | 85.7 [85.7–85.8] (3) | 76.8 [76.7–76.8] (3) | 76.3 [76.2–76.3] (3) | 76.2 [76.2–76.2] (3) |
| Music 3 INT8 after swap ¹ | 79.8 [79.0–80.0] (3) | 52.7 [52.7–52.7] (3) | 57.4 [57.4–57.6] (3) | 57.4 [57.3–57.4] (3) |
| Music 3 INT8 new seed ¹ | 79.1 [78.7–80.0] (3) | 52.6 [52.6–52.7] (3) | 57.3 [57.2–57.4] (3) | 57.2 [57.1–57.3] (3) |
| Music 3 INT8 new song ¹ | 133.4 [109.1–157.1] (6) | 86.8 [84.2–89.8] (6) | 99.8 [96.8–102.6] (6) | 99.8 [97.0–102.5] (6) |

H3: image to video, 6 steps, 124 frames with audio, 480×864. Krea-2 Turbo: 8 steps, 1024².
Qwen-Image 2.1: 25 steps (Viggle Turbo: 6 steps), 1280×720 unless stated. Music 3: 2 minutes, 30 steps.

- **Without DynamicVRAM, model swaps are slow.** Every "first" and "new prompt" row of the *ours*
  column is slower than b3; with DynamicVRAM (*dv*) they match or beat it. This is why the 0.2.0-b1
  image starts with DynamicVRAM.
- **With DynamicVRAM on, pinned memory makes no difference** (*dv* against *dvnp*, all rows within
  noise; H3 new prompt 67.8 against 67.9).
- **Not faster than b3**, with overlapping ranges: Krea-2 bf16 new prompt (11.9 vs. 12.2), Qwen-Image
  2.1 bf16 resident (15.3 vs. 16.3), Viggle Turbo (5.3 vs. 5.9).
- ¹ Measured before the Music 3 fix for DynamicVRAM: under DynamicVRAM the fused GLU path found its
  weights still on the CPU and fell back to the unfused path on every call. After the fix
  (`fixes/music3_glu_fused.py` takes its weights through ComfyUI's cast context), INT8 with a new
  seed took 51.7 s in a separate check, with output identical sample for sample to the run without
  DynamicVRAM.

### Against Intel 0.2.0-b3: H3-Image, FLUX 3, ACE

Our column is with DynamicVRAM, except ACE (see ³).

| | b3 | ours |
|---|---|---|
| H3-Image 4 MP first | 21.6 [21.5–21.9] (3) | 23.5 [23.5–24.9] (3) |
| H3-Image 4 MP resident | 9.8 [9.8–9.9] (3) | 9.2 [9.2–9.5] (3) |
| H3-Image 4 MP new prompt ² | 16.5 [16.5–16.6] (3) | 16.9 [16.9–17.5] (3) |
| H3-Image 16 MP (first at 16 MP) | 58.0 [57.9–58.0] (3) | 57.2 [57.2–57.4] (3) |
| H3-Image 16 MP resident | 52.1 [52.0–52.6] (3) | 49.4 [49.4–49.5] (3) |
| FLUX 3 Klein first | 13.7 [11.4–19.0] (3) | 11.7 [10.3–15.6] (3) |
| FLUX 3 Klein resident | 6.8 [6.4–10.5] (6) | 4.9 [4.8–11.7] (6) |
| FLUX 3 Klein new prompt | 6.6 [5.5–11.6] (3) | 6.5 [5.1–10.2] (3) |
| ACE 60 s first ³ | does not run | 182.5 [181.9–184.5] (3) |
| ACE new diffusion seed ³ | does not run | 11.4 [11.3–11.5] (3) |
| ACE new song ³ | does not run | 174.4 [167.8–180.5] (6) |

H3-Image: the official template's graph, pruned INT8 ConvRot model, H3's INT8 text encoder, fp16
VAE, 6 steps. FLUX 3 Klein: distilled, INT8 ConvRot, 15 steps, 1024². ACE Music V1 Flash: INT8
ConvRot, 60 s of audio, 15 steps; a new song changes the seed of the score and text-encoder stage.

- ² These rounds ran with H3's INT8 ConvRot text-encoder path off (our default then; Intel's image
  sets `OMNIXPU_H3_TE_INT8_CR=1`). With it on, two rounds: new prompt 15.9 and 15.9 s, text encoding
  5.46 / 3.82 s against b3's 5.51 / 3.86 s. The 0.2.0-b1 image sets it to 1.
- ³ ACE ran on our stack without DynamicVRAM (under DynamicVRAM, ComfyUI 0.49 on XPU stopped with
  `Writable weights require prefetch` until `--async-offload 2 --force-non-blocking` were added).
  On b3 the workflow fails with `Node 'AceMusicFlashGenerateABC' not found. The custom node may not
  be installed.` (ComfyUI 0.45 has no such node). In one first run (186.8 s, before the median runs
  above), 56 s went to 937 score tokens and 89 s to 1492 music tokens, both at about 16.7 tokens/s.
- FLUX 3 sampling time jumped between 4 and 9 s in both stacks, also on a fresh server running only
  FLUX; round 2 was slower on both sides. The cause was not investigated.

### ACE Music V1 Flash: broken audio and the fix

Some ACE songs came out as a constant full-scale signal (mean level 0.0 dB): 2 of 12 runs at 60 s,
16 of 16 at 210 s. A NaN appears in the first RefinerBlock's attention, where all audio queries
attend to 16 keys; ComfyUI normalises the decoded audio by its standard deviation, so one NaN ruins
the whole song. It is torch 2.14.1's XPU half-precision SDPA with a short key sequence, not an
OmniXPU kernel (6 of 6 broken at 210 s with OmniXPU attention on and off). The fix computes SDPA in
fp32 when there are fewer than 128 keys and at least 1024 queries (`OMNIXPU_SDPA_TINY_KV`, on by
default).

| | 60 s | 210 s |
|---|---|---|
| Fix off | 6 of 6 good | 6 of 6 broken (0.0 dB) |
| Fix on | 6 of 6 good | 6 of 6 good (−15.8 to −17.0 dB) |

Same inputs on both sides (song seed 42, six diffusion seeds). No speed difference: re-sampling a
210 s song 28.8 – 29.1 s with the fix, 28.4 – 29.1 s without (5 runs each); a whole 210 s song
465.8 against 469.0 s.

### The Docker image, verified

The numbers above are from the bare-metal install. The image built from this repository
(`comfyui-b70-xpu:0.2.0-b1-comfyui-bmg`, **10.7 GB in 32 layers**: two single files of 1269 MB and
914 MB that cannot be split, every other layer 466 MB or less) was run on the same machine with
`--privileged --device=/dev/dri --network=host --shm-size=16g --memory=256g`, in its default
configuration: DynamicVRAM with `--async-offload 2 --force-non-blocking`.

- `validate_comfyui_image.sh`: 41 checks, all passed.
- Startup log: `XPU pinned host memory enabled`, no `runtime provider rejected`, no `IMPORT FAILED`,
  no traceback; the custom nodes loaded (OmniXPU, MiniMax-H3-Turbo, and the Viggle node mounted
  from the host). Wusong Studio came up with every tab complete.
- Full suite (`suite.sh`, 42 jobs): all successful. **Single run** each:

| Seconds | Bare metal (dv, median) | In the container |
|---|---|---|
| H3 480p first / resident / new prompt | 76.4 / 56.6 / 67.8 | 73.8 / 56.0 – 56.3 / 64.6 |
| H3 INT8 VAE first / resident / new prompt | 65.2 / 53.2 / 64.7 | 62.3 / 53.5 / 61.2 |
| Krea-2 bf16 first / resident / new prompt | 19.9 / 10.4 / 12.2 | **28.2** / 10.0 – 10.4 / 12.5 |
| Krea-2 INT8 first / resident | 9.8 / 8.3 | **13.2** / 7.0 – 7.9 |
| Qwen-Image 2.1 bf16 720p first / resident | 24.5 / 16.3 | **32.0** / 16.1 |
| Qwen-Image 2.1 Viggle 6-step | 5.9 | 5.0 – 6.1 |
| Qwen-Image 2.1 INT8 720p first / resident | 13.7 / 12.2 | **17.4** / 10.0 |
| Qwen-Image 2.1 INT8 2048² | 67.9 | 65.6 – 68.0 |
| Music 3 fp16 first / new seed | 102.2 / 76.3 | 103.3 / 75.9 |
| Music 3 INT8 after swap / new seed ¹ | 57.4 / 57.3 | 52.2 / 51.9 |
| Music 3 INT8 new song ¹ | 99.8 | 88.4 – 92.9 |
| H3-Image 4 MP first / resident / new prompt ² | 23.5 / 9.2 / 15.9 | 19.2 / 9.3 / **17.2** |
| H3-Image 16 MP first / resident | 57.2 / 49.4 | 55.0 / 49.8 |
| FLUX 3 Klein first / resident / new prompt | 11.7 / 4.9 / 6.5 | 14.0 / 5.5 – 6.7 / 6.0 |
| ACE 60 s first / new diffusion seed / new song ³ | 182.5 / 11.4 / 174.4 | 171.4 / 11.8 / 163.0 – 169.6 |

- Bare-metal column: the *dv* medians from the tables above (H3-Image new prompt: the two rounds
  with the INT8 text encoder on; ACE: without DynamicVRAM). The container ran with the Music 3 fix,
  the INT8 H3 text encoder and, for ACE, DynamicVRAM with the two offload flags.
- **ACE under DynamicVRAM works in the image**, and the four songs are sound: mean levels −16.9,
  −17.0, −16.9 and −18.2 dB (a broken song measures 0.0 dB). The short-key SDPA fix ran 384 times.
- **Slower in this single run: the first run of Krea-2 and Qwen-Image 2.1** (3.4 – 8.3 s more than
  the bare-metal medians, also more than b3) **and H3-Image with a new prompt** (17.2 against 15.9).
  The server logs are line for line the same as on bare metal; the extra time is in the first
  sampling step (Krea-2 bf16: 11.7 s), which with DynamicVRAM is where the weights are streamed in.
  **Cause: a cold file cache, not the container.** The image default, the image without
  `--async-offload 2 --force-non-blocking` and bare metal, three rounds each, interleaved, a fresh server
  per round: medians the same within noise (Krea-2 bf16 first 18.8 / 19.3 / 19.2 s, Krea-2 INT8 first
  9.8 / 10.3 / 9.5, Qwen-Image 2.1 bf16 720p first 24.5 / 24.9 / 24.1, INT8 first 14.9 / 13.9 / 14.0,
  H3 480p first 73.8 / 75.5 / 75.4, H3-Image 4 MP new prompt 15.7 / 16.3 / 15.9). Only one round was slow:
  the very first, straight after the 64 GB test had left the model files out of the page cache
  (Krea-2 bf16 first 27.2 s). Then bare metal with the model files evicted first: Krea-2 bf16 first 27.9 s,
  Krea-2 INT8 12.7, Qwen-Image 2.1 bf16 30.8, INT8 17.1, H3 86.6; the next round, cache warm: 19.2, 10.5,
  23.9, 13.8, 75.0. The single container run had started on a cold cache. The first job of each model after
  a reboot reads its weights from disk; with DynamicVRAM that time falls in the first sampling step.
  The two flags cost nothing measurable on these models.
- **Not run: a three-round suite in the container.** The container numbers above are single runs; the
  three-round comparisons are on bare metal.
- **Capped at 64 GB** (`--memory=64g`, model files evicted from the page cache first, as after a fresh boot):
  the full suite again succeeded, 42 of 42, single run each; no swap, no OOM kill. Memory sat at the cap
  (68.7 GB peak, of which about 60 GB file cache and 8.6 GB anonymous). Same as at 256 GB within a few percent:
  H3 new prompt 65.3 s, Music 3 INT8 new seed 52.1 / 51.7 s, ACE new song 162.6 / 168.9 s. Slower: H3-Image
  4 MP with a new prompt, 29.2 s against 17.2 s (it shares H3's 27 GB text encoder, which no longer stays in the
  file cache), and Krea-2 bf16 first run 30.6 s. Wusong Studio, 9 jobs, all finished; time per job from submit
  to result, prompt expansion included: H3 video 5 s 480p 93 – 105 s, reference video 107 s, H3-Image 1K
  69 – 319 s, 2K 248 s, Music 3 60 s song 218 s, ACE 30 s song 111 s.
- **Re-published build** (12-18, same tag): rebuilt with two Wusong Studio fixes, without the README screenshots, and nothing changed in
  the model stack, then tested again in the container at 256 GB: validator 41 of 41; the full suite 42 of 42,
  single run each (H3 new prompt 64.7 s, Music 3 INT8 new seed 52.0 / 51.8 s, ACE new song 162.4 / 169.1 s);
  Wusong Studio 9 of 9; with DynamicVRAM off, H3, Krea-2 INT8 and Qwen-Image 2.1 INT8 ran. The 64 GB run
  above was on the first build.
- **Second re-published build** (12-19, same tag): the cancel fix (`OMNIXPU_INTERRUPT_LOOKAHEAD`) and the new
  Wusong Studio inputs, nothing else in the model stack; tested again in the container at 256 GB, single run each:
  validator 41 of 41; the full suite 42 of 42 (H3 new prompt 65.2 s, Music 3 INT8 new seed 52.9 / 52.7 s, ACE new
  song 171.7 / 178.1 s); Wusong Studio 11 of 11, among them H3 with a first frame and an 8 s sound as soundtrack
  (116.8 s generation), Video · Reference with 9 images, a reference video and a sound (420.0 s), and ACE with
  its score and plan downloaded; a 720p H3 job cancelled while sampling stopped 1.21 s after the cancel, and the
  image queued behind it finished 12.2 s after the cancel; with DynamicVRAM off, H3, Krea-2 INT8 and
  Qwen-Image 2.1 INT8 ran.
- Routing counters over the whole suite: runtime providers active, Kitchen XPU backend with 51
  capabilities; attention: 21,790 calls to the CUTE kernel and 22,552 to PyTorch's path (mostly
  batch sizes the kernel does not take: 4, 58, 2); Music 3 fused GLU 8,640 (INT8) and 4,320 fp16
  calls that do not apply; dense RoPE 12,960; window batching 180; H3 in-layer fusions off.

## 0.1.0-b1: ComfyUI 0.39.0, torch 2.13.0, compared with Intel 0.2.0-b1

The numbers of the first release, unchanged. "Intel image" in this section is `intel/llm-scaler-omni:0.2.0-b1`.

### Test machine

| | |
|---|---|
| GPU | Intel Arc Pro B70, 32 GB, 230 W power limit (stock) |
| Host | AMD EPYC 7C13, 96 GB RAM, Debian 13 in an unprivileged LXC container on Proxmox (kernel 7.0.14) |
| Driver | compute-runtime 26.22.38646.4, Level Zero 1.31.0 |
| Stack | ComfyUI master `a4b5a045` (0.39.0), torch 2.13.0+xpu, Python 3.13, comfy-kitchen 0.2.37 + XPU backend, `omni_xpu_kernel 0.2.0b1+torch213.bmg` built from this repo |
| Dates | 2026-10-09 and 10-10. Intel's image was re-run on the same day |

### How the numbers were measured

- **ComfyUI caches node outputs by input.** Re-running with only a new seed skips the text
  encoder and the model swaps around it. That is the "new seed" (resident) number and it mostly
  measures the kernels. A real job has a new prompt: text encoder loaded, run, unloaded, main
  model reloaded. On H3 the difference is 14 – 30 s. **Compare "new prompt" numbers.**
- Times are server-side, from `/history`: `execution_start` → `execution_success`. No queueing, no polling.
- Run-to-run noise is about ±1 s on H3. Ranges are min – max over 2 – 3 runs. Rows marked
  *single run* are exactly that.
- "First" is the first run after another model was on the card (includes loading from page cache).
- Scripts: `../benchmarks/suite.sh` runs everything in the two summary tables against a running server.

### MiniMax H3 (INT8 main model + Turbo LoRA, 6 steps, 124 frames with audio)

| | Intel image | Before upgrade (ComfyUI 0.34) | **This repo, fp16 video VAE** | This repo, INT8 video VAE |
|---|---|---|---|---|
| 480×864, new seed | 59.2 – 59.4 | 55.9 – 56.1 | **55.7 – 56.0** | 52.3 – 52.4 |
| 480×864, new prompt | 87.5 – 87.8 | 69.7 – 74.7 | **69.9 – 72.4** | 77.3 – 78.7 |
| 704×1280, new seed | 181.5 – 181.7 | 169.9 – 170.0 | **169.5 – 169.8** | 163.0 – 163.2 |
| 704×1280, new prompt | 210.9 – 213.3 | 185.4 – 185.5 | **185.1 – 185.2** | 176.8 – 177.2 |

- "Before upgrade" already contained the September kernels and pinned memory, which is why it
  matches the current column: for H3 the October work kept the speed through the ComfyUI upgrade,
  it did not add to it.
- The INT8 video VAE is faster whenever only the seed changes, and at 704×1280 also with a new
  prompt. At 480×864 with a new prompt it shows no gain: 77 – 79 s on bare metal (two runs, slower
  than fp16's 70 – 72 s) and 73.9 s in the container (one run). We have not found out why the
  seed-only gain does not carry over; for 480p production, stay on the fp16 VAE. Same-seed PSNR
  between the two VAEs is 37.8 dB.

Other H3 workflows (seconds; *single runs* unless a range is given):

| | Before upgrade | This repo, fp16 VAE | This repo, INT8 VAE |
|---|---|---|---|
| Third-party Turbo sampler node, right after a model swap / repeated | 69.4 / 57.0 | 73.7 / 61.4 | 93.3 / 57.7 |
| MultiRef, two shots, 2 × 362 frames, euler chain | 562.3 | 556.2 (510 in an earlier run) | 496.0 |

### Krea-2 Turbo (8 steps)

| | Before upgrade, bf16 | This repo, bf16 | This repo, INT8 |
|---|---|---|---|
| 1024², new seed | 9.9 – 10.2 | 9.9 | **6.9 – 7.3** |
| 1024², new prompt | 13.3 – 13.4 | 14 – 16 | **7.6** |
| 1536×1024 | 19.8 | 23.2 | **11.8** |

With bf16 weights the 26 GB model and its text encoder do not fit together, so every new prompt
swaps them. The INT8 model is 13.5 GB and both stay resident.

### Qwen-Image 2.1

ComfyUI 0.34 and Intel's image cannot load this model, so there is no "before" column.

| | bf16 | INT8 |
|---|---|---|
| Original, 25 steps, 1280×720 | 15.4 – 15.8 | **10.3 – 10.6** |
| Original, 25 steps, 2048×2048 | 89.7 – 89.8 (first: 126.6) | **67 – 68** |
| Viggle Turbo, 6 steps, 1280×720 | **5.1** | 4.2 – 4.4, faces degrade |
| Viggle Turbo, 6 steps, 2048×2048 | **27.5 – 29.4** | not measured |

### MiniMax Music 3 (2 minutes, 30 steps)

| | Before upgrade, fp16 | This repo, fp16 DiT | This repo, INT8 DiT |
|---|---|---|---|
| Same lyrics, new seed | 87.9 – 88.0 | 79.0 | **53.2** |
| New song (new lyrics / new text-encoder seed) | 113 – 121 | 110 – 113 | **87 – 90** |

A new song costs about 26 s of autoregressive token generation, then DiT sampling (80 s fp16 /
57 s INT8), then about 6 s of decoding and saving. The first song of each process is slower
(186.6 s measured once on fp16).

### The Docker image, verified

The numbers above are from the bare-metal install. The image built from this repository
(`comfyui-b70-xpu:0.1.0-b1-comfyui-bmg`, **10.8 GB**) was then run on the same machine with
`../benchmarks/suite.sh`, started with `--privileged --device=/dev/dri --network=host
--shm-size=16g --memory=96g`. `validate_comfyui_image.sh`: all checks passed. Errors in the
container log over the whole run: 0.

| Seconds | Bare metal | In the container |
|---|---|---|
| H3 480×864, new seed | 55.7 – 56.0 | 55.1 – 55.7 |
| H3 480×864, new prompt | 69.9 – 72.4 | 73.8 |
| H3 480×864, INT8 video VAE, new seed / new prompt | 52.3 – 52.4 / 77.3 – 78.7 | 52.8 / 73.9 |
| H3 704×1280, new seed / new prompt | 169.5 – 169.8 / 185.1 – 185.2 | 171.4 / 187.4 |
| Krea-2 Turbo bf16, new seed / new prompt | 9.9 / 14 – 16 | 9.9 – 10.0 / 12.7 |
| Krea-2 Turbo INT8, new seed | 6.9 – 7.3 | 6.9 |
| Qwen-Image 2.1 bf16, 25 steps, 1280×720 | 15.4 – 15.8 | 15.8 |
| Qwen-Image 2.1 + Viggle Turbo, 6 steps | 5.1 | 5.1 |
| Qwen-Image 2.1 INT8, 1280×720 / 2048² | 10.3 – 10.6 / 67 – 68 | 10.3 / 67.5 – 69.8 |
| Music 3 fp16 DiT, same lyrics | 79.0 | 78.0 |
| Music 3 INT8 DiT, same lyrics / new song | 53.2 / 87 – 90 | 53.1 – 55.0 / 75.2 – 86.3 |

Container values are one or two runs each. Within run-to-run noise the image reproduces the
bare-metal install. With `--memory=96g` the pinned-memory budget inside the container is 80 GB;
without it, on this LXC host, it came out as 917 GB. The startup log lists `convrot_w4a4` and
`int8_tensorwise` under `Native ops`. The GPU drivers in the image are the ones from Intel's image,
older than the host's (the card is reported as `Intel(R) Graphics [0xe223]`); no speed difference
showed up. The image published on Docker Hub is a later build of the same content split into 17
layers; it passed the validator and one job per model (H3 55.8 s new seed) before it was pushed.
After publication it was pulled anonymously onto a machine with no local copy (all 17 layers
downloaded, 4.05 GB, same digest) and passed the validator again. The full suite was then run in
that pulled image: 29 jobs, all successful, 0 errors in the container log. H3 55.6 – 55.7 s new seed
and 73.7 s new prompt (INT8 VAE: 52.8 / 76.8 s); Krea-2 9.9 s bf16, 15.2 s new prompt, 6.9 s INT8;
Qwen-Image 2.1 15.7 s bf16, 5.1 s Viggle, 10.3 s INT8, 67.3 – 69.2 s at 2048²; Music 3 78.7 s fp16,
53.5 – 55.3 s INT8, 77.1 – 88.7 s new song.
Not run in the container: the Turbo sampler node and MultiRef workflows (third-party
nodes), and anything without `--privileged`.