# Optimizations

Everything this repository changes relative to Intel's published images, with what each change is worth.
Summary and quick start: [README](../../README.md). Full benchmark tables: [BENCHMARKS.md](BENCHMARKS.md).

Part 1 is release 0.2.0-b1 (ComfyUI 0.49.0, torch 2.14.1, built from Intel's `0.2.0-b3`). Part 2 is the work of
0.1.0-b1 (ComfyUI 0.39, torch 2.13, compared with Intel's `0.2.0-b1`), carried into 0.2.0-b1 and described as it was
measured then.

Five upstream layers are involved. Each row says where the change lives.

| Layer | Upstream | In this repo |
|---|---|---|
| Native kernels (SYCL / ESIMD / CUTLASS-SYCL) | `omni_xpu_kernel`, `sycl-tla` | `omni_xpu_kernel/` (full source), `patches/sycl-tla-fmha-b70.patch` |
| Operator dispatch | `comfy-kitchen` + Intel's XPU backend fork | `patches/comfy-kitchen-0.2.44-xpu.patch`, built into the `comfy-kitchen-xpu-runtime` provider wheel |
| DynamicVRAM allocator | `comfy-aimdo` + Intel's XPU fork | `patches/comfy-aimdo-0.6.2-xpu.patch`, built into the `comfy-aimdo-xpu-runtime` provider wheel |
| ComfyUI integration | `ComfyUI-OmniXPU` custom node | `ComfyUI-OmniXPU/` (full source); our modules are in its `fixes/` |
| Front end | none | `webui/` (Wusong Studio) |

`patches/vs-intel-0.2.0-b3/` holds the exact diff of the two source directories against the sources inside Intel's
`0.2.0-b3` image, for review.

Unless a line says otherwise, the timings in part 1 are server-side times on the bare-metal install the image is built
from, median of three rounds with a fresh server each round.

# Part 1: 0.2.0-b1

## 1. Porting onto Intel's current code

Intel's `main` (at `3f107f5`) has about 23,000 more lines of kernels and 5,500 more lines of node code than the
`0.2.0-b1` image our earlier work was based on. Our roughly 2,000 lines were moved onto it, not the other way
round. Where Intel had added its own version of something we had (RMSNorm with modulation, a fused RMSNorm + ConvRot),
both were kept and the route is chosen per shape. Three bugs surfaced in the merge, none of which would have raised an
error:

- Intel added a fast path for two-row inputs (`m == 2`) that skips oneDNN. Unguarded, it silently skipped our SiLU ×
  mul post-processing: wrong results, no error.
- Our own fused-ConvRot fallback called itself recursively. It had never been reached in production because the
  row-split kernel was always available.
- Intel's build selects the C++ standard by torch version but did not pass it on Linux; torch 2.14 needs C++20.

The ESIMD kernels are built explicitly for the B70 (`OMNI_XPU_OCLOC_DEVICE=bmg-g31`; without it they are built for
`bmg-g21`, the B580). The H3 video-VAE attention keeps the KV-64, three-stage tile on the B70 (Intel uses it only on
B60 / B580).

## 2. comfy-kitchen 0.2.44 and comfy-aimdo 0.6.2 on XPU

ComfyUI 0.49 requires comfy-kitchen 0.2.44 and comfy-aimdo 0.6.2; Intel's XPU forks stop at 0.2.41 and 0.6.0. Both
were ported and are packaged the way Intel packages them: the stock packages are installed, and the XPU code ships as
two "runtime provider" wheels that the node routes imports to before torch is loaded.

| Change upstream | Effect on XPU | Fix |
|---|---|---|
| `sol_attn` is called with `q_offset` and `key_order_from` on every call; the head-dim 128 check moved from the shared rule to each backend | The native XPU kernel takes neither argument: every call would raise `TypeError`. Found by a static comparison of all 60 keyword-dispatched operators with their XPU implementations | A wrapper; calls with an offset, keys longer than queries or a row order go to the eager implementation; the head-dim rule is registered for XPU. Checked on CPU; which models reach it on XPU was not traced |
| The gated-delta slot count went from 8 to 16 | Intel's native kernel is built for 8 slots: ACE Music V1 Flash stops with `proj buffer shape/device/dtype mismatch` | XPU uses 8 slots (ComfyUI 0.49's MTP mode needs at most 8 rows) and falls back to torch if the control layout does not match |

Two traps found on the way:

- The node checks every file of a provider against the hashes in its `provider.json`. Editing a file inside the
  installed provider makes it reject the whole provider and fall back to stock comfy-kitchen ("runtime provider
  rejected"), without the XPU kernels: ACE then generated 3 tokens/s. Rebuild the wheel instead.
- With DynamicVRAM, the AIMDO allocator is preloaded (`LD_PRELOAD`, `AIMDO_XPU_ALLOCATOR_MODE=native_hook`). It needs
  the Intel runtime inside the venv on `LD_LIBRARY_PATH` (`libsvml`, `libsycl`); without it Python exits at startup.
  Intel's image gets this from the `LD_LIBRARY_PATH` it exports. The image's start script sets it.

## 3. Pinned host memory, silently off again

Since ComfyUI 0.43 Intel's node has a RAM staging adapter that sets the pinned-memory budget first, with a stand-in
for CUDA's host-register call that reports success but leaves the memory pageable. Our pinned-memory fix saw a budget
above zero, concluded that ComfyUI had pinned memory on its own, and stepped aside. It now recognises Intel's marker
and takes over. The startup log has to show `XPU pinned host memory enabled`. Its effect was not timed separately on
0.49; with DynamicVRAM on (section 5) it made no measurable difference.

## 4. INT8: 3-D inputs and the ConvRot butterfly

**3-D inputs.** The comfy-kitchen 0.2.44 port lost the flattening of inputs with more than two dimensions (section A3),
so 3-D activations again took the generic path: rotate to memory, quantise separately, then GEMM. The flattening is now
in the kernel package's `int8_linear`, after Intel's exact-shape 3-D routes (Krea-2 `(1, 4192, 6144)` and others), not
in comfy-kitchen, where it would shadow those routes. Microbenchmark, 3-D vs. 2-D: bit-identical and as fast.

| Shape | Before | After |
|---|---|---|
| 3650×12288 → 3072 | 1.86 ms | 1.31 ms |
| 4096×6144 → 6144 | 1.51 ms | 1.37 ms |

**The butterfly.** Intel's ConvRot activation quantisation still runs the first Hadamard stage as scalar butterflies
(`radix4_hadamard_stage`), so in `0.2.0-b3` it takes a two-pass path. Our vectorised single-pass version (A6) was
carried onto `main`:

| K | Intel `0.2.0-b3` | This repo |
|---|---|---|
| 5376 | 1.21 ms | 0.58 ms |
| 14336 | 4.19 ms | 1.43 ms |

This is the main structural reason INT8 jobs are faster here than on Intel's image.

## 5. DynamicVRAM, now the default

Intel's image starts ComfyUI with `--enable-dynamic-vram --reserve-vram 4` and the AIMDO allocator. Our first runs of
the 0.49 stack were without it, and every job that swaps a model was slower than Intel's, while jobs with the model
already loaded were as fast or faster. Three rounds per stack, full suite, fresh server per round:

| Job | Intel `0.2.0-b3` | Ours, no DynamicVRAM | Ours, DynamicVRAM | Ours, DynamicVRAM, no pinned memory |
|---|---|---|---|---|
| H3 480p, first run | 77.7 | 86.0 | 76.4 | 76.2 |
| H3 480p, new prompt | 69.9 | 77.2 | 67.8 | 67.9 |
| H3, INT8 video VAE, new prompt | 67.0 | 81.4 | 64.7 | 64.4 |
| Krea-2 bf16, new prompt | 11.9 | 18.6 | 12.2 | 12.5 |
| Krea-2 INT8, first run | 10.8 | 19.4 | 9.8 | 10.6 |
| Qwen-Image 2.1 INT8 720p, first run | 14.1 | 23.5 | 13.7 | 13.6 |
| Qwen-Image 2.1 INT8 720p, model loaded | 11.9 | 9.7 | 12.2 | 11.5 |
| Music 3 fp16, first run | 121.4 | 111.9 | 102.2 | 102.1 |
| Music 3 INT8, new seed | 79.1 | 52.6 | 57.3 | 57.2 |
| Music 3 INT8, new song | 133.4 | 86.8 | 99.8 | 99.8 |

- **Model swaps are what DynamicVRAM fixes.** With it, every first run and new-prompt job caught up with or beat
  Intel's.
- **Pinned memory does nothing measurable under DynamicVRAM** (last two columns).
- **Its cost** showed up on Music 3 (fixed, section 6) and on Qwen-Image 2.1 INT8 with the model loaded (9.7 → 12.2 s,
  but the three runs spread from 9.4 to 12.7 s; not investigated, possibly noise).
- Intel's image fails under DynamicVRAM too, now and then: one H3-Image first run there stopped with
  `RuntimeError: Fault failed: 2` (an AIMDO page-in failure).

**ACE needs two more flags.** Under DynamicVRAM, ComfyUI 0.49 asserts `Writable weights require prefetch` on ACE
Music V1 Flash: on XPU the default number of offload streams is 0 and non-blocking copies are off, so no prefetch
queue is ever created. `--async-offload 2 --force-non-blocking` gets past it. From 0.2.0-b1 the image starts with
DynamicVRAM and these two flags by default (`B70_DYNAMIC_VRAM=0` turns all of it off). In the image's first full suite
(single run) ACE produced normal audio with them (new songs 163.0 and 169.6 s). On the other models they cost nothing
measurable: image default and image without the two flags, three rounds each, gave the same medians
(BENCHMARKS.md, "The Docker image, verified").

## 6. Music 3 under DynamicVRAM

With DynamicVRAM, Music 3 INT8 was 52.6 → 57.3 s per new seed. Running it alone was just as slow (so not memory
pressure); a profile showed Python waiting on the GPU 92–96% of the time; wrapping every native call with synchronised
timing showed one difference: only under DynamicVRAM, `quantize_int8_convrot_fused_split` on `[40020, 8192]` ran 1085
times. The fused GLU path (`fixes/music3_glu_fused.py`, A4) required the down-projection weight to be on the GPU
already; under DynamicVRAM weights stay on the host until a layer runs, so it fell back to the original forward on every
call, with an extra rotate + quantise pass (2.1 ms per layer). It now gets the weight through ComfyUI's
`CastBiasWeightContext`, as ComfyUI's own INT8 layer does.

INT8, new seed: **56.9 → 51.7 s** (52.9 s without DynamicVRAM), with output sample-identical to the run without
DynamicVRAM (Music 3 is deterministic). Krea-2 was checked and is not affected: its native calls are the same with and
without DynamicVRAM (9,700 calls, 8.02 vs. 7.95 s).

## 7. H3 text encoder on the INT8 ConvRot path

H3-Image with a new prompt was slower than on Intel's image (16.9 vs. 16.5 s). Per-node timing put the difference in
the text encoder: Intel's image sets `OMNIXPU_H3_TE_INT8_CR=1`, our node defaulted to 0. With it on, text encoding takes
5.46 and 3.82 s (Intel: 5.51 and 3.86), and H3-Image with a new prompt **15.9 s** in both of two rounds. The first run
is 22.1 / 21.7 s against Intel's 21.6 s; the remaining difference (first VAE decode +0.8 s, PNG save +0.3 s) was not
investigated. The image sets the switch to 1. The adapter uses the converted weight it is handed, so DynamicVRAM does
not make it fall back.

## 8. ACE Music V1 Flash: broken audio from short-key SDPA

ACE sometimes produced a song that was a full-scale constant (mean 0.0 dB): 2 of 12 at 60 s, 16 of 16 at 210 s. ComfyUI
normalises the decoded audio by its standard deviation, so a single NaN ruins the whole song. Hooking every module of
the DiT found the first non-finite output: the refiner attention of the first refiner block, where all audio queries
(5248 for a 210 s song) attend to a bank of 16 keys. NaN appeared in blocks of 16 rows around step 7 and stayed in the
latent.

It is not our attention adapter: that shape is not admitted to the CUTE kernel, and with `OMNIXPU_ATTENTION` on or off
the result was 6 of 6 broken either way. It is torch 2.14.1's half-precision SDPA on XPU. A standalone reproduction
(200 calls per variant, q 5248, kv 16, d 128, bf16): 7 broken as called, 9 with K/V made contiguous, 5 with everything
contiguous; 0 with the math backend and 0 in fp32. Across shapes (100 calls each), the shorter the keys and the longer
the queries, the more often it fails; at kv ≥ 128 never.

`fixes/xpu_sdpa_tiny_kv.py` computes half-precision SDPA in fp32 on XPU when there are fewer than 128 keys and at least
1024 queries (`OMNIXPU_SDPA_TINY_KV`, on by default). At q 5248 / kv 16 that call takes 1.36 ms instead of 0.81 ms; ACE
makes 1,152 such calls per 210 s song.

| Same inputs, 6 runs each | 210 s song | 60 s song | 210 s, whole job |
|---|---|---|---|
| Fix on | 6 of 6 good (−15.8 to −17.0 dB) | 6 of 6 good | 465.8 s |
| Fix off | **6 of 6 broken (0.0 dB)** | 6 of 6 good | 469.0 s |

Not tested: whether torch 2.13 or CUDA have the same problem.

## 9. Qwen-Image 2.1 attention: Intel's route replaces ours

Intel's `main` routes Qwen-Image 2.1's rectangular attention itself (`prefix_rectangular`: batch 1, 32 heads, fewer
queries than keys, at least 2048 queries, segmented views handled). Our own route (A5) and its switches
`OMNIXPU_QWEN21_CUTE` / `OMNIXPU_QWEN21_CUTE_MIN_KV` were removed. 2048², INT8: 67.9 s with DynamicVRAM, against 67.8 s
with our route on 0.1.0-b1 and 72.3 s on Intel's `0.2.0-b3`.

## Open, and not faster

- **Not faster than Intel's `0.2.0-b3`** (DynamicVRAM on both sides): Krea-2 bf16 with a new prompt (12.2 vs. 11.9 s),
  Qwen-Image 2.1 bf16 with the model loaded (16.3 vs. 15.3 s), Qwen-Image 2.1 with Viggle Turbo (5.9 vs. 5.3 s). The
  ranges of the runs overlap in all three.
- **FLUX 3 Klein's sampling time jumps between 4 and 9 s**, also on a fresh server running nothing else. Not explained.
- **ACE is mostly token generation.** A first run of 186.8 s for 60 s of audio: score (937 tokens) 56 s, music tokens
  (1,492) 89 s, both about 16.7 tokens/s; diffusion 10 s; VAE 6 s. The template says about 30 s per 60 s of audio on
  CUDA. Not worked on yet.
- **Another GPU process on the same card can take ComfyUI down.** When a second Level Zero process allocates nearly all
  VRAM without counting ComfyUI's share and copies between host and device, ComfyUI's jobs time out, the driver resets
  the GPU, and both processes get `UR_RESULT_ERROR_DEVICE_LOST` (reproduced 9 of 9 times; allocation, compute or long
  kernels alone do not trigger it). ComfyUI's worker thread then dies while the HTTP server keeps accepting jobs. Keep
  the two processes' VRAM together under 32 GB. Reported as
  [intel/llm-scaler#811](https://github.com/intel/llm-scaler/issues/811).

# Part 2: carried over from 0.1.0-b1

Measured on ComfyUI 0.39 / torch 2.13 against Intel's `0.2.0-b1` image. Section numbers carry an A so that part 1 can
refer to them.

### A1. Compatibility fixes for ComfyUI 0.39

All three had a startup log that reported every hook as applied.

| What upstream changed | Effect on XPU | Fix |
|---|---|---|
| New `model_management.supports_int8_compute()` returns `False` for Intel XPU | Every INT8 linear layer is flagged "full precision": weights are de-quantised to bf16 on each call. H3 sampling went from 6.2 to 7.3 s/step, with no error | `ComfyUI-OmniXPU/fixes/xpu_int8_compute.py` |
| comfy-kitchen's `int8_linear` gained four parameters that the dispatcher always passes | `TypeError` in the XPU backend the first time an INT8 layer runs | XPU backend wrapper accepts and applies them |
| `pin_memory()` gained an `evict_active` parameter | Qwen-Image 2.1 crashes on its first step (its KV cache is the only caller; H3 and Krea-2 never reach it) | `ComfyUI-OmniXPU/fixes/xpu_pinned_memory.py` |

Also part of the port: building `omni_xpu_kernel` for torch 2.13 / Python 3.13 (compiler and
oneDNN moved to the 2026.0 generation, parallel build, torch-minor whitelist), re-applying
Intel's XPU backend onto comfy-kitchen 0.2.37, and widening the node's torch version checks.

### A2. Pinned host memory (any Intel GPU, any model)

ComfyUI sets up pinned memory only when `is_nvidia() or is_amd()`, and pins through CUDA's
host-register call. On XPU every model load and unload is a pageable copy. Measured on this
machine: host→device 1.87 GB/s pageable vs. 26.75 GB/s pinned; device→host 2.14 vs. 9.56 GB/s.

`ComfyUI-OmniXPU/fixes/xpu_pinned_memory.py` sets the same budget ComfyUI uses elsewhere, pins by copy-and-swap
(torch-xpu has no register API), and makes whole-model unloads land in pinned memory.

- H3, every new prompt (text encoder in, text encoder out, main model back in): **81 – 83 s → 69 – 74 s**.
- Same-seed reruns are unchanged (nothing is swapped).
- Under rotation of all four models on a 96 GB host the benefit is mixed: some switches get 22 – 24 s
  faster, one gets 14 – 21 s slower. Our reading is host-memory pressure (pinned copies plus page
  cache exceed RAM and a model is re-read from disk), inferred from two sequences, not directly sampled.

Intel's image has no pinned memory in either of its start modes.

### A3. INT8 fast path for inputs that are not 2-D (Krea-2, Qwen-Image 2.1, Music 3)

The kernel's fused "rotate + quantise + GEMM" path only admitted 2-D inputs. H3 passes `(M, K)`;
every other model passes `(B, N, K)` and silently took the generic path (materialise bf16 →
rotate → quantise → GEMM). The XPU backend now flattens contiguous inputs to `(rows, K)` first.

| Full run, INT8 weights | Before | After |
|---|---|---|
| Qwen-Image 2.1, 25 steps, 1280×720 | 11.6 s | 10.3 s |
| Krea-2 Turbo, 1024² | 7.4 s | 6.9 s |
| Music 3 | 66.8 s | 61.8 s |

Qwen-Image 2.1 stays pixel-identical between reruns of the same seed.

### A4. Music 3

| Change | Switch | Full run | Output |
|---|---|---|---|
| Batch the equal-length windows of each step (a 2-minute song is 30 overlapping windows per step, evaluated one by one upstream) | `OMNIXPU_MUSIC3_BATCH` | 87.7 → 83.5 s | correlation 1.0000 |
| Partial RoPE on dense copies. Element-wise ops on strided XPU tensors run at ~80 GB/s, dense ones at ~450 GB/s | `OMNIXPU_MUSIC3_ROPE` | fp16 83.5 → 79.0 s; INT8 61.8 → 58.2 s | sample-identical |
| GLU gate folded into the INT8 down-projection: SiLU × mul + rotation + quantisation in one pass, straight to int8 (needs kernel phase 9) | `OMNIXPU_MUSIC3_GLU` | INT8 58.2 → 53.2 s | correlation 0.99998 |

Altogether: 88.4 s before the upgrade → 79.0 s (fp16) → 53.2 s (INT8 DiT).

### A5. Qwen-Image 2.1: large attention on the CUTE kernel

Qwen-Image 2.1's attention has more keys than queries (prefix + image rows), which the adapter
did not route to the CUTLASS kernel. Measured per call, the kernel loses on small shapes and wins
on large ones (q 3600 / kv 3650: ×0.93; + 3 reference images: ×1.09; + 10 images: ×1.36;
2048² text-to-image: ×1.43), so it is admitted only from `kv_len ≥ 7168`
(`OMNIXPU_QWEN21_CUTE_MIN_KV`). 2048², INT8, 25 steps: **76.7 → 67.8 s**; 1280×720 is unchanged
and pixel-identical. Multi-reference full runs were not measured, only the per-call numbers.

### A6. Native kernels for H3 (September work, carried over and re-verified)

Per-layer microbenchmarks at real shapes; the sum of the per-block microbenchmark (140.3 ms)
matches the profiled layer time (141.6 ms).

| Kernel | What changed | Microbench | Numerics |
|---|---|---|---|
| Fused ConvRot + INT8 quantise, v2 | Intel's kernel was slow because the first Hadamard stage ran 64 scalar butterflies. Rewritten as 4 vector ops on a 2-D view; one row per 16 threads; rotated values stay in registers for the second pass | K=14336: 4.13 → 1.43 ms (490 GB/s) | scale identical; 1–3 int8 values per 10⁸ differ by 1 LSB |
| Attention: lazy rescale | Skip the 128 multiplies of the output accumulator when no row maximum in the subgroup changed | 71.7 → 70.4 ms | bit-identical |
| RMSNorm with AdaLN modulation folded in | scale/shift applied in the normalisation pass | 2.03 → 0.67 ms | 1 LSB |
| RoPE subgroup kernel | 16-lane subgroup per row, no shared local memory, no barrier | 2.75 → 1.90 ms (492 GB/s) | max 1 LSB |
| "Producer" fusions: SiLU×mul → int8, and (residual +) norm + modulation → int8 | The op in front of each INT8 GEMM writes int8 directly instead of bf16 that is re-read and quantised | 4.03 → 2.20 ms; 2.23 → 1.18 ms | bit-identical / ~1500 per 10⁸ at 1 LSB |
| H3 video-VAE attention tile | KV tile 64 + 3 pipeline stages, for this route only | 0.346 → 0.292 ms | 40.9 dB |
| Adapter: norm on VAE q/k views | 7560 calls per video no longer fall back to torch | 0.33 → 0.21 ms | |

On a full 480p run these took the same-seed time from 58.0 to 56.3 – 56.6 s. Two of them (the block
fusion and the AdaLN fusion) are **off by default** in this repo; see the next section.

### A7. Reproducibility: same seed, same video

With everything enabled, the same H3 seed produced visibly different videos from run to run
(30.8 – 37.7 dB between runs). We ran each configuration six times and compared latents bit by bit:

| Configuration | Distinct latents | Relative latent difference | Video |
|---|---|---|---|
| Upstream only (all of our code and the XPU backend off) | 4 in 4 runs | 5e-6 or 5e-2 | 2 runs differ (36.4 dB) |
| XPU backend on, both H3 fusions off | 3 in 6 runs | ~1e-6 | **6 of 6 identical** |
| Everything on | 4 in 6 runs | 4e-2 … 1.2e-1 | 4 runs differ |

The source is upstream: a ~1e-6 perturbation that appears whenever the model has been reloaded
and lands on one of a few fixed results. It is there with all of our code disabled. Our two H3
in-layer fusions amplify it to 4 – 12%; without them it stays at 1e-6 and the frames are identical.
Decoding is deterministic; the fork happens in sampling.

So `OMNIXPU_BLOCK_FUSED` and `OMNIXPU_ADALN_FUSED` default to `0`. Cost: under 1 s per video
(55.7 – 56.0 s vs. 54.9 – 55.2 s). Qwen-Image 2.1 is pixel-identical between reruns either way.
Krea-2 is not, with or without our code. Where the upstream perturbation comes from is not known.

### What did not help (0.1.0-b1)

Recorded so that nobody has to repeat it. Two entries were overturned in 0.2.0-b1, as noted.

- **torch 2.14.1** (0.2.0-b1 moved to it anyway, for ComfyUI 0.49 and to match Intel's kernels and compiler
  generation; speed was the same, as below). A complete side-by-side environment was built (needs C++20, compiler 2026.1,
  oneDNN 2026.0.2). Steady-state times for all four models are the same as on 2.13. No model needs
  it. XPU graph capture (new in 2.14) gives 4 – 13× on workloads made of hundreds of tiny ops and
  1.0× on compute-bound ones; none of these four models has a stage where it pays.
- **FP8 weights.** The card has no FP8 matrix multiply. The native FP8 path runs at bf16 speed
  (130 vs. 129 TFLOPS); INT8 runs at 207 – 238. For speed on this card, use INT8.
- **A faster attention kernel.** The H3 attention kernel is at 82% of a sustained bf16 GEMM on the
  same silicon. Tile sizes, pipeline stages, keeping Q in registers, splitting the dependency
  chain, different subgroup layouts: all flat or slower. The card sits at its 230 W limit, so
  time = cycles ÷ clock, and the clock depends on how many bits toggle (random data 70.8 ms at
  1983 MHz; all-zero data 52.5 ms at 2633 MHz, same instruction count). Benchmarks that feed an
  attention kernel constant or low-entropy data overstate it by about 11%. Upstream `sycl-tla`
  main is slower than the pinned revision on this card (147 vs. 63 ms on its own example).
- **Sharing one activation quantisation across q/k/v.** 13% in a microbenchmark, but it needs
  tensor version counters and ComfyUI runs under `torch.inference_mode()`, where they do not exist.
  Reverted. Microbenchmarks of anything touching tensor metadata must run under `inference_mode`.
- **INT8 text encoder for Music 3**, **CUTE attention for Music 3** (sequences too short),
  **SwiGLU folded into the GEMM post-op** (slower), **Intel's `--enable-dynamic-vram` entrypoint**
  (the slowest way to start on XPU on 0.39: 90.6 s where a direct start takes 59 s; on 0.49 with comfy-aimdo 0.6.2 it
  is what makes model swaps fast, and it is the image default, part 1 section 5).
