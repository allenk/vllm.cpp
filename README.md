<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/logo-light.png">
    <img alt="vllm.cpp" src="assets/logo-dark.png" width="420">
  </picture>
</p>

<p align="center">
  <b>Same tokens as vLLM. Same throughput. 140x less to install.</b><br>
  <sub>Continuous batching, paged KV, 47 registered architectures, CUDA / CPU / Metal / Vulkan. No Python anywhere.</sub>
</p>

<p align="center">
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/License-Apache_2.0-blue"></a>
  <a href="docs/BENCHMARKS.md"><img alt="vs vLLM" src="https://img.shields.io/badge/Qwen3.6--27B_vs_vLLM-token--exact_%2B_same_throughput-3ec8e0"></a>
  <a href="#project-status"><img alt="Architectures" src="https://img.shields.io/badge/architectures-25%2B_gated-7ee787"></a>
  <a href="#performance"><img alt="Binary size" src="https://img.shields.io/badge/one_binary-66_MiB,_no_Python-6e7681"></a>
  <a href="https://github.com/mudler/LocalAI"><img alt="LocalAI" src="https://img.shields.io/badge/LocalAI-Run_Locally-orange"></a>
</p>

**Brought to you by the [LocalAI](https://github.com/mudler/LocalAI) team**, the folks behind LocalAI, the open-source AI engine that runs any model (LLMs, vision, voice, image, video) on any hardware, no GPU required.

> **Independent and unofficial.** vllm.cpp is a community port. It is not affiliated with, endorsed
> by, or sponsored by the vLLM project, the PyTorch Foundation, or the Linux Foundation. "vLLM" is
> used here only to name the upstream project this port mirrors and is measured against. See
> [Trademarks](#trademarks).

> **Why this exists:** [MANIFESTO.md](MANIFESTO.md).

> ⚠️ **Under heavy development.** This project moves fast right now: internals, CLI flags, and
> server behavior can change between commits, so expect breakage if you track `main`.
> The one thing we keep disciplined is the **C ABI** in [`include/vllm.h`](include/vllm.h):
> it is versioned (`VLLM_ABI_VERSION`, checkable at runtime with `vllm_abi_version()`), grows by
> appending fields whose zero value keeps existing behavior byte-identical, and only bumps on an
> incompatible change. If you embed us, embed through that header.

## This fork

This repository is **[allenk/vllm.cpp](https://github.com/allenk/vllm.cpp)**, a fork of
[mudler/vllm.cpp](https://github.com/mudler/vllm.cpp). Everything above and most of what
follows is upstream's. This section says which parts are not, so the two are not read as
one, and so nothing here is claimed that upstream already does.

Procedure and version identity: [FORK.md](FORK.md). Artifacts:
[releases](https://github.com/allenk/vllm.cpp/releases).

**One release lane upstream does not have.** Comparing the release workflow's jobs against
upstream's `main`, this fork adds exactly one: **`windows-x86_64-msvc-cuda`**, built for
eight SM targets (80, 86, 87, 89, 90a, 110, 120a, 121a). `sm_100a` and `sm_103a` are
excluded because CCCL's tcgen05 PTX headers expand to an empty asm operand under `cl.exe`
and `/Zc:preprocessor` does not fix it (measured, not assumed). Upstream's own tree already
carries the Windows CPU and Vulkan lanes.

**Flint on CUDA in `0.0.4-vk.3`.** RecursiveSI's Flint (`FlintForCausalLM`, a 40B MoE with about
2.5B parameters active per token) serves on CUDA from its official NVFP4 GGUF,
`RecursiveSI/flint-nvfp4-gguf` (`flint-nvfp4.gguf`). Upstream's Flint runs on CPU and Tenstorrent
and refuses every other device by name (upstream `main` of 2026-11-30). Here the NVFP4 weights stay
packed (W4A16 Marlin) on the paged engine, so requests are batched, and decode replays a CUDA graph.
The kernels around the GEMMs follow vLLM's Flint numerics: q/k RMSNorm with the RoPE in f32, the
learned per-head attention sink inside FlashAttention-2, the sigmoid top-6 router, and the fused
add + RMSNorm. The shared expert runs on a second CUDA stream beside the routed experts, as vLLM does.

On one RTX PRO 6000 Blackwell (sm_120), against vLLM nightly on the same file, teacher-forced over
3,724 tokens, the mean NLL is 2.628 for both. Greedy 24-token chains are not token-exact: 3 of 8
prompts match vLLM, while vLLM matches llama.cpp on 5 of 8, because the router picks 6 of 256
experts and meets many near-ties. Speed, measured 2026-10-28 in one window with a native Windows
build of the branch merged into this release, against vLLM nightly in WSL2:

```
                          vllm.cpp (Windows)   vLLM nightly (WSL2)
decode c=1                252 to 276           251 to 256 tok/s
decode c=16, aggregate    2,019 to 2,077       2,044
```

To serve it: `vllm-server --model flint-nvfp4.gguf --device cuda --tool-call-parser glm47
--reasoning-parser think_auto`. The chat template, the stop tokens and the sampling defaults are read
from the GGUF. `tool_choice` set to `required` or to a named function is constrained to one valid
GLM-format call. Only the NVFP4 file has run on CUDA, not the K-quant files, and no GPU other than
sm_120 has run it. Every layer keeps a full-length KV cache, the sliding-window layers included, where
vLLM gives those layers their own smaller group, so a long context takes more memory here.

**Qwen3.6-35B-A3B-FP8 in `0.0.4-vk.2`.** Qwen's own FP8 release of Qwen3.6-35B-A3B
(`Qwen/Qwen3.6-35B-A3B-FP8`, 128x128 block-FP8 weights) loads and serves on CUDA. `0.0.4-vk.1`
refused it at load, as upstream does: the MoE loader read only per-tensor FP8 scales, and this
checkpoint carries `.weight_scale_inv` block grids instead.

On sm_89 and newer, the routed experts run the way vLLM 0.28.0 runs them: each activation row is
quantized to FP8 in groups of 128, and multiplied in e4m3 tensor-core MMAs (W8A8). Two cases use a
W8A16 kernel (FP8 weights, bf16 activations) instead:
- decode-sized steps, of up to 64 token-expert pairs;
- GPUs below sm_89, where vLLM serves FP8 the same way (Marlin).

`VT_MOE_FP8_BLOCK_W8A8=0` keeps every step on W8A16, as in the first `0.0.4-vk.2` candidate. The
W8A16 kernels are compiled for every SM target of the CUDA archives, the W8A8 kernel for sm_89 and
newer; only sm_120a has run them. The decode kernels are captured in the decode CUDA graph. The
experts' host copies are released once they are on the device, and the server's private working set
after loading is 3.2 GiB.

Against vLLM 0.28.0 on one RTX PRO 6000 Blackwell (350 W power cap), in one session, one server at a
time, two interleaved rounds each: the Windows zip from the CI dry run before the tag (MSVC with CUDA
13.2; the one commit in between changes only code for GPUs older than sm_89), a Linux server built
from this release's source (GCC with CUDA 13.4, in WSL2), and vLLM in WSL2. 887-token prompt, greedy,
512 tokens. Three fixed prompts give the same tokens as vLLM on both (12/12, 12/12, 10/10). Run back
to back, that CI-built Windows server and a local build of the same source measured within 2% of
each other on every row below, with the same tokens on the fixed prompts.

```
                          Windows (MSVC)   Linux (GCC, WSL2)   vLLM 0.28.0 (WSL2)
decode c=1                230.0 / 236.5    225.9 / 223.7       206.9 / 222.5 tok/s
decode c=4, aggregate     596.7 / 608.8    586.9 / 587.0       543.5 / 572.7
time to first token c=1   62 / 60 ms       76 / 65 ms          123 / 85 ms
```

vLLM moved more between its two rounds than either build, so compare within a round. Decode is level
with or ahead of vLLM, and the first token comes sooner.

**Prefix caching on Qwen3.5 and Qwen3.6.** `--enable-prefix-caching` now works on these hybrid
models, in the mode vLLM 0.28.0 uses for them ("align"): the attention block is raised until one
block holds one recurrent-state page (1,056 tokens on Qwen3.6-35B-A3B, 544 on Qwen3.5-2B), the
linear-attention (GDN) state is kept at every block boundary, and a request whose prompt starts with
cached blocks resumes from the state of the last one. A request that hits the cache produces the
same greedy tokens as the same request on a miss, and the same text as with caching off, on
Qwen3.5-2B and on Qwen3.6-35B-A3B-FP8. Before this release, forcing caching on resumed the GDN
layers from another request's state; on Qwen3.5-2B a request that hit the cache continued the
English source instead of translating it.

vLLM turns prefix caching on by default for these models; here it stays off until asked for, and
prefix caching together with speculative decoding (MTP or DFlash) is refused at load, which vLLM
0.28.0 serves. A `0.0.4-vk.1` server started with both now stops at load with a message naming
the two flags; in `0.0.4-vk.1` a request served from the cache dropped its DFlash draft and its
GDN layers resumed from another request's state. Each block carries its own
GDN state rows, where vLLM shares one page between an attention layer and three GDN layers: about
86 MB per block on the 35B, so an 8 GiB pool (`--kv-cache-memory 8589934592`) holds 99 blocks of
1,056 tokens.

Two translation-shaped workloads, Qwen3.6-35B-A3B-FP8, the same session as the table above: 480
requests, a short source segment each, 36 output tokens, temperature 0.2, 8 concurrent clients. In the
first, every request shares a system prompt of about 1,100 tokens, which fills one 1,056-token cache
block. In the second, the system prompt is about 860 tokens, too short to fill a block, so every
request computes its whole prompt; this happens on both engines.

```
                                     Windows       Linux         vLLM 0.28.0
system prompt shared (cache hits)    29.8 / 29.4   30.3 / 30.0   30.8 / 28.1 s
  prompt tokens from cache           90.1%         90.1%         90.1%
system prompt too short (no hits)    44.2 / 44.1   47.2 / 47.7   47.3 / 47.5 s
```

On the first workload the three are within about 7% of each other, and which one is fastest changes
between rounds. On the second, the Windows build is about 7% faster than vLLM and the Linux build
level with it.

The first `0.0.4-vk.2` candidate took about 1.6 times as long as vLLM on the first workload. A
profile put most of that in the routed-expert GEMM of the steps that carry a prefill chunk. Three
changes in that path closed it, none of which changes an output:
- a pipelined 16-row tile;
- gate and up projections in one launch;
- the expert grouping computed in parallel.

On the second workload W8A8 is what makes the difference. With `VT_MOE_FP8_BLOCK_W8A8=0` (the W8A16
kernels), an earlier session on the same day measured 51.3 s on it against vLLM's 46.15 s.

**Sampled decoding.** The random draw for each sampled token was keyed by the request's row in the
batch and did not change from one step to the next, so at temperature 1.0 a request could fall into
a loop of one repeated token, and two requests without a seed drew the same text from the same row.
Draws are now keyed by the request's seed and its position. Sampled output therefore differs from
`0.0.4-vk.1` for the same seed, by design; greedy output is unchanged. A batch of sampled requests
is also sampled on the device without a host round trip per step: 6.08 to 5.43 ms per token on the
35B at one request.

Rows whose requests all set a top-k of at most 64 are now sampled by one operation. It reads the logits
once across the GPU, finishes on each row's top-k candidates, and draws the same token as the separate
top-k/top-p, softmax and sampling kernels. On the 35B at temperature 0.2, top-k 20 and top-p 0.95, it
takes 0.04 ms per decode step, against 1.2 ms before. `VT_FUSED_TOPK_SAMPLE=0` keeps the separate
kernels. When a decode step with up to 64 rows has its shared expert on the block-FP8 path, the shared
expert now runs on a second CUDA stream beside the routed experts, as vLLM does.

**`/metrics` counts the prompt the way vLLM 0.28.0 does.** `vllm:prompt_tokens_cached` was always
0, and `vllm:iteration_tokens_total` counted cached prompt tokens as computed; both now come from
the split the scheduler records when it admits a request. Under async scheduling the prefix-cache
lookups published on a step without request outputs were dropped, about 430 requests' worth on one
book translation; they are now reported. Two families vLLM always registers are added,
`vllm:prompt_tokens_by_source` and `vllm:request_prefill_kv_computed_tokens`. On 96 requests of
the workload above, `prefix_cache_queries` equals `prompt_tokens` and `prefix_cache_hits` equals
`prompt_tokens_cached`.

**Smaller Windows archives.** The zips are deflated. The CUDA archive's server is 486.8 MiB of
kernel images for eight SM targets, which compress to about 124 MiB, so the archive is in the size
class of the Linux CUDA tarball instead of 507 MiB. The links in the release notes now point at the
downloads; in `v0.0.4-vk.1` they returned 404 until the notes were corrected by hand.

**`VLLM_CPP_FA2_HEAD_DIMS`** builds FlashAttention-2 for a subset of head dims, since FA-2 is the
largest part of a CUDA binary. `-DVLLM_CPP_FA2_HEAD_DIMS=256` (the Qwen3.5 / 3.6 / 3.8 family)
takes a sm_120a `vllm-server` from 93.7 to 59.1 MB with the same greedy tokens on Qwen3.5-2B; a
model whose head dim was left out takes the attention path of a build without FA-2. The release
archives build all four (64, 128, 192, 256).

**Windows CUDA in `0.0.4-vk.1`.** Three Windows-only defects are fixed in this release. Each was
found by running a Windows build and the Linux build of the same commit on one GPU (RTX PRO 6000
Blackwell, sm_120a) and comparing what ran:

- **The archive now contains FlashAttention-2 and the CUTLASS GEMMs.** The `v0.0.3-vk.1` Windows
  CUDA archive was configured without CUTLASS headers, so it compiled neither, while its configure
  log still listed both as enabled (`CUDA FA2 compiled-arch manifest: []`). Decode attention ran on
  the fallback paged-attention kernel, NVFP4 linears took a slow path, and 128x128 block-FP8
  checkpoints were refused at load. The lane now fetches CUTLASS 4.5.0, as the Linux lanes do, and
  fails when the FA2 manifest lacks sm_80, sm_86, sm_89 or sm_120a. It builds with CUDA 13.2:
  CUTLASS 4.5.0's CuTe does not compile as C++20 under `cl.exe` with nvcc 13.3 or newer, and
  configure now refuses that combination instead of failing an hour into the build.
- **TMA descriptors were misaligned under MSVC.** `cl.exe` reports `__cplusplus` as `199711L`
  unless `/Zc:__cplusplus` is given, and `cuda.h` then leaves `alignas(128)` off `CUtensorMap`, so
  every CUTLASS kernel that reads a TMA descriptor from its parameters faulted on Windows;
  Qwen3.8-27B FP8 failed on its first request. Those translation units now take the flag and launch
  through an entry point that receives the parameters as bytes, because CUTLASS's by-value kernel
  parameter does not compile under MSVC once the alignment is kept (C2719). In the sm_120a build all
  44 kernels that read a TMA descriptor have the descriptor offsets of the Linux build. The sm_90 and
  sm_100 build-verify units take the same path: they compile under MSVC and GCC with identical
  descriptor offsets, and no sm_90 or sm_100 board has run them.
- **Checkpoint pages are released after loading.** The safetensors loader returned consumed mmap
  pages to the OS with `madvise` on Linux and did nothing on Windows; it now calls `VirtualUnlock`.
  Working set after loading Qwen3.6-35B-A3B NVFP4: 21.75 GiB before, 3.55 GiB after.

Measured with local builds of the same source and configuration as the archive (the archive itself
is built on GitHub's Windows runner, which has no GPU). CUDA 13.2, 350 W power cap, decode tok/s,
887-token prompt, greedy:

```
                                       Windows (MSVC)   Linux (GCC, WSL2)
Qwen3.6-35B-A3B NVFP4      c=1         171.7            171.3          same session
Qwen3.8-27B FP8            c=1 / c=4   35.7 / 103.6     37.6 / 108.2

Windows, built without CUTLASS (the v0.0.3-vk.1 configuration):
Qwen3.6-35B-A3B NVFP4      c=1         124
Qwen3.8-27B NVFP4          c=1         5.4              (59.3 with CUTLASS)
Qwen3.8-27B FP8                        refused at load
```

The dense 27B model runs at the power cap, where single runs vary by about 4%. A 2,295-paragraph
book translation (3,375 requests at concurrency 8) with Qwen3.8-27B FP8 on the Windows build
finished with no failed request.

**The Windows archives start on a host without OpenSSL.** Every `v0.0.3-vk.1` Windows archive
(CPU, Vulkan and CUDA) imported `libssl-3-x64.dll` and `libcrypto-3-x64.dll` without carrying
them, so `vllm-server.exe` stopped with `STATUS_DLL_NOT_FOUND` (0xC0000135) unless an OpenSSL
happened to be on `PATH`. GitHub's Windows runner has one installed, with its `bin` on `PATH`, so
the build linked it and every check on the runner passed. The `0.0.4-vk.1` Windows archives are
built without the Hugging Face download: `--model` takes a local checkpoint directory, and
`--model org/repo` is refused with a message naming the build options. Packaging now refuses a
Windows archive that imports any DLL other than a Windows component or the backend's host runtime
(cuBLAS for CUDA). The Linux archives and the container images keep the download.

**Running a Windows archive.** Unzip it anywhere and run `bin\vllm-server.exe`. The CUDA archive
needs an NVIDIA driver that supports CUDA 13 and the CUDA 13 cuBLAS DLLs (`cublasLt64_13.dll`),
which it does not carry: install the CUDA Toolkit 13.x and put its `bin\x64` folder on `PATH`. The
Vulkan archive uses the Vulkan loader the GPU driver installs, and is started with
`--device auto`. Download the checkpoint first, for example
`hf download Qwen/Qwen3.5-2B --local-dir D:\models\Qwen3.5-2B`, then
`vllm-server.exe --model D:\models\Qwen3.5-2B --device cuda --port 8000`.

**GGUF on the Vulkan archives expands to bf16.** Vulkan has no quantized GEMM in this release, so
the loader expands every GGUF weight to bf16 at load, and a checkpoint needs its bf16 size in device
memory: about 1.9 times a Q8_0 file, 3.3 to 3.6 times a 4-bit one. The expansion keeps the file's
[N, K] order, the one Vulkan's decode GEMV reads, and Qwen3.5-2B Q8_0 decodes at about 200 tok/s on
an idle RTX PRO 6000. Earlier builds transposed the weights to [K, N], which sent every decode matmul
to the scalar kernel: about 4 tok/s for the same model. `VT_GGUF_EXPAND_NK=0` reproduces that load.

**Known issue since `0.0.4-vk.1`: some mixed-precision GGUF files fail on CPU and CUDA.** A file that
stores some tensors as F16 beside block-quantized ones, such as Unsloth's Qwen3.5-2B-UD-Q8_K_XL,
loads, and its first request then stops the engine with an error. Two checks fire. On CUDA an F16
token embedding stays F16, and the CUDA embedding kernel takes only f32, bf16 or block-quantized
tables. On CPU and CUDA, a Qwen3.5 linear-attention layer whose `attn_qkv` is block-quantized
while its `attn_gate` is F16 is refused.
`VT_GGUF_KEEP_QUANT=0` runs such a file by expanding every weight to bf16, which costs that memory.
The Vulkan archives expand GGUF weights anyway and run it.

**Block-FP8 activation quant, on every platform.** The quant in front of each 128x128 block-FP8
GEMM gave a whole 128-wide group to one thread; it now splits the group across 16 lanes, as
upstream's kernel does, and its output is bit-identical. A Qwen3.8-27B FP8 decode step runs 304
of these quants. Captured in one CUDA graph on the same GPU they took 4.57 ms before and 0.33 ms
after at one token (K=5120), and 16.11 ms and 0.35 ms at eight. The 27B FP8 decode numbers
above were measured before this change.

**An `sm_120a` AOT tree.** Upstream vendors six Triton AOT trees; this fork adds a seventh
for consumer Blackwell, and flips `AOT_AVAILABILITY["120a"]` from `False` to `True` to match
what is actually on disk.

**A Triton-CPU acceleration provider** ([`src/vt/triton_cpu/`](src/vt/triton_cpu/)):
upstream has no equivalent. It registers on `kCPU` above the built-in kernels, serves nine
ops, and declines back to them for anything it cannot take. Kernels arrive by `dlopen` from
`VLLM_CPP_TRITON_CPU_DIR`, so the binary carries the ability to load a kernel rather than a
kernel. What that means in practice, measured on the published `v0.0.3-vk.1` archives
(Qwen3-0.6B, 128-in/32-out, c=1, 16 threads, two interleaved passes):

```
Linux, hand-written GEMM + Triton paged_attn/rms_norm/rms_norm_resid/silu_and_mul
                                              28.32 - 29.37 out tok/s   <- best
Linux, all hand-written                       26.78 - 26.83
Linux, all eight Triton kernels               24.02 - 24.99   <- worse than hand-written
```

⚠️ Two things follow, and both are part of the result. **The mix wins; switching everything
to Triton loses**. `matmul_bt` is a net negative and the hand-written GEMM should stay.
And **the release archives contain no Triton kernels**, so this configuration is not
reachable from a downloaded archive today.

⚠️ **On Windows the provider is selected but never executes.** `VLLM_CPP_TRITON_CPU=1`
makes `VT_OP_PROVIDER_STATS` report `selected=triton-cpu` for seven ops, while the kernel
loader is compiled out under `_WIN32`, so every call forwards to the built-in kernels and
throughput is indistinguishable from the hand-written path.

**Vulkan.** This fork carries 23 changed files under `src/vt/vulkan/` (+28,542 / −5,264),
built around keeping NVIDIA fast paths behind a capability gate so portability is a design
constraint rather than a repair. ⚠️ Upstream has been active in the same directory (40
commits since 2026-08-01), and a file-by-file comparison against upstream's current work
has not been done yet, so this is a statement of size and direction, not a claim of being
ahead.

**Platforms.** Shipped: Windows x86_64 (CPU / Vulkan / CUDA), Linux x86_64 (glibc CPU /
Vulkan / CUDA, musl static CPU), Linux aarch64 (glibc CPU / CUDA, which is the Jetson
artifact, verified by running it on the board). macOS arm64 (Metal, Metal+MLX) shipped through
`0.0.4-vk.3` and is paused from the next release, because GitHub's hosted macOS runners stopped
picking up the build jobs.
⚠️ **In development, not shipped: Android**, covering Vulkan,
cooperative-matrix and ARM CPU. There is no Android artifact to download.

The three sections marked *"Added in this fork"* below are the engineering write-ups for
the above. A handful of smaller edits are not marked individually: the architecture count,
and per-cell `SUPERSEDED` annotations in the llama.cpp comparison table.

## News

- **2026-09** **Quantized Qwen completes smoke runs on Tenstorrent.** Qwen3.8-27B and
  Qwen3.5-0.8B Q4_K_M completed two prompts each on a Blackhole P150 with
  `VT_TT_KEEPQUANT_INT8DOT=1`. These runs establish completion only.
  See the [measurements and limits](docs/benchmarks/tt-keepquant-27b-decode.md).
- **2026-09** **C ABI 26 exposes more engine controls.** Applications can select the KV cache
  dtype, read speculative acceptance counters, and disable the model-level sliding window.
  See the [C API reference](docs/reference/c-api.md#recent-abi-additions) for defaults and limits.
- **2026-09** **EXL3 gains a native ROCm path.** Llama-3.2-1B-Instruct EXL3 generated on
  gfx1151 with zero CPU fallbacks. Discrete AMD validation and competitive performance remain
  unmeasured. See the [ROCm build guide](docs/BUILD.md#rocm-build-amd-gpus).
- **2026-08** **EXL3 checkpoints now generate on CPU and CUDA.** A stock
  Llama-3.2-1B-Instruct EXL3 checkpoint loads through the shared dense model path and emits text.
  The current CUDA path supports its 3-bit body and 6-bit output head. No speed claim is available.
- **2026-08** **GLM-5.3-Flash now generates on CPU from a 101.25 GiB GGUF.** The shipped
  `UD-Q2_K_XL` artifact emits coherent text while keeping IQ2_XS and IQ4_XS blocks compressed.
  Both formats also have CUDA keep-quant kernels, but this model's CUDA forward and every speed
  gate remain pending.
- **2026-08** **GLM-5.3 joins the model registry.** Its GGUF loader and first-token forward run
  through the shared expert-streaming path. The real 201.83 GiB artifact has not completed a load,
  and resumed sparse decoding still needs the indexer side cache, so no real-checkpoint token or
  speed claim is available.
- **2026-08** **Hybrid CPU/GPU expert placement reaches five architecture families.** Qwen3-MoE,
  Qwen3.5/3.6, Nemotron-H, DeepSeek-V2, and Kimi-Linear can run routed experts on the CPU while the
  rest of the model stays on the selected accelerator. The end-to-end token and speed gates are
  still pending.
- **2026-08** **IndexTTS 2.5 now uses its reference audio.** The clip conditions both the talker
  and S2Mel stages. Repeated runs with one clip are bit-identical, while different clips change
  the output. Voice-cloning parity with vLLM-Omni remains unmeasured.
- **2026-08** **FP8 KV cache storage reaches the server.** `--kv-cache-dtype fp8` stores K/V in
  1-byte E4M3 pages. A fixed memory budget holds twice as many blocks, but the throughput trade-off
  is not measured yet.
- **2026-08** **The server returns prompt log probabilities.** Both completion endpoints accept
  `prompt_logprobs`, including `-1` for the full vocabulary, and reject unsupported request shapes
  with `400`.
- **2026-08** **MiniMax-Music3 generates music through the public API.** Every pipeline stage is
  implemented and gated. The server exposes it through `POST /v1/audio/speech`; no reference speed
  number is available yet.
- **2026-08** **LTX-2.5 gains its video and audio pipeline surface.** Text-to-audio, retake,
  audio-to-video, keyframe interpolation, and one-stage and two-stage video recipes are wired and
  fixture-gated.
- **2026-08** **v0.0.2 ships eight server archives.** Download CPU, CUDA, Vulkan, Metal, and MLX
  builds from [GitHub Releases](https://github.com/mudler/vllm.cpp/releases/tag/v0.0.2).
- **2026-08** **MiniMax-H3 generates video with audio.** All tasks run through `POST /v1/videos`;
  use Q4_K_M.
- **2026-08** **MXFP4 holds parity with vLLM.** Qwen3-8B MXFP4 runs W4A16 Marlin by default,
  matches the vLLM oracle token for token, and decodes **45.45 vs 41.94 tok/s**.

vllm.cpp is a from-scratch C++20 inference engine chasing three things at once: be the
**smallest** thing you can deploy, be the **fastest** on the hardware you already own, and still
carry **every feature people actually want**. No Python and no PyTorch at inference time.

It gets there by taking the best of each engine rather than reimplementing one of them.
[vLLM](https://github.com/vllm-project/vllm)'s serving core (continuous batching, block-paged KV,
automatic prefix caching, speculative decoding). [SGLang](https://github.com/sgl-project/sglang)'s
scheduling ideas (RadixAttention, LPM cache-aware admission, jump-forward decoding).
[llama.cpp](https://github.com/ggml-org/llama.cpp)'s deployment story (one library behind a flat C
ABI, GGUF straight off the shelf, and compute directly on the quantized blocks). MLX's GEMM where it
wins on Apple Silicon. Safetensors and GGUF, CUDA and CPU and Metal and Vulkan, from one source tree.

## Project status

vllm.cpp is under heavy development. The README carries the stable public
overview; [Features](docs/FEATURES.md) lists shipped surfaces and
[Benchmarks](docs/BENCHMARKS.md) indexes published measurements. Contributors
derive detailed lifecycle state and history from Git, row specs, and matrices.

Completed architecture gates compare **token output against vLLM** on the same workload. Rows that
have only a fixture or a blocked gate say so. Speed claims use the reference engine's production
configuration.

![vllm.cpp vs vLLM on Qwen3.6-27B: identical output at every concurrency](benchmarks/media/concurrency_race.gif)

> The same model, the same prompts, side by side: **token-for-token identical output**, finishing a
> hair ahead. That margin is inside our noise band at five of the six concurrencies
> ([full clip](benchmarks/media/concurrency_race.mp4)).

Where that stands today:

- **Small.** **66 MiB** of binary against a **9.1 GiB** vLLM install, both measured on the same GB10:
  about **140x less to deploy**, serving the same model in **24.88 GiB of peak host memory against
  vLLM's 28.18**. No interpreter in the process, and 0 bytes of bundled CUDA userspace.
- **Fast.** On Qwen3.6-27B we **match vLLM's throughput** against its graphed production config,
  ahead at all six concurrencies but only c1 outside our noise band. Also **1.18x llama.cpp's
  prefill** on the same GGUF file (denominator SUPERSEDED, see below), and **ahead of MLX-LM on
  prefill** on Apple Silicon. Most other architectures are speed-pending, and say so.
- **Everything.** 47 registered architectures, 38 tool-parser families, structured output including
  GBNF, three speculative decoders, image, video, and audio input, music generation, external KV
  offload, Prometheus metrics, and the SGLang knobs, all in a library you can `dlopen`. Multimodal
  input runs on the single-sequence drivers. No multimodal request is served over HTTP yet
  ([#2300](https://github.com/mudler/vllm.cpp/issues/2300)).

## Performance

Qwen3.6-27B (NVFP4) on NVIDIA GB10, greedy, closed loop, against the vLLM oracle in its
**production graphed config** (not `--enforce-eager`). Output is token-for-token identical at every
point on this curve:

| Concurrency | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| **vllm.cpp** (tok/s) | **86.05** | **159.68** | **292.34** | **508.77** | **801.76** | **1095.01** |
| vLLM (tok/s) | 82.32 | 158.03 | 290.31 | 505.46 | 789.16 | 1076.25 |
| **Ratio** | **1.045x** | **1.011x** | **1.007x** | **1.007x** | **1.016x** | **1.017x** |

We are ahead at all six, but only c1 at 4.5% is clearly outside our 0.5% run-to-run noise band, so
treat c2 through c32 as ties. The tokens are identical either way, and the install is 66 MiB against
9.1 GiB.

Cold start to first `/health`: **53 s vs vLLM's 780 s (14.7x)**, medians of three, and
deliberately NOT like-for-like -- we answer `/health` on process liveness, so the first
request then pays 91.6 s of real first-inference cost that vLLM front-loads
([measurement details](docs/benchmarks/vllm-online-serving.md)).

Peak host memory is a clean win at **24.88 GiB vs vLLM's 28.18 GiB**, with no Python stack behind it:

![What you install: a 9.1 GiB venv, or one 66 MiB binary](benchmarks/media/footprint.png)

And we hold every other engine to the same treatment: same model, same workload, same box.


### vs llama.cpp, on CPU, from the same GGUF file

| | vllm.cpp | llama.cpp | ratio | |
|---|--:|--:|--:|---|
| prefill | **223.8 tok/s** | 177.3 | **1.18x** | denominator SUPERSEDED |
| decode | 24.7 tok/s | 25.4 | 0.97x (tie) | denominator SUPERSEDED |
| peak memory | 2.83 GiB | 2.80 GiB | 1.01x | denominator SUPERSEDED |

> **SUPERSEDED**, per cell and not only in the note further down this page: the
> llama.cpp column was built from `237ad9b96`, our own local-only fork 65
> performance commits deep. The pin is now stock `b10451`, so each figure is owed
> a re-take that can move it either way
> ([#1003](https://github.com/mudler/vllm.cpp/issues/1003),
> [source table](docs/benchmarks/llama-cpp-cpu.md)). The **byte-identical** claim
> below is unaffected -- it is an equality against that build's tokens, not a
> ratio against its speed.

Decode lands inside llama.cpp's own spread, and the memory gap is 30 MiB. Tokens are
**byte-identical to llama.cpp's greedy decode**.

#### Concurrent serving on CPU, and what it cost to get there

> *Added in this fork ([allenk/vllm.cpp](https://github.com/allenk/vllm.cpp)). Upstream: [mudler/vllm.cpp](https://github.com/mudler/vllm.cpp).*

That axis used to read "unmeasured" here. It is measured now, on three CPUs, and it does not
flatter us.

The quantised CPU path computes one output row per pass over the weights, so concurrent requests
share nothing and throughput goes flat from about four of them. The **q8_0 repack tier** interleaves
four output rows so a single fetched weight element feeds sixteen multiply-accumulates instead of
one. Same file, same binary, one switch (`VT_CPU_QUANT_REPACK`), 128-in/128-out, interleaved legs
behind a discarded warmup:

| concurrency | 1 | 4 | 8 | 16 | 32 | **scaling** |
|---|--:|--:|--:|--:|--:|--:|
| repack **off** | 13.9 | 23.8 | 24.8 | 25.1 | 25.1 | **1.84x** |
| repack **on** | 16.6 | 39.5 | 53.2 | 61.2 | 64.3 | **3.88x** |

On a Snapdragon 8 Gen 3 the same switch reads **1.18x → 1.72x**. With the tier off, x86, the phone
and a Jetson Orin all converge on ~1.1–1.2x, which is the clearest statement available that the
figure describes the kernel and not the silicon.

**llama.cpp is still ahead on this axis**, and by how much is now located rather than guessed:

| | llama.cpp / vllm.cpp |
|---|--:|
| decode, c=1 | 1.17x |
| decode, c=8 | 1.38x |
| **prefill (TTFT)** | **2.76x** |
| concurrency scaling | 1.51x |

Decode is close; **prefill is where the deficit lives**. Four candidate causes have been priced and
all four are small. A larger tile (1.00x; llama.cpp's `tinyBLAS_Q0_AVX` caps at the same 4x4),
AVX-VNNI (1.025x, implemented and instruction-verified), parallelising the serial activation prep
(≤1.09x, from an Amdahl fit over a thread sweep), and deferring the in-loop reduction (1.22x). Their
product is ~1.36x against a per-thread gap of 3.27x, and both kernels reach the same 8 MACs per
instruction, so the remainder is **open and deliberately unattributed**
([open gaps](docs/benchmarks/open-gaps.md)).

Two more things the same work established. Our thread scaling is the *better* of the two (6.99x
against 5.59x from 1 to 16 threads), so reading only the many-thread cell **understates** the kernel
gap rather than overstating it. And on an Arm chip with `dotprod` but no `i8mm`, our tier is gated
off entirely while upstream ggml serves that chip through a second arm we have not ported, so
everything measured there is repacked-against-not-repacked.

Method, per-platform tables, and the engagement checks that are not throughput:
[docs/benchmarks/cpu-q8-0-repack.md](docs/benchmarks/cpu-q8-0-repack.md).

> **Every llama.cpp denominator here is SUPERSEDED**: they came from `237ad9b96`, our own local-only
> fork, 65 performance commits deep. The pin is now stock `b10451` and each figure is owed a re-take
> that can move it either way ([#1003](https://github.com/mudler/vllm.cpp/issues/1003)).

### vs MLX-LM, on Apple M4, warm b=1

| | vllm.cpp | MLX-LM | ratio |
|---|--:|--:|--:|
| prefill TTFT | **524.5 ms** | 532.6 ms | **1.5% ahead** |
| decode | 27.23 tok/s | 27.85 | 97.8% |
| warm total | 24.37 tok/s | 24.96 | **97.6%** |

That 2.4% is a real gap, not run-to-run noise: across 6 interleaved runs our spread was 0.12% and
MLX-LM's 0.34%. All of it sits in decode, 0.81 ms per token, and we know where it goes. Prefill is
ahead.

Under the hood on Metal: our GEMM runs at **97% of MLX's own** (3.91 TFLOP/s mma issue rate), the
decode GEMV streams weights at **83% of the part's memory-bandwidth peak**, and moving prefill
attention onto the matrix units was worth **4.3x**. Indicative rather than binding: two models
(OPT-125m, Qwen3-0.6B), 18 of 75 ops native, and the 97.6% needs the optional MLX GEMM provider
shape-gated to prefill (95.9% on the default build).

### Speculative decoding

MTP is **token-identical to vLLM's MTP and about 4% faster** at c1 on Qwen3.6-27B-NVFP4, on both gate
models end to end. Block-diffusion DFlash runs **2.9x over spec-off** and lands at vLLM's own
DFlash (1.003x); its successor DFlash2 is the one still **behind, at 0.8017x**, on an open bf16
acceptance floor. Every speculator's current position is in
[the speculative-decoding measurements](docs/benchmarks/speculative-decoding.md).

Full per-axis grids, memory tables, the nine residual axes, and exact reproduction recipes:
[docs/BENCHMARKS.md](docs/BENCHMARKS.md). The two figures above are rendered from these measured
numbers by [`benchmarks/demo/`](benchmarks/demo/), which reads its values from a committed spec, so
every figure traces back to the run that produced it.

> **Pre-release, under heavy development.** Correctness is gated token-for-token against a pinned
> vLLM oracle across 27 gated architectures. Speed is proven on one GPU (GB10, sm_121a) plus a CPU
> path that matches or beats llama.cpp single-stream on GGUF, against a SUPERSEDED fork denominator
> (#1003). On the CONCURRENT CPU axis, measured on three CPUs against a freshly built llama.cpp, we
> are behind: 1.17-1.38x on decode and 2.76x on prefill, with the prefill remainder open.
> The current public overview is kept in [Project status](#project-status).

## Quickstart

Start at **[docs/QUICKSTART.md](docs/QUICKSTART.md)**. It runs one model from one command, with
no build and no checkpoint of your own: a container lane, the `curl` that answers it, the release
archive for a host without Docker, and the cache, token, and offline notes. `--model` accepts a
directory, a `.gguf` file, `org/repo`, or `org/repo:TAG`, and fetches what your cache lacks.

Full CLI, server, and library reference: [docs/USAGE.md](docs/USAGE.md) and
[docs/reference/](docs/reference/README.md). CUDA, Metal, Vulkan, and every CMake option:
[docs/BUILD.md](docs/BUILD.md).

## Features: vLLM parity, then everything else

vllm.cpp **mirrors vLLM by default**: same scheduler, same sampling order, same flags, same JSON
configs, token-for-token the same output. Switching to it should be boring. Everything below is what
you get on top, most of it borrowed from whichever engine does it best:

- **One 66 MiB binary instead of a 9.1 GiB install.** A flat, exception-free, llama.cpp-style C ABI
  ([`include/vllm.h`](include/vllm.h), ABI v26) for C, C++, Go, or Rust. No Python
  interpreter in the process.
- **GGUF as a first-class citizen.** Load the same quantized files llama.cpp uses, and on CPU
  **compute directly on the compressed blocks** (Q4_0, Q8_0, Q3_K, Q4_K, Q5_K, Q6_K, IQ2_XS,
  and IQ4_XS) with no BF16 expansion. Byte-identical greedy output to llama.cpp on the gated paths.
- **EXL3 trellis weights.** A stock 3.0 bpw Llama-3.2-1B-Instruct checkpoint generates on CPU and
  CUDA through the shared dense model path. Native ROCm generation is measured on gfx1151.
  The DeepSeek-V4 rank-sliced layout remains partial.
- **SGLang's good ideas, as documented toggles.** RadixAttention / prefix caching, LPM cache-aware
  scheduling, jump-forward decoding, and custom logits processors, opt-in from the library, the C
  ABI, or server flags. Each defaults to today's behavior, so an engine that sets none of them is
  byte-identical to one built without them ([docs/SGLANG-COMPAT.md](docs/SGLANG-COMPAT.md)).
- **Runs on hardware people actually have.** CUDA, CPU, Metal, and Vulkan ship from one tree. ROCm
  and Tenstorrent are growing; Apple MLX and Arm i8mm providers cover their useful shapes.
- **Speculative decoding beyond ngram.** MTP, block-diffusion DFlash, and draft-free ngram, through
  the same `--speculative-config` JSON vLLM takes
  ([docs/SPECULATIVE-DECODING.md](docs/SPECULATIVE-DECODING.md)).
- **Smaller KV pages when capacity matters.** `--kv-cache-dtype fp8` stores K/V in 1-byte E4M3
  pages on the routed model families. The memory win and current kernel trade-offs are documented
  in [the usage guide](docs/USAGE.md#halve-the-kv-cache-with---kv-cache-dtype-fp8).
- **Additive by design.** New architectures and new GPU targets land as additive files mirroring
  vLLM's own structure, so upstream changes port mechanically and a contribution stays a small diff.
- **Honest numbers.** Every capability is labelled correctness-complete, speed-pending, build-only,
  or hardware-blocked, and the evidence is in the record. Nothing is called fast that was not
  measured against a reference.

<details>
<summary><b>The full feature surface</b> (serving core, sampling, structured output, tool calling, multimodal, external KV)</summary>

- **vLLM's serving core.** Continuous batching, block-paged KV cache, automatic prefix caching (on
  by default for dense models), and the V1 / Model Runner V2 scheduler and engine step loop.
- **Sampling.** Greedy, temperature, top-k/p, min-p, presence/frequency/repetition penalties, seed,
  stop sequences, `logit_bias`, `allowed_token_ids`, and `bad_words`, in vLLM's exact order, plus
  sample logprobs.
- **Structured output.** JSON schema, JSON object, regex, choice, and GBNF grammar, enforced in the
  engine with a per-step logits bitmask.
- **Tool calling and reasoning.** 38 tool-parser families (42 accepted names) and 12 reasoning
  parser names, streaming, selectable with `--tool-call-parser` / `--reasoning-parser`. Chat templates
  render through the vendored google/minja engine, the same renderer llama.cpp ships.
- **Multimodal.** Image, video, and audio to text, token-correct against committed goldens on the
  single-sequence drivers. The OpenAI server parses image content parts on `/v1/chat/completions`
  and carries them into the engine, and that seam is gated. Two residuals then stop the request
  before the model. The server decodes only raw RGB, so a PNG or JPEG data URI is refused first.
  The GPU runner does not pass image features to the model forward
  ([#2300](https://github.com/mudler/vllm.cpp/issues/2300)). No multimodal request is served end
  to end.
- **Quantization.** NVFP4 W4A4/W4A16, compressed-tensors NVFP4A16, EXL3 trellis, GGUF F32/F16,
  Q4_0, Q8_0, Q3_K, Q4_K, Q5_K, Q6_K, IQ2_XS, IQ4_XS, and an FP8 W8A8 slice.
- **External KV.** KV offload to CPU/disk and an `lm://` LMCache client, plus KV-cache events for
  external routers. Opt-in, off by default ([docs/KV-OFFLOAD.md](docs/KV-OFFLOAD.md)).
- **Observability.** Prometheus `/metrics` with vLLM's metric names, `/server_info`, `/tokenize`,
  `/detokenize`, and `/reset_prefix_cache`.

Per-capability lifecycle state, active gaps, and the next gate for each:
[Project status](#project-status).

</details>

## Supported models

Each row states its current correctness gate. Most completed gates compare tokens against the pinned
vLLM oracle on GB10. Where vLLM's greedy output is deterministic, the bar is strict token identity.
Where bf16 near-ties make vLLM self-inconsistent, the bar uses the ratified near-tie check. "Speed"
is a separate bar (match or beat vLLM on every axis).

**Gate models:** Qwen3.6-27B and Qwen3.6-35B-A3B (hybrid GDN + MoE, NVFP4), both token-exact, the
27B at or above vLLM throughput on every axis. **Also running:** Llama-3.x, Mistral, Qwen3/Qwen2
dense and MoE, DeepSeek-V2 and V4-Flash (MLA), GLM-4 and GLM-4.7-Flash, Laguna-S/XS-2.1,
Kimi-Linear-48B, Gemma-1 through Gemma-4, Phi-1 through Phi-4, OLMo-2, Granite-3, StableLM,
InternLM2/3, MiniCPM and MiniCPM3, Yi, OPT, plus Qwen3-VL and Qwen3.6-27B vision (image + video)
and Voxtral (audio).

<details>
<summary><b>The full architecture matrix</b> (47 registered architectures grouped by family)</summary>

| Architecture | Example checkpoint | GGUF | Correctness | Speed |
|---|---|:---:|---|---|
| Qwen3.5/3.6 hybrid (GDN + MoE) | Qwen3.6-27B, Qwen3.6-35B-A3B | 35B only | Token-exact | 27B at/above vLLM; 35B prefill-pending |
| Qwen3 / Qwen2 dense | Qwen3-4B, Qwen3-32B | dense qwen35 | Token-exact (near-tie-robust) | Speed-pending |
| Qwen3-MoE | Qwen3-Coder-30B-A3B | - | Token-exact (near-tie-robust) | Speed-pending |
| Llama-3.x dense | Llama-3.2-1B | - | Token-exact (near-tie-robust) | Speed-pending |
| Mistral dense | Mistral-7B-v0.3 | - | Token-exact | Speed-pending |
| OPT | OPT-125m | - | Strict token-exact | Speed-pending |
| DeepSeek-V2 (MLA) | DeepSeek-V2-Lite | - | Token-exact | Speed-pending |
| DeepSeek-V4-Flash (MLA + MHC + DSA) | DeepSeek-V4-Flash-GGUF (80.7 GB, single GB10) | keep-quant | Coherent (near-tie-robust) | Decode beats ds4 1.144x by default (byte-exact) |
| GLM-4 dense | GLM-4-9B-0414 | - | Token-exact | Speed-pending |
| GLM-4.7-Flash (MLA MoE) | zai-org/GLM-4.7-Flash | - | Token-exact (near-tie-robust) | Speed-pending |
| GLM-5.3 / GLM-5.3-Flash | unsloth GLM-5.3 GGUFs | keep-quant | Flash emits coherent text; GLM-5.3 synthetic first token only | Speed-pending |
| Laguna-S / Laguna-XS 2.1 (MoE) | poolside/Laguna-S-2.1-NVFP4 | NVFP4 + Q4_K | Near-tie (byte-exact) | vLLM parity+ 1.03x by default |
| Kimi-Linear-48B-A3B (KDA + MLA + MoE) | Kimi-Linear-48B-A3B | - | Near-tie (106/128) | 1.59 tok/s, default off |
| Nemotron-H hybrid (Mamba2 + GQA + MoE) | Nemotron-3.5-Lightning-30B-A3B-NVFP4 | NVFP4 | Host gate strict 96/96; GB10 rerun pending | Speed-pending |
| Muse Glimmer text + vision | Muse Glimmer 30B | GGUF text only | Text partial-depth gated; vision ungated | Speed-pending |
| Gemma-3 / Gemma-2 / Gemma-1 dense | gemma-3-1b-it, gemma-2-2b-it, gemma-2b | - | Token-exact (48/48 each) | Speed-pending |
| Gemma-4 text (Gemma4ForConditionalGeneration) | unsloth/gemma-4-E4B-it | - | Strict token-exact 32/32 (text path) | Speed-pending |
| OLMo-2 dense | OLMo-2-0425-1B | - | Token-exact (near-tie-robust) | Speed-pending |
| OLMo-3 dense | OLMo-3-1025-7B | - | Implemented, oracle-blocked | Speed-pending |
| Granite-3 dense | granite-3.3-2b-instruct | - | Token-exact (16/16) | Speed-pending |
| Phi-3 / Phi-4 dense | Phi-4-mini-instruct, phi-4 (14B) | - | Token-exact (near-tie 16/16) | Speed-pending |
| Phi-1 / Phi-2 dense | microsoft/phi-2 | - | Token-exact (16/16) | Speed-pending |
| StableLM dense | stablelm-2-1_6b | - | Token-exact (16/16) | Speed-pending |
| InternLM2 / InternLM3 dense | internlm2-chat-1_8b, internlm3-8b-instruct | - | Token-exact (16/16 each) | Speed-pending |
| MiniCPM dense | openbmb/MiniCPM-2B-sft-bf16 | - | Token-exact (16/16) | Speed-pending |
| MiniCPM3 (MLA) | openbmb/MiniCPM3-4B | - | Token-exact (16/16) | Speed-pending |
| Yi (Llama architecture) | 01-ai/Yi-Coder-1.5B-Chat | - | Token-exact (16/16) | Speed-pending |
| Command-R / Cohere dense | (HF-gated) | - | Implemented, gate-blocked | Speed-pending |
| Qwen3-VL (image + video) | Qwen3-VL-4B-Instruct | - | Strict token-exact 32/32 (image) | Speed-pending |
| Qwen3.6-27B vision (image + video) | Qwen3.6-27B | - | Strict token-exact 32/32 | Speed-pending |
| Voxtral (audio) | Voxtral-Mini-3B-2507 | - | Near-tie-robust (decoder 48/48 exact) | Speed-pending |
| Pooling / embeddings | synthetic `LlamaModel` fixture | - | Fixture-gated; real checkpoint pending | Not applicable |
| Parakeet ASR (CTC, RNNT, TDT) | Parakeet 0.6B / 1.1B families | - | Token IDs exact vs HF on retained runs | Speed-pending |
| **MiniMax-H3 (video + audio GENERATION)** | MiniMaxAI/MiniMax-H3 | Q4_K_M / NVFP4 | Renders 864x480 / 124f with audio | **34.6 s/step, one Jetson Thor** |

**Video + audio GENERATION is supported**, not just video *input*. MiniMax-H3 renders end to
end: prompt -> Qwen3-VL-32B encoder -> DiT denoise -> ViT3D video VAE + DAC/BigVGAN audio VAE
-> MP4 with a stereo track. The project's first DIFFUSION architecture (no KV cache, no
sampler, no logits); upstream is `vllm-project/vllm-omni`. Five conditioning modes and
`POST /v1/videos`. Use **Q4_K_M**. See [Project status](#project-status).

Compressed-tensors NVFP4A16 (W4A16) dense weights also load and compute natively
(RedHatAI/Qwen3-32B-NVFP4A16). Long-context RoPE (YaRN, Llama-3, LongRoPE, dynamic-NTK) and
sliding-window attention are gated feature-positive. The authoritative per-architecture list, bound
to the C++ registry (all 47 registered architectures with their tested checkpoint and gate, plus the
standalone audio/diffusion lanes and the inventoried-but-blocked archs), is in
[docs/FEATURES.md](docs/FEATURES.md); family-by-family lifecycle detail, including what is
hardware-blocked and why, is linked from [Project status](#project-status).

</details>

## Hardware

| Backend | Hardware | State |
|---|---|---|
| **CUDA** | GB10 / DGX Spark (sm_121a) | Runtime-gated. 27B at/above vLLM throughput, 35B prefill-pending |
| **CUDA** | Blackwell, Hopper, Ampere, Ada (sm_80 to sm_121a) | Per-arch builds pass; ten-SM archive candidate awaits hosted cubin audit; no runtime proof here |
| **CPU (Triton)** | x86-64 Linux | Optional provider above the native CPU one, off unless `VLLM_CPP_TRITON_CPU` is set. Linux-only: kernels load via `dlopen`. |
| **RISC-V (RVV)** | riscv64 | Feasibility only: correct under `qemu-riscv64`, faithful to the x86 reference. No performance numbers, not in the release matrix |
| **CPU** | x86-64, arm64 | Correctness / CI reference. At or ahead of llama.cpp on every GGUF axis (SUPERSEDED, #1003), Arm i8mm tier |
| **Metal** | Apple Silicon | Two models end to end, 18 of 75 ops native. Prefill ahead of MLX-LM, warm total 97.6% with the MLX provider |
| **Vulkan** | Portable GPU | `opt-125m` STRICT token-exact; Qwen3.6-27B decode **matches llama.cpp Vulkan** (4.36 vs 4.35, denominator SUPERSEDED, #1003). Eight added shaders; coopmat2 behind a capability gate. |
| **ROCm** | AMD GPUs | Native EXL3 generation on gfx1151, matching the CPU reference. Discrete GPU correctness and competitive performance remain unverified ([evidence](.agents/specs/backend-rocm-exl3.md)) |
| **Tenstorrent** | Blackhole P150 | OPT-125m strict 6/6. Quantized Qwen smoke completion with an opt-in path ([build and limits](docs/BUILD.md#tenstorrent-build-blackhole)) |
| **Intel XPU / ANE** | Intel, Apple NPU | Spiked or roadmap |

### Vulkan: NVIDIA fast paths behind a capability gate, portable by construction

> *Added in this fork ([allenk/vllm.cpp](https://github.com/allenk/vllm.cpp)). Upstream: [mudler/vllm.cpp](https://github.com/mudler/vllm.cpp).*

The Vulkan backend carries eight compute shaders beyond the portable set. Two of
them use `VK_NV_cooperative_matrix2` -- a workgroup-scope cooperative-matrix GEMM
with tensor addressing, and prefill attention expressed as matrix multiplies with
the online softmax kept in cooperative matrices. The rest are portable: split-K
decode attention and its merge pass, a gated-delta-net prefill that holds the
recurrent state in registers, a causal conv1d forward, and a SwiGLU that takes
gate and up as two separate tensors, which is the shape a GGUF checkpoint
produces.

**Every NVIDIA-specific path is reached only after the device is asked.** The
cooperative-matrix-2 paths query the seven feature bits and the supported
workgroup dimensions and decline, with a logged reason, when a shape is not
offered; a device without them runs the portable kernels rather than failing to
create a pipeline. Speedups from those two paths are NVIDIA hardware results and
are not a cross-device improvement to this backend.

**Portability is tested, not asserted.** The suite runs on Mesa lavapipe, whose
subgroups are 8 wide against NVIDIA's 32. That found three memory overflows no
NVIDIA GPU can produce: two attention kernels sized per-lane and per-split state
from a hardcoded 32, which is simultaneously an assumption and, on NVIDIA, a
fact. Both bounds now come from the device. On a 32-wide subgroup they
specialize back to the values that were hardcoded, so the shared-memory
footprint is unchanged there and the fix costs nothing on the device that was
never broken -- measured at 0.996x with byte-identical output.

### Triton on the CPU, and RISC-V

> *Added in this fork ([allenk/vllm.cpp](https://github.com/allenk/vllm.cpp)). Upstream: [mudler/vllm.cpp](https://github.com/mudler/vllm.cpp).*

A Triton-CPU acceleration provider registers above the native CPU provider and
declines back to it for every op it does not serve, so a build that does not
enable it is byte-identical to one without it. It is off unless
`VLLM_CPP_TRITON_CPU` is set, loads its kernels from a shared library at run
time, and can be turned off again in the same binary with
`VT_OP_PROVIDER_DISABLE=triton-cpu` for an A/B.

**It serves ops on Linux only, today.** The kernel loader is `dlopen` and is
compiled out on Windows (`src/vt/triton_cpu/triton_cpu_provider.cpp`), so a
Windows build with `VLLM_CPP_TRITON_CPU=1` registers the provider and then
declines every op: correct, and identical to leaving it off. That is the
`dlopen` rung of the linking ladder degrading exactly as designed, but it means
a Windows CPU release carries the native provider alone. Lifting it needs
`LoadLibrary`/`GetProcAddress` here AND a Windows toolchain that can emit the
kernels, which is the larger half. Naming: `VLLM_CPP_TRITON`
already means the CUDA Triton-AOT cubins; these are unrelated paths.

**RISC-V (RVV) is feasibility-verified, not shipped.** The compiler path
(ONNX to a riscv64+RVV artifact) and a library path both execute correctly under
`qemu-riscv64`, faithful to a host x86 reference. That is a functional result on
an emulator: there are no performance numbers and there will not be until real
silicon, so RVV is deliberately absent from the release matrix. Hand-written
kernels for vendor matrix extensions are the direction after that, not a
commitment.

Per-arch build flags, per-op coverage, and the quantization format table:
[docs/BUILD.md](docs/BUILD.md).

## Build

CMake (>= 3.24) and a C++20 compiler. The core has no ML dependencies, and the tree builds
-Werror-clean on gcc 14.2.

```sh
cmake -S . -B build && cmake --build build -j   # CPU: the correctness / CI reference
ctest --test-dir build
```

```sh
cmake -S . -B build-cuda -DVLLM_CPP_CUDA=ON   # NVIDIA GB10
cmake --build build-cuda -j
```

Triton-AOT cubins for the fast GDN path are vendored, so Python and Triton are needed only to
regenerate them, never to build or run them; a CUDA build ships them. Metal is auto-detected on
Apple hosts; Vulkan is opt-in with `-DVLLM_CPP_VULKAN=ON`. Every CMake option, per-backend recipe,
and the quantization format table: [docs/BUILD.md](docs/BUILD.md).

## Running inference (CLI)

```sh
build/examples/vllm-cli --model /path/to/Qwen3.6-27B --prompt "The capital of France is" --max-tokens 64
```

`vllm-bench` (throughput/latency harness) and `tokenize` (tokenizer smoke tool) ship alongside it.
All flags, including `--speculative-config`: [docs/USAGE.md](docs/USAGE.md).

### Multimodal INPUT and video GENERATION

Multimodal INPUT goes through `/v1/chat/completions` content parts. The server parses an
`image_url` part and carries it into the engine. It refuses a `video_url` or an `input_audio`
part at that seam with HTTP 400. The served limit is one image and zero of every other modality.
Two residuals then stop an image request. The server decodes only raw RGB, so a PNG or JPEG data
URI is refused first. The GPU runner does not pass image features to the model forward
([#2300](https://github.com/mudler/vllm.cpp/issues/2300)). No multimodal request is served end to
end. Video GENERATION:

```sh
build/examples/minimax-h3-gen --dit MiniMax-H3-FL2VA-Q4_K_M.gguf --dequant-bf16 \
  --encoder qwen3vl-32B-MiniMax-H3-Q4_K_M.gguf --tokenizer tokenizer.json \
  --video-vae video_vae.safetensors --audio-vae audio_vae.safetensors \
  --prompt "A golden retriever runs across a sunlit beach" \
  --frames 124 --height 480 --width 864 --steps 50 --device cuda --out out.mp4
```

Weights: [realrebelai/MiniMax-H3_GGUFs](https://huggingface.co/realrebelai/MiniMax-H3_GGUFs)
(DiT + encoder) and [MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) (VAEs,
tokenizer). For SPEECH put the spoken line in the prompt. Recipe: [docs/USAGE.md](docs/USAGE.md).

## OpenAI-compatible server

```sh
build/examples/vllm-server --model /path/to/Qwen3.6-27B --port 8000 --max-num-seqs 32
```

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8000/v1", api_key="not-needed")
print(client.completions.create(model="Qwen3.6-27B",
                                prompt="The capital of France is",
                                max_tokens=64).choices[0].text)
```

`/v1/completions`, `/v1/chat/completions`, `/v1/models`, `/health`, `/ping`, `/version`,
Prometheus `/metrics` with vLLM's metric names, `/tokenize`, `/detokenize`, `/server_info`, and
`/reset_prefix_cache`. The full endpoint and flag tables are in [docs/USAGE.md](docs/USAGE.md).

For a production deployment, use [LocalAI](https://localai.io), which can embed engines like this
behind a model gallery, multi-model serving, the full OpenAI API surface, auth, and metrics.

## Use it as a library (C API)

Link `libvllm` and include [`include/vllm.h`](include/vllm.h): a flat, exception-free,
llama.cpp-style C ABI (currently `VLLM_ABI_VERSION 26`) suitable for `dlopen` / FFI. Check the
header for the version that your build provides.

```c
vllm_model_params mp = vllm_model_params_default();
mp.model_path = "/path/to/model";

vllm_engine *engine = NULL;
if (vllm_engine_load(&mp, &engine) != VLLM_OK) { fprintf(stderr, "%s\n", vllm_last_error()); return 1; }

vllm_sampling_params sp = vllm_sampling_params_default();
sp.max_tokens = 64;               /* sp.temperature = 0.0 means greedy */

vllm_completion out;
if (vllm_complete(engine, "The capital of France is", &sp, &out) == VLLM_OK) {
    printf("%s\n", out.text);
    vllm_completion_free(&out);
}
vllm_engine_free(engine);
```

Structured output, chat with tools, tool and reasoning parser selection, speculative decoding,
prefix caching, custom logits processors, and engine sizing all have ABI surface. C++ consumers get
`LoadedEngine::FromModelDir(...)` handing back the same `LLMEngine` / `AsyncLLM` the server uses.
Both surfaces: [docs/USAGE.md](docs/USAGE.md).

## Why vllm.cpp

Every engine today makes you give something up. vLLM has the best serving core in the business, but
running it drags in a heavy Python / PyTorch / CUDA stack and assumes a datacenter. llama.cpp is
wonderfully light and runs anywhere, but it is built around one user at a time. SGLang has scheduling
ideas nobody else ships. MLX is excellent, and only on a Mac.

We do not think you should have to choose. vllm.cpp is the attempt to have all of it in one place:
**real continuous batching and paged KV, in a 66 MiB library, on the hardware you already own, with
the features the community keeps asking for, and none of the Python.** Where another engine has
solved something better, we port from it and cite the file we ported from rather than inventing our
own version.

What makes that checkable is the gate. A new architecture is not "done" here when it produces
plausible text; it is done when it emits **the same tokens as vLLM**, and it is not "fast" until it is
measured against the reference in that reference's own production configuration. When we fall short,
the number stays in the README and the label says *speed-pending*.

## Documentation

| Doc | What is in it |
|---|---|
| [Contribute](CONTRIBUTING.md) | Agent contribution guide |
| [docs/USAGE.md](docs/USAGE.md) | CLI, server endpoints/flags, C ABI and C++ API |
| [docs/BUILD.md](docs/BUILD.md) | Backend recipes, CMake options, hardware and quantization |
| [docs/BENCHMARKS.md](docs/BENCHMARKS.md) | Measured grids, memory and repro recipes |
| [docs/FEATURES.md](docs/FEATURES.md) | Feature comparison: vLLM, SGLang and llama.cpp |
| [Project status](#project-status) | Stable public overview and contributor sources of truth |
| [docs/SGLANG-COMPAT.md](docs/SGLANG-COMPAT.md) | SGLang knobs and when to use them |
| [docs/SPECULATIVE-DECODING.md](docs/SPECULATIVE-DECODING.md) | MTP, DFlash, ngram |
| [docs/KV-OFFLOAD.md](docs/KV-OFFLOAD.md) | CPU/disk KV offload, LMCache and events |
| [docs/ENVIRONMENT.md](docs/ENVIRONMENT.md) | Runtime environment variables |

The canonical project record is indexed by [AGENTS.md](AGENTS.md) and lives
under [`.agents/`](.agents/). See [current state](.agents/NOW.md),
[parity evidence](.agents/parity-ledger.md), the
[model inventory](.agents/model-matrix.md), and the
[portfolio roadmap](.agents/specs/roadmap-v1-completion.md).

## Credits, and what we borrow

vllm.cpp exists because other people built excellent engines first. Every implementation here is
grounded in upstream source and cites the file it was ported from, so this is where the work comes
from:

- **[vLLM](https://github.com/vllm-project/vllm)** is the reference this project is measured against
  and the origin of the serving core: continuous batching, block-paged KV, the V1 scheduler, sampling
  order, speculative decoding. It is also the oracle: every architecture here has to emit the same
  tokens vLLM does before it counts as working.
- **[SGLang](https://github.com/sgl-project/sglang)** contributed serving ideas nobody else ships,
  which we carry as documented toggles: RadixAttention, LPM cache-aware scheduling, and jump-forward
  decoding ([docs/SGLANG-COMPAT.md](docs/SGLANG-COMPAT.md)).
- **[llama.cpp](https://github.com/ggml-org/llama.cpp)** set the deployment standard we copied
  outright: one library, a flat C ABI, quantized weights straight off the shelf, and the vendored
  google/minja chat-template renderer it also ships. It is our CPU speed bar, and the reason GGUF is a
  first-class input here.
- **[MLX](https://github.com/ml-explore/mlx)** is the Apple Silicon bar, and optionally the GEMM
  provider on that path.
- Kernel work is ported from **CUTLASS**, **FlashInfer**, **Marlin**, and **TRT-LLM** rather than
  reinvented, cited per kernel in the porting inventory.

**A note on ggml:** vllm.cpp does not use ggml. It reads GGUF and follows llama.cpp's C ABI style, but
tensors, kernels, and dispatch are its own portable `vt::` runtime
([`include/vt/`](include/vt/)) with no ggml or PyTorch dependency at any point. ggml is a superb piece of engineering and llama.cpp
built the ecosystem this project plugs into; we needed a different tensor layer, that is all.

## Citation

If you use vllm.cpp, please cite this repository and the upstream vLLM project:

```bibtex
@software{vllm_cpp,
  title  = {vllm.cpp: a C++ inference engine porting vLLM},
  author = {Di Giacinto, Ettore},
  url    = {https://github.com/mudler/vllm.cpp},
  year   = {2026}
}
```

vLLM is by the vLLM project ([vllm-project/vllm](https://github.com/vllm-project/vllm)). Model
weights are governed by their own licenses, so check each model card.

## Author

Ettore Di Giacinto ([@mudler](https://github.com/mudler)).

## Trademarks

vllm.cpp is an independent community project. It is **not affiliated with, endorsed by, or sponsored
by** the vLLM project, the [PyTorch Foundation](https://pytorch.org/projects/vllm/), or the Linux
Foundation.

"vLLM" is a mark of its respective owners. It is used throughout this repository in its descriptive
sense only: to identify the upstream project that vllm.cpp ports, mirrors, and is gated against.
Nothing here should be read as a claim of ownership of that mark, or as a suggestion that the vLLM
project has reviewed, approved, or endorsed this software. The Apache License, Version 2.0 under
which vLLM is distributed grants no trademark rights (section 6), and none are claimed.

Other names and marks (llama.cpp, SGLang, MLX, CUTLASS, and the rest) belong to their respective
owners and are likewise used descriptively.

## License

vllm.cpp is released under the [Apache License, Version 2.0](LICENSE). See [NOTICE](NOTICE) for
third-party attributions. The model weights keep their own licenses.

---

Built by the [LocalAI](https://github.com/mudler/LocalAI) team. If you want to run LLMs (and vision, voice, image, and video models) locally on any hardware with an OpenAI-compatible API, [give LocalAI a star](https://github.com/mudler/LocalAI).
