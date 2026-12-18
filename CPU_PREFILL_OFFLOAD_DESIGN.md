# CPU prompt-expert offload for ninfer-all -- design document

Status: proposal (revision 2; rev 1 corrected for cost-model order, ISA, activation/product
traffic, Strata rule direction, PCIe bandwidth, span granularity and numerics claims)
Target: `iamwavecut/ninfer-all` (analyzed at tag `2026-12-17.7` / master `8c6106bb0`)
Scope: CPU-shared computation of routed MoE experts during prompt prefill (`Flash-Next`,
`Qwen4-35B-A3B`, and by extension the other host/disk-expert families)
Author: homelab analysis, 2026-12-17
Related: `manifests/ai/runtime/ninfer.md`, `manifests/ai/llama-swap.config.yaml`

---

## 0. Executive summary

- The ask: close the prefill gap against Strata on the operator's rig for the
  Qwen3.8-Flash-Next / Qwen4 family by letting the CPU compute part of the prompt's
  expert work, as Strata (and Maya's GLM engine) do.
- A 16-token "windowed prefill" is **not** the mechanism to build. Small windows do not
  reduce the expert bytes that must cross the bus; they only spread the same set thinly
  over 1-2 pairs per expert and drop the GPU to decode-grade efficiency. Measured in this
  engine: 48-token windows run at 228-274 tok/s where chunked prefill runs at 1,606-2,837
  tok/s on the same model class.
- What does work is **chunked prefill with a CPU share of whole experts**. ninfer-all
  already implements ~80% of this for calls of up to 64 tokens: bit-exact CPU expert
  kernels, an order-independent fixed-point merge, a fitted copy-vs-CPU split, and
  per-family CPU drivers. The remaining work is to lift the width gates, compact the
  activation/product traffic, and decide the numerics contract.
- **The feature is only net-positive for short chunks.** CPU-computed expert weights cross
  no bus, but the activations that feed the CPU (D2H) and its products (H2D) do. Counting
  those bytes, the share pays only when the tokens per expert-set copy are below a byte
  threshold T* (about 2.2k tokens for IQ3-class files, 9-10k for Q5-class ones; nearly
  independent of the share while both sides scale with it). The time balance against the
  measured AVX2 CPU rate can bind earlier and must be measured. This is the same shape as
  Strata's rule (`STRATA_PREFILL_CPU_SHARE_MAX = 3072` default, `3.4 x F` token limit, F =
  copy time per chunk). At 16,384-token span width the traffic is net-negative; long
  prompts are not fixable this way, and the operator's 3.5k Strata figure on long prompts is
  most likely not the CPU share.
- **Design granularity follows from the span.** A prompt span copies each layer's missing
  experts once per span. A per-chunk CPU decision inside a multi-chunk span saves nothing
  unless the expert is on CPU for every chunk of the span. The decision must be per span
  per layer (aggregate pair counts), or the feature must be scoped to prompts that fit a
  single chunk (where span == chunk).
- Effort: Phase 0 diagnostics first (recompute the cost model with measured CPU, link and
  traffic numbers). If it passes: roughly 2-4 weeks for single-chunk prompts on
  `qwen4_exp` plus 1-2 weeks of validation; the multi-chunk span split is a separate
  change (2-4 more weeks) and, per the traffic arithmetic, is unlikely to pay on this rig.

---

## 1. Context

### 1.1 Operator stack

Three inference engines behind llama-swap, plus llama.cpp for small models:

| Engine | Role in the stack (before consolidation) |
| --- | --- |
| Strata (`/opt/strata`) | Qwen3.8-Flash-Next (and previously DeepSeek, retired by Strata in v0.2.13) |
| Maya (`/opt/maya`) | GLM-5.3-Flash, DeepSeek-V4.1-Flash-1214, Hy4-Flash |
| ninfer-all (`/opt/ninfer`) | Qwen3.8-27B, Inkling-2-Mini, Qwen4-35B-A3B, Mistral 5 Nano (planned) |
| llama.cpp (`/opt/llamacpp`) | Gemma 4, small dense models |

The design question behind this document: whether the CPU-offload trick Strata uses for
prompt processing is worth porting into ninfer-all so Strata can be dropped for the Qwen
family.

### 1.2 Operator hardware

- 2x NVIDIA RTX 3090 (24 GB each, sm_86), PCIe 4.0 x16 each, NVLink bridge between them.
  PCIe 4.0 x16 line rate is 32 GB/s per direction; practical pinned H2D DMA is about
  **25 GB/s per link**. With `--devices 0,1` pipeline stages (each card owns half the layers)
  different chunks can copy on both links concurrently, so aggregate bandwidth is
  25-50 GB/s depending on overlap; for a single chunk moving through the stages, one link
  carries a layer's experts at a time.
- CPU: AMD EPYC 7532P -- Zen 2, 32 cores, 8-channel DDR4-3200 (about 200 GB/s peak RAM
  bandwidth), `znver2` build target (`manifests/ai/runtime/Dockerfile`, llama.cpp stage;
  `AGENTS.md`). **ISA: AVX2, FMA, F16C. No AVX-512, no AVX-VNNI** (AMD added those in
  Zen 4). Consequence for this engine: `gguf_expert_cpu.cpp::automatic_backend()` checks
  `avxvnni`, then `avx512f/vl/vnni`, then `avx2`, so on this host the CPU expert kernels run
  the **`Avx2`** backend. The VNNI backends would not help much anyway: the engine compiles
  them as 256-bit `vpdpbusd` rows (`-mavx512f -mavx512vl -mavx512vnni`;
  `gguf_expert_cpu.h`: "AVX512-VNNI with AVX512VL on 256-bit vectors"), and their measured
  gain over the AVX2 rows is 1-10% on some formats (`gguf_cpu_rows_backend` comment); per-TU
  flags are `-mavx2 -mfma -mf16c -ffp-contract=off` (`src/ops/basic_sources.cmake`). The
  CPU capacity model must therefore be built from AVX2 kernel rates, not from a
  512-bit-VNNI assumption.
- 256 GB RAM (~220 GB usable), 200 GiB pod limit in `manifests/ai/02-llama-swap.yaml`
  (that manifest sets no CPU limit; the risk is host contention from other pods on
  `k8s-worker-intel-01`, not CFS quota throttling, unless a quota is added later).
- 48 GB VRAM total. Approximate usable VRAM for the expert cache after dense weights and
  KV: 38-40 GB.

### 1.3 Observed numbers

| Measurement | Value |
| --- | --- |
| Strata, Qwen3.8-Flash-Next UD-Q5_K_XL on 2x3090 (operator-measured) | ~3.5k tok/s long-sequence prefill, ~105 tok/s decode with high draft acceptance |
| ninfer, Flash-Next UD-IQ3_XXS, 1x3090, all experts pinned, MTP 3 drafts, 14,839-token prompt | 2,837 tok/s prefill, 90.4 tok/s decode (`docs/flash-experts.md`) |
| same, 3,208-token prompt | 1,606 tok/s prefill, 91.1 tok/s decode |
| same, 27,000 MiB pinned / disk | 2,815 / 1,444 tok/s prefill, 60.2 / 32.2 tok/s decode |
| ninfer, 2x3090 Ti, Q2_0 device-resident experts, no drafts | 1,504 tok/s prefill, 90.2 / 107 tok/s decode (`docs/flash-performance.md`) |
| ninfer, 2x4090, host experts, two pipeline stages, MTP 3 drafts, 5,879-token prompt | 3,806 tok/s prefill, 204 / 208 tok/s decode |
| ninfer, 48-token windows, Q2_0 device experts, 1x A6000 | 228-274 tok/s (`src/ops/moe_experts/moe_experts_gguf.cu`) |
| ninfer CPU share on decode (IQ3_S host experts, 1x4090) | bus 172.5 -> 85.8 MB/token, decode 68.4 -> 71.1 / 74.2 tok/s |
| ninfer CPU share on 48-token windows (host experts, 12 GiB cache, A6000) | 77.3-78.9 tok/s vs 44.6-44.9 without the 9-64-token split; no gain with the 34.1 GiB auto cache |

The 3,208-token 1,606 tok/s figure is consistent with a cold-cache span: the 48.5 GiB expert
set copied once at ~25 GB/s is 1.9 s, which is 0.6 ms/token over 3,208 tokens. Copy time is
a large fraction of short-prompt prefill, which is exactly where a CPU share can pay.

Strata's own documentation states the CPU prompt share is armed for prompt chunks **under**
3,072 tokens by default (`STRATA_PREFILL_CPU_SHARE_MAX=3072`), and that the auto rule raises
that limit with `T* ~ 3.4 x F` tokens, where `F` is the **copy time** of the chunk's missing
experts in milliseconds (`F = missing_bytes / link_bandwidth`): a slower link or a smaller
cache means a larger F and therefore a larger limit. On this rig (PCIe 4.0 x16, model in RAM,
8,192-token chunks) the limit is low, so for long prompts the share is most likely **not
armed**; the 3.5k figure more likely comes from chunk width, layer-major prompt reading and
prefetch. This matters for expectation setting (section 6).

### 1.4 The operator's proposed schedule (steps 1-4)

Referred to below as "the operator's steps":

1. Determine which experts must be computed for this window/chunk (routing).
2. Count those not already resident in VRAM.
3. Pick a subset to stream to VRAM, and have the CPU compute the remainder, using a
   calibration that compares the time to stream an expert over PCIe with the time the CPU
   needs to compute it from RAM.
4. Dispatch the chunk/window and continue.

ninfer's `stage_wide` already implements this shape for calls up to 64 tokens (section 2.2);
the calibration exists as `cpu_balance`/`--expert-dma-share auto`. The open question is
granularity and width, not the concept.

---

## 2. As-built ninfer-all (baseline to design against)

### 2.1 Expert residency and delivery

- `--expert-residency device|host|disk` (default `device`). Host experts live in pinned RAM;
  disk experts are read through the OS page cache.
- Missing experts are served while cached ones run. Narrow calls (decode, verification) post
  misses to pinned host memory via a doorbell and can replay inside one CUDA graph. Wide
  calls (half the layer's experts or more, e.g. a prompt chunk) bring misses into whole-layer
  device banks (`src/core/expert_delivery.cu`, `--expert-prefill-buffers 2` double-buffers the
  next layer).
- The expert cache (`core/expert_tier.h`) is filled by a routing profile at startup and
  updated from decode counts (decay 0.95, swap up to 64 per round, paced 16 per pass).
- Prompt spans: a prompt runs block by block over spans of up to eight chunks (16,384 tokens
  by default; up to 16/32/64 chunks when memory allows), so each layer's missing experts are
  copied **once per span** rather than once per chunk. "Each layer of a prompt span reads the
  experts its cache lacks from the files once, so a longer span reads them for more tokens."
  Where the cache holds every expert, a chunk copies nothing.
- `--prefill-chunk` default 1024 (multiples of 128); 4096 for native MoE host/disk experts;
  up to 4096 for a single sequence of Qwen4/Flash-Next with room; 2048 for DeepSeek-V4.1.

### 2.2 The CPU share (what already exists)

Contract in `src/core/expert_delivery.h`: a family's `ExpertCpuProducts` computes "the routed
experts a call leaves to the CPU ... from the experts' stored bytes in host memory ... They
reproduce the GPU's products bit for bit, so how a call splits its misses never changes a
result."

- CPU kernels: `src/ops/moe_experts/gguf_expert_cpu.cpp` plus `_avx2`, `_avx_vnni`,
  `_avx512_vnni`, `gguf_expert_cpu_x86_rows.h`, `gguf_cpu_tables.h`. Formats: Q2_0, Q4_0,
  Q5_0, Q8_0, Q2_K..Q6_K, IQ1_S/M, IQ2_XXS/XS/S, IQ3_XXS/S, IQ4_XS/NL, NVFP4. The activation
  is quantized as ggml q8_1 with the per-32 scale rounded to binary16; each format has a
  documented exact reduction order; SwiGLU middle rounded to BF16 before the down product;
  translation units are built without FP contraction.
- Merge: a 2^-32 fixed-point plane (`ops/common/fixed_point.cuh`, `MoeOutput::weighted`,
  `moe_weighted_rows`, `add_fixed_parts` up to 8 parts). Integer addition is associative, so
  CPU and GPU products mix in any split order.
- Planning: `src/models/qwen4_exp/expert_misses.cu` `stage_wide` partitions a wide call's
  missing experts into GPU copies and CPU products:
  - `cpu_balance` fits two straight lines (copy time vs CPU product time) to earlier calls and
    picks the split whose two sides finish soonest; `cpu_share` or `--expert-dma-share auto`
    is the fixed/auto variant.
  - GPU experts are staged in rounds of half the staging while the previous round's products
    run; CPU-computed experts "cross no bus and take no slot" (their **weights**; the
    activation and product traffic is section 5.4); the second stage waits for the request on
    the GPU and adds the CPU's products.
  - Expert order: `order` is stable-sorted by route count descending, the CPU takes the
    **tail** of the eligible list -- "A fixed share gives the CPU the experts with the fewest
    pairs" (`docs/flash-experts.md`). That order is correct (section 5.5).
  - Sizing: `input_bytes = cpu_tokens * kMaxHidden * 2` (BF16 activation plane copied D2H);
    `rank.products` is a pinned buffer of `cpu_pairs * product_width * 4` bytes (FP32,
    pair-indexed), with `cpu_pairs = cpu_tokens * max_top`; `host_m` holds the D2H inputs.
  - Per-family CPU drivers: `src/models/{mistral5,gemma4,flint,inkling2,hy4_flash,deepseek_v41}/cpu_experts.cpp`
    (Mistral 5's `cpu_rows_avx512.cpp` is the newest); `qwen4_exp` has its GGUF CPU path in
    `expert_misses.cu` (`compute()` around lines 738-1030).
- CPU pool: `src/core/cpu_spin_pool.cpp`, `--expert-cpu-threads` (one per physical core by
  default, quota-aware, leaves one usable CPU in eight free).

### 2.3 The width gates (what blocks prompt-width sharing today)

| Constant / check | Value | Location |
| --- | --- | --- |
| `kNarrowMissTokens` (doorbell + graph path) | 8 | `src/models/qwen4_exp/expert_misses.h` |
| `kGgufMoeVectorPairs` (pairs a CPU-eligible expert may have) | 8 | `include/ninfer/ops/moe_experts.h` |
| `kGgufMoeSplitTokens` (widest call that keeps few-pair experts on the vector products) | 64 | same header |
| `kCpuMissTokens` (widest call whose misses the CPU may compute) | `= kGgufMoeSplitTokens` = 64 | `expert_misses.h` |
| `kVectorTokens` (widest narrow MoE call) | 8 | `src/ops/moe_experts/moe_experts_gguf.cu` |
| `static_assert(kGgufMoeVectorPairs <= kVectorTokens && kGgufMoeSplitTokens > kVectorTokens)` | compile-time coupling | same file |
| `cpu_tokens = min(token_capacity, kCpuMissTokens)`; `cpu = rank.host_m && tokens <= cpu_tokens && wide_cpu() && cpu_capable(layer)` | excludes prompt chunks | `expert_misses.cu` ~line 356 and ~1547 |
| `const bool divided = (gate_up_matrix || down_matrix) && tokens <= kGgufMoeSplitTokens;` | no vector/matrix split past 64 tokens | `moe_experts_gguf.cu` |
| Same gates repeated for latent experts (Edge0) | 64 | `src/ops/moe_experts/moe_latent_gguf.cu` |

So today: <= 8 tokens, any missing expert may be CPU-computed; 9-64 tokens, only experts
with <= 8 pairs; > 64 tokens (prompt chunks), every routed expert runs on the GPU with the
integer matrix kernel and nothing is offered to the CPU.

Why the 8-pair limit exists (`docs/flash-experts.md`, "The CPU share"): the CPU reproduces
the vector kernel, which rounds each 32 activations' q8_1 scale to binary16, while the
matrix kernel keeps it in FP32 and sums in mma tile order. Only experts that the GPU would
also run on the vector kernel in every placement can be CPU-computed while keeping "a call's
result does not depend on where its experts reside".

### 2.4 Numerics and quality status

- Integer prefill routes cost +0.004% perplexity and prefill 49-67% faster
  (`docs/maintainer/quality-trade-experiments.md`).
- CPU share is currently bit-exact against the GPU vector products and placement-invariant,
  because the expert's product is identical whether CPU or GPU computes it.
- `--prefill-cublas` (+0.156% perplexity, 43-83% faster prefill) is the only other prefill
  trade, opt-in.
- The project rule (`AGENTS.md` / `CONTRIBUTING.md`): lossless by default, every model
  family, every platform, the best measured default, comparable measurements.

---

## 3. Problem statement

Definitions: call/window of `w` tokens, `k` routes per token (Flash-Next `k = 10`),
`E = 512` routed experts per layer, `L = 48` layers, `s` bytes per expert-layer
(Q2_0 1.44 MB, IQ3_XXS 2.12 MB, UD-Q5_K_XL 4.00 MB), `C` experts already cached per layer,
`S` tokens in a span.

- Pairs per call: `P(w) = k * w` (top-k routes per token).
- Distinct experts touched per layer by `w` tokens: `U(w) <= min(E, k * w)`; the uniform
  expectation `E * (1 - (1 - 1/E)^(k*w))` is an upper-envelope reference, not a prediction:

| Window w | Distinct experts/layer | Pairs per active expert |
|---:|---:|---:|
| 16 | ~137 | 1.17 |
| 64 | ~367 | 1.74 |
| 128 | ~469 | 2.73 |
| 256 | ~508 | 5.04 |
| 512 | ~512 | 10.0 |
| 2048 | 512 | 40.0 |

- Chunked/span copies per token: `(E - C) * L * s / S`. This is also a **floor** for any
  scheme: every uncached expert the span needs must cross the bus at least once.
- Windowed copies per token: bounded below by the same floor (the union over the span is
  the same set), and above by `sum_over_windows(U(w)) / total_tokens` when nothing is reused
  across windows; with locality the per-window distinct count and misses shrink, but the
  floor does not move. Windowing can tie chunked on bytes; it cannot beat it, and it pays
  per-window fixed costs.
- The CPU split (the operator's steps 1-4) is orthogonal to window size: it decides, per
  uncached expert, whether crossing the bus is cheaper than computing it from RAM. Both
  paths can use it; only the chunked path keeps the GPU's kernel efficiency.
- The CPU split is **not** free of bus traffic: activations go D2H and products go H2D
  (section 5.4). The saving is `x * (E - C) * s` per call per layer (x = share of missing
  experts on the CPU); the cost is
  `w * (k * x * hidden * 4 + hidden * 2 * (1 - (1 - x)^k))` bytes per layer for sparse FP32
  products plus a filtered input copy. Their ratio gives the tokens-per-copy threshold T*
  derived in section 6.

---

## 4. Options considered

### 4.1 Option A -- 16-token windowed prefill (rejected)

Idea: run prefill as a stream of 16-token calls using the decode-style (vector) kernels so
that the existing narrow/wide CPU share and its host sync apply unchanged.

Rejected for three independent reasons.

**4.1.1 Bus traffic cannot go below the chunked floor.** Table in section 3: a 16-token
window touches ~137 experts/layer with ~1.2 pairs each. Locality reduces the per-window
distinct count and the miss count (adjacent tokens reuse experts, and the cache tier learns
the conversation's routes), and it reduces the chunked path's union by the same amount. What
differs is reuse: with a chunk or span, one copied expert serves every pair that picked it
(up to thousands of tokens); with a 16-token window it serves ~1.2 pairs, and any expert
evicted between windows is copied again. Over 16,384 tokens the span copies the missing set
once; 1,024 windows each touch their own subset. Windowing can tie the floor with perfect
retention; it cannot go below it.

**4.1.2 The GPU falls back to decode-grade expert kernels.** The integer tensor-core matrix
kernel only pays once a call routes enough rows per expert: `docs/deepseek-execution.md`
records IQ1_M needing ~6 rows per expert for down products and >16 for gate/up, reached "from
384 and 1,025 tokens" with 384 experts. A 16-token window has ~1.2 pairs per expert, so
experts run on the vector products (or fill a fraction of each mma tile).

Measured in the engine itself:
- 48-token windows, Q2_0 device experts, 1x A6000: 228-274 tok/s
  (`moe_experts_gguf.cu`, `kDividedVectorChunk` comment).
- Chunked prefill of the same family: 2,837 tok/s on a 3090, 3,806 on two 4090s.
So the windowed path is an order of magnitude slower, not 10x cheaper.

**4.1.3 Per-window fixed costs.** The dense side is read once per window: 3.7 GB for the
Q2_0 release (`docs/flash-experts.md`). On two pipeline stages each card holds half the
layers (1.85 GB); a single 16-token window passes stage 0 then stage 1, so its latency is
~2 ms per stage (~4 ms end to end, about 4k tok/s for an isolated window). Pipelining
windows across stages can overlap the two reads to ~2 ms per window (~8k tok/s) as a
best-case ceiling, but only one link at a time carries a given chunk's experts and every
window pays a stage handoff. On top of that, a wide call synchronises the host per layer per
call: 2,048/16 = 128 windows x 48 layers = 6,144 handshakes per 2K chunk. Strata does not do
this: it keeps 8,192-token chunks and runs the CPU share as jobs of 8 tokens **inside one
expert** (`STRATA_PREFILL_CPU_SHARE_NT`: "the pool runs such an expert as jobs of 8 tokens
that share its weights"), per-expert work units inside a chunk, not model windows.

**4.1.4 Verdict.** Windowing is a decode technique (verify windows of 3-16 tokens exist for
MTP/DFlash/DSpark drafting). Using it for prefill trades away the two things that make
ninfer's prefill fast (matrix-kernel efficiency and per-chunk reuse) for a CPU split that can
be had at chunk width.

### 4.2 Option B -- chunked prefill with a CPU share of experts (chosen, scoped)

Keep the chunk and span machinery; let the CPU take whole experts out of a call's routed set,
computed from pinned RAM, merged through the fixed-point plane. Scoped by the traffic
arithmetic (section 6) to:

- **Phase 1: prompts that fit one chunk** (span == chunk; prompts <= `--prefill-chunk`
  tokens, typically <= 2,048-4,096). Here the decision is per call, no span pre-pass is
  needed, and the economics are positive.
- **Phase 2 (only if Phase 0 measurements justify it): per-span decisions for multi-chunk
  spans**, including the routing pre-pass over the span's chunks (section 5.3).

### 4.3 Option C -- tuning only (fallback)

If Phase 0 shows the bus is not exposed (or is exposed in a way the CPU share cannot
relieve): pin all experts, tune `--prefill-chunk`/span size, keep the new shared
expert-delivery path (`584e28b48`, next layer's experts on their own copy stream), and do
not add this feature.

---

## 5. Detailed design (Option B)

### 5.1 Invariants

1. Artifact format unchanged (`.ninfer` v3/v4 both readable). No converter change.
2. Device experts still run the existing paths; the CPU share only affects host (and, later,
   disk) residency. Device-resident and all-cached cases are untouched.
3. The sum over experts remains order-independent (2^-32 fixed point). The CPU's products are
   added by the family's second stage exactly as today.
4. CPU-computed expert **weights** cross no bus and take no cache slot. Their **activations**
   (D2H) and **products** (H2D) do cross, and are counted in the cost model (5.4, 6).
5. Default behavior on upgrade stays byte-identical unless the feature is enabled (project
   rule: lossless by default).

### 5.2 Numerics contract -- two variants, and what each preserves

**V2 (recommended first cut, opt-in): CPU experts use the vector-kernel arithmetic and the
prompt's last bits may change.** This is exactly Strata's CPU share contract ("Output changes
in the last bits"; forced-token KL against the default path ratio 0.98-1.05, every interval
containing 1) and the same class as any re-blocking. It requires no change to the GPU kernel
choice: the CPU takes whole experts out of the call; the GPU keeps the matrix kernel for the
rest.

What V2 preserves and what it does not:
- Within a given split, the result is deterministic (each side's kernels are deterministic).
- The expert's product now depends on which kernel computes it (CPU vector vs GPU matrix).
  So **the split becomes a numerics parameter**:
  - `device` residency runs the matrix kernel for every expert; `host` with a share runs the
    CPU's experts on the vector-equivalent path. **`device` and `host` no longer agree bit
    for bit under V2.** Drop any placement-invariance claim across device vs host/disk for
    the share mode.
  - An `auto`/`cpu_balance` split that varies between runs can change near-tie tokens between
    runs on the same placement. For reproducible answers, pin the share (fixed
    `--expert-prefill-cpu-share X`) or disable the feature. Document this next to the flag,
    the same way Maya documents `MAYA_GLM_SAME_ANSWERS` and Strata documents its KL.

**V1 (exact against the device path): the GPU runs CPU-eligible experts on the vector
products too.** Then the expert's product is the same whichever side computes it, and
placement invariance (device == host == disk) is restored. This needs the GPU's
vector/matrix split to be a function of pair count for *all* placements (not only when a
share is on), which means relaxing the `divided` gate (`tokens <= kGgufMoeSplitTokens`) and
lifting `kGgufMoeVectorPairs` plus its `static_assert`, and verifying the vector path's
column tiling (`kDividedVectorChunk`) with tens of pairs per expert. Cost: the GPU pays
vector-kernel speed for every eligible expert even when the CPU takes none (measured on the
A6000: the split cost device experts 288.2 -> 267.7 tok/s on 48-token windows and 173.3 ->
176.3 under MTP). V1 is the stricter, slower mode; V2 is the default shape.

Neither variant reproduces the *matrix* kernel's arithmetic on the CPU: matching int8 mma
tile accumulation order and FP32-scaled activation rounding on the CPU is architecture
dependent (mma shapes differ across sm_80..sm_120a) and not worth it.

### 5.3 Granularity: span, not chunk

The span's layer bank is filled once per span with the layer's missing experts (section 2.1).
Consequence:

- A per-chunk CPU decision inside a multi-chunk span saves **nothing** for an expert that any
  other chunk of the span routes to the GPU: that chunk forces the copy anyway, while the
  chunk that put the expert on CPU still paid its CPU time.
- Therefore, for a multi-chunk span, the CPU/GPU decision must be **per span per layer**,
  using the aggregate pair count of each expert over all chunks of the span.
- That needs a routing pre-pass per block over the span's chunks before the layer's experts
  are chosen. Feasible: the span already holds every chunk's residuals/normalized inputs, and
  routing for layer `l` depends only on those inputs and layer `l`'s router. The block loop
  becomes: (a) route every chunk of the span for this block, (b) aggregate pair counts,
  (c) plan the CPU set, (d) copy the GPU's missing experts once for the block, (e) run the
  block's chunks (CPU windows in parallel with GPU copies/compute).
- The cost model for a span decision uses span-aggregate pairs (a span's expert can carry
  hundreds of pairs), so the "fewest pairs first" order applies to the aggregate and the
  T* threshold applies to **span length** in tokens.
- For a prompt that fits one chunk, the span is one chunk: the decision is per call, no
  pre-pass, and T* applies to the prompt length. This is Phase 1.
- Explicitly rejected: per-chunk decisions in a multi-chunk span (mid-span bank churn or no
  saving), and a static per-prompt share chosen before routing (no knowledge of the prompt's
  routes).

### 5.4 Token-windowed CPU jobs and the activation/product traffic

**Buffers as built.** `ExpertCpuOptions::input_bytes` is the BF16 activation plane copied
D2H (`tokens * hidden * 2`; for qwen4_exp `cpu_tokens * kMaxHidden * 2`). Products are FP32
and **pair-indexed**: qwen4_exp's `rank.products` is `cpu_pairs * product_width * 4` bytes
with `cpu_pairs = cpu_tokens * max_top` (`expert_misses.cu` ~line 476); Mistral 5's
`product_bytes(tokens) = selected * tokens * latent * 2` for `selected = top` is the same
per-route size. At 64 tokens that is 6.5 MB per rank; at prompt width it is not.

**Traffic per call per layer** (hidden 2560, `k = 10`, share `x` of missing experts):

| Stream | Bytes |
|---|---|
| D2H inputs (full plane) | `w * 2560 * 2` = 5,120 B/token |
| D2H inputs (only tokens that hit a CPU expert) | `w * 5,120 * (1 - (1 - x)^10)` |
| H2D products, current per-pair-indexed FP32 buffer (all `k*w` pairs) | `k * w * 2560 * 4` = 102,400 B/token |
| H2D products, compacted to CPU pairs, FP32 | `k * x * w * 2560 * 4` = 102,400 * x B/token |
| H2D products, CPU-reduced per-token fixed-point plane (int64 2^-32) | `w * 2560 * 8` = 20,480 B/token |

Concrete sizes:

| Call width | Full D2H plane | Current FP32 product buffer | Compacted FP32 (x=0.25) | Reduced fixed-point plane |
|---:|---:|---:|---:|---:|
| 64 (today) | 0.33 MB | 6.6 MB | 1.6 MB | 1.3 MB |
| 2,048 | 10.5 MB | 210 MB | 52 MB | 42 MB |
| 16,384 | 83.9 MB | 1.68 GB | 420 MB | 336 MB |

So at prompt width the existing buffer geometry is unusable as-is. Required changes:

1. **Compact the product buffer** to the pairs the CPU actually computed: index by a CPU-pair
   ordinal plus a scatter map, instead of the call's pair id. That alone fixes the 4x waste
   at x = 0.25.
2. **Or (better for x above about 0.2) reduce on the CPU into a per-token fixed-point plane**
   (int64, 2^-32, the same encoding the GPU accumulates into), weighted and rounded per pair
   exactly as `moe_weighted_rows` does, and H2D only that plane; the GPU adds it integer to
   integer into its own plane. Break-even against compacted FP32 is `k*x*4 = 8` (x = 0.2).
   A per-token plane also needs no scatter map and only the touched tokens.
3. **Filter the D2H input** to tokens that route to at least one CPU expert (factor
   `1 - (1 - x)^10`; 0.65 at x = 0.10, 0.97 at x = 0.25), or send q8-quantized activation rows
   if the CPU's q8_1 quantization is done on the GPU and the 1-byte codes are sent instead of
   BF16 (halves D2H again; the CPU already quantizes q8_1 bit-exactly, so the codes could be
   shared rather than recomputed).
4. **Tile CPU work by token windows** (64 tokens recommended; 32 with a small pool) so the
   CPU buffers, the D2H copy and the accumulate steps stay bounded regardless of chunk or
   span width. The CPU kernels already take arbitrary `columns`; `GgufCpuActivation` already
   takes `tokens` columns. This is planner/buffer work, not new kernels.
5. CPU job granularity on the CPU side stays at its current group size (the AVX2 row kernels
   work in groups of columns; the 256-bit VNNI rows' 8-token groups are not available on this
   host, so do not rely on them for sizing).

Existing sizes to update in code: `ExpertCpuOptions::input_bytes`/`product_bytes`, qwen4_exp
`expert_misses.cu` lines ~438-477 (`input_bytes`, `rank.products`, `host_m`), and the
`ExpertCpuProducts::Work`/`Done` interface (5.7).

The planner charges the activation traffic a split actually makes: `ExpertSplit::prompt_d2h_suffix`
counts each busy token window's whole BF16 plane once (the last window only as wide as the call),
so a small share whose tokens fall in a few windows pays for those windows rather than the whole
input plane above. Window-granular skipping remains the shipped filter; per-token filtering within
a window is the open 5.4 item.

The window also sets the CPU's *weight* traffic: the matrix kernel reads an expert's whole gate, up
and down once per job whatever its row count, so an expert reads its weights once per window it
takes a token in -- about once per pair when pairs are sparse. `ExpertSplit::clamp_prefill_window`
bounds the width (default 64; `NINFER_PREFILL_CPU_WINDOW` forces one for A/B runs), and a window as
wide as the call is the expert-major shape this section's cost model assumes: one weight read per
expert per block of `kGgufCpuVectorTokens` of its tokens, cost in `cpu_work` rising with the expert's
pairs instead of multiplying by them. That block width is the vector rows' own: they compute an
activation of at most 16 tokens in one weight pass and take the scalar rows past it, measured fifty
times slower a token, so one job of 17 tokens costs more than one of 16 and one of 1.

### 5.5 Planner and cost model

**Order: fewest pairs first.** Copy cost per expert is `s_e / B_link`, constant in the
expert's pair count; CPU cost grows with pairs (`weight reads + pairs * per-pair compute`, and
re-reads of the weights every column group). Saved copy bytes per CPU-second is therefore
strictly decreasing in `pairs_e`. Taking the fewest-pair experts first (a) saves the same bus
bytes for the least CPU work, and (b) removes from the GPU exactly the under-filled mma tiles,
where the matrix kernel is least efficient. This matches the existing code (`order` sorted
descending, CPU takes the tail; "A fixed share gives the CPU the experts with the fewest
pairs").

**Stopping rule: makespan balance, not marginal equality.** With CPU work and GPU+DMA work
running concurrently, the call's time is `max(T_CPU(x), T_GPU_DMA(x))`. Choose `x` to balance
them, where

- `T_GPU_DMA(x) = (copy bytes of the (1-x) GPU experts) / B_link + T_GPU_compute(1-x)`,
- `T_CPU(x) = (CPU product time of the x experts' pairs) + T_D2H(x) + T_H2D(x)`, with T_D2H the
  busy windows' BF16 planes that split copies (5.4) and T_H2D its compacted products,

and the split cannot exceed the traffic threshold `T*` (section 6): if the call/span is wider
than T* at the chosen x, no share pays, because the activation/product traffic outweighs the
copy saved. `cpu_balance` already fits two lines and picks "the split whose copies and CPU
products end soonest"; extend it to include the D2H/H2D terms and the per-pair CPU term
(today's `ExpertSplit::cpu_work` is per-expert with a pair count argument; a per-pair slope
is needed at span width where pairs range from a handful to hundreds).

**Cold start and prompt-length variance.** The auto model has no samples on the first call
and varies with prompt length. Proposal:

- First call and until a minimum sample count exists: share = 0 (off) for `auto`; a fixed
  `--expert-prefill-cpu-share 0..1` always applies (and is the way to get reproducible
  answers).
- Fit per-call from that call's own copy bytes, aggregate pairs and the last fitted lines, so
  a 128-token prompt and a 16K prompt get different `x` from the same model.
- Keep the existing damping (`a sample counts at most four times or a quarter of its line's
  value`) and the existing side-starved fallback (a side unused for 8 calls takes one expert).
- Hysteresis: avoid re-picking `x` for every call within a span (the span decision is per
  span per layer, 5.3).
- A CPU ceiling: cap `x` so `T_CPU(x)` cannot exceed `T_GPU_DMA(x)` by more than a small
  margin even if the fitted lines are stale.
- Expose `--expert-prefill-cpu-share auto|0..1` (separate flag; do not silently change
  `--expert-dma-share`'s narrow-call meaning). Off by default in the first release; `auto`
  enables the fitted rule.

### 5.6 Scheduling, delivery and overlap

- GPU copy rounds are partitioned by **experts** (per call, half the staging per round); CPU
  work is partitioned by **tokens**. There is no per-window copy round. The actual overlap
  is: the CPU's token windows for a call run concurrently with (a) the GPU's copy rounds for
  that call, (b) the GPU's matrix-kernel compute for the call once its copies land, and
  (c) the next layer's copy stream (`584e28b48`, `--expert-prefill-buffers 2`). The planner's
  makespan balance (5.5) is what makes (a) and (b) overlap useful.
- At chunk width the whole chunk's activations for a layer are available once the previous
  layer finishes, so CPU windows can start immediately after the D2H copy; for a span, the
  per-block routing pre-pass (5.3) produces the aggregate pairs before the copies start.
- `ExpertDelivery` already distinguishes "a call that comes with the CPU's operands" and a
  wide call "leaves the next layer's misses to the CPU and the bus by the measured split
  instead of bringing in the whole layer" (`src/core/expert_delivery.h`). The prefill share is
  the same path with `cpu_tokens` raised and the compaction/plane options added.
- CUDA graphs: none on the prompt path; no interaction beyond `kReadAheadMissTokens`.

### 5.7 Per-family integration

| Family | Executor / prompt path | CPU driver | Notes |
| --- | --- | --- | --- |
| Flash-Next, Qwen4-35B-A3B | `src/models/qwen4_exp/executor.cpp`, `expert_misses.{cu,h}` | GGUF path in `expert_misses.cu` (uses `ops/moe_experts/gguf_expert_cpu*`) | First target; gates in `moe_experts_gguf.cu`, `moe_latent_gguf.cu` |
| Mistral 5 | `src/models/mistral5/executor.cpp` | `cpu_experts.cpp` + `cpu_rows_avx2/avx512.cpp` | Single GPU, no TP; same pattern |
| Inkling 2 | `src/models/inkling2/executor.cpp` | `cpu_experts.cpp` | |
| Gemma 4, Flint, Hy4-Flash | respective `executor.cpp` | `cpu_experts.cpp` | |
| DeepSeek-V4.1 | `src/models/deepseek_v41/executor.cpp` | `cpu_experts.cpp` | No CPU share under TP today |
| Qwen3.5/3.6/3.8 dense+MoE | `src/models/qwen3_5/execution/expert_runtime.cpp` | shares `ops/moe_experts` | |

Interface change: `ExpertCpuProducts::compute(Work)` takes the whole call (`ids`, `inputs`,
`products`) and returns `Done{bytes, microseconds}`. To window and compact, either add a token
range + CPU-pair scatter map to `Work`, or call `compute` per window with a compacted `ids`
slice and a products buffer sized for that window. The second is less invasive for the
families that already group pairs (`mistral5` groups by expert with `kCpuColumns`).

Also `src/ops/moe_experts/moe_experts_gguf.cu` (`divided` gate and workspace sizing),
`src/ops/linear/gguf/ggml_bridge.{cu,h}` (split call, masking helpers), and the executor
prompt/span loop in `qwen4_exp/executor.cpp` for the per-span routing pre-pass (Phase 2).

### 5.8 Limits and interactions

- **Device-resident experts and models that fit in cache**: nothing to share; the planner
  must disable itself (the narrow path already skips the share when the cache holds every
  expert of the layer).
- **Tensor parallelism**: CPU share is off under TP today for DeepSeek; keep that rule, and
  note TP also reads nothing ahead. Pipeline stages (`--devices 0,1`) are the supported
  2-GPU layout for host experts; each stage owns its layers, so each stage needs its own
  CPU pool and the span's blocks alternate links (section 1.2 and 6).
- **Disk experts**: the 9-64-token share already covers disk experts for some families (the
  CPU reads from the file); for prompt chunks the windowed CPU reader would read the same
  file bytes the copy would have read. Phase 2.
- **Native (non-GGUF) artifacts**: `--expert-dma-share < 1` on native host banks is
  documented as experimental and not numerically qualified; Flash-Next native ("groupwise")
  experts are excluded from CPU share in `auto`. Out of scope.
- **Cache admission**: CPU-computed experts enter the cache only via tier rounds (existing
  rule); a prompt's routes join the tier counts scaled to decode steady state, so a long
  prompt never outweighs the reply.
- **Concurrency**: at `--max-concurrency > 1`, the prompt share applies per admitted prompt
  pass; the CPU pool is shared with the decode share.

### 5.9 Interface, logging, metrics

- New flag: `--expert-prefill-cpu-share auto|0..1` (off by default in the first release).
- Startup log: pool size (already), the share ceiling, the fitted lines; one debug line per
  prompt call with experts taken, pairs, bytes avoided, D2H/H2D bytes, microseconds.
- Counters: `cpu_routes` (pairs the CPU computed) and `transferred_bytes` (expert bytes
  copied to the devices) exist in the request log. Add prompt-phase D2H/H2D byte counters so
  the operator can compute bytes saved vs bytes spent per prompt (the key tuning metric, and
  the way to check section 6 on any card).

### 5.10 Numerics and testing gates

- Per family: perplexity A/B with share on/off on the standard corpora
  (`ninfer-perplexity --quick`), published next to the other precision options.
- Under V2: golden updates and a greedy-token comparison against a no-share run within the
  expected near-tie band (not bit-identical). Explicitly test that `device` and `host` differ
  (expected) and that a fixed share is reproducible run to run while `auto` may not be.
- Under V1: placement equality (device == host == disk) must pass.
- Re-run the existing placement checks only for the modes that claim them.

---

## 6. Performance model and expected payoff

Fixed link: use **25 GB/s** for a single PCIe 4.0 x16 pinned DMA link; 25-50 GB/s aggregate
when both pipeline stages transfer concurrently. Cache `C` from a 38 GB VRAM budget
(Flash-Next: C ~ 512/512 for Q2_0, ~373 for IQ3_XXS, ~202 for UD-Q5_K_XL).

Span copy (the floor), at 25 GB/s:

| File model | Copies per 16K span (all layers) | Bytes/token | Copy time per token | At 50 GB/s |
|---|---:|---:|---:|---:|
| Q2_0 | 0 (cache holds all) | 0 | 0 | 0 |
| IQ3_XXS | ~14.1 GB | 0.86 MB | 34 us | 17 us |
| UD-Q5_K_XL | ~59.5 GB | 3.6 MB | 144 us | 72 us |

A 3.5k tok/s prefill spends 286 us/token. So span copies are ~12% (IQ3_XXS, single link) to
~50% (Q5_K_XL, single link) of the step if unoverlapped; the next-layer copy stream and
double-buffered banks hide part of it. For a **2K prompt** (one chunk = one span), the whole
missing set is copied once over 2,048 tokens: Q5_K_XL 59.5 GB / 2,048 = 29 MB/token = 1.16 ms
per token at 25 GB/s, which is why the measured 3,208-token IQ3_XXS prefill (1,606 tok/s,
0.62 ms/token) matches the ~1.9 s cold copy.

Net traffic of a CPU share with share `x` (per layer, per call/span of `w` tokens):

```
saved   = x * (E - C) * s
spent   = w * [ k*x*hidden*4 + hidden*2*(1 - (1-x)^k) ]        (compacted FP32 products)
        = w * [ hidden*2*(1 - (1-x)^k) + hidden*8 ]            (CPU-reduced fixed plane)
T*      = saved / spent_per_token
```

With hidden 2560, k 10:

| File, x=0.1 | saved per span/layer | spent per token (compacted FP32 + filtered D2H) | T* (byte threshold) |
|---|---:|---:|---:|
| IQ3_XXS (E-C=139, s=2.12 MB) | 29.5 MB | 13.6 KB | ~2,200 tokens |
| UD-Q5_K_XL (E-C=310, s=4.0 MB) | 124 MB | 13.6 KB | ~9,100 tokens |

At `x = 0.25` the per-token spend rises to ~30 KB, but the saved bytes rise with it, so the
byte threshold barely moves: IQ3 ~2,400 tokens, Q5 ~10,200 tokens. T* is almost independent
of `x` while both sides are linear in `x`; the input term saturating only nudges it upward.
Link bandwidth does not enter this byte threshold. It enters the *time* balance: with two
links (50 GB/s) the copy time the CPU competes with halves, so a given CPU rate can take a
larger share at the same chunk width, but the byte ceiling is unchanged. On this host the
makespan constraint is the uncertain one (section "CPU capacity" below) and Phase 0 must
measure it. The byte threshold is what disables the share for long spans regardless of how
fast the CPU turns out to be.

So on this rig:

- **2K prompts/chunks**: share pays (T* > 2,048 for Q5 at both link counts; for IQ3 at single
  link only). This is where to enable it.
- **8K-16K spans**: share is traffic-negative for IQ3-class, marginal-to-negative for
  Q5-class. It should self-disable via the T* ceiling.
- **Long-prompt prefill** (the 3.5k vs ninfer comparison): not addressable this way. The gap
  to close there is copy overlap (next-layer stream, span length, `--prefill-chunk`), not
  CPU compute.

Cross-check with Strata's rule: `F` = copy time of the chunk's missing experts on the link
(Q5_K_XL, 59.5 GB at 25 GB/s = 2.38 s = 2,380 ms), `T* = 3.4 * F = 8,092` tokens; at 50 GB/s
`F = 1,190 ms`, `T* = 4,046`. IQ3_XXS at 25 GB/s: `F = 565 ms`, `T* = 1,921` -> clamped to
the 3,072 floor. Strata's rule is a *time* bound (`F` grows as the link slows), while the
byte threshold above is link-independent; they land in the same range (a few thousand
tokens) and both explain the 3,072 default and why the share is not armed for 8,192-token
chunks on a fast link.

CPU capacity on this host: the `Avx2` backend (1.2). Phase 0 must measure pairs/s on the
EPYC (a microbenchmark over 4 MB Q5_K experts at 1-16 columns per expert). This is a real
constraint, not a formality: at an estimated 10-40k pairs/s the whole 2,048-token chunk
(20,480 pairs) is 0.5-2 s of CPU time against a ~0.6 s GPU step, so the CPU rate caps `x`
at roughly 0.1 (10k pairs/s) to 0.3 (40k pairs/s) on this box. A byte-positive share is
typically `x = 0.1-0.25`, so the measured rate decides whether the feature is usable at all;
the planner's makespan balance (5.5) caps `x` at whatever the measurement allows, and if the
CPU is too slow the feature correctly does nothing.

Measured anchors that bound the payoff:

- 4090, IQ3_S host experts, 65K context: CPU share cut bus bytes per token 172.5 -> 85.8 MB
  (59 threads) and decode rose 68.4 -> 71.1 / 74.2 tok/s.
- A6000, 48-token windows, host experts, 12 GiB cache: 77.3-78.9 vs 44.6-44.9 tok/s with the
  9-64-token split; with the 34.1 GiB auto cache, no gain (168-177 vs 174 tok/s).
- Rule of thumb: **the share pays exactly when the bus binds and the CPU has spare cores; it
  does nothing once the working set fits VRAM, and at wide spans the activation/product
  traffic cancels the saving.**

---

## 7. Risks and mitigations

| Risk | Mitigation |
| --- | --- |
| Feature is traffic-negative on long prompts (the case the operator actually cares about) | Phase 0 recomputes section 6 with measured numbers; the T* ceiling disables the share automatically; docs state it is a short-chunk feature |
| Numerics drift from the opt-in share (V2 is a last-bit change; `auto` may vary run to run) | Opt-in flag, default off; fixed-share mode for reproducibility; measure KL and perplexity per family; document alongside `--prefill-cublas`; golden updates |
| Vector path at >8 pairs per expert (V1 only) untested | Keep V2 as the shipped shape; treat V1 as a separate change with its own oracle tests |
| Per-chunk split inside a multi-chunk span saves nothing / churns the span bank | Phase 1 scoped to single-chunk prompts; Phase 2 requires the per-span routing pre-pass (5.3) |
| Activation D2H + product H2D traffic silently outweighs the saving | Counted in the planner; D2H/H2D counters; compacted products or CPU-reduced fixed-point plane (5.4) |
| Host CPU contention on a shared node (no CPU limit in `02-llama-swap.yaml`; other pods) | Respect cgroup quota if one is added; keep the pool quota-aware; `auto` backs off when the pool is busy; spinning workers must not steal the GPU-issue thread (the default leaves one usable CPU in eight free) |
| Workspace explosion (product/input buffers) | Windowed CPU jobs; compacted/plane buffers; cap `product_bytes` per call |
| Per-family maintenance (6+ families with CPU drivers) | First cut only `qwen4_exp`; other families later and only if measured |
| CPU slower than modelled on this host (AVX2 only) | Phase 0 benchmark; planner uses measured pairs/s |

---

## 8. Phased plan and effort

| Phase | Scope | Estimate |
|---|---|---:|
| 0. Diagnostics | Measure on the operator's box: `transferred_bytes` per prompt token, D2H/H2D counters, startup span line, `--prefill-chunk` and cache sweeps, an AVX2 CPU-expert microbenchmark (pairs/s per format); recompute section 6; go/no-go | 1-2 days |
| 1. Single-chunk prompts, qwen4_exp | Compacted products or CPU-reduced plane (5.4); token windows; `stage_wide` planner (per-pair slope, makespan balance, fewest-pairs order already there, T* ceiling, cold start); lift `kCpuMissTokens` for prompt width; flag, logs, counters | 5-9 days |
| 2. Validation | Perplexity A/B, token tests, fixed-share reproducibility, 1K/2K/4K benchmarks, cache sweep, thread sweep | 5-8 days |
| 3. Other families | Mistral 5, Inkling 2, Gemma 4, Flint, Hy4, DeepSeek, Qwen3.5, single-chunk prompts | ~2-3 months total, incremental |
| 4. Multi-chunk spans (Phase 2 of the feature) | Per-span routing pre-pass and per-span split (5.3); only if Phase 0 or Phase 2 measurements show a win on this rig | 2-4 weeks |

Rough total for Phase 1-2 on the first family: 2-4 weeks implementation plus 1-2 weeks
validation for someone familiar with the codebase.

---

## 9. Test plan

- Unit: per-format CPU row kernels against the GPU vector kernel (existing oracle harness);
  fixed-point accumulation across window orders (associativity); planner split lines
  (fewest-pairs order, makespan balance, T* ceiling, cold start); buffer sizing and compaction
  for window sizes 32/64/128; D2H/H2D byte accounting.
- Integration: prompts of 64/512/1,024/2,048/4,096 tokens with share 0 / 0.25 / 0.5 / auto.
- Numerics:
  - V2: fixed share reproducible run to run; greedy tokens against no-share within the
    documented near-tie band; `device` vs `host` expected to differ (assert they do, so the
    claim is not silently reintroduced); perplexity A/B per family.
  - V1 only: placement equality (device == host == disk).
- Performance: prompt tok/s at 512/2K/4K/8K/16K with all-pinned host experts, partial cache,
  disk; `transferred_bytes` and D2H/H2D bytes per prompt token; CPU thread sweep; confirm the
  share turns itself off above T*.
- Regression: default path (feature off) yields byte-identical results to the previous build
  for the existing test corpus.

---

## 10. Open questions

1. Should the flag be new (`--expert-prefill-cpu-share`) or extend `--expert-dma-share`? A
   new flag keeps the default path stable and narrow-call semantics unchanged.
2. V2 (opt-in last-bit change, recommended) or V1 (exact vs vector, slower GPU for eligible
   experts) as the shipped contract?
3. Whole-expert granularity or per-pair splitting inside one expert (Strata's 8-token jobs
   across CPU/GPU for the same expert)? Whole experts avoid the vector/matrix agreement
   problem; per-pair splitting needs V1.
4. Compacted FP32 per-pair products or a CPU-reduced per-token fixed-point plane (crossover
   about x = 0.2; the plane also needs a GPU kernel to add it into the existing plane)?
5. Is D2H activation sharing possible (GPU quantizes q8_1 and sends the 1-byte codes the CPU
   would quantize anyway), halving D2H input bytes?
6. For multi-chunk spans: does the per-span routing pre-pass fit the span's memory budget
   (the span already holds the residuals/normalized inputs and the scoring routes), and does
   the decision interact with lent banks between prompts?

---

## 11. References (all paths relative to the ninfer-all checkout)

Code:
- `src/core/expert_delivery.{h,cu}` -- delivery, banks, spans, CPU operands, fixed-point merge
- `src/core/expert_tier.h` -- cache slots and rounds
- `src/core/cpu_spin_pool.{cpp,h}` -- CPU pool
- `src/core/file_read_pool.{cpp,h}` -- disk reads on 8 threads (commit `642e4df2b`)
- `src/models/qwen4_exp/expert_misses.{h,cu}` -- wide/narrow split, `stage_wide`, planner,
  `input_bytes`/`rank.products` sizing, CPU `compute()`
- `src/models/qwen4_exp/executor.cpp` -- prompt path, spans, chunks
- `src/ops/moe_experts/moe_experts_gguf.cu`, `moe_latent_gguf.cu` -- MoE kernels, `divided` gate
- `src/ops/moe_experts/gguf_expert_cpu*.{cpp,h}`, `gguf_cpu_tables.h` -- CPU expert kernels
  (`automatic_backend()` -> Avx2 on Zen 2)
- `src/ops/basic_sources.cmake` -- per-TU CPU flags (`-mavx2 -mfma -mf16c -ffp-contract=off`)
- `src/ops/linear/gguf/ggml_bridge.{cu,h}` -- `moe_sort_routes_split`, masks, `moe_weighted_rows`,
  fixed-point sums
- `include/ninfer/ops/moe_experts.h` -- `kGgufMoeVectorPairs = 8`, `kGgufMoeSplitTokens = 64`
- `include/ninfer/expert_limits.h` -- `kMaxExpertsPerToken = 16`
- per-family `src/models/*/cpu_experts.cpp`, `mistral5/cpu_rows_{avx2,avx512}.cpp`

Docs:
- `docs/flash-experts.md` -- expert cache, CPU share, prompt spans, measured reads
- `docs/flash-performance.md` -- placement tables, CPU share measurements
- `docs/options.md` -- `--prefill-chunk`, `--expert-residency`, `--expert-dma-share`,
  `--expert-cpu-threads`, `--expert-prefill-buffers`
- `docs/deepseek-execution.md` -- prompt spans, matrix-kernel row thresholds
- `docs/maintainer/quality-trade-experiments.md` -- precision option costs
- `docs/maintainer/release-process.md` -- rolling date.N releases
- `docs/qwen4-35b-a3b.md`, `docs/qwen4-performance.md`, `docs/qwen4-validation.md`

Strata (for comparison of the CPU prompt share):
- `docs/SETTINGS.md` (`STRATA_PREFILL_CPU_SHARE`, `_MAX`, `_NT`, `_AUTO` rule)
- `docs/QUANTS.md`, `docs/HOW_IT_WORKS.md`, `docs/MULTI_GPU.md`, `docs/DETAILS.md`
