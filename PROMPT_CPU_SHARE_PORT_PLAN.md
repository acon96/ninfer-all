# Prompt-width CPU expert share: porting plan

Working plan for giving the other families the prompt-width CPU expert share that Qwen3.8-Flash-Next
has today (`--expert-prefill-cpu-share`: a share of a prompt call's missing experts computed on CPU
threads from the stored GGUF blocks, one job per expert per window, in windows of
`ExpertSplit::clamp_prefill_window` tokens). Temporary: remove when the port lands.

Companion documents: [CPU prefill offload design](CPU_PREFILL_OFFLOAD_DESIGN.md) (the Flash-Next
design), [the work plan](PREFILL_CPU_OFFLOAD_WORK_PLAN.md) (its history, G/H items),
[docs/flash-experts.md](docs/flash-experts.md) (the shipped behaviour).

## 1. What the Flash-Next work actually consists of

Five separable pieces, in the order that makes each portable:

| # | Piece | Where it lives now | Portable home |
|---|---|---|---|
| 1 | Window planning: window width, per-suffix D2H bytes, the cap on a call's compacted product rows, the CPU-count estimate from clean CPU phases | `core/expert_split.{h,cpp}` (`clamp_prefill_window`, `prompt_pair_rows`, `prompt_d2h_suffix`, `cpu_count_prompt`) | already shared; no per-family fork |
| 2 | The delivery contract for prompt width: `ExpertCpuProducts::prompt_windowed()`, `compute_window()`, `ExpertCpuOptions::prompt_window` (the window's D2H input slice, quantized activations and compacted products) | declared in `core/expert_delivery.h:55-120`; **no family implements it** | already shared: this is the seam to implement |
| 3 | Window copies off the expert-copy queue (the 30-60 ms stall: a busy window's D2H queued behind the round's expert H2D on the shared copies stream) | `expert_misses.cu`'s own `rank.window_copies` stream | belongs in `core/expert_delivery.cu` beside `copies`/`ahead_copies` (`:403`, `:812`) |
| 4 | Keeping every CPU product inside the vector rows' width: the rows take the scalar path past `gguf_cpu_vector_tokens()` (16 by default), ~40x a token | `expert_misses.cu` cuts each expert's tokens into blocks of that width | belongs in `ops::gguf_cpu_rows` itself, so no caller can fall off it (work plan H4/H5) |
| 5 | Timing that the planner can use: per-phase CPU time (`quantize`, `gate_up`, `middle`, `down`), the widest expert's fan-in, jobs and windows in the debug line; feeding only product phases to the estimator | `expert_misses.cu`'s `PromptTiming` | a small shared timing record in `core/expert_delivery.h`, filled by each family's `compute_window` |

Pieces 1 and 2 are the reason the port is per-family work rather than a rewrite: the planner and the
interface already exist in `core`. Pieces 3 and 4 are the two generic fixes to land **first**, because
every family needs them and neither is family-specific.

## 2. Phase 0 — shared prerequisites (do before any family port)

- [x] **P0.1 Tile inside `ops::gguf_cpu_rows`.** Split a call whose tokens exceed the width in force
      into blocks of it, so the scalar fallback stops being a throughput cliff for every caller. This
      is the same split the Flash-Next prompt share does by hand today, and the shipped test already
      asserts the split is lossless (`test_gguf_expert_cpu`'s blocked-versus-whole cases). It also
      removes the cliff the other six families are open to **today**: each builds one job per expert
      over the whole call (`gemma4/cpu_experts.cpp:97` `job.input.fit(int(n), hidden_)` with `n` its
      pairs, and the same shape in `flint`, `inkling2`, `hy4_flash`, `deepseek_v41`, `mistral5`), and a
      64-sequence batch with an MTP or DSpark draft puts 17 or more pairs on one expert routinely.
      With this in, the per-family ports need no blocking code of their own.
      Keep `rows_scalar` as the reference path; do not raise `kGgufCpuVectorTokens` past 16 here
      (H5: Q3_K's vector rows are not bit-qualified above 16 tokens).
- [x] **P0.2 A window copy route in `core/expert_delivery.cu`.** Give prompt-window D2H/H2D their own
      stream (or queue, with `ExpertDeliveryOptions::copy_kernel`) so a window never waits behind the
      round's expert copies. Verify both copy routes (`copy_kernel` on and off) and record wall-CPU
      per window, the way the Flash-Next debug line does; the stall this fixes was invisible until the
      CPU and wall times were printed side by side.
- [x] **P0.3 Audit the window plumbing that `ExpertCpuOptions::prompt_window` already implies** — the
      input slice, the quantized activations and the compacted products of a window — and fill what is
      missing in core rather than in a family. The Flash-Next path keeps these buffers alive across
      windows and calls (`pw_jobs`, activation buffers, `GgufCpuActivation::fit`); the same persistence
      should be core's, not six copies of it.
- [x] **P0.4 Shared phase timing.** Move the `quantize / gate and up / middle / down` timing record
      into `core/expert_delivery.h` and give `ExpertSplit::cpu_count_prompt` the same input contract
      (product phases only, never a wall time that contains a stall). One debug-line shape for all
      families: pairs, experts, jobs, windows, widest expert, bytes avoided, D2H/H2D, CPU and wall ms,
      the four phases, and the rounds' host enqueue.

## 3. Phase 1 — the first port as the template

Order by how little the family has to change:

1. **Mistral 5 Nano** — already has host and disk expert placements with expert parallelism over them
   (`mistral5/executor.cpp:732-760` `plan_ranges`, `expert_ranges()`), GGUF CPU products
   (`mistral5/cpu_experts.cpp`), and `ExpertDelivery`. Nearest to the Flash-Next shape.
2. **DeepSeek-V4.1-Flash** — same expert-parallel-over-host-or-disk design
   (`deepseek_v41/executor.cpp:532-544`), prompt chunks of 2048 to 4096, so a prompt-width share has
   real work at once.
3. **Gemma 4 26B-A4B**, 4. **Flint**, 5. **Inkling 2 Mini** (loop: see §4), 6. **Hy4-Flash**.
7. **Qwen3.5-core native MoE** last: its CPU share is an Op (`ops/sparse_moe/streamed_cpu.cpp`), not a
   family module, so the port lands in the Op and serves every Qwen3.5-core family at once.

Per-family checklist (each one commit, with its tests and docs):

- [x] `prompt_windowed()` → true; implement `compute_window()` from the family's existing per-expert
      job code, with the window's token slice instead of the call's rows. (Mistral 5 and
      DeepSeek-V4.1 done; the remaining families below.)
- [x] Feed `ExpertCpuOptions::prompt_window` from the same place the family reads its other
      `--expert-*` options; default it off, and reuse `ExpertSplit::clamp_prefill_window` and
      `prompt_pair_rows` rather than local constants. (Mistral 5 and DeepSeek-V4.1 done; both take
      the built-in 64-token window.)
- [x] Plan the share with `ExpertSplit::cpu_count_prompt` plus `prompt_d2h_suffix` so a suffix's busy
      windows charge their own D2H bytes (the Flash-Next estimator fix). (Done in
      `core/expert_delivery.cu`'s `cpu_share_prompt`, shared by all windowed families.)
- [x] Keep the fixed-point 2^-32 merge as the only place the products land; a window's products and a
      decode call's must not use different accumulation. (DeepSeek-V4.1 merges window rows into the
      same 2^-32 sums; Mistral 5's products are the decode products' very rows.)
- [x] Emit the shared debug line (P0.4) and add the family's line to its execution doc. (One shared
      line in the delivery; `docs/mistral5.md`, `docs/deepseek-v41.md`, `docs/options.md` and
      `docs/flash-experts.md` updated.)
- [x] Tests: see §5. (Mistral 5 and DeepSeek-V4.1: `test_cpu_experts.cpp` in each family's test
      directory, CPU-only; the GPU-side checks below still pending for these two.)

## 4. Per-family deltas worth knowing before starting

| Family | Expert matrices | Prompt width today | Port watch-outs |
|---|---|---|---|
| Mistral 5 Nano | GGUF `[gate; up]` + down, host/disk banks and cache | host/disk chunks already wide | expert ranges per rank (`plan_ranges`) and the cache's share of the routing; `hot` placement measured slower |
| DeepSeek-V4.1-Flash | stored IQ1/IQ2 blocks, `gate_up` + down | 2048-4096 | CPU threads already compute a share of a decode call's misses from stored blocks: reuse that path, do not add a second GGUF reader; engram and DSpark draft interplay |
| Gemma 4 26B-A4B | `[gate; up]` rows of `hidden`, down rows of `width` | 2048 chunks | one job per expert over the whole call (`cpu_experts.cpp:97`) → P0.1 applies directly; vision tower runs on the same host threads as an option |
| Flint | same shape as Gemma 4 | 2048 chunks | GLM-4.7 tool-call markup irrelevant; its windowed-attention KV formats irrelevant |
| Inkling 2 Mini | GGUF blocks, 24 stored layers run as 48 visits | 2048 chunks | **a window is per visit**: a stored layer's three visits have their own keys, values and convolution histories, so a prompt window's jobs must be built per visit or the share silently takes only one visit's pairs |
| Hy4-Flash | GGUF host/disk banks | 2048 chunks | refuses `--tensor-parallel` off-device today (§6) |
| Qwen3.5-core (native MoE) | native banks plus GGUF for the CPU Op | `--prefill-chunk 4096` documented for host/disk experts | the CPU share is `ops::sparse_moe::streamed_cpu`: the port lands in the Op layer; resident-MTP experts stay on the device |

Two things every family inherits for free and must not re-implement: window planning (piece 1) and
bit-exactness (`ops::gguf_expert_cpu` reproduces the GPU products bit for bit; the merge is
order-independent), so a family's port never changes a bit of output.

## 5. Verification contract per port

- Existing per-family CPU-share tests, widened to prompt width: the same pairs through the GPU route
  and the CPU route must give **identical bits** (their current decode-width pattern, with a window of
  256, 1024 and 4096 tokens and a hot expert above the vector width).
- `test_expert_split` — planner cases: window clamping, the per-suffix D2H table, the product-row cap,
  and clean samples keeping the chosen share.
- `test_gguf_expert_cpu` — blocked-versus-whole at every width the family uses (already in tree).
- End to end, temperature 0, share off versus share on: **identical text**. This is the gate before any
  measurement is quoted.
- No GPU in the development container: compile plus the CPU-only tests here, GPU qualification on the
  operator rig, per the existing convention.

## 6. Tensor parallelism with host-resident experts

Today this combination is refused at load in five families and required in two:

| Family | `--tensor-parallel` with `--expert-residency host\|disk` | Guard |
|---|---|---|
| Qwen3.8-Flash-Next | refused, needs `device` | `qwen4_exp/model.cpp:1577-1581` |
| Qwen3.5-core | refused, needs `device` | `qwen3_5/load/text.cpp:520-523` |
| Gemma 4 / Flint / Inkling 2 / Hy4-Flash | refused, needs `device` | `gemma4/model.cpp:196`, `flint/model.cpp:124`, `inkling2/model.cpp:160`, `hy4_flash/model.cpp:137` |
| DeepSeek-V4.1-Flash | the opposite: TP **requires** host or disk | `deepseek_v41/executor.cpp:532-538` |
| Mistral 5 Nano | both routes exist: device experts (`model.cpp:149`) and host or disk experts (`executor.cpp:733-742`) | — |

So this is a documented capability split, not a Flash-Next defect: the engine has two mutually
exclusive multi-GPU designs for MoE — divide **device** expert banks (Flash-Next, Qwen3.5-core,
Gemma 4, Flint, Inkling 2, Hy4-Flash) or divide **host/disk** experts across ranks with each rank's own
banks, cache and copies (DeepSeek-V4.1-Flash, Mistral 5 Nano).

Why Flash-Next cannot simply take the second design:

- `qwen4_exp`'s `bind_moe` decides host residency inside its per-expert loop
  (`model.cpp:738-776`: `PinnedOrFiles` / `Registered` / `Host`, plus the `located_*` file placements),
  and that loop only runs when `split.empty()`. Under a split it binds device runs through
  `bind_expert_shares` (or latent groups) instead, so nothing binds "rank r reads experts [a, b) of
  this layer from pinned host memory or the files".
- The family has no `ExpertBanks`/`ExpertDelivery` at all — its off-device path is the self-contained
  `expert_misses.cu`, which is per **stage** rank (each stage owns whole layers, all of a layer's
  experts, its own device cache) and has no notion of a rank owning a run of experts within a layer.
- Routing semantics are already a known obstacle: `--expert-route-bias` is refused under
  `--tensor-parallel` because "tensor-parallel devices would each route by their own cache"
  (`executor.cpp:2070-2076`). With each rank caching only its own run, per-rank routing choices would
  diverge; a decision has to be made about who chooses the experts of a layer.

To lift the guard, the work is (roughly, in order): per-rank expert ranges sized by each rank's free
device memory and bus the way `mistral5/executor.cpp:plan_ranges` does it; a host-residency variant of
`bind_expert_shares` (or moving the family onto `core::ExpertDelivery`, which is the larger and cleaner
of the two and also gives it pieces 2, 3 and 5 for free); per-rank miss instances limited to the rank's
run; one routing decision per layer (rank 0 chooses, or a fixed shared cache policy) so the experts a
token takes do not depend on which card answered first; the ranks' expert parts merged through the
family's existing TP partial-sum transport (`tensor_parallel_transport`,
`tensor_parallel_prompt_partials`) with the fixed-point merge keeping its order-independence; per-rank
D2H/H2D sizing and cache sizing; then docs (`docs/server-options.md:223`, the tensor-parallelism guide)
and schema/CLI tests.

The supported alternative today on two cards with host experts is pipeline staging
(`--devices 0,1 --stage-layers …`), where each stage keeps host residency for the layers it owns.

## 7. Open questions

1. Does the port keep a per-family option name, or does `--expert-prefill-cpu-share` become the one
   engine-wide flag once two families have it?
2. Should the window default stay 64 for the new families until each is measured, or ship at the wide
   window once Flash-Next's A/B says wide wins?
3. Inkling 2: is a prompt window per stored layer or per visit (per visit is the bit-safe reading, and
   it changes the planner's inputs)?
4. DeepSeek-V4.1: reuse its stored-block CPU products for prompt width, or route prompt misses through
   the same GGUF rows as everyone else?
5. Does the Qwen3.5-core Op port want prompt width at all while its experts are native banks
   (`Registered`/pageable) rather than GGUF blocks — that is, is the CPU share there gated on GGUF
   storage in practice?
6. Is host-residency tensor parallelism wanted for Flash-Next (§6) — it is the only family in the
   first group whose users hit the device-cache wall at 24 GB — and if so, is the `ExpertDelivery`
   migration acceptable as the way to get it?
