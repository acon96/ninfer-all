# CPU prefill expert offload — implementation work plan

Status: active
Design: `CPU_PREFILL_OFFLOAD_DESIGN.md` (rev 2, Option B)
Decisions fixed up front (2026 session):

- Numerics contract: **V2** (opt-in flag; CPU experts use vector arithmetic; the prompt's last
  bits may change; fixed share is reproducible run to run, `auto` may not be).
- Product buffer: **compacted FP32 per-pair products now**; the CPU-reduced per-token
  int64 fixed-point plane is a tracked follow-up (crossover ≈ x 0.2).
- Flag: **new `--expert-prefill-cpu-share auto|0..1`**, off by default. `--expert-dma-share`
  keeps its narrow-call meaning untouched.
- Scope this round: **Phase 1 — qwen4_exp, single-chunk prompts** (span == chunk), plus shared
  `ExpertCpuProducts` interface changes designed so other families can follow. Multi-chunk
  span decisions (design Phase 2/4), other families' enablement, and q8_1-code D2H sharing are
  explicitly out of scope (tracked as follow-ups at the end).
- Verification here is **compile + CPU-only unit tests** (no GPU in this container). All GPU
  performance and numerics validation is deferred to the operator's rig; the plan carries a
  concrete runbook (section G) for it.
- No commits; everything stays in one working tree for review.

Ground rules from `AGENTS.md`/`CONTRIBUTING.md` that bind every step:

- Default behavior (feature off) must stay byte-identical to today.
- No converter or artifact-format change; device-resident and fully-cached cases untouched.
- Fixed-point 2^-32 merge stays order-independent; the split never changes which side's
  arithmetic an expert's product uses beyond the documented V2 contract.
- Every numerical change is qualified against an independent oracle where one exists; CPU-only
  oracle tests run here, GPU oracle tests are listed in the runbook.

---

## A. Interface and scaffolding (shared, family-neutral)

- [x] A1. Extend `ExpertCpuProducts` (`src/core/expert_delivery.h`) with a prompt-width shape:
      a `Work` that carries a token window (range) plus a CPU-pair scatter map (expert-ordinal
      -> call pair ids), or a per-window `compute` call with a compacted `ids` slice — choose the
      less invasive form for existing families; keep today's narrow-call `Work` unchanged so
      `mistral5`, `inkling2`, `gemma4`, `flint`, `hy4_flash`, `deepseek_v41` drivers compile
      and behave bit-identically without modification. (Done as `Work` window/scatter fields plus
      defaulted `prompt_windowed()`/`compute_window()`; no driver calls it until E3.)
- [x] A2. Buffer geometry in the delivery/misses contract: `input_bytes` sized for a windowed
      BF16 activation plane; product buffer sized `cpu_pairs_in_window * product_width * 4`
      (compacted), replacing the pair-indexed full-call geometry at prompt width only.
      Cap product bytes per call/window. (One compacted call-level buffer capped at 128 MiB;
      windowed input planes; the cap clamps the planner's CPU-pair count.)
- [x] A3. D2H input filtering to tokens that route to >= 1 CPU expert (factor
      `1-(1-x)^k`), behind the same prompt-width path; BF16 planes stay (q8_1 codes = follow-up).
      (Window-granular: a window whose tokens no CPU expert takes is skipped, D2H and all;
      per-token filtering within a window is a follow-up.)
- [x] A4. CPU job token-windowing (64 tokens default) in the planner-facing options; CPU kernels
      already take arbitrary columns — planner/buffer work only. (`MissOptions::cpu_window`,
      16..256, default 64.)

## B. qwen4_exp: gates, planner, second stage (Phase 1 core)

- [x] B1. Lift the width gates for the prompt path only, behind the new option:
      `kCpuMissTokens` (`src/models/qwen4_exp/expert_misses.h`), the `tokens <= cpu_tokens`
      checks in `expert_misses.cu` (~356, ~1436, ~1547), and the `divided` gate coupling in
      `src/ops/moe_experts/moe_experts_gguf.cu` as applied to CPU-eligible prompt calls.
      Device-residency and share-off paths keep the old constants exactly. (Under V2 the GPU keeps
      its matrix kernel at prompt width, so the ops-side `divided` gate and its `static_assert`
      need no change; the lifted gates are the prompt path's pair-count restriction and the
      `tokens <= cpu_tokens` checks in `stage_wide`/`begin`.)
- [x] B2. Extend the `stage_wide` planner (`cpu_balance`) with:
      per-pair CPU slope (today `ExpertSplit::cpu_work` is per-expert), D2H/H2D traffic terms in
      `T_CPU(x)` / `T_GPU_DMA(x)`, makespan balance, and the T* byte ceiling
      (section 6 of the design) that self-disables the share above ~2-10k tokens depending on
      file class. Cold start: `auto` share = 0 until a minimum sample count; fixed share always
      applies. Keep existing damping and side-starved fallback. Hysteresis is trivially satisfied
      (single chunk == single call per span).
      (`ExpertSplit::cpu_count_prompt`; `cpu_work` already carries the per-pair term.)
- [x] B3. Keep fewest-pairs-first order (existing tail-of-descending-sort) at prompt width;
      verify with aggregate pair counts. (Prompt planning takes the tail of the same descending
      order; the product cap drops most-paired CPU experts first.)
- [x] B4. Second stage: add compacted CPU products into the fixed-point plane exactly as today's
      `add_fixed_parts` does; window the accumulation if A4 windows the jobs. (The existing
      `add_products` call adds the compacted rows through `product_pairs`; integer addition keeps
      the window order irrelevant.)
- [x] B5. Wire `--expert-prefill-cpu-share auto|0..1` through qwen4_exp options/config,
      `--help`, and executor validation (reject with host-experts requirement; GGUF host experts
      only; not under the native path — same rule as `--expert-prefill-buffers`).

## C. Tests (CPU-runnable here)

- [x] C1. Fixed-point accumulation associativity across window orders and compaction indices
      (extend the existing ops test style, e.g. `tests/ops/test_gguf_expert_cpu.cpp`).
      (`tests/ops/test_fixed_point_windows.cpp`: per-pair rounding against the FP64 definition on
      the host, and the merge bit-identical across windows 32/64/128 in forward, reversed and
      interleaved orders, shuffled compacted rows with their scatter map, and 8 added parts.
      Host-only, no device; ran green standalone with g++ 13 here.)
- [x] C2. Planner unit tests: fewest-pairs order, makespan balance picks, T* ceiling disables
      above threshold, cold-start off, fixed-share determinism, CPU-ceiling cap.
      (`tests/test_expert_split.cpp`, ran green standalone with g++: hand-computed probe period,
      T* byte-ceiling disable for the IQ3- and Q5-class geometries including past the probe's
      reach, the makespan pick at a worked geometry, the CPU-ceiling margin inside the oracle
      rule, gpu_least/empty edges, and a 200-geometry grid against an independently written rule
      over a fresh split's exact prior lines. The fixed share's determinism lives in the .cu
      (`lround(size * share)`, fewest-pairs tail) and the auto warmup (`kPrefillWarmupCalls`) --
      reviewed, not unit-runnable without CUDA; the runbook's F2 covers them. Found and fixed:
      the eight-call probe overrode the T* byte ceiling, taking one expert above the threshold --
      the header's own "with every split skipped the CPU takes none" contract and the design's
      self-disable; `cpu_count_prompt` now probes only when a split passed the byte ceiling.)
- [x] C3. Buffer sizing/compaction tests at window sizes 32/64/128 and prompt widths
      (512/2048/4096 tokens); D2H/H2D byte accounting matches the design's table.
      (Same file: the 128 MiB cap's pair rows at both product widths (13,107 / 16,384), the
      pair clamp against a prefix-sum oracle (drop most-paired first), the design's D2H bytes at
      512/2048/4096 tokens and the window planes' bytes. The cap and clamp now run through
      `ExpertSplit::prompt_pair_rows` / `cap_prompt_pairs`, host-callable production code that
      `expert_misses.cu` uses, so the tests exercise the shipped arithmetic.)
- [x] C4. Default-path regression: with the flag off, existing expert tests
      (`test_expert_placement.cpp`, `test_moe_experts_gguf.cpp`, etc.) pass unchanged.
      (The suite cannot run here -- no build system, no GPU. Code review instead: every touched
      branch is gated on `prefill_cpu`/`prefill_share`/the new options; the flag-off sizes,
      events, pool, planner calls and buffers are unchanged; `call.products` now points at the
      rank buffer for wide calls, but the second stage reads it only when `stage_wide` returns a
      nonzero pair count, which the flag-off wide path never does; the pair-count histogram is an
      exact refactor of the per-expert scan. The ordering bug fixed under C2 is flag-on only.)
- [ ] C5. Build all affected targets with `cmake --build build -j` (no GPU needed) and run the
      CPU test subset; record what could not run (GPU tests) for the runbook.
      (BLOCKED HERE: this container has no cmake and no nvcc, so the full build and the test
      bundle cannot run. Strongest available verification, all done: g++ 13 compiled and ran the
      C1/C2/C3 tests and the whole CLI-options test standalone (including the new
      `--expert-prefill-cpu-share` parse cases); `expert_misses.cu` type-checked through a host
      shim (kernel-launch substitution over the CUDA pip headers); `-fsyntax-only` clean on
      executor.cpp, qwen4_exp_core.cpp, request_log.cpp, hybrid_experts.cpp, the delivery shim,
      and `test_public_api.cpp`; `expert_split.cpp` warning-clean; `git diff --check` clean.
      Remaining for the operator's rig: the full build, the CPU test subset under CTest, and the
      F-section runs.)

## D. Observability and docs

- [x] D1. Per-prompt debug line: experts taken, CPU pairs, copy bytes avoided, D2H/H2D bytes,
      microseconds. Add prompt-phase D2H/H2D byte counters beside the existing `cpu_routes` /
      `transferred_bytes` request-log counters.
      (The Debug-level line per prompt-wide CPU call lives in `stage_wide`, behind
      `MissOptions::diagnostic` (the engine's observer; product log level gates Debug) and the
      flag; an Info startup line names the share. `prompt_d2h_bytes`/`prompt_h2d_bytes` flow
      MissStats -> ExpertCacheStats -> ExpertResidencyStats -> the request log's `experts` object
      (documented in request-logs.md). Also fixed while here: the windowed D2H now waits for the
      call's split event on the copy stream (the input is the stream's device memory), and empty
      windows skip their D2H as A3's note claimed.)
- [x] D2. `docs/options.md`: `--expert-prefill-cpu-share` entry with the V2 numerics note and
      the reproducibility caveat (`auto` may vary near-tie tokens between runs; pin a fixed
      share for reproducible answers), next to `--expert-dma-share` and `--prefill-cublas`.
      (Entry after `--expert-dma-share`, with the T* short-chunk limitation and the host-GGUF
      requirement; the `--expert-dma-share` entry now points to it.)
- [x] D3. `docs/flash-experts.md` (and `docs/qwen4-35b-a3b.md` if applicable): the prefill share,
      its T* limitation ("short-chunk feature"), and the deferred items.
      (New "The prompt-width share" section: mechanism, windows, cap, merge, T* numbers, the
      request-log counters, deferred follow-ups; the CPU-share section's "wider calls always use
      the GPU" sentence now qualifies it; qwen4-35b-a3b.md's capability list names the flag.)
- [x] D4. `python3.11 docs/assets/render.py` clean; `git diff --check` clean.
      (python3.11 is absent here; render.py is stdlib-only and ran clean under python 3.13 with
      no SVG changes -- no diagram inputs touched. `git diff --check` clean.)

## E. Follow-ups (tracked, NOT this round)

- [ ] E1. CPU-reduced per-token int64 fixed-point plane + GPU add-into-plane kernel (wins x > 0.2).
- [ ] E2. q8_1 activation-code D2H sharing (GPU quantizes, CPU reuses codes).
- [ ] E3. Other families' enablement (mistral5, inkling2, gemma4, flint, hy4_flash, deepseek_v41,
      qwen3_5) via the A1 interface.
- [ ] E4. Multi-chunk spans: per-span routing pre-pass and per-span split (design 5.3/Phase 4).
- [ ] E5. V1 exact mode (placement invariance) as a separate change if ever wanted.
- [ ] E6. Disk-residency prompt-width CPU share.

## F. Operator validation runbook (deferred; needs the 2x3090/EPYC rig)

First field results from the operator's rig are recorded in section G below (2026-12-18);
F1/F3 are partially covered by them, F2 and F4 remain open.

- [ ] F1. Phase 0-style micro-measurements: AVX2 CPU pairs/s per format (IQ3_XXS, Q5_K_XL) at
      1-16 columns/expert; `transferred_bytes` per prompt token; span/copy timing. Recompute T*
      and the makespan bound; confirm the feature is armed at all on this box (expected x ~ 0.1-0.3).
      (Partly covered by G: the feature arms, `auto` throttles to ~4-6% of missing experts at
      4,096-token width. The direct pairs/s microbenchmark at 1-16 columns/expert still awaits;
      the debug lines bound the rate at ~8-13k pairs/s mid-model at chunk 1024, and show the
      small-share time is fixed-overhead-bound, not kernel-bound (G, H1).)
- [ ] F2. Numerics: fixed-share run-to-run reproducibility; `device` vs `host` expected to differ
      under V2 (assert the difference so the claim is not silently reintroduced); greedy-token
      A/B within the near-tie band; `--quick` perplexity A/B on the standard corpora.
- [ ] F3. Performance: prompt tok/s at 512/2048/4096/8192/16384 tokens with all-pinned host
      experts, partial cache, and disk; D2H/H2D bytes per prompt token; confirm the share
      self-disables above T*; thread sweep (`--expert-cpu-threads`); pipeline-stage behavior
      (`--devices 0,1`).
      (Partly covered by G at one prompt width (7,072) with the partial cache. Still open:
      the width sweep, disk residency, the thread sweep, and an attribution-grade off-vs-auto
      comparison -- G explains the confound in the first comparison.)
- [ ] F4. Golden updates for the V2 contract and doc updates with measured numbers.

## G. Field results — operator rig, 2026-12-18 (qwen3.8-flash-next, 2x RTX 3090, EPYC AVX2)

Setup: `--expert-residency host` (partial cache: ~250-260 of 512 experts per layer resident,
~3.8 MiB per expert-layer), `--devices 0,1`, `--max-concurrency 2`, int8 KV with host+disk
cache tiers. `--expert-prefill-cpu-share` off / 0.25 / 0.5 / auto; `--prefill-chunk` default
1024 and 4096. Cold prompt = 7,072 tokens, prefix cache 0%. Sources: the request JSONL
(`timings_seconds.ttft`, the `experts` object on `throughput` events) and the per-layer debug
lines. This validates the first real-hardware behavior of several F-section items.

Measured (TTFT, and prefill tok/s over computed prompt tokens):

| Config | TTFT | tok/s |
|---|---:|---:|
| chunk 1024, fixed 0.25 | 15.46 s | 457 |
| chunk 1024, fixed 0.5 | 13.53 s | 523 |
| chunk 4096, share off (single sample) | 9.31 s | 759 |
| chunk 4096, auto, request 1 (auto still cold, share=0 by design) | 9.02 s | 784 |
| chunk 4096, auto, requests 2-4 | 8.18 / 8.06 / 8.00 s | ~884 |

Findings:

1. **Mechanics validated on hardware.** The share arms, takes fewest-pair experts first,
   compacts products, and stays byte-positive: at 4096 width `auto` avoided 45-90 MiB of
   expert copies per layer-chunk for ~2-7 MiB D2H + ~0.1-0.4 MiB H2D (run totals: D2H 1.92 GB,
   H2D 0.09 GB). The planner self-throttled to ~4-6% of missing experts (13-24 of ~290 per
   layer) -- the makespan/CPU-ceiling rules, not a fixed fraction.
2. **Chunk width is the larger lever.** `--prefill-chunk 4096` alone moved the off run to
   759 tok/s vs 523 at chunk 1024 with fixed 0.5: wider calls amortize each layer's missing
   set over more tokens per copy. Keep it as the operating default on this rig.
3. **Fixed shares mis-price the CPU.** At chunk 1024 the layer wall tracked the CPU ms line
   for line (~8-13k pairs/s mid-model): the CPU was the critical path and the fixed 0.5 share
   oversupplied it. `auto` balances instead; that is the intended operating mode here.
4. **The off-vs-auto delta is NOT yet attribution-grade.** The off baseline is a single
   request, while auto's requests 2-4 also saw the expert cache warm across repeats (hit rate
   41% -> 66% over the file), and auto's request 1 (-3% vs off) ran with share 0 by the cold-
   start rule. Expect the true share contribution in the +3-8% band pending the protocol in
   note 6; do not bank +16%.
5. **Small shares are fixed-overhead-bound, not compute-bound.** The debug times are bimodal:
   a call whose CPU experts fall in one window reports 3-6 ms; the same pair count scattered
   over several windows reports 35-50 ms -- roughly 8-10 ms of per-busy-window fixed cost
   (D2H sync, per-window job rebuild/reallocation, pool dispatch), while the real products are
   microseconds. Tracked as H1; diagnosed in H1's note: not per-window CPU work, but a single
   wait behind the GPU's round expert copies on the shared copy stream once a third busy window
   is needed.
6. **Open protocol for a clean attribution** (next campaign on this rig): same cold prompts,
   5 requests with share off and 5 with `auto` (fresh or rotated prompts to keep the prefix
   cache out), compare request 2+ against request 2+, and log `--log-level debug` so the
   per-layer wall-vs-CPU-ms balance is readable; then one `auto` repeat of the 112K-token
   cold prompt from the field session (452 tok/s at chunk 1024, off) with chunk 4096.

## H. Follow-up open item: the prompt share's fixed per-window CPU overhead

- [ ] H1. Investigate and reduce the ~8-10 ms per-busy-window fixed cost found in G.5 (it
      dominates the CPU time at the small shares `auto` picks at 4,096-token width, so the
      share's saved copies are paid back by CPU sync). Candidates, in rough order of expected
      effect, all inside the prompt-window path of `expert_misses.cu` / the CPU drivers:
      (a) one contiguous D2H gather of the busy tokens instead of whole-plane copies per busy
          window (the real per-token A3 filter), (b) reuse of per-window job and per-expert
          activation buffers across windows and calls (the implementer flagged the rebuild
          churn), (c) issue all busy windows' D2H copies up front and wait once instead of
          sync-per-window, (d) skip windows between busy windows without touching events.
      Acceptance: at a ~5% share at 4,096-token width, the per-layer CPU ms in the debug line
      approaches the product work (target: busy-window overhead under ~1 ms/window), and the
      attribution protocol in G.6 shows the share's true sign and size on this rig; if the
      overhead was masking a real gain, re-measure the share ceiling (`auto` should take more
      experts for the same makespan).
      Diagnosis (2026-12-18, code + stdout debug lines + request log): the bimodal 1-3/4-6 ms vs
      30-50 ms calls are not per-window CPU work. Calls needing at most two busy windows are fast
      (the two ping-pong window copies are enqueued before `issue()`); a third busy window's D2H
      copy was enqueued on `rank.copies` after `issue()` had queued every GPU round's H2D expert
      copies and their `round_free` waits on that same in-order stream, so the host's wait for
      its event blocked until the layer's GPU copy cascade (missing experts x ~3.8 MiB at ~24 GB/s)
      drained. A least-squares fit of the 512-token chunk's slow layers (37 of 48) gives
      ms = 2.3 + 0.161 x missing experts (0.161 ms/expert = 3.8 MiB at ~24 GB/s), independent of
      the CPU expert/pair count; the request log's `transferred_bytes` (50.8-52.6 GB per 4096-token
      chunk, ~1.1 GB per layer) matches. Because `compute_prompt_windows` returned its whole wall
      time to `prompt_split.computed`, those stall samples also inflated the planner's CPU line
      and `auto` throttled the share to a few experts. Fixed in tree: window D2H copies and events
      use a dedicated per-rank `window_copies` stream; the planner receives only the CPU product
      phases' time (the debug line reports `X ms CPU (Y ms wall)`); per-window jobs/activation
      buffers persist across windows and calls; only tokens routed to CPU experts are quantized;
      the CPU pool spins during a prompt-wide CPU call; and `cpu_count_prompt` prices each
      candidate split's actual busy-window D2H bytes (`ExpertSplit::prompt_d2h_suffix`).
      Remaining: the operator's rig re-measurement and G.6 attribution protocol; per-window (a)
      token gather and per-token filtering remain open if the re-measured overhead warrants it.

- [x] H2. Probe the CPU jobs' weight traffic before restructuring them (in tree 2026-12-18).
      The 4096-token debug lines fit `ms = 4.6 + 32.6 us x pairs` while pairs per CPU expert runs
      2.8-6.2 across chunk widths, so the CPU pays a full 3.81 MiB expert weight read per pair at
      ~122-134 GB/s: the window loop builds one job per expert per busy window, and the matrix
      kernel reads that expert's whole gate, up and down once per job whatever its row count. The
      cheap probe widens the window instead of restructuring. `ExpertSplit::clamp_prefill_window`
      now bounds 16..4096 tokens (default 64) and `NINFER_PREFILL_CPU_WINDOW` forces a width for A/B
      runs, so a width at or above the prompt chunk leaves one window per call, hence one job per
      expert holding all its pairs and one weight read. Each expert's own activation buffer now
      follows its own row count (grown on demand through `GgufCpuActivation::fit`) instead of the
      window width, which keeps host memory proportional to the call's pairs rather than to window x
      experts (a 4096-token window over ~140 CPU experts would otherwise hold ~20-35 MB of
      activation per expert, several GB a rank; the call's one shared quantized plane adds ~16 MB per
      format at that width, and the pinned window pair 42 MiB a rank). The prompt debug line names
      the busy window count
      with the pairs, so `1 window of 4096` is the wide shape and 64 the default.
      Run on the rig with debug logs, otherwise the operator's server line unchanged:
      `NINFER_PREFILL_CPU_WINDOW=4096 ninfer-serve ... --expert-prefill-cpu-share auto`, and compare
      the 4096-token lines with the 64-token run.
      Expected from the fits: CPU ms per layer at 4096 tokens falls from ~32 ms to ~7-10 ms (139
      experts x 3.81 MiB = 0.53 GB instead of ~3.0 GB); D2H stays one plane per layer (20 MiB);
      `auto` then takes a much larger share for the same makespan (pin `0.7` to read the ceiling at
      once, as `auto` needs several calls to refit its CPU line); chunk-4096 prefill should leave
      1.5k tok/s upward. If the CPU line does not fall, the per-pair cost is not weight bandwidth:
      keep the 64-token window, record that here, and do not restructure on this hypothesis.
      Verified in tree: the window bounds and their expert-major D2H accounting are tested with
      `ninfer_expert_split_test` (compile-time bound assertions, the one-plane and two-plane
      accounts), and `expert_misses.cu` compiles through the host CUDA shim with -Werror.
      Measured on the operator's rig (build cd36c72e5, `NINFER_PREFILL_CPU_WINDOW=4096`, the same
      7,072-token request; the host is one NUMA node, a 32-core 3rd-gen EPYC, pool 56 pinned
      threads). The shape arrived: every layer read `1 window of 4096`, D2H was one 20.0 MiB plane
      and wall less CPU fell to 0.1-1.4 ms. The split did NOT: 31 of 45 layers at 4096 tokens ran
      4.1-10.5 ms of CPU for 227-976 pairs (~9-11 us a pair, against the 64-token window's 32.6),
      while 14 of them ran 48-130 ms for 590-1285 pairs (~82-130 us a pair, against the same
      layers' 25-45 ms with 64-token windows). The mean over the 4096-token layers is ~33 ms, the
      64-token run's 31.8 ms: the common case got 3-4x cheaper and a third of the layers 2-3x
      dearer. The later chunks of the same request improved (2304 tokens: 7-9 ms typical, one
      101.3 ms layer; 665 tokens: 5-8 ms, no slow layer). End to end the request was slightly
      worse than the default window: 1.09k tokens/s prefill and 6.5 s to first token against
      1.15-1.16k and 6.2 s.
      The slow and fast layers are not separated by pairs (13: 877 pairs 113.3 ms; 19: 876 pairs
      10.0 ms), by pairs per expert, by the experts taken or the missing count, and the slow set
      shifts between chunks. With one window there is nothing left to overlap, so wall is CPU plus
      about 1 ms: the extra time is inside the four pool phases, not in a copy wait.
      Do not make the wide window the default on this evidence.

- [x] H3. Name the phase a prompt CPU call spends its time in (in tree, and it settled the question
      on 2026-12-18). The prompt debug line carries `widest expert N pairs`, the job count and the
      four phases -- `quantize`, `gate and up` (with the rounds' host enqueue named inside it),
      `middle`, `down`. On the rig (build ed83c27f4, the wide window still forced) the rounds' host
      enqueue is 0.4-2.9 ms on every layer, slow and fast alike, so the copy queue is not the
      mechanism; on a slow layer both row phases inflate together (layer 0 at 4096 tokens: 1941
      pairs, gate and up 285.6 ms, down 136.0 ms) while `quantize` (5.4) and `middle` (0.7) keep
      their fast-layer sizes. One variable separates the two populations in every chunk of both
      runs: the widest expert. Slow layers have one taking at least 17 tokens of the window, fast
      layers at most 16 (the 4096-token chunk puts 753 pairs at 17 tokens in 66.3 ms beside 732
      pairs at 14 tokens in 8.5 ms; the 2304-token chunk's two slow layers have 22 and 17).
      Cause: `kMaxTokens` in `gguf_expert_cpu_x86_rows.h` -- `rows_x86` gives an activation of more
      than 16 tokens to `rows_scalar`, about fifty times slower a token. Measured here on AVX2 with
      the project's flags (`-ffp-contract=off`), one thread, the Flash-Next gate (640 x 2560 Q5_K):
      16 tokens 0.95 ms (55 GFLOP/s), 17 tokens 45.7 ms (1.2 GFLOP/s). The 64-token window never
      reached it, because one expert rarely takes 17 of 64 consecutive tokens; widening the window
      to the whole chunk moved every hot expert past it, which is why the wide run's slow set is
      exactly its hot experts. Fixed in tree: the prompt share cuts an expert's tokens in a window
      into blocks of the width the vector rows cover -- `ops::kGgufCpuVectorTokens`, the published
      constant `kMaxTokens` now derives from -- so every job runs on the vector rows and a hot
      expert's weights are read ceil(n/16) times instead of once per 64-token window. The narrow
      path was already inside the bound (it takes experts of at most `kGgufMoeVectorPairs` = 8 pairs).
      Lossless: `test_gguf_expert_cpu`'s new `check_blocked` asserts that a matrix's tokens computed
      in blocks of that width give the same bits as one call over all of them (Q5_K, Q3_K, Q8_0 at
      640 x 2560 and 2560 x 640, 17 and 33 tokens, every available vector backend) -- that is, the
      products the wide-window run got from the scalar rows and the ones the blocks get from the
      vector rows agree exactly. Verified here for AVX2: 12 of 12 cases equal, the test reports OK.
      The wide window stays off until the rig re-measures it with the blocks in place.

- [ ] H4. Two follow-ups this found outside the prompt share. The same cliff is open to the other
      families' CPU shares: `gemma4`, `flint`, `inkling2`, `hy4_flash` and `deepseek_v41` build one
      job per expert with n its pairs across the batch, which 64 concurrent decodes with an MTP
      draft can push past 16 tokens; either cut those jobs at the width in force, or tile the token
      blocks inside `gguf_cpu_rows` so no caller can fall off it (tiling there also lets a model keep
      one job per expert). Instrumented for the choice on 2026-12-18: the vector rows' width is now
      the run-time `ops::gguf_cpu_vector_tokens()` (`NINFER_GGUF_CPU_VECTOR_TOKENS`, default 16, the
      same bound the prompt share blocks its jobs at), the tile they compile with is
      `kGgufCpuVectorTileTokens` = 64, and `ninfer_gguf_cpu_rows_bench` takes `--vector-tokens`
      alongside `--tokens` and prints the rows a call took plus nanoseconds a row-token, so one run
      on the rig reads as a table of width against fan-in. Measured here on AVX2 (one thread, Q5_K at
      k 2560, 256 MB working set): 86 ns a row-token at 16 tokens of any width; at 17 tokens 4146 ns
      through the scalar rows with the width at 16 against 85 ns with it at 32 or 64; at 64 tokens 83.5
      ns with the width at 64. So the compiled tile costs nothing at the widths a call does not use,
      and a width of 32 or 64 would keep a hot expert in one weight pass. And on this rig, unrelated
      to the window: `--expert-cpu-threads 28` or 32 against the 56 pinned threads, since
      `cpu_spin_pool.h` measured that one thread per physical core saturates the weight reads and more
      threads than cores throttled the process.
- [ ] H5. Qualify the vector rows above 16 tokens per format before any width above 16 ships.
      Nothing past the width has ever run in production -- it all fell to the scalar rows -- so the
      wide paths are unexercised code, and `test_gguf_expert_cpu`'s new blocked-versus-whole cases
      found one that disagrees: with the width at 32, Q3_K's vector rows differ from the scalar
      reference for 33 and more tokens (640x2560 and 2560x640, AVX2, first difference in the first
      block, so at the rows themselves rather than where a block ends), while Q5_K, Q8_0 and IQ4_NL
      give the scalar bits at 17, 33 and 65 tokens. The test therefore asserts the wide widths only
      for the formats qualified (Q5_K at 640x2560, Q8_0 and IQ4_NL at both orientations), Q3_K only
      at width 16, and `kGgufCpuVectorTokens` stays 16. Work: find which side of the Q3_K disagreement
      is right against the FP64 oracle the same test uses (`check` at 33 tokens compares every backend
      with the scalar rows bit for bit, so it fails the same way), fix the rows, then extend the
      widths' format list and the `check` token lists past 16 format by format -- the i-quant rows
      carry more decode state than Q5_K's and none of them has been looked at. Then the rig's
      `--vector-tokens` table decides the shipped width, and H4's tiling inside `gguf_cpu_rows` can
      retire the cliff for the families whose fan-in exceeds it.

---

## Execution order and fan-out

Sequential (shared working tree, no commits — parallel agents would collide):

1. Agent 1: sections A + B (interface, gates, planner, wiring) until the tree builds.
2. Agent 2: section C + D (tests, counters, docs), then a final build/test sweep.
3. Parent: review the whole diff, verify default-off byte identity claim in code paths, report.