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

- [ ] F1. Phase 0-style micro-measurements: AVX2 CPU pairs/s per format (IQ3_XXS, Q5_K_XL) at
      1-16 columns/expert; `transferred_bytes` per prompt token; span/copy timing. Recompute T*
      and the makespan bound; confirm the feature is armed at all on this box (expected x ~ 0.1-0.3).
- [ ] F2. Numerics: fixed-share run-to-run reproducibility; `device` vs `host` expected to differ
      under V2 (assert the difference so the claim is not silently reintroduced); greedy-token
      A/B within the near-tie band; `--quick` perplexity A/B on the standard corpora.
- [ ] F3. Performance: prompt tok/s at 512/2048/4096/8192/16384 tokens with all-pinned host
      experts, partial cache, and disk; D2H/H2D bytes per prompt token; confirm the share
      self-disables above T*; thread sweep (`--expert-cpu-threads`); pipeline-stage behavior
      (`--devices 0,1`).
- [ ] F4. Golden updates for the V2 contract and doc updates with measured numbers.

---

## Execution order and fan-out

Sequential (shared working tree, no commits — parallel agents would collide):

1. Agent 1: sections A + B (interface, gates, planner, wiring) until the tree builds.
2. Agent 2: section C + D (tests, counters, docs), then a final build/test sweep.
3. Parent: review the whole diff, verify default-off byte identity claim in code paths, report.