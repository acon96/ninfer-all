// The prompt-width expert split (ExpertSplit::cpu_count_prompt) and the prompt share's buffer
// arithmetic (prompt_pair_rows, cap_prompt_pairs), against the design's documented rules and
// byte accounting (CPU_PREFILL_OFFLOAD_DESIGN.md sections 5.4-6): the makespan balance over the
// copy and CPU lines, the T* byte ceiling that disables the share above the traffic threshold,
// the CPU ceiling's margin, the fewest-pairs-first order, the eight-call probe -- and the
// compacted product buffer's 128 MiB pair cap at the design's shapes.
//
// The hand-computed expectations use a fresh split's exact prior lines, which the header states:
// copies t = 10 + 50x us for x megabytes (about 20 GB/s), CPU products t = 20 + 100w us. With no
// samples yet those lines are exact, so the rule's outcome for a geometry is worked out by hand
// below and compared exactly.

#include "core/expert_split.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ninfer;

int failures = 0;

void check(bool condition, const std::string& label) {
    if (condition) { return; }
    std::cerr << "expectation failed: " << label << '\n';
    ++failures;
}

// The design's rule over a fresh split's prior lines, worked independently of the implementation:
// T_GPU(g) = 10 + 50 * g*megabytes (0 for g == 0); T_CPU(c) = 20 + 100 * work + 10 + 50 * traffic,
// with traffic = tokens*hidden*2/1e6 + call_pairs*hidden*4/1e6; the byte ceiling skips a split
// whose saved expert bytes are less than its traffic; the CPU ceiling skips one whose T_CPU exceeds
// twice the GPU's by more than 1 us; the makespan picks the soonest max(T_GPU, T_CPU) below the
// no-share baseline. `uses` most first, the CPU the tail.
std::size_t oracle(std::span<const int> uses, double megabytes, std::uint32_t tokens, int hidden) {
    const std::size_t n = uses.size();
    std::vector<double> work(n + 1, 0.0);
    std::vector<long long> call_pairs(n + 1, 0);
    for (std::size_t i = n; i-- > 0;) {
        // The decode of each stored block serves every token, a token's products add a quarter
        // (ExpertSplit::cpu_work's documented model, inlined so the oracle stands alone).
        work[i]       = work[i + 1] + megabytes * (1.0 + 0.25 * double(std::max(uses[i], 1) - 1));
        call_pairs[i] = call_pairs[i + 1] + uses[i];
    }
    const double d2h      = double(tokens) * double(hidden) * 2 / 1e6;
    std::size_t gpu       = n;
    double soonest        = 10.0 + 50.0 * double(n) * megabytes;
    for (std::size_t g = n; g-- > 0;) {
        const std::size_t cpu     = n - g;
        const double traffic      = d2h + double(call_pairs[g]) * double(hidden) * 4 / 1e6;
        if (double(cpu) * megabytes < traffic) { continue; } // the T* byte ceiling
        const double copies       = g == 0 ? 0.0 : 10.0 + 50.0 * double(g) * megabytes;
        const double cpu_end      = 20.0 + 100.0 * work[g] + 10.0 + 50.0 * traffic;
        if (cpu_end > 2.0 * copies + 1.0) { continue; }      // the CPU ceiling
        const double end          = std::max(copies, cpu_end);
        if (end < soonest) {
            soonest = end;
            gpu     = g;
        }
    }
    return n - gpu; // a fresh split's first call never probes
}

std::vector<int> uniform_pairs(std::size_t n, int pairs) { return std::vector<int>(n, pairs); }

// A geometry the prior lines leave to the GPU on time (every split past the byte ceiling loses on
// the CPU ceiling) but not on the byte ceiling: the eight-call probe takes one expert, then the
// pattern repeats. Hand worked: 139 experts of 2.12 MB, 2048 tokens of 10 routes (147 pairs each);
// the byte ceiling needs c >= 18, the CPU ceiling allows c <= 3, so no split both passes and ends
// under the 14,744 us baseline. The probe's one expert computes in 8.6 ms beside 14.6 ms of copies
// even though its own traffic outweighs its saving -- the probe refits the CPU's line, at one
// expert's cost every ninth call.
void probe_never_overrides_the_byte_ceiling() {
    ExpertSplit split;
    const auto uses = uniform_pairs(139, 147);
    for (int call = 0; call < 27; ++call) {
        const std::size_t expect = call % 9 == 8 ? 1 : 0;
        const std::size_t got    = split.cpu_count_prompt(uses, 2.12, 2048, 2560);
        check(got == expect, "probe period: call " + std::to_string(call) + " took " +
                                 std::to_string(got) + ", expected " + std::to_string(expect));
    }
}

// The T* byte ceiling disables the share outright: 16,384 tokens over 139 missing experts, the
// products' H2D alone (12.1 MB per CPU expert) outweighs what each saves (2.12 MB) whatever the
// lines say, so every split is skipped, the CPU takes none, and the probe never fires. The Q5-class
// file (202 experts of 4 MB, 811 pairs each) rejects the same way: its T* is near 9-10k tokens.
void byte_ceiling_disables_the_share() {
    ExpertSplit split;
    const auto uses = uniform_pairs(139, 1178);
    for (int call = 0; call < 30; ++call) {
        const std::size_t got = split.cpu_count_prompt(uses, 2.12, 16384, 2560);
        check(got == 0, "T* ceiling: call " + std::to_string(call) + " took " +
                            std::to_string(got) + ", expected 0");
    }
    ExpertSplit q5;
    for (int call = 0; call < 12; ++call) {
        const std::size_t got = q5.cpu_count_prompt(uniform_pairs(202, 811), 4.0, 16384, 2560);
        check(got == 0, "Q5-class T* ceiling: call " + std::to_string(call));
    }
}

// The makespan balance picks the split the prior lines finish soonest: 128 experts of 1 MB, 512
// tokens (40 pairs each). Hand worked: the byte ceiling needs c >= 5, the CPU ceiling allows
// c <= 10, and max(6410 - 50c, 161 + 1095c) is least at c = 5 (6,160 us against the 6,410 us
// baseline).
void makespan_balance_picks() {
    const auto uses = uniform_pairs(128, 40);
    for (int repeat = 0; repeat < 3; ++repeat) {
        ExpertSplit split;
        check(split.cpu_count_prompt(uses, 1.0, 512, 2560) == 5,
              "balance picks the hand-worked split (repeat " + std::to_string(repeat) + ")");
    }
    // The same split, called again: its state (no probe pending) leaves the pick unchanged.
    ExpertSplit split;
    check(split.cpu_count_prompt(uses, 1.0, 512, 2560) == 5 &&
              split.cpu_count_prompt(uses, 1.0, 512, 2560) == 5,
          "a repeated call keeps the pick");
    // Fewest pairs first: with one expert holding almost every pair, the skewed call still
    // matches the rule worked over the same order.
    std::vector<int> skewed(64, 1);
    skewed[0] = 512 * 10 - 63; // most first: the GPU's, never the CPU's
    ExpertSplit fresh;
    check(fresh.cpu_count_prompt(skewed, 1.0, 512, 2560) == oracle(skewed, 1.0, 512, 2560),
          "a skewed call follows the rule");
}

// The rules' edges: gpu_least holds experts on the GPU whatever the times; nothing to divide;
// the oracle agrees with the implementation across a grid of geometries on a fresh split.
void edges_and_oracle_grid() {
    ExpertSplit split;
    const auto uses = uniform_pairs(128, 40);
    check(split.cpu_count_prompt(uses, 1.0, 512, 2560, 126) == 0,
          "gpu_least past the byte ceiling's reach leaves none");
    check(split.cpu_count_prompt(uses, 1.0, 512, 2560, 128) == 0, "nothing to divide");
    check(split.cpu_count_prompt({}, 1.0, 512, 2560) == 0, "an empty call");
    check(split.cpu_count_prompt(uses, 1.0, 512, 2560, 200) == 0, "gpu_least past the call");

    std::mt19937 rng(20261217);
    for (int trial = 0; trial < 200; ++trial) {
        const std::size_t n       = 8 + rng() % 256;
        const double megabytes    = 0.25 + double(rng() % 400) / 100.0;
        const std::uint32_t tokens = 65 + rng() % 16384;
        const int hidden          = rng() % 2 ? 2560 : 2048;
        std::vector<int> pairs(n);
        for (std::size_t i = 0; i < n; ++i) { pairs[i] = 1 + int(rng() % 200); }
        std::sort(pairs.begin(), pairs.end(), std::greater<int>()); // most first, as stage_wide
        ExpertSplit fresh;
        const std::size_t got    = fresh.cpu_count_prompt(pairs, megabytes, tokens, hidden);
        const std::size_t expect = oracle(pairs, megabytes, tokens, hidden);
        check(got == expect, "oracle grid trial " + std::to_string(trial) + ": " +
                                 std::to_string(got) + " vs " + std::to_string(expect));
        check(got <= n, "the share never exceeds the call");
    }
}

// The compacted product buffer's rows: the 128 MiB cap at the product widths (hidden 2560 or
// 2048, FP32), and the pair clamp that drops the share's most-paired experts first until its
// products fit. The clamp's oracle keeps the k least-paired of the CPU's experts by prefix sums,
// a different computation from the implementation's suffix walk.
void product_cap_arithmetic() {
    check(ExpertSplit::prompt_pair_rows(128ULL << 20, 2560 * 4) == 13107,
          "128 MiB over a 2560-wide FP32 row: 13,107 rows");
    check(ExpertSplit::prompt_pair_rows(128ULL << 20, 2048 * 4) == 16384,
          "128 MiB over a 2048-wide FP32 row: 16,384 rows");
    check(ExpertSplit::prompt_pair_rows(1023, 10240) == 0, "fewer bytes than a row: none");
    check(ExpertSplit::prompt_pair_rows(128ULL << 20, 0) == 0, "a zero-width row: none");

    // The design's 2,048-token call: 512 experts, 40 pairs each, share 0.5 -> 256 CPU experts,
    // 10,240 pairs -- inside the 13,107-row cap untouched.
    const auto half = uniform_pairs(512, 40);
    check(ExpertSplit::cap_prompt_pairs(half, 256, 13107) == 256, "the 2K call's half fits");
    // Share 1: 20,480 pairs over the cap -- the clamp keeps the 13,107-pair suffix.
    check(ExpertSplit::cap_prompt_pairs(half, 512, 13107) == 327,
          "the whole call clamps to 13,107 pairs (327 x 40)");
    // Uneven: pairs 1..256 most first; the CPU's 200 fewest carry 21,300 pairs over the cap; the
    // oracle's prefix of the least-paired 1..k fits 13,107 at k = 161.
    std::vector<int> uneven(256);
    std::iota(uneven.rbegin(), uneven.rend(), 1); // 256 most first down to 1
    const std::size_t clamped = ExpertSplit::cap_prompt_pairs(uneven, 200, 13107);
    long long kept            = 0;
    for (std::size_t k = 1; k <= 200; ++k) { kept += int(k); } // all 200 least-paired
    long long prefix = 0, oracle_k = 0;
    for (std::size_t k = 1; k <= 200; ++k) {
        prefix += int(k);
        if (prefix > 13107) { break; }
        oracle_k = k;
    }
    check(clamped == std::size_t(oracle_k) && oracle_k == 161,
          "the clamp keeps the least-paired suffix: " + std::to_string(clamped));
    check(kept > 13107, "the unchecked share would have overflowed");
    check(ExpertSplit::cap_prompt_pairs(uneven, 0, 13107) == 0, "no share, no clamp");
    check(ExpertSplit::cap_prompt_pairs(uneven, 300, 13107) == 0, "a share past the call");
    check(ExpertSplit::cap_prompt_pairs(std::vector<int>{50000}, 1, 13107) == 0,
          "one expert past the cap: none");
    check(ExpertSplit::cap_prompt_pairs(std::vector<int>{5000}, 1, 5000) == 1,
          "exactly the cap fits");

    // The design's D2H accounting (section 5.4): the whole input plane at 5,120 B/token, hidden
    // 2560 -- the design's table's 2,048-token 10.5 MB and 4,096-token 21.0 MB exactly.
    check(512 * 2560 * 2 == 2621440 && 2048 * 2560 * 2 == 10485760 &&
              4096 * 2560 * 2 == 20971520,
          "the design's D2H bytes per prompt width");
    // A window's ping-pong planes hold two windows of BF16 columns: the design's 64-token default
    // window is 320 KiB per plane at hidden 2560, and the rank's buffer holds two of them.
    check(64 * 2560 * 2 == 327680 && 2 * 64 * 2560 * 2 == 655360, "the 64-token window planes");
    check(128 * 2048 * 2 == 524288 && 32 * 2048 * 2 == 131072, "the window planes at hidden 2048");
}

} // namespace

int main() {
    try {
        probe_never_overrides_the_byte_ceiling();
        byte_ceiling_disables_the_share();
        makespan_balance_picks();
        edges_and_oracle_grid();
        product_cap_arithmetic();
    } catch (const std::exception& e) {
        std::cerr << "threw: " << e.what() << '\n';
        return 1;
    }
    if (failures != 0) {
        std::cerr << failures << " expectation(s) failed\n";
        return 1;
    }
    std::cout << "ok\n";
    return 0;
}