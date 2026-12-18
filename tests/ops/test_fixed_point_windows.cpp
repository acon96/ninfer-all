// The 2^-32 fixed-point merge of a prompt's CPU-computed experts: the sum over a token's pairs is
// integer addition of per-pair contributions, so it does not depend on the order the pairs arrive
// in -- the property the prompt-width share's token windows and compacted product buffer rely on
// (CPU_PREFILL_OFFLOAD_DESIGN.md invariant 3). The per-pair contribution is round(value * weight *
// 2^32), clamped, ties to even: checked here against its FP64 definition on the host (the device
// test covers the kernel's own path), and the sums are compared bit for bit across window sizes
// 32/64/128 in forward, reversed and interleaved window orders, and across compaction
// permutations of the CPU pairs' product rows with their scatter map.
//
// Host only: no device, no Op library.

#define __host__
#define __device__
#define __forceinline__ inline
#include "ops/common/fixed_point.cuh"
#undef __host__
#undef __device__
#undef __forceinline__

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

using namespace ninfer;

int failures = 0;

void check(bool condition, const std::string& label) {
    if (condition) { return; }
    std::cerr << "expectation failed: " << label << '\n';
    ++failures;
}

// The FP64 definition fixed_product documents: __double2ll_rn of the clamped product.
long long reference(float value, float weight) {
    const double scaled =
        std::fmin(std::fmax(double(value) * double(weight) * 4294967296.0, -4.0e18), 4.0e18);
    return std::llrint(scaled);
}

float any_float(std::mt19937& rng) {
    const std::uint32_t pick = rng() % 32;
    if (pick == 0) { return 0.0F; }
    if (pick == 1) { return -0.0F; }
    if (pick == 2) { return std::numeric_limits<float>::infinity(); }
    if (pick == 3) { return 1e30F; }  // products past the clamp with a large weight
    if (pick == 4) { return -1e30F; }
    if (pick == 5) { return std::ldexp(1.0F, -140); } // subnormal territory
    if (pick == 6) { return 0.5F; }  // exact halves of the 2^32 scale
    const std::uint32_t exponent = rng() % 255;
    const std::uint32_t bits     = (rng() & 0x807FFFFFu) | (exponent << 23);
    return std::bit_cast<float>(bits);
}

// The per-pair contribution equals its definition, on the values that bound it: the clamp, exact
// halves, subnormals, signed zeros and every exponent.
void per_pair_rounding() {
    std::mt19937 rng(20261217);
    for (int i = 0; i < 200000; ++i) {
        const float value  = any_float(rng);
        const float weight = any_float(rng);
        const long long got = ops::fixed_product(value, weight);
        long long want;
        if (std::isfinite(value) && std::isfinite(weight) && value != 0.0F && weight != 0.0F) {
            want = reference(value, weight);
        } else {
            // NaN, infinite times zero and the clamp's corners: the documented -/+4e18 behaviour,
            // which the FP64 form agrees with only where fmin/fmax do; compare those directly.
            const double scaled = std::fmin(
                std::fmax(double(value) * double(weight) * 4294967296.0, -4.0e18), 4.0e18);
            if (std::isnan(scaled)) { want = -ops::kFixedClamp; } // fmax(NaN, -4e18) is -4e18
            else { want = std::llrint(scaled); }
        }
        if (got != want) {
            check(false, "fixed_product(" + std::to_string(value) + ", " +
                             std::to_string(weight) + ") = " + std::to_string(got) + ", want " +
                             std::to_string(want));
            return;
        }
    }
    check(true, "per-pair rounding");
}

// One token's pairs' contributions, summed in pair order: the sum every arrangement must reach.
std::vector<long long> call_sums(const std::vector<float>& values,
                                 const std::vector<float>& weights, int tokens, int top) {
    std::vector<long long> sums(std::size_t(tokens), 0);
    for (std::size_t p = 0; p < values.size(); ++p) {
        sums[std::size_t(p) / std::size_t(top)] += ops::fixed_product(values[p], weights[p]);
    }
    return sums;
}

// The merge the second stage performs: each window's (or each compacted row's) contributions added
// into the plane as they arrive. `order` gives the arrival order of the pairs.
std::vector<long long> merge_in_order(const std::vector<float>& values,
                                      const std::vector<float>& weights, int tokens, int top,
                                      const std::vector<int>& order) {
    std::vector<long long> plane(std::size_t(tokens), 0);
    for (const int p : order) {
        plane[std::size_t(p) / std::size_t(top)] += ops::fixed_product(values[p], weights[p]);
    }
    return plane;
}

void window_and_compaction_orders() {
    std::mt19937 rng(7);
    constexpr int kTokens = 512, kTop = 10;
    const std::size_t pairs = std::size_t(kTokens) * kTop;
    std::vector<float> values(pairs), weights(pairs);
    std::normal_distribution<float> normal(0.0F, 4.0F);
    std::uniform_real_distribution<float> unit(0.0F, 1.0F);
    for (std::size_t p = 0; p < pairs; ++p) {
        values[p]  = normal(rng);
        weights[p] = unit(rng);
    }
    // The clamp's corners among the pairs: a saturated contribution must land the same wherever.
    for (std::size_t p = 0; p < pairs; p += 512) {
        values[p] = 1e30F;
    }
    const auto reference_sums = call_sums(values, weights, kTokens, kTop);

    // Windows of 32/64/128 tokens, forward, reversed and interleaved: every arrangement's plane is
    // the pair-order plane's bits.
    for (const int window : {32, 64, 128}) {
        std::vector<std::vector<int>> windows;
        for (int t0 = 0; t0 < kTokens; t0 += window) {
            const int t1 = std::min(kTokens, t0 + window);
            std::vector<int> ids;
            for (int t = t0; t < t1; ++t) {
                for (int k = 0; k < kTop; ++k) { ids.push_back(t * kTop + k); }
            }
            windows.push_back(std::move(ids));
        }
        // Forward.
        {
            std::vector<int> order;
            for (const auto& w : windows) { order.insert(order.end(), w.begin(), w.end()); }
            check(merge_in_order(values, weights, kTokens, kTop, order) == reference_sums,
                  "windows of " + std::to_string(window) + ", forward");
        }
        // Reversed window order.
        {
            std::vector<int> order;
            for (auto w = windows.rbegin(); w != windows.rend(); ++w) {
                order.insert(order.end(), w->begin(), w->end());
            }
            check(merge_in_order(values, weights, kTokens, kTop, order) == reference_sums,
                  "windows of " + std::to_string(window) + ", reversed");
        }
        // Interleaved: one pair-row of each window in turn, as two ranks' windows overlap.
        if (windows.size() >= 2) {
            std::vector<int> order;
            order.reserve(pairs);
            for (std::size_t i = 0; i < windows.front().size(); ++i) {
                for (const auto& w : windows) {
                    if (i < w.size()) { order.push_back(w[i]); }
                }
            }
            check(order.size() == pairs, "the interleaving covers every pair");
            check(merge_in_order(values, weights, kTokens, kTop, order) == reference_sums,
                  "windows of " + std::to_string(window) + ", interleaved");
        }
    }

    // Compaction: the CPU takes some of the call's pairs (here: two of every token's three route
    // groups), compacted into rows and returned in a shuffled order; the GPU runs the rest. The
    // second stage adds the CPU's row i through the call's pair id scatter[i], and the plane is
    // the pair-order plane's bits whatever both sides' orders.
    for (int trial = 0; trial < 8; ++trial) {
        std::vector<int> scatter, rest;
        for (std::size_t p = 0; p < pairs; ++p) {
            if ((p + std::size_t(trial)) % 3 != 0) {
                scatter.push_back(int(p));
            } else {
                rest.push_back(int(p));
            }
        }
        // Shuffle both sides' arrival orders: the products come back in any order.
        for (std::vector<int>* ids : {&scatter, &rest}) {
            for (std::size_t i = ids->size(); i-- > 0;) {
                std::swap((*ids)[i], (*ids)[rng() % (i + 1)]);
            }
        }
        std::vector<int> arrival = scatter;
        arrival.insert(arrival.end(), rest.begin(), rest.end()); // the CPU's rows, then the GPU's
        check(merge_in_order(values, weights, kTokens, kTop, arrival) == reference_sums,
              "compacted rows, shuffled (trial " + std::to_string(trial) + ")");
    }

    // Eight parts, as add_fixed_parts takes: the windows' planes added as separate parts.
    {
        std::vector<std::vector<long long>> parts;
        for (int w = 0; w < 8; ++w) {
            std::vector<int> order;
            for (int t = w; t < kTokens; t += 8) {
                for (int k = 0; k < kTop; ++k) { order.push_back(t * kTop + k); }
            }
            parts.push_back(merge_in_order(values, weights, kTokens, kTop, order));
        }
        std::vector<long long> summed(kTokens, 0);
        for (const auto& part : parts) {
            for (int t = 0; t < kTokens; ++t) { summed[t] += part[t]; }
        }
        check(summed == reference_sums, "eight parts added as integers");
    }
}

} // namespace

int main() {
    try {
        per_pair_rounding();
        window_and_compaction_orders();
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