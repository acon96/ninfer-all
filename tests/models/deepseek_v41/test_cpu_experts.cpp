// DeepSeek-V4.1's CPU experts at prompt width: ExpertCpuProducts::compute_window()'s compacted
// tile products against the whole-call compute()'s per-token fixed-point sums (the same stored
// blocks and the same q8_1 arithmetic, so the bits must meet), across tiles, in the scatter's
// pair order, and against a naive per-pair recomputation of the documented products.

#include "models/deepseek_v41/cpu_experts.h"

#include "ops/common/fixed_point.cuh"
#include "ops/moe_experts/gguf_expert_cpu.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::models::deepseek_v41;

namespace {

int failures = 0;

void require(bool condition, const std::string& what) {
    if (!condition) {
        std::printf("FAIL: %s\n", what.c_str());
        ++failures;
    }
}

// The test's geometry: hidden 64, expert width 32, two routed experts a token, four of them.
constexpr int kHidden = 64, kWidth = 32, kTop = 2, kExperts = 4, kTokens = 9;
constexpr float kLimit = 7.0F;
constexpr std::int64_t kUpRowBytes = (kHidden / 32) * 34; // one [gate; up] row: hidden values
constexpr std::int64_t kDownRowBytes = (kWidth / 32) * 34;

float half_to_float(std::uint16_t bits) {
    return __half2float(__ushort_as_half(bits));
}

std::uint16_t float_to_half(float v) { return __half_as_ushort(__float2half(v)); }

// Q8_0 blocks of a synthetic expert: d from a small table (exact in binary16), random codes.
struct Expert {
    std::vector<std::uint8_t> gate_up, down; // [2*width][hidden], [hidden][width]
};

void write_block(std::mt19937& rng, std::uint8_t* block, float d) {
    const std::uint16_t bits = float_to_half(d);
    block[0]                 = std::uint8_t(bits & 0xFF);
    block[1]                 = std::uint8_t(bits >> 8);
    std::uniform_int_distribution<int> code(-128, 127);
    for (int j = 0; j < 32; ++j) { block[2 + j] = std::uint8_t(std::int8_t(code(rng))); }
}

Expert make_expert(std::mt19937& rng) {
    static const float kScales[3] = {0.5F, 0.25F, 1.0F};
    Expert e;
    // The stored bytes' tail the vector rows may read past a row's end, as the engine stages them.
    e.gate_up.resize(std::size_t(2 * kWidth) * (kHidden / 32) * 34 + 256);
    e.down.resize(std::size_t(kHidden) * (kWidth / 32) * 34 + 256);
    for (std::size_t i = 0; i < e.gate_up.size() / 34; ++i) {
        write_block(rng, e.gate_up.data() + i * 34, kScales[i % 3]);
    }
    for (std::size_t i = 0; i < e.down.size() / 34; ++i) {
        write_block(rng, e.down.data() + i * 34, kScales[i % 3]);
    }
    return e;
}

} // namespace

int main() {
    std::mt19937 rng(20261210);
    const std::vector<CpuExpertLayer> expert_layers(
        kExperts, CpuExpertLayer{QType::GGUF_Q8_0, QType::GGUF_Q8_0, kUpRowBytes, kDownRowBytes});
    CpuExperts cpu(expert_layers, kHidden, kWidth, kTop, kLimit);
    std::vector<Expert> experts;
    for (int e = 0; e < kExperts; ++e) { experts.push_back(make_expert(rng)); }

    // The call: tokens' BF16 inputs, each token's two distinct experts and their weights, guard
    // factors.
    std::normal_distribution<float> normal(0.0F, 1.0F);
    std::vector<std::uint16_t> xb(std::size_t(kTokens) * kHidden);
    for (auto& v : xb) {
        const std::uint32_t bits = std::bit_cast<std::uint32_t>(normal(rng));
        v                        = std::uint16_t(bits >> 16);
    }
    std::vector<std::int32_t> ids(std::size_t(kTokens) * kTop);
    std::vector<float> weights(ids.size()), scales(kTokens);
    std::uniform_int_distribution<int> pick(0, kExperts - 1);
    for (int t = 0; t < kTokens; ++t) {
        ids[std::size_t(t) * kTop]     = pick(rng);
        ids[std::size_t(t) * kTop + 1] = (pick(rng) + 1 + ids[std::size_t(t) * kTop]) % kExperts;
        weights[std::size_t(t) * kTop]     = 0.25F + 0.5F * normal(rng);
        weights[std::size_t(t) * kTop + 1] = 0.25F + 0.5F * normal(rng);
        scales[std::size_t(t)]             = 0.5F + 0.1F * normal(rng);
    }
    std::vector<std::int32_t> all(kExperts);
    std::iota(all.begin(), all.end(), 0);

    // The whole-call products: compute()'s inputs are the call's q8_1 activation (the CPU's own
    // quantization, so the two paths meet bit for bit), the weights and the guards.
    ops::GgufCpuActivation whole(kTokens, kHidden);
    whole.prepare_bf16(QType::GGUF_Q8_0, xb.data(), kHidden, kTokens);
    const int groups = kHidden / 32;
    std::vector<std::int8_t> codes(std::size_t(kTokens) * kHidden);
    std::vector<std::uint16_t> ds(std::size_t(kTokens) * groups * 2);
    for (int t = 0; t < kTokens; ++t) {
        std::memcpy(codes.data() + std::size_t(t) * kHidden, whole.codes(t), kHidden);
        for (int g = 0; g < groups; ++g) {
            ds[std::size_t(t) * groups * 2 + g * 2]         = float_to_half(whole.scales(t)[g]);
            ds[std::size_t(t) * groups * 2 + g * 2 + 1]     = float_to_half(whole.value_sums(t)[g]);
        }
    }
    std::vector<std::byte> decode_inputs(codes.size() + ds.size() * 2 + weights.size() * 4 +
                                         scales.size() * 4);
    std::memcpy(decode_inputs.data(), codes.data(), codes.size());
    std::memcpy(decode_inputs.data() + codes.size(), ds.data(), ds.size() * 2);
    std::memcpy(decode_inputs.data() + codes.size() + ds.size() * 2, weights.data(),
                weights.size() * 4);
    std::memcpy(decode_inputs.data() + codes.size() + ds.size() * 2 + weights.size() * 4,
                scales.data(), scales.size() * 4);

    std::vector<std::vector<const std::byte*>> blobs(kExperts);
    for (int e = 0; e < kExperts; ++e) {
        blobs[e] = {reinterpret_cast<const std::byte*>(experts[e].gate_up.data()),
                    reinterpret_cast<const std::byte*>(experts[e].down.data())};
    }
    const std::size_t product_bytes = std::size_t(kTokens) * kHidden * 8;
    std::vector<std::byte> whole_products(product_bytes);
    // The tile's products are per pair, compacted: one row per CPU pair, not per token.
    std::vector<std::byte> tile_products(ids.size() * kHidden * 8);

    ExpertCpuProducts::Work whole_work;
    whole_work.layer    = 0;
    whole_work.experts  = all;
    whole_work.blobs    = blobs;
    whole_work.ids      = ids;
    whole_work.inputs   = decode_inputs.data();
    whole_work.products = whole_products.data();
    const auto whole_done = cpu.compute(whole_work);
    require(whole_done.bytes == product_bytes, "the whole call's products fill the buffer");

    // The naive per-pair oracle: one token's column quantized on its own, the expert's rows over
    // it, the clamped middle, the down rows, weighted into the pair's fixed product.
    const auto naive = [&](int pair, std::int64_t* row) {
        const int token           = pair / kTop;
        const auto* column        = xb.data() + std::size_t(token) * kHidden;
        ops::GgufCpuActivation up_act(1, kHidden), down_act(1, kWidth);
        up_act.prepare_bf16(QType::GGUF_Q8_0, column, kHidden, 1);
        const CpuExpertLayer& layer = expert_layers[std::size_t(ids[pair])];
        std::vector<float> gate(kWidth), up(kWidth);
        std::vector<std::uint16_t> middle_bf16(kWidth);
        const ops::GgufCpuMatrix gu{QType::GGUF_Q8_0, experts[std::size_t(ids[pair])].gate_up.data(),
                                    layer.gate_up_row_bytes, kWidth, kHidden};
        ops::gguf_cpu_rows(gu, up_act, 0, kWidth, gate.data(), kWidth,
                           ops::GgufCpuBackend::Scalar);
        const ops::GgufCpuMatrix upm{
            QType::GGUF_Q8_0,
            experts[std::size_t(ids[pair])].gate_up.data() + kWidth * layer.gate_up_row_bytes,
            layer.gate_up_row_bytes, kWidth, kHidden};
        ops::gguf_cpu_rows(upm, up_act, 0, kWidth, up.data(), kWidth,
                           ops::GgufCpuBackend::Scalar);
        ops::gguf_cpu_clamped_swiglu_bf16(gate.data(), up.data(), std::size_t(kWidth),
                                          scales[std::size_t(token)], kLimit, true,
                                          middle_bf16.data(), ops::GgufCpuBackend::Scalar);
        down_act.prepare_bf16(QType::GGUF_Q8_0, middle_bf16.data(), kWidth, 1);
        const ops::GgufCpuMatrix down{QType::GGUF_Q8_0, experts[std::size_t(ids[pair])].down.data(),
                                      layer.down_row_bytes, kHidden, kWidth};
        std::vector<float> rows(kHidden);
        ops::gguf_cpu_rows(down, down_act, 0, kHidden, rows.data(), kHidden,
                           ops::GgufCpuBackend::Scalar);
        for (int r = 0; r < kHidden; ++r) {
            row[r] = ops::fixed_product(rows[r], weights[std::size_t(pair)]);
        }
    };

    // The tile plane of the call's tokens: their BF16 rows, the pairs' weights, the guards.
    const auto plane_of = [&](int begin, int end) {
        std::vector<std::byte> plane(std::size_t(end - begin) * kHidden * 2 +
                                     std::size_t((end - begin) * kTop) * 4 +
                                     std::size_t(end - begin) * 4);
        std::memcpy(plane.data(), xb.data() + std::size_t(begin) * kHidden,
                    std::size_t(end - begin) * kHidden * 2);
        std::memcpy(plane.data() + std::size_t(end - begin) * kHidden * 2,
                    weights.data() + std::size_t(begin) * kTop,
                    std::size_t((end - begin) * kTop) * 4);
        std::memcpy(plane.data() + std::size_t(end - begin) * kHidden * 2 +
                        std::size_t((end - begin) * kTop) * 4,
                    scales.data() + std::size_t(begin), std::size_t(end - begin) * 4);
        return plane;
    };

    // One tile over the whole call: its rows are the call's CPU pairs in ascending order.
    {
        const std::vector<std::byte> plane = plane_of(0, kTokens);
        ExpertCpuProducts::Work work;
        work.layer       = 0;
        work.experts     = all;
        work.blobs       = blobs;
        work.ids         = ids;
        work.token_begin = 0;
        work.token_end   = kTokens;
        work.inputs      = plane.data();
        work.products    = tile_products.data();
        work.pool        = nullptr;
        std::vector<std::int32_t> scatter(ids.size());
        std::iota(scatter.begin(), scatter.end(), 0);
        work.scatter = scatter;
        const auto done = cpu.compute_window(work);
        require(done.bytes == std::size_t(ids.size()) * kHidden * 8,
                "the tile's products fill their rows");
        require(done.widest > 0 && done.jobs > 0, "the tile counts jobs and its widest expert");
        require(done.phases.quantize + done.phases.gate_up + done.phases.middle + done.phases.down >
                    0,
                "the tile's phases took time");
        std::vector<std::int64_t> sums(std::size_t(kTokens) * kHidden, 0), row(kHidden);
        bool naive_ok = true;
        for (std::size_t i = 0; i < ids.size(); ++i) {
            const auto* got = reinterpret_cast<const std::int64_t*>(tile_products.data()) +
                              i * kHidden;
            naive(int(i), row.data());
            for (int r = 0; r < kHidden; ++r) {
                if (std::int64_t(got[r]) != row[r]) { naive_ok = false; }
                sums[std::size_t(int(i) / kTop) * kHidden + r] += got[r];
            }
        }
        require(naive_ok, "the tile's rows equal the naive per-pair products");
        const auto* whole_sums = reinterpret_cast<const std::int64_t*>(whole_products.data());
        bool sums_ok = true;
        for (int t = 0; t < kTokens; ++t) {
            for (int r = 0; r < kHidden; ++r) {
                if (std::int64_t(whole_sums[std::size_t(t) * kHidden + r]) !=
                    sums[std::size_t(t) * kHidden + r]) {
                    sums_ok = false;
                }
            }
        }
        require(sums_ok, "the tile's per-token sums equal the whole call's");
    }

    // Two tiles: the rows in tile order, scattered, meet the same sums.
    {
        const int split = 4;
        std::vector<std::int64_t> sums(std::size_t(kTokens) * kHidden, 0);
        bool ok = true;
        for (int begin = 0; begin < kTokens; begin += split) {
            const int end             = std::min(kTokens, begin + split);
            const std::vector<std::byte> plane = plane_of(begin, end);
            ExpertCpuProducts::Work work;
            work.layer       = 0;
            work.experts     = all;
            work.blobs       = blobs;
            work.ids         = ids;
            work.token_begin = begin;
            work.token_end   = end;
            work.inputs      = plane.data();
            work.products    = tile_products.data();
            work.pool        = nullptr;
            std::vector<std::int32_t> scatter;
            for (int p = begin * kTop; p < end * kTop; ++p) { scatter.push_back(p); }
            work.scatter = scatter;
            const auto done = cpu.compute_window(work);
            const std::size_t rows = done.bytes / (std::size_t(kHidden) * 8);
            require(rows == scatter.size(), "the tile's rows match its scatter");
            for (std::size_t i = 0; i < rows; ++i) {
                const auto* got = reinterpret_cast<const std::int64_t*>(tile_products.data()) +
                                  i * kHidden;
                std::vector<std::int64_t> row(kHidden);
                naive(scatter[i], row.data());
                for (int r = 0; r < kHidden; ++r) {
                    if (std::int64_t(got[r]) != row[r]) { ok = false; }
                    sums[std::size_t(scatter[i] / kTop) * kHidden + r] += got[r];
                }
            }
        }
        require(ok, "both tiles' rows equal the naive per-pair products");
        const auto* whole_sums = reinterpret_cast<const std::int64_t*>(whole_products.data());
        bool sums_ok = true;
        for (int t = 0; t < kTokens; ++t) {
            for (int r = 0; r < kHidden; ++r) {
                if (std::int64_t(whole_sums[std::size_t(t) * kHidden + r]) !=
                    sums[std::size_t(t) * kHidden + r]) {
                    sums_ok = false;
                }
            }
        }
        require(sums_ok, "the two tiles' sums equal the whole call's");
    }

    // One expert's noncontiguous pairs over the full input plane: the tile's scatter, rather than
    // the token range, determines both the jobs and the compacted rows.
    {
        int expert = 0, most = -1;
        for (int e = 0; e < kExperts; ++e) {
            const int count = int(std::count(ids.begin(), ids.end(), e));
            if (count > most) { most = count; expert = e; }
        }
        std::vector<std::int32_t> tile_pairs;
        for (std::size_t p = 0; p < ids.size(); ++p) {
            if (ids[p] == expert) { tile_pairs.push_back(std::int32_t(p)); }
        }
        const std::vector<std::byte> plane = plane_of(0, kTokens);
        std::vector<std::int32_t> tile_experts{expert};
        std::vector<std::vector<const std::byte*>> tile_blobs{blobs[std::size_t(expert)]};
        ExpertCpuProducts::Work work;
        work.layer       = 0;
        work.experts     = tile_experts;
        work.blobs       = tile_blobs;
        work.ids         = ids;
        work.token_begin = 0;
        work.token_end   = kTokens;
        work.inputs      = plane.data();
        work.products    = tile_products.data();
        work.pool        = nullptr;
        work.scatter     = tile_pairs;
        const auto done  = cpu.compute_window(work);
        require(done.bytes == tile_pairs.size() * kHidden * 8,
                "a single-expert tile writes exactly its scatter rows");
        bool tile_ok = true;
        std::vector<std::int64_t> row(kHidden);
        for (std::size_t i = 0; i < tile_pairs.size(); ++i) {
            naive(tile_pairs[i], row.data());
            const auto* got = reinterpret_cast<const std::int64_t*>(tile_products.data()) +
                              i * kHidden;
            for (int r = 0; r < kHidden; ++r) {
                if (got[r] != row[r]) { tile_ok = false; }
            }
        }
        require(tile_ok, "a single-expert tile equals the naive products at its call pairs");
    }

    if (failures == 0) {
        std::printf("deepseek_v41 cpu experts: OK\n");
        return 0;
    }
    std::printf("deepseek_v41 cpu experts: %d failure(s)\n", failures);
    return 1;
}