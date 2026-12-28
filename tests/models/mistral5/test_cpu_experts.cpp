// Mistral 5's CPU experts at prompt width: ExpertCpuProducts::compute_window()'s compacted tile
// products against the whole-call compute()'s per-pair products and against one cpu_rows_scalar
// call per pair (the qualified primitive), across tiles and in the scatter's pair order.

#include "models/mistral5/cpu_experts.h"

#include "models/mistral5/cpu_rows.h"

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
using namespace ninfer::models::mistral5;

namespace {

int failures = 0;

void require(bool condition, const std::string& what) {
    if (!condition) {
        std::printf("FAIL: %s\n", what.c_str());
        ++failures;
    }
}

// The test's geometry: latent 32 (one MXFP4 block), expert width 64 (two blocks), two routed
// experts a token, three of them.
constexpr int kLatent = 32, kWidth = 64, kRoutes = 2, kExperts = 3, kTokens = 5;

// A synthetic MXFP4 row: one 17-byte block per 32 values -- an exponent-only scale byte and 16
// bytes of nibbles.
struct Expert {
    std::vector<std::uint8_t> up, down; // [width][latent], [latent][width]
};

void write_row(std::mt19937& rng, std::uint8_t* row, int k) {
    static const std::uint8_t kExponents[4] = {120, 124, 127, 130};
    std::uniform_int_distribution<int> nibble(0, 255);
    for (int at = 0; at < k; at += 32) {
        std::uint8_t* block = row + std::size_t(at / 32) * 17;
        block[0]            = kExponents[(at / 32 + rng()) % 4];
        for (int j = 0; j < 16; ++j) { block[1 + j] = std::uint8_t(nibble(rng)); }
    }
}

Expert make_expert(std::mt19937& rng) {
    Expert e;
    e.up.resize(std::size_t(kWidth) * ((kLatent + 31) / 32) * 17);
    e.down.resize(std::size_t(kLatent) * ((kWidth + 31) / 32) * 17);
    for (std::size_t r = 0; r < kWidth; ++r) { write_row(rng, e.up.data() + r * 17, kLatent); }
    for (std::size_t r = 0; r < kLatent; ++r) { write_row(rng, e.down.data() + r * 34, kWidth); }
    return e;
}

} // namespace

int main() {
    std::mt19937 rng(20261211);
    CpuExperts cpu(kLatent, kWidth, kRoutes, false, {}, {}, ops::GgufCpuBackend::Scalar);
    std::vector<Expert> experts;
    for (int e = 0; e < kExperts; ++e) { experts.push_back(make_expert(rng)); }

    // The call: tokens' BF16 rows, each token's two distinct experts.
    std::normal_distribution<float> normal(0.0F, 1.0F);
    std::vector<std::uint16_t> xb(std::size_t(kTokens) * kLatent);
    for (auto& v : xb) {
        const std::uint32_t bits = std::bit_cast<std::uint32_t>(normal(rng));
        v                        = std::uint16_t(bits >> 16);
    }
    std::vector<std::int32_t> ids(std::size_t(kTokens) * kRoutes);
    std::uniform_int_distribution<int> pick(0, kExperts - 1);
    for (int t = 0; t < kTokens; ++t) {
        ids[std::size_t(t) * kRoutes]     = pick(rng);
        ids[std::size_t(t) * kRoutes + 1] = (pick(rng) + 1 + ids[std::size_t(t) * kRoutes]) % kExperts;
    }
    std::vector<std::int32_t> all(kExperts);
    std::iota(all.begin(), all.end(), 0);
    std::vector<std::vector<const std::byte*>> blobs(kExperts);
    for (int e = 0; e < kExperts; ++e) {
        blobs[e] = {reinterpret_cast<const std::byte*>(experts[e].up.data()),
                    reinterpret_cast<const std::byte*>(experts[e].down.data())};
    }

    // The whole-call products: one row per pair.
    const std::size_t whole_bytes = std::size_t(ids.size()) * kLatent * 2;
    std::vector<std::byte> whole_products(whole_bytes), tile_products(whole_bytes);
    ExpertCpuProducts::Work whole_work;
    whole_work.layer    = 0;
    whole_work.experts  = all;
    whole_work.blobs    = blobs;
    whole_work.ids      = ids;
    whole_work.inputs   = reinterpret_cast<const std::byte*>(xb.data());
    whole_work.products = whole_products.data();
    const auto whole_done = cpu.compute(whole_work);
    require(whole_done.bytes == whole_bytes, "the whole call's products fill the buffer");

    // The qualified primitive: one pair's product as a single cpu_rows_scalar call each way.
    const auto naive = [&](int pair, std::uint16_t* row) {
        const int token = pair / kRoutes;
        float x[kLatent];
        for (int i = 0; i < kLatent; ++i) {
            x[i] = std::bit_cast<float>(std::uint32_t(xb[std::size_t(token) * kLatent + i]) << 16);
        }
        float middle[kWidth], out[kLatent];
        CpuRowsCall up;
        up.weights   = experts[std::size_t(ids[pair])].up.data();
        up.k         = kLatent;
        up.begin     = 0;
        up.end       = kWidth;
        up.columns   = 1;
        up.x[0]      = x;
        up.out[0]    = middle;
        up.activate  = true;
        cpu_rows_scalar(up);
        CpuRowsCall down;
        down.weights = experts[std::size_t(ids[pair])].down.data();
        down.k       = kWidth;
        down.begin   = 0;
        down.end     = kLatent;
        down.columns = 1;
        down.x[0]    = middle;
        down.out[0]  = out;
        cpu_rows_scalar(down);
        for (int r = 0; r < kLatent; ++r) {
            row[r] = std::uint16_t(std::bit_cast<std::uint32_t>(out[r]) >> 16);
        }
    };

    // The tile plane: the tile's BF16 rows.
    const auto plane_of = [&](int begin, int end) {
        std::vector<std::byte> plane(std::size_t(end - begin) * kLatent * 2);
        std::memcpy(plane.data(), xb.data() + std::size_t(begin) * kLatent, plane.size());
        return plane;
    };

    // One tile over the whole call: its rows are the call's pairs in ascending order.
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
        require(done.bytes == whole_bytes, "the tile's products fill their rows");
        require(done.widest > 0 && done.jobs > 0, "the tile counts jobs and its widest expert");
        require(done.phases.quantize + done.phases.gate_up + done.phases.down > 0,
                "the tile's phases took time");
        bool ok = true;
        std::vector<std::uint16_t> row(kLatent);
        for (std::size_t i = 0; i < ids.size(); ++i) {
            const auto* got = reinterpret_cast<const std::uint16_t*>(tile_products.data()) +
                              i * kLatent;
            naive(int(i), row.data());
            for (int r = 0; r < kLatent; ++r) {
                if (got[r] != row[r]) { ok = false; }
            }
        }
        require(ok, "the tile's rows equal the per-pair products");
        // A tile of one token: its rows are that token's pairs, however few experts it routes to.
        {
            const std::vector<std::byte> plane = plane_of(0, 1);
            ExpertCpuProducts::Work one;
            one.layer       = 0;
            one.experts     = all;
            one.blobs       = blobs;
            one.ids         = ids;
            one.token_begin = 0;
            one.token_end   = 1;
            one.inputs      = plane.data();
            one.products    = tile_products.data();
            one.pool        = nullptr;
            std::vector<std::int32_t> sc;
            for (int p = 0; p < kRoutes; ++p) { sc.push_back(p); }
            one.scatter = sc;
            const auto done = cpu.compute_window(one);
            require(done.bytes == std::size_t(kRoutes) * kLatent * 2, "the one-token tile's rows");
            std::vector<std::uint16_t> nr(kLatent);
            bool one_ok = true;
            for (std::int32_t p : sc) {
                naive(p, nr.data());
                const auto* got = reinterpret_cast<const std::uint16_t*>(tile_products.data()) +
                                  std::size_t(p) * kLatent;
                for (int r = 0; r < kLatent; ++r) {
                    if (got[r] != nr[r]) { one_ok = false; }
                }
            }
            require(one_ok, "the one-token tile's rows equal the per-pair products");
        }
        const auto* whole_rows = reinterpret_cast<const std::uint16_t*>(whole_products.data());
        bool whole_ok = true;
        for (std::size_t i = 0; i < ids.size(); ++i) {
            for (int r = 0; r < kLatent; ++r) {
                const auto* got = reinterpret_cast<const std::uint16_t*>(tile_products.data()) +
                                  i * kLatent;
                if (got[r] != whole_rows[i * kLatent + r]) { whole_ok = false; }
            }
        }
        require(whole_ok, "the tile's rows equal the whole call's pair rows");
    }

    // Two tiles: the rows in tile order meet the same products.
    {
        const int split = 3;
        bool ok = true;
        for (int begin = 0; begin < kTokens; begin += split) {
            const int end                   = std::min(kTokens, begin + split);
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
            for (int p = begin * kRoutes; p < end * kRoutes; ++p) { scatter.push_back(p); }
            work.scatter = scatter;
            const auto done = cpu.compute_window(work);
            const std::size_t rows = done.bytes / (std::size_t(kLatent) * 2);
            require(rows == scatter.size(), "the tile's rows match its scatter");
            std::vector<std::uint16_t> row(kLatent);
            for (std::size_t i = 0; i < rows; ++i) {
                const auto* got = reinterpret_cast<const std::uint16_t*>(tile_products.data()) +
                                  i * kLatent;
                naive(scatter[i], row.data());
                for (int r = 0; r < kLatent; ++r) {
                    if (got[r] != row[r]) { ok = false; }
                }
            }
        }
        require(ok, "both tiles' rows equal the per-pair products");
    }

    // One expert's noncontiguous pairs over the full input plane: only those tokens are converted,
    // and the tile's scatter determines the compacted rows.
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
        require(done.bytes == tile_pairs.size() * kLatent * 2,
                "a single-expert tile writes exactly its scatter rows");
        bool tile_ok = true;
        std::vector<std::uint16_t> row(kLatent);
        for (std::size_t i = 0; i < tile_pairs.size(); ++i) {
            naive(tile_pairs[i], row.data());
            const auto* got = reinterpret_cast<const std::uint16_t*>(tile_products.data()) +
                              i * kLatent;
            for (int r = 0; r < kLatent; ++r) {
                if (got[r] != row[r]) { tile_ok = false; }
            }
        }
        require(tile_ok, "a single-expert tile equals the naive products at its call pairs");
    }

    if (failures == 0) {
        std::printf("mistral5 cpu experts: OK\n");
        return 0;
    }
    std::printf("mistral5 cpu experts: %d failure(s)\n", failures);
    return 1;
}