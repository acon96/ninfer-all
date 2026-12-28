#pragma once

// One token window of a prompt-width call's GGUF routed experts, computed on the CPU from the
// window's BF16 rows: the gate and up rows over the window's q8_1 activation, the family's middle
// (activation) rounded to BF16 and quantized as q8_1, and the down rows, each pair's product
// weighted by its route into compacted int64 2^-32 fixed-point rows in the window's pair order.
// The delivery's token windows (ExpertCpuProducts::compute_window) call this for every family
// whose experts are GGUF blocks; the activation is the family's own (SwiGLU, clamped SwiGLU,
// GeGLU, SiTU, ...), supplied as a callback, and the weights as a callback so a family may fold
// its overflow guard into them. The products are the GPU's vector kernels' bit for bit, and
// integer sums do not depend on order, so no split of a call's misses changes a bit of the
// block's output.

#include "core/cpu_spin_pool.h"
#include "core/expert_split.h"
#include "ops/common/fixed_point.cuh"
#include "ops/moe_experts/gguf_expert_cpu.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace ninfer::ops {

struct GgufWindowLayer {
    QType gate_up = QType::GGUF_Q4_0, down = QType::GGUF_Q4_0;
    std::int64_t gate_up_row_bytes = 0, down_row_bytes = 0;
    // Gate and up rows in two banks: gate_up is then the gate rows' format.
    bool split                = false;
    QType up                  = gate_up;
    std::int64_t up_row_bytes = 0;
};

struct GgufWindowStats {
    std::size_t bytes = 0; // the compacted product rows written, from products' start
    double microseconds = 0;
    double quantize = 0, gate_up = 0, middle = 0, down = 0;
    std::uint32_t jobs = 0;
    int widest = 0; // the most pairs of one expert in the window
};

namespace gguf_window_detail {

constexpr int kRowQuantum = 16; // rows per task: 64 bytes of FP32 outputs

template <class Job>
void run(CpuSpinPool* pool, std::size_t count, Job&& job) {
    if (pool) { return pool->run(count, job); }
    for (std::size_t i = 0; i < count; ++i) { job(i); }
}

struct Job {
    std::int32_t expert = -1;
    std::vector<int> pairs, tokens; // per column: the pair and its window-local token
    const std::uint8_t* gate_up = nullptr;
    const std::uint8_t* up_rows = nullptr;
    const std::uint8_t* down    = nullptr;
    GgufCpuActivation input, middle, up_input;
    std::vector<float> gate, up, rows;
    std::vector<std::uint16_t> middle_bf16;
};

} // namespace gguf_window_detail

// `xb`: the call's BF16 rows [tokens][hidden]. `pair_ids`: the call pair indices in scatter order.
// `tile_offsets`: when non-empty (length `experts.size() + 1`), tile `i` owns
// `pair_ids[tile_offsets[i] .. tile_offsets[i + 1])`; when empty, each expert in `experts` takes
// every matching pair in `pair_ids`. `weights`: the pairs' FP32 route weights, by call pair.
// `products`: one compacted fixed-point row of `hidden` int64 values per entry of `pair_ids`.
// `activate(gate, up, width, token, pair, job, column, out)` writes one column's BF16 middle from
// its gate and up rows; `weight(pair, job, column)` gives the weight its down product carries (the
// route weight, folded with any guard the family applies). Returns the bytes written and the
// phases' times.
template <class Activate, class Weight>
GgufWindowStats gguf_window_experts(const GgufWindowLayer& layer,
                                    std::span<const std::int32_t> experts,
                                    std::span<const std::vector<const std::byte*>> blobs,
                                    std::span<const std::int32_t> ids,
                                    std::span<const std::int32_t> pair_ids, const std::uint16_t* xb,
                                    const float* weights, int token_begin, int token_end, int top_k,
                                    int hidden, int width, std::uint64_t* products,
                                    CpuSpinPool* pool, GgufCpuBackend backend, Activate&& activate,
                                    Weight&& weight,
                                    std::span<const std::uint32_t> tile_offsets = {}) {
    using namespace gguf_window_detail;
    using Clock = std::chrono::steady_clock;
    const int pairs = int(ids.size());
    const int from  = std::max(0, token_begin * top_k);
    const int to    = std::min(pairs, token_end * top_k);
    const int tokens = token_end - token_begin;
    if (tokens <= 0 || from >= to || (to - from) % top_k != 0 || experts.empty() ||
        pair_ids.empty()) {
        throw std::invalid_argument("gguf window experts: a window of whole tokens");
    }
    const bool tiled = !tile_offsets.empty();
    if (tiled && (tile_offsets.size() != experts.size() + 1 || tile_offsets.front() != 0 ||
                  tile_offsets.back() != pair_ids.size())) {
        throw std::invalid_argument("gguf window experts: invalid tile offsets");
    }
    // The scatter is authoritative: map each call pair to its compacted product row.
    const std::int32_t largest = *std::max_element(experts.begin(), experts.end());
    if (largest < 0) { throw std::invalid_argument("gguf window experts: negative expert id"); }
    std::vector<std::uint8_t> is_cpu(std::size_t(largest) + 1, 0);
    for (const auto e : experts) {
        if (e < 0) { throw std::invalid_argument("gguf window experts: negative expert id"); }
        is_cpu[std::size_t(e)] = 1;
    }
    std::vector<int> row_of(ids.size(), -1);
    for (std::size_t row = 0; row < pair_ids.size(); ++row) {
        const int p = pair_ids[row];
        if (p < from || p >= to) {
            throw std::invalid_argument("gguf window experts: pair outside its input range");
        }
        const std::int32_t e = ids[std::size_t(p)];
        if (e < 0 || std::size_t(e) >= is_cpu.size() || is_cpu[std::size_t(e)] == 0) {
            throw std::invalid_argument("gguf window experts: pair outside the tile's experts");
        }
        if (row_of[std::size_t(p)] != -1) {
            throw std::invalid_argument("gguf window experts: duplicate pair in a prompt tile");
        }
        row_of[std::size_t(p)] = int(row);
    }
    std::vector<Job> jobs(experts.size());
    if (tiled) {
        for (std::size_t i = 0; i < experts.size(); ++i) {
            const std::uint32_t b = tile_offsets[i], e = tile_offsets[i + 1];
            if (e < b) { throw std::invalid_argument("gguf window experts: unsorted tile offsets"); }
            Job& job   = jobs[i];
            job.expert = experts[i];
            job.pairs.reserve(e - b);
            job.tokens.reserve(e - b);
            for (std::uint32_t r = b; r < e; ++r) {
                const int p = pair_ids[r];
                if (ids[std::size_t(p)] != job.expert) {
                    throw std::invalid_argument("gguf window experts: tile pair expert mismatch");
                }
                job.pairs.push_back(p);
                job.tokens.push_back(p / top_k - token_begin);
            }
        }
    } else {
        std::vector<int> job_of(std::size_t(largest) + 1, -1);
        for (std::size_t i = 0; i < experts.size(); ++i) {
            jobs[i].expert                    = experts[i];
            job_of[std::size_t(experts[i])]   = int(i);
        }
        for (const auto p : pair_ids) {
            const int j = job_of[std::size_t(ids[std::size_t(p)])];
            if (j < 0) { continue; }
            jobs[std::size_t(j)].pairs.push_back(p);
            jobs[std::size_t(j)].tokens.push_back(p / top_k - token_begin);
        }
    }
    for (std::size_t i = 0; i < experts.size(); ++i) {
        Job& job = jobs[i];
        if (job.pairs.empty()) { continue; }
        if (blobs[i].size() < (layer.split ? 3U : 2U)) {
            throw std::invalid_argument("gguf window experts: an expert without its blobs");
        }
        job.gate_up = reinterpret_cast<const std::uint8_t*>(blobs[i][0]);
        job.up_rows = layer.split ? reinterpret_cast<const std::uint8_t*>(blobs[i][1])
                                  : job.gate_up + std::size_t(width) * layer.gate_up_row_bytes;
        job.down    = reinterpret_cast<const std::uint8_t*>(blobs[i][layer.split ? 2 : 1]);
        const std::size_t n = job.pairs.size();
        job.input.fit(int(n), hidden);
        job.middle.fit(int(n), width);
        job.input.reset(layer.gate_up, int(n));
        job.middle.reset(layer.down, int(n));
        if (layer.split) {
            job.up_input.fit(int(n), hidden);
            job.up_input.reset(layer.up, int(n));
        }
        job.gate.resize(n * width);
        job.up.resize(n * width);
        job.middle_bf16.resize(n * width);
        job.rows.resize(n * hidden);
    }
    int widest = 0;
    for (const auto& job : jobs) { widest = std::max(widest, int(job.pairs.size())); }
    const int rows = int(pair_ids.size());
    // Quantize: each column's BF16 token as q8_1, a column a task.
    std::vector<std::pair<std::size_t, int>> columns;
    double cost = 0;
    for (std::size_t i = 0; i < jobs.size(); ++i) {
        cost += ExpertSplit::cpu_work(1.0, int(jobs[i].pairs.size()));
        for (std::size_t j = 0; j < jobs[i].pairs.size(); ++j) { columns.emplace_back(i, int(j)); }
    }
    const std::uint32_t threads = pool ? pool->threads() : 1;
    auto begun = Clock::now();
    run(pool, columns.size(), [&](std::size_t index) {
        const auto [i, j] = columns[index];
        Job& job          = jobs[i];
        job.input.quantize_bf16(j, xb + std::size_t(job.tokens[std::size_t(j)]) * hidden, 0,
                                job.input.groups());
        if (layer.split) {
            job.up_input.quantize_bf16(j, xb + std::size_t(job.tokens[std::size_t(j)]) * hidden, 0,
                                       job.up_input.groups());
        }
    });
    const double quantize_us =
        std::chrono::duration<double, std::micro>((pool ? pool->finished() : Clock::now()) - begun)
            .count();
    // Gate and up rows: the stored [gate; up] matrix's first and second `width` rows, or a split
    // bank's own up rows.
    std::vector<RowPart> parts;
    std::vector<std::size_t> active; // the jobs the window routes to, in job order
    for (std::size_t i = 0; i < jobs.size(); ++i) {
        if (jobs[i].pairs.empty()) { continue; }
        active.push_back(i);
        const double one = ExpertSplit::cpu_work(1.0, int(jobs[i].pairs.size()));
        parts.push_back({width, one});
        parts.push_back({width, one});
    }
    auto tasks = row_tasks(parts, threads, kRowQuantum);
    const std::size_t gu_tasks = tasks.size();
    begun                     = Clock::now();
    run(pool, tasks.size(), [&](std::size_t index) {
        const RowTask& task = tasks[index];
        Job& job            = jobs[active[task.part / 2]];
        const bool is_up    = (task.part & 1U) != 0;
        const bool own      = is_up && layer.split;
        const GgufCpuMatrix w{own ? layer.up : layer.gate_up, is_up ? job.up_rows : job.gate_up,
                              own ? layer.up_row_bytes : layer.gate_up_row_bytes, width, hidden};
        gguf_cpu_rows(w, own ? job.up_input : job.input, task.begin, task.end,
                      (is_up ? job.up : job.gate).data(), width, backend);
    });
    const double gate_up_us =
        std::chrono::duration<double, std::micro>((pool ? pool->finished() : Clock::now()) - begun)
            .count();
    // The BF16 middle, as the GPU stores it before quantizing it for the down rows, a pair a task.
    begun = Clock::now();
    run(pool, columns.size(), [&](std::size_t index) {
        const auto [i, j] = columns[index];
        Job& job          = jobs[i];
        const std::size_t at = std::size_t(j) * width;
        activate(job.gate.data() + at, job.up.data() + at, width, job.tokens[std::size_t(j)],
                 job.pairs[std::size_t(j)], i, j, job.middle_bf16.data() + at);
        job.middle.quantize_bf16(j, job.middle_bf16.data() + at, 0, job.middle.groups());
    });
    const double middle_us =
        std::chrono::duration<double, std::micro>((pool ? pool->finished() : Clock::now()) - begun)
            .count();
    // The down rows: each pair's weighted product, int64 2^-32 fixed point, compactly in the
    // window's pair order -- the family's second stage adds them into the token's fixed sum.
    const RowPart down{hidden, cost};
    tasks = row_tasks(std::span(&down, 1), threads, kRowQuantum);
    begun = Clock::now();
    run(pool, tasks.size(), [&](std::size_t index) {
        const int begin = tasks[index].begin;
        const int end   = tasks[index].end;
        for (std::size_t i = 0; i < active.size(); ++i) {
            Job& job = jobs[active[i]];
            const GgufCpuMatrix w{layer.down, job.down, layer.down_row_bytes, hidden, width};
            gguf_cpu_rows(w, job.middle, begin, end, job.rows.data(), std::size_t(hidden), backend);
            for (std::size_t j = 0; j < job.pairs.size(); ++j) {
                // Family callbacks index their per-expert state by the original job, not by the
                // compacted active ordinal (the scatter order remains independent of this index).
                const float wgt = weight(job.pairs[j], active[i], j);
                const float* row = job.rows.data() + j * hidden;
                auto* to = products + std::size_t(row_of[std::size_t(job.pairs[j])]) * hidden;
                for (int r = begin; r < end; ++r) {
                    to[r] = static_cast<std::uint64_t>(fixed_product(row[r], wgt));
                }
            }
        }
    });
    const double down_us =
        std::chrono::duration<double, std::micro>((pool ? pool->finished() : Clock::now()) - begun)
            .count();
    return {std::size_t(rows) * hidden * 8, quantize_us + gate_up_us + middle_us + down_us,
            quantize_us, gate_up_us, middle_us, down_us,
            std::uint32_t(gu_tasks + 2 * columns.size()), widest};
}

} // namespace ninfer::ops
