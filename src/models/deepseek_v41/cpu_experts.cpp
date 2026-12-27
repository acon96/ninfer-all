#include "models/deepseek_v41/cpu_experts.h"

#include "core/cpu_spin_pool.h"
#include "core/expert_split.h"
#include "core/qtype.h"
#include "ops/linear/gguf/ggml_bridge.h"
#include "ops/linear/gguf/gguf_linear.h"
// After the bridge, which brings the CUDA host definitions fixed_point.cuh's qualifiers need.
#include "ops/common/fixed_point.cuh"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <stdexcept>

namespace ninfer::models::deepseek_v41 {
namespace {

namespace gguf = ops::gguf;

// Rows per task are a multiple of 16 (64 bytes of FP32 outputs). A [gate; up] task takes rows of
// one expert's gate or up, a down task the same rows of every CPU expert, so that no two tasks add
// to the same sums.
constexpr int kRowQuantum = 16;

template <class Job>
void run(CpuSpinPool* pool, std::size_t count, Job&& job) {
    if (pool) { return pool->run(count, job); }
    for (std::size_t i = 0; i < count; ++i) { job(i); }
}

} // namespace

CpuExperts::CpuExperts(std::vector<CpuExpertLayer> layers, int hidden, int width, int top_k,
                       float limit)
    : layers_(std::move(layers)), hidden_(hidden), width_(width), top_k_(top_k), limit_(limit),
      backend_(ops::gguf_cpu_backend_selected(ops::GgufCpuBackend::Automatic)) {
    if (hidden <= 0 || width <= 0 || hidden % 32 != 0 || width % 32 != 0 || top_k <= 0 ||
        !(limit > 0)) {
        throw std::invalid_argument("DeepSeek-V4.1 CPU experts: invalid expert geometry");
    }
}

bool CpuExperts::computes(const CpuExpertLayer& layer, int hidden, int width) noexcept {
    const auto fits = [](QType format, int k) {
        return ops::gguf_cpu_supported(format) && k % gguf_block_shape(format).elements == 0;
    };
    return fits(layer.gate_up, hidden) && fits(layer.down, width) &&
           (!layer.split || fits(layer.up, hidden));
}

std::size_t CpuExperts::activation_bytes(int tokens) const {
    return gguf::vector_activation_bytes(hidden_, tokens);
}
std::size_t CpuExperts::weight_bytes(int tokens) const { return std::size_t(tokens) * top_k_ * 4; }
std::size_t CpuExperts::input_bytes() const {
    return activation_bytes(kMaxTokens) + weight_bytes(kMaxTokens) + scale_bytes(kMaxTokens);
}
std::size_t CpuExperts::product_bytes() const { return std::size_t(kMaxTokens) * hidden_ * 8; }

bool CpuExperts::supports(std::size_t layer) const {
    return layer < layers_.size() && computes(layers_[layer], hidden_, width_);
}

ExpertCpuProducts::Done CpuExperts::compute(const Work& work) {
    using Clock                 = std::chrono::steady_clock;
    const auto started          = Clock::now();
    const CpuExpertLayer& layer = layers_.at(work.layer);
    const int pairs  = int(work.ids.size());
    const int tokens = pairs / top_k_;
    if (pairs % top_k_ != 0 || tokens < 1 || tokens > kMaxTokens) {
        throw std::invalid_argument("DeepSeek-V4.1 CPU experts: a call of 1 to 64 tokens");
    }
    const auto* base    = reinterpret_cast<const std::uint8_t*>(work.inputs);
    const auto* codes   = reinterpret_cast<const std::int8_t*>(base);
    const auto* ds      = reinterpret_cast<const std::uint16_t*>(
        base + gguf::vector_activation_scales_offset(hidden_, tokens));
    const auto* weights = reinterpret_cast<const float*>(base + activation_bytes(tokens));
    const auto* scales  =
        reinterpret_cast<const float*>(base + activation_bytes(tokens) + weight_bytes(tokens));
    auto* sums = reinterpret_cast<std::uint64_t*>(work.products);
    std::memset(sums, 0, std::size_t(tokens) * hidden_ * 8);

    const std::size_t count = work.experts.size();
    if (jobs_.size() < count) { jobs_.resize(count); }
    for (std::size_t i = 0; i < count; ++i) {
        Job& job   = jobs_[i];
        job.expert = work.experts[i];
        job.pairs.clear();
        job.tokens.clear();
        for (int p = 0; p < pairs; ++p) {
            if (work.ids[std::size_t(p)] != job.expert) { continue; }
            job.pairs.push_back(p);
            job.tokens.push_back(p / top_k_);
        }
        if (job.pairs.empty() || work.blobs[i].size() < (layer.split ? 3U : 2U)) {
            throw std::invalid_argument("DeepSeek-V4.1 CPU experts: an expert without pairs or blobs");
        }
        job.gate_up = reinterpret_cast<const std::uint8_t*>(work.blobs[i][0]);
        job.up_rows = layer.split ? reinterpret_cast<const std::uint8_t*>(work.blobs[i][1])
                                  : job.gate_up + std::size_t(width_) * layer.gate_up_row_bytes;
        job.down    = reinterpret_cast<const std::uint8_t*>(work.blobs[i][layer.split ? 2 : 1]);
        const std::size_t n = job.pairs.size();
        job.input.fit(int(n), hidden_);
        job.middle.fit(int(n), width_);
        job.input.load_q8_1(layer.gate_up, codes, ds, job.tokens);
        if (layer.split) {
            job.up_input.fit(int(n), hidden_);
            job.up_input.load_q8_1(layer.up, codes, ds, job.tokens);
        }
        job.middle.reset(layer.down, int(n));
        job.gate.resize(n * width_);
        job.up.resize(n * width_);
        job.middle_bf16.resize(n * width_);
        job.rows.resize(n * hidden_);
    }

    // Gate and up rows: the stored [gate; up] matrix's first and second `width` rows.
    std::vector<RowPart> parts;
    double cost = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const double one = ExpertSplit::cpu_work(1.0, int(jobs_[i].pairs.size()));
        parts.push_back({width_, one});
        parts.push_back({width_, one});
        cost += one;
    }
    const std::uint32_t threads = work.pool ? work.pool->threads() : 1;
    auto tasks                  = row_tasks(parts, threads, kRowQuantum);
    run(work.pool, tasks.size(), [&](std::size_t index) {
        const RowTask& task = tasks[index];
        Job& job            = jobs_[task.part / 2];
        const bool is_up    = (task.part & 1U) != 0;
        const bool own      = is_up && layer.split;
        const ops::GgufCpuMatrix w{
            own ? layer.up : layer.gate_up, is_up ? job.up_rows : job.gate_up,
            own ? layer.up_row_bytes : layer.gate_up_row_bytes, width_, hidden_};
        ops::gguf_cpu_rows(w, own ? job.up_input : job.input, task.begin, task.end,
                           (is_up ? job.up : job.gate).data(), width_, backend_);
    });
    const auto rows_done = work.pool ? work.pool->finished() : Clock::now();
    const auto middle    = Clock::now();
    // The BF16 middle, as the GPU stores it before quantizing it for the down rows, a pair a task.
    std::vector<std::pair<std::uint32_t, int>> columns;
    for (std::size_t i = 0; i < count; ++i) {
        for (int j = 0; j < int(jobs_[i].pairs.size()); ++j) { columns.emplace_back(i, j); }
    }
    run(work.pool, columns.size(), [&](std::size_t index) {
        const auto [i, j]    = columns[index];
        Job& job             = jobs_[i];
        const std::size_t at = std::size_t(j) * width_;
        ops::gguf_cpu_clamped_swiglu_bf16(job.gate.data() + at, job.up.data() + at,
                                          std::size_t(width_), scales[job.tokens[std::size_t(j)]],
                                          limit_, true, job.middle_bf16.data() + at, backend_);
        job.middle.quantize_bf16(j, job.middle_bf16.data() + at, 0, job.middle.groups());
    });
    const RowPart down{hidden_, cost};
    tasks = row_tasks(std::span(&down, 1), threads, kRowQuantum);
    run(work.pool, tasks.size(), [&](std::size_t index) {
        const int begin = tasks[index].begin;
        const int end   = tasks[index].end;
        for (std::size_t i = 0; i < count; ++i) {
            Job& job = jobs_[i];
            const ops::GgufCpuMatrix w{layer.down, job.down, layer.down_row_bytes, hidden_, width_};
            ops::gguf_cpu_rows(w, job.middle, begin, end, job.rows.data(), std::size_t(hidden_), backend_);
            for (std::size_t j = 0; j < job.pairs.size(); ++j) {
                const float weight = weights[job.pairs[j]];
                const float* row   = job.rows.data() + j * hidden_;
                std::uint64_t* sum = sums + std::size_t(job.tokens[j]) * hidden_;
                // Two's complement: the GPU's unsigned atomic additions, modulo 2^64.
                for (int r = begin; r < end; ++r) {
                    sum[r] += static_cast<std::uint64_t>(ops::fixed_product(row[r], weight));
                }
            }
        }
    });
    const auto done = Clock::now();
    return {
        std::size_t(tokens) * hidden_ * 8,
        std::chrono::duration<double, std::micro>(rows_done - started + (done - middle)).count()};
}


std::size_t CpuExperts::prompt_input_bytes(int hidden, int top_k, int tokens) {
    return std::size_t(tokens) * hidden * 2 + std::size_t(tokens) * top_k * 4 +
           std::size_t(tokens) * 4;
}

ExpertCpuProducts::Done CpuExperts::compute_window(const Work& work) {
    using Clock                 = std::chrono::steady_clock;
    const CpuExpertLayer& layer = layers_.at(work.layer);
    const int pairs  = int(work.ids.size());
    const int top    = top_k_;
    const int from   = std::max(0, work.token_begin * top);
    const int to     = std::min(pairs, work.token_end * top);
    const int tokens = work.token_end - work.token_begin;
    if (tokens <= 0 || from >= to || (to - from) % top != 0 || work.experts.empty()) {
        throw std::invalid_argument("DeepSeek-V4.1 CPU experts: a window of whole tokens");
    }
    // The window plane: the window's BF16 rows, its pairs' route weights and its tokens' guard
    // factors, back to back at the delivery's prompt_input_stride.
    const auto* base       = reinterpret_cast<const std::uint8_t*>(work.inputs);
    const std::size_t xb_bytes = std::size_t(tokens) * hidden_ * 2;
    const std::size_t w_bytes  = std::size_t(to - from) * 4;
    const auto* xb           = reinterpret_cast<const std::uint16_t*>(base);
    const auto* weights      = reinterpret_cast<const float*>(base + xb_bytes);
    const auto* scales       = reinterpret_cast<const float*>(base + xb_bytes + w_bytes);
    auto* products           = reinterpret_cast<std::uint64_t*>(work.products);
    // The window's CPU pairs in ascending order: product row i is the i-th of them, as the
    // delivery's scatter maps them.
    is_cpu_.assign(std::size_t(*std::max_element(work.experts.begin(), work.experts.end())) + 1, 0);
    for (const auto e : work.experts) { is_cpu_[std::size_t(e)] = 1; }
    std::vector<int> row_of(std::size_t(to - from), -1);
    int rows = 0, widest = 0;
    for (int p = from; p < to; ++p) {
        const std::int32_t e = work.ids[std::size_t(p)];
        if (e >= 0 && std::size_t(e) < is_cpu_.size() && is_cpu_[std::size_t(e)]) {
            row_of[std::size_t(p - from)] = rows++;
        }
    }
    const std::size_t count = work.experts.size();
    if (jobs_.size() < count) { jobs_.resize(count); }
    for (std::size_t i = 0; i < count; ++i) {
        Job& job   = jobs_[i];
        job.expert = work.experts[i];
        job.pairs.clear();
        job.tokens.clear();
        for (int p = from; p < to; ++p) {
            if (work.ids[std::size_t(p)] != job.expert) { continue; }
            job.pairs.push_back(p);
            job.tokens.push_back(p / top - work.token_begin);
        }
        if (job.pairs.empty()) { continue; } // a window routes to some experts only
        if (work.blobs[i].size() < (layer.split ? 3U : 2U)) {
            throw std::invalid_argument(
                "DeepSeek-V4.1 CPU experts: an expert the window routes to without its blobs");
        }
        job.gate_up = reinterpret_cast<const std::uint8_t*>(work.blobs[i][0]);
        job.up_rows = layer.split ? reinterpret_cast<const std::uint8_t*>(work.blobs[i][1])
                                  : job.gate_up + std::size_t(width_) * layer.gate_up_row_bytes;
        job.down    = reinterpret_cast<const std::uint8_t*>(work.blobs[i][layer.split ? 2 : 1]);
        const std::size_t n = job.pairs.size();
        job.input.fit(int(n), hidden_);
        job.middle.fit(int(n), width_);
        if (layer.split) { job.up_input.fit(int(n), hidden_); }
        job.gate.resize(n * width_);
        job.up.resize(n * width_);
        job.middle_bf16.resize(n * width_);
        job.rows.resize(n * hidden_);
    }
    widest = 0;
    for (const auto& job : jobs_) { widest = std::max(widest, int(job.pairs.size())); }
    const std::uint32_t threads = work.pool ? work.pool->threads() : 1;
    // The columns of the window's jobs: (job, window-local column), ascending.
    std::vector<std::pair<std::size_t, int>> columns;
    double cost = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const std::size_t n = jobs_[i].pairs.size();
        cost += ExpertSplit::cpu_work(1.0, int(n));
        for (std::size_t j = 0; j < n; ++j) { columns.emplace_back(i, int(j)); }
    }
    // Quantize: each column's BF16 token as q8_1, a column a task. The window's input crossed the
    // bus as BF16, so the CPU quantizes it as the GPU's vector kernels would.
    auto begun = Clock::now();
    run(work.pool, columns.size(), [&](std::size_t index) {
        const auto [i, j]    = columns[index];
        Job& job             = jobs_[i];
        job.input.quantize_bf16(j, xb + std::size_t(job.tokens[std::size_t(j)]) * hidden_, 0,
                                job.input.groups());
        if (layer.split) {
            job.up_input.quantize_bf16(j, xb + std::size_t(job.tokens[std::size_t(j)]) * hidden_, 0,
                                       job.up_input.groups());
        }
    });
    const double quantize_us = std::chrono::duration<double, std::micro>(
        (work.pool ? work.pool->finished() : Clock::now()) - begun).count();
    // Gate and up rows: the stored [gate; up] matrix's first and second `width` rows, or a split
    // bank's own up rows.
    std::vector<RowPart> parts;
    std::vector<std::size_t> active; // the jobs the window routes to, in job order
    for (std::size_t i = 0; i < count; ++i) {
        if (jobs_[i].pairs.empty()) { continue; }
        active.push_back(i);
        const double one = ExpertSplit::cpu_work(1.0, int(jobs_[i].pairs.size()));
        parts.push_back({width_, one});
        parts.push_back({width_, one});
    }
    auto tasks = row_tasks(parts, threads, kRowQuantum);
    const std::size_t gu_tasks = tasks.size();
    begun                     = Clock::now();
    run(work.pool, tasks.size(), [&](std::size_t index) {
        const RowTask& task = tasks[index];
        Job& job            = jobs_[active[task.part / 2]];
        const bool is_up    = (task.part & 1U) != 0;
        const bool own      = is_up && layer.split;
        const ops::GgufCpuMatrix w{
            own ? layer.up : layer.gate_up, is_up ? job.up_rows : job.gate_up,
            own ? layer.up_row_bytes : layer.gate_up_row_bytes, width_, hidden_};
        ops::gguf_cpu_rows(w, own ? job.up_input : job.input, task.begin, task.end,
                           (is_up ? job.up : job.gate).data(), width_, backend_);
    });
    const double gate_up_us = std::chrono::duration<double, std::micro>(
        (work.pool ? work.pool->finished() : Clock::now()) - begun).count();
    // The BF16 middle, as the GPU stores it before quantizing it for the down rows, a pair a task.
    begun = Clock::now();
    run(work.pool, columns.size(), [&](std::size_t index) {
        const auto [i, j]    = columns[index];
        Job& job             = jobs_[i];
        const std::size_t at = std::size_t(j) * width_;
        ops::gguf_cpu_clamped_swiglu_bf16(job.gate.data() + at, job.up.data() + at,
                                          std::size_t(width_),
                                          scales[job.tokens[std::size_t(j)]], limit_, true,
                                          job.middle_bf16.data() + at, backend_);
        job.middle.quantize_bf16(j, job.middle_bf16.data() + at, 0, job.middle.groups());
    });
    const double middle_us = std::chrono::duration<double, std::micro>(
        (work.pool ? work.pool->finished() : Clock::now()) - begun).count();
    // The down rows: each pair's weighted product, int64 2^-32 fixed point, compactly in the
    // window's pair order -- the family's second stage adds them into the token's fixed sum.
    const RowPart down{hidden_, cost};
    tasks = row_tasks(std::span(&down, 1), threads, kRowQuantum);
    begun = Clock::now();
    run(work.pool, tasks.size(), [&](std::size_t index) {
        const int begin = tasks[index].begin;
        const int end   = tasks[index].end;
        for (std::size_t i = 0; i < active.size(); ++i) {
            Job& job = jobs_[active[i]];
            const ops::GgufCpuMatrix w{layer.down, job.down, layer.down_row_bytes, hidden_, width_};
            ops::gguf_cpu_rows(w, job.middle, begin, end, job.rows.data(),
                               std::size_t(hidden_), backend_);
            for (std::size_t j = 0; j < job.pairs.size(); ++j) {
                const float weight = weights[std::size_t(job.pairs[j]) - from];
                const float* row   = job.rows.data() + j * hidden_;
                auto* to           = products + std::size_t(row_of[std::size_t(job.pairs[j]) - from]) *
                                               hidden_;
                // This task's rows of the pair's product, written once by the one task that owns
                // them.
                for (int r = begin; r < end; ++r) {
                    to[r] = static_cast<std::uint64_t>(ops::fixed_product(row[r], weight));
                }
            }
        }
    });
    const double down_us = std::chrono::duration<double, std::micro>(
        (work.pool ? work.pool->finished() : Clock::now()) - begun).count();
    return {std::size_t(rows) * hidden_ * 8,
            quantize_us + gate_up_us + middle_us + down_us,
            ExpertCpuPhases{.quantize = quantize_us, .gate_up = gate_up_us, .middle = middle_us,
                            .down     = down_us},
            std::uint32_t(gu_tasks + 2 * columns.size()), widest};
}

} // namespace ninfer::models::deepseek_v41
