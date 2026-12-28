#include "core/expert_split.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace ninfer {

TimeFit::TimeFit(double a, double b) : prior_(a), a_(a), b_(b) { add(2.0, a + 2.0 * b, 4.0); }

void TimeFit::add(double x, double t, double weight) {
    constexpr double kDecay = 0.99, kPull = 1.0, kReach = 4.0;
    const double line = at(x);
    t   = std::clamp(t, line / kReach, line * kReach);
    s0_ = kDecay * s0_ + weight;
    s1_ = kDecay * s1_ + weight * x;
    s2_ = kDecay * s2_ + weight * x * x;
    t0_ = kDecay * t0_ + weight * t;
    t1_ = kDecay * t1_ + weight * x * t;
    const double m00 = s0_ + kPull, det = m00 * s2_ - s1_ * s1_;
    if (!(det > 1e-12)) { return; }
    double a = ((t0_ + kPull * prior_) * s2_ - s1_ * t1_) / det;
    double b = (m00 * t1_ - s1_ * (t0_ + kPull * prior_)) / det;
    if (a < 0) {
        a = 0;
        b = t1_ / s2_;
    }
    if (std::isfinite(a) && std::isfinite(b) && b > 0) {
        a_ = a;
        b_ = b;
    }
}

ExpertSplit::ExpertSplit() = default;

double ExpertSplit::cpu_work(double megabytes, int pairs) {
    constexpr double kTokenWork = 0.25;
    return megabytes * (1.0 + kTokenWork * double(std::max(pairs, 1) - 1));
}

std::size_t ExpertSplit::cpu_count(std::span<const int> pairs, double megabytes,
                                   std::size_t gpu_least) {
    constexpr std::uint32_t kProbe = 8;
    const std::size_t n = pairs.size();
    if (n <= gpu_least) { return 0; }
    std::vector<double> work(n + 1, 0.0); // the CPU's work on experts [g, n)
    for (std::size_t i = n; i-- > gpu_least;) {
        work[i] = work[i + 1] + cpu_work(megabytes, pairs[i]);
    }
    std::size_t gpu = n;
    double soonest  = copy_.at(double(n) * megabytes);
    for (std::size_t g = n; g-- > gpu_least;) {
        const double copies = g == 0 ? 0.0 : copy_.at(double(g) * megabytes);
        const double end    = std::max(copies, cpu_.at(work[g]));
        if (end < soonest) {
            soonest = end;
            gpu     = g;
        }
    }
    if (gpu == n && without_cpu_ >= kProbe) {
        gpu = n - 1;
    } else if (gpu == 0 && without_copies_ >= kProbe) {
        gpu = 1;
    }
    without_cpu_    = gpu < n ? 0 : without_cpu_ + 1;
    without_copies_ = gpu > 0 ? 0 : without_copies_ + 1;
    return n - gpu;
}

std::size_t ExpertSplit::cpu_count_prompt(std::span<const int> pairs, double megabytes,
                                          std::uint32_t tokens, int input_width,
                                          std::uint32_t product_row_bytes,
                                          std::size_t gpu_least) {
    constexpr std::uint32_t kProbe = 8;
    constexpr double kCpuMargin   = 2.0; // T_CPU may not exceed T_GPU by more than this
    const std::size_t n = pairs.size();
    if (n <= gpu_least) { return 0; }
    std::vector<double> work(n + 1, 0.0);  // the CPU's work on experts [g, n)
    std::vector<int> call_pairs(n + 1, 0); // their pairs in the call
    for (std::size_t i = n; i-- > gpu_least;) {
        work[i]       = work[i + 1] + cpu_work(megabytes, pairs[i]);
        call_pairs[i] = call_pairs[i + 1] + pairs[i];
    }
    // The whole call's input plane crosses once. The CPU's products' H2D scales with the
    // candidate's pairs; expert-major job grouping changes weight reads, not this traffic.
    const double full_d2h = double(tokens) * double(input_width) * 2 / 1e6;
    std::size_t gpu       = n;
    double soonest        = copy_.at(double(n) * megabytes);
    // Whether any split passed the byte ceiling: the eight-call probe refits a stale CPU line but
    // never overrides the ceiling -- above the byte threshold the share stays off, as documented.
    bool any_paid = false;
    for (std::size_t g = n; g-- > gpu_least;) {
        const std::size_t cpu  = n - g;
        const double traffic   = full_d2h + double(call_pairs[g]) * double(product_row_bytes) / 1e6;
        // The byte ceiling: the CPU's experts must save at least the traffic they add.
        if (double(cpu) * megabytes * 1e6 < traffic * 1e6) { continue; }
        any_paid = true;
        const double copies = g == 0 ? 0.0 : copy_.at(double(g) * megabytes);
        const double cpu_end = cpu_.at(work[g]) + copy_.at(traffic);
        // The CPU ceiling: a stale line must not put the call's time far past the GPU's.
        if (cpu_end > kCpuMargin * copies + 1.0) { continue; }
        const double end = std::max(copies, cpu_end);
        if (end < soonest) {
            soonest = end;
            gpu     = g;
        }
    }
    if (gpu == n && any_paid && without_cpu_ >= kProbe) {
        gpu = n - 1;
    } else if (gpu == 0 && without_copies_ >= kProbe) {
        gpu = 1;
    }
    without_cpu_    = gpu < n ? 0 : without_cpu_ + 1;
    without_copies_ = gpu > 0 ? 0 : without_copies_ + 1;
    return n - gpu;
}

std::uint32_t ExpertSplit::prompt_pair_rows(std::uint64_t product_bytes, std::uint32_t row_bytes) {
    return row_bytes == 0 ? 0 : std::uint32_t(product_bytes / row_bytes);
}

std::vector<ExpertSplit::PromptCpuTile> ExpertSplit::prompt_cpu_tiles(
    std::span<const std::int32_t> ids, std::uint32_t tokens, int top_k,
    std::span<const std::int32_t> experts) {
    if (top_k <= 0 || ids.size() != std::size_t(tokens) * std::size_t(top_k)) {
        throw std::invalid_argument("expert split: prompt pairs are not whole tokens");
    }
    if (tokens == 0) { return {}; }
    std::int32_t largest = -1;
    for (const auto e : ids) { largest = std::max(largest, e); }
    std::vector<std::vector<std::int32_t>> by_expert(std::size_t(largest + 1));
    for (std::size_t p = 0; p < ids.size(); ++p) {
        if (ids[p] >= 0) { by_expert[std::size_t(ids[p])].push_back(std::int32_t(p)); }
    }
    std::vector<std::uint8_t> seen(by_expert.size(), 0);
    std::vector<PromptCpuTile> tiles;
    for (const auto expert : experts) {
        if (expert < 0 || std::size_t(expert) >= by_expert.size() ||
            seen[std::size_t(expert)] != 0) {
            throw std::invalid_argument("expert split: invalid or duplicate prompt expert");
        }
        seen[std::size_t(expert)] = 1;
        const auto& pairs = by_expert[std::size_t(expert)];
        PromptCpuTile tile;
        tile.expert = expert;
        int previous_token = -1, tile_tokens = 0;
        for (const auto p : pairs) {
            const int token = int(p) / top_k;
            if (token != previous_token) {
                if (tile_tokens == kCpuExpertTileTokens) {
                    tiles.push_back(std::move(tile));
                    tile = PromptCpuTile{};
                    tile.expert = expert;
                    tile_tokens = 0;
                }
                ++tile_tokens;
                previous_token = token;
            }
            tile.pairs.push_back(p);
        }
        if (!tile.pairs.empty()) { tiles.push_back(std::move(tile)); }
    }
    return tiles;
}

std::size_t ExpertSplit::cap_prompt_pairs(std::span<const int> uses, std::size_t cpu_count,
                                          std::uint64_t rows) {
    const std::size_t n = uses.size();
    if (cpu_count == 0 || cpu_count > n) { return 0; }
    std::vector<std::uint64_t> tail(n + 1, 0); // the CPU's pairs from each expert on
    for (std::size_t i = n; i-- > 0;) {
        tail[i] = tail[i + 1] + std::uint64_t(uses[i]);
    }
    std::size_t g = n - cpu_count;
    while (g < n && tail[g] > rows) { ++g; }
    return n - g;
}

} // namespace ninfer
