#include "core/expert_split.h"

#include <algorithm>
#include <cmath>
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
                                          std::uint32_t tokens, int hidden,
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
    // The call's D2H activations (its whole input plane) and the CPU's products' H2D at full
    // share, megabytes: the product traffic scales with the candidate's pairs.
    const double d2h = double(tokens) * double(hidden) * 2 / 1e6;
    std::size_t gpu  = n;
    double soonest   = copy_.at(double(n) * megabytes);
    // Whether any split passed the byte ceiling: the eight-call probe refits a stale CPU line but
    // never overrides the ceiling -- above the byte threshold the share stays off, as documented.
    bool any_paid = false;
    for (std::size_t g = n; g-- > gpu_least;) {
        const std::size_t cpu  = n - g;
        const double traffic   = d2h + double(call_pairs[g]) * double(hidden) * 4 / 1e6;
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
