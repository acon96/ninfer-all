#pragma once

// How a decode or verification call divides the routed experts its device cache lacks between
// copies to the GPU and products on the CPU, for every MoE family with host or disk experts: the
// split whose copies and CPU products end soonest by two straight lines fitted to earlier calls'
// copy and CPU times. The GPU takes the experts with the most pairs (a copy serves all of them at
// once; the CPU's work grows with each pair), the CPU the rest. A side left unused for eight calls
// takes one expert, so both lines follow the machine.

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace ninfer {

// t = a + b x, fitted by least squares with exponential forgetting and the intercept drawn toward
// its prior: how long a call's copies take for the bytes they move, or its CPU products for the
// work they do (x in megabytes, t in microseconds). The prior line seeds the fit. A sample counts at
// most four times the line's value (or a quarter of it), so a copy queued behind other transfers or
// a descheduled CPU request moves the line gradually; and a negative intercept is refitted as zero,
// the line through the origin, since samples of one size (one expert while a side only probes)
// leave the slope to the prior's point.
class TimeFit {
public:
    TimeFit(double a, double b);
    void add(double x, double t, double weight = 1.0);
    [[nodiscard]] double at(double x) const { return a_ + b_ * x; }

private:
    double prior_, a_, b_;
    double s0_ = 0, s1_ = 0, s2_ = 0, t0_ = 0, t1_ = 0;
};

class ExpertSplit {
public:
    ExpertSplit();
    // The CPU's work on one expert of `megabytes` stored bytes with `pairs` pairs: the decode of
    // each stored block serves every token, a token's products add about a quarter.
    [[nodiscard]] static double cpu_work(double megabytes, int pairs);
    // How many of a call's missing experts the CPU computes: the last ones of `pairs` (each
    // missing expert's pairs in the call, most first), all experts `megabytes` large. The first
    // `gpu_least` stay on the GPU whatever the times.
    [[nodiscard]] std::size_t cpu_count(std::span<const int> pairs, double megabytes,
                                        std::size_t gpu_least = 0);
    // Prompt width (a single-chunk prompt's wide call): the split whose copies and CPU products
    // -- plus the call's activation and product traffic on the bus, D2H for the copied input and
    // H2D for the CPU's pairs at the product width `hidden` -- end soonest. `d2h_megabytes`, when
    // non-empty, holds for each suffix start g (pairs' order, most paired first, size `pairs.size()
    // + 1`) the megabytes the activation copies of the CPU experts [g, n) transfer -- the busy
    // token windows' BF16 planes (prompt_d2h_suffix); empty charges the whole input plane
    // `tokens * hidden * 2` for every split. A split whose saved expert bytes are less than the
    // traffic it adds never pays (the byte ceiling, the design's T*): it is skipped whatever the
    // times, and with every split skipped by it the CPU takes none -- the share disables itself
    // above the byte threshold, probe or no probe. A split past the CPU ceiling (a stale slow
    // line) still lets the eight-call probe take one expert, so the CPU's line follows the
    // machine. The CPU's time may not exceed the GPU's by more than a small margin even on stale
    // lines. The first `gpu_least` stay on the GPU; `pairs` most first, as cpu_count.
    [[nodiscard]] std::size_t cpu_count_prompt(std::span<const int> pairs, double megabytes,
                                               std::uint32_t tokens, int hidden,
                                               std::size_t gpu_least = 0,
                                               std::span<const double> d2h_megabytes = {});
    // The prompt call's activation D2H megabytes for each candidate split: offsets[i]..offsets[i+1)
    // of `tokens_of_experts` are the call tokens that route to the i-th missing expert of the
    // planner's order (most paired first). Entry g (size offsets.size(), entry n = 0) counts every
    // token window any of experts [g, n) takes once, at the window's BF16 bytes -- the whole
    // `window` columns, the last window only as wide as the call -- in megabytes.
    [[nodiscard]] static std::vector<double> prompt_d2h_suffix(
        std::span<const std::uint32_t> offsets, std::span<const std::int32_t> tokens_of_experts,
        std::uint32_t tokens, std::uint32_t window, int hidden);
    // The compacted product rows a prompt share's buffer holds: `product_bytes` of it over the
    // bytes one FP32 product row takes, floored. The call's products fit the buffer or the share
    // gives way (cap_prompt_pairs).
    [[nodiscard]] static std::uint32_t prompt_pair_rows(std::uint64_t product_bytes,
                                                        std::uint32_t row_bytes);
    // Caps a prompt share to its product buffer: `uses` most first, as the planner's order, and the
    // CPU computes the last `cpu_count` (the fewest pairs). While their compacted products exceed
    // `rows`, the share gives way from its most-paired expert; 0 when even the least-paired one
    // does not fit.
    [[nodiscard]] static std::size_t cap_prompt_pairs(std::span<const int> uses,
                                                      std::size_t cpu_count, std::uint64_t rows);
    // A call's copies of `megabytes` took `microseconds`; its CPU products of `work` took theirs.
    void copied(double megabytes, double microseconds) { copy_.add(megabytes, microseconds); }
    void computed(double work, double microseconds) { cpu_.add(work, microseconds); }

private:
    TimeFit copy_{10.0, 50.0}; // about 20 GB/s
    TimeFit cpu_{20.0, 100.0}; // about 10 GB/s, refitted by the first CPU calls
    std::uint32_t without_copies_ = 0, without_cpu_ = 0;
};

} // namespace ninfer
