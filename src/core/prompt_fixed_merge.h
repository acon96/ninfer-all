#pragma once

// A prompt-width call's second stage: the GPU stage's product rows and the CPU's compacted
// window products meet in one exact fixed-point sum. The GPU rows are weighted by the call's
// route weights for the pairs run_ids names (the call's ids with the CPU's pairs left out);
// the CPU's rows land through the scatter map. Several pairs of one token race on the same
// sum, so the adds are atomic (gguf::add_weighted_rows, gguf::add_fixed_scatter).

#include "core/arena.h"
#include "core/device_launch.h"
#include "ops/linear/gguf/ggml_bridge.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer {

[[nodiscard]] inline unsigned long long* prompt_fixed_merge(
    WorkspaceArena& space, const float* rows, const float* weights, const std::int32_t* run_ids,
    const void* products, const std::int32_t* scatter, const std::int32_t* scatter_rows, int pairs,
    int top_k, int hidden, cudaStream_t stream) {
    const int tokens = pairs / top_k;
    auto* fixed      = static_cast<unsigned long long*>(
        space.alloc_bytes(std::size_t(tokens) * hidden * 8).data);
    CUDA_CHECK(cudaMemsetAsync(fixed, 0, std::size_t(tokens) * hidden * 8, stream));
    ops::gguf::add_weighted_rows(fixed, rows, weights, run_ids, pairs, top_k, hidden, stream);
    ops::gguf::add_fixed_scatter(fixed, products, scatter, scatter_rows, pairs, top_k, hidden,
                                 stream);
    return fixed;
}

} // namespace ninfer
