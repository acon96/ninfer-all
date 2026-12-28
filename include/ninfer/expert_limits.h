#pragma once

namespace ninfer {

// Maximum routed choices per token in the variable-width routers. Shared experts are separate.
inline constexpr int kMaxExpertsPerToken = 16;

// Tokens one CPU expert job's vector row pass serves. Prompt offload groups an expert's pairs
// first, then puts overflow in another job at this boundary; the scalar reference rows have no
// such limit. Keep this in the small public geometry header so the delivery planner and the GGUF
// rows cannot drift to different tile widths.
inline constexpr int kCpuExpertTileTokens = 16;

} // namespace ninfer
