// Flint: prompt spans with host or disk experts on a real artifact (skipped without one), as
// tests/models/prompt_span_check.h checks them:
//   NINFER_FLINT_ARTIFACT  a .ninfer of the family
//   NINFER_TEST_KV         the KV storage by its --kv-dtype name (F16 by default)
//   NINFER_SPAN_EXPERTS  host (the default) or disk
//   NINFER_SPAN_CACHE_MIB  a fixed expert cache (its span rows then live in the workspace);
//                          unset, an automatic cache (elastic where the device allows), which
//                          lends a span its rows
//   NINFER_SPAN_HOLD_MIB  device memory held before the model loads, so that an automatic cache
//                         lacks experts (beside a cache that would hold them all, spans are off)
#include "artifact/reader.h"
#include "core/device.h"
#include "models/flint/executor.h"
#include "models/flint/model.h"
#include "../real_test_env.h"
#include "../prompt_span_check.h"

#include <cstdlib>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

int main() {
    using namespace ninfer;
    const char* artifact_path = std::getenv("NINFER_FLINT_ARTIFACT");
    if (artifact_path == nullptr) {
        std::cout << "SKIP Flint prompt spans: NINFER_FLINT_ARTIFACT unset\n";
        return 77;
    }
    DeviceContext device(0);
    device.bind_to_current_thread();
    void* held = nullptr;
    if (const char* mib = std::getenv("NINFER_SPAN_HOLD_MIB")) {
        CUDA_CHECK(cudaMalloc(&held, std::size_t(std::stoull(mib)) << 20));
    }
    const artifact::Reader reader(artifact_path);
    models::flint::LoadOptions load{.artifact = artifact_path};
    const char* place = std::getenv("NINFER_SPAN_EXPERTS");
    load.experts      = place != nullptr && std::string_view(place) == "disk" ? ExpertResidency::Disk
                                                                              : ExpertResidency::Host;
    auto model = models::flint::load_model(reader, load, device);
    const std::uint32_t history = model->config().sliding_window + 100;
    models::flint::ExecutorOptions options;
    options.prefill_chunk = 512;
    options.max_context   = history + 8 * options.prefill_chunk;
    options.sequences     = 1;
    if (const char* mib = std::getenv("NINFER_SPAN_CACHE_MIB")) {
        options.expert_cache_bytes = std::stoull(mib) << 20;
    }
    options.kv_cache = test::kv_from_env();
    const auto make  = [&](std::optional<float> share) {
        options.expert_dma_share = share;
        auto executor = std::make_unique<models::flint::Executor>(*model, device, options);
        executor->warm_up();
        return executor;
    };
    int failures = test::prompt_span_check(*make({}), history, options.prefill_chunk);
    if (load.experts == ExpertResidency::Host) { failures += test::short_prompt_check(make); }
    {
        options.expert_cache_bytes = 16ULL << 20;
        const std::uint32_t total = 3 * options.prefill_chunk + 100;
        const auto tokens = test::wide_tokens(total, 731);
        const auto run = [&](bool share) {
            options.prompt_cpu.share = share ? 1.0F : 0.0F;
            auto executor = make(1.0F);
            executor->reset(0);
            const auto before = executor->expert_stats();
            for (std::uint32_t at = 0; at < total; at += options.prefill_chunk) {
                const auto n = std::min(options.prefill_chunk, total - at);
                executor->forward(0, std::span<const std::int32_t>(tokens).subspan(at, n),
                                  at + n == total ? 1 : 0, 0, total);
            }
            auto logits = test::shared_logits(*executor, 1)[0];
            const auto stats = executor->expert_stats() - before;
            if (stats.prompt_d2h_bytes != 0 || stats.prompt_h2d_bytes != 0) {
                std::cerr << "FAIL a long prompt offloaded an internal chunk or its short tail\n";
                ++failures;
            }
            if (share) {
                executor->reset(0);
                const auto short_before = executor->expert_stats();
                executor->forward(0, std::span<const std::int32_t>(tokens).first(100), 1, 0, 100);
                (void)test::shared_logits(*executor, 1);
                if (executor->expert_stats().prompt_h2d_bytes == short_before.prompt_h2d_bytes) {
                    std::cerr << "FAIL a subsequent short prompt lost CPU sharing\n";
                    ++failures;
                }
                const auto packed_before = executor->expert_stats();
                executor->reset(0);
                const models::flint::PromptPiece piece{
                    .sequence = 0,
                    .tokens = std::span<const std::int32_t>(tokens).last(100),
                    .logits = true};
                executor->forward_pieces(std::span(&piece, 1), total);
                (void)test::shared_logits(*executor, 1);
                if (executor->expert_stats().prompt_h2d_bytes != packed_before.prompt_h2d_bytes) {
                    std::cerr << "FAIL a packed long-prompt tail used CPU sharing\n";
                    ++failures;
                }
            }
            return logits;
        };
        const auto baseline = run(false);
        if (baseline != run(true)) {
            std::cerr << "FAIL disabling long-prompt CPU sharing changed GPU logits\n";
            ++failures;
        }
    }
    std::cout << (failures == 0 ? "PASS" : "FAIL") << " Flint prompt spans\n";
    return failures == 0 ? 0 : 1;
}
