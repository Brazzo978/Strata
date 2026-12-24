#include "strata/core/dspine2_target.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>

namespace strata::core {
struct QsaState {};
}

using strata::core::ModelGeometry;
using strata::core::QsaState;
using namespace strata::core::dspine2;

namespace {

void require(bool condition, const char* message) {
    if (condition) return;
    std::fprintf(stderr, "%s\n", message);
    std::exit(1);
}

}  // namespace

int main() {
    ModelGeometry geometry;
    geometry.n_layers = 40;
    geometry.n_embd = 2048;
    geometry.n_head = 16;
    geometry.ssm_v_heads = 32;
    geometry.ssm_conv_channels = 8192;
    constexpr uint64_t stride = 32 * 128 * 128 + 8192 * 3;
    std::array<std::array<QsaState, 10>, 4> qsa{};
    std::array<float, 4> gdn{};
    std::array<TargetStage, 4> split;
    for (int device = 0; device < 4; ++device) {
        const int lo = 10 * device, hi = lo + 10;
        const int q0 = lo / 4, nq = hi / 4 - q0;
        split[device] = {device, lo, hi, 262144, qsa[device].data(), q0, nq,
                         &gdn[device], lo - q0, hi - lo - nq, stride};
    }

    std::string error;
    TargetState result;
    require(qwen4_target_state(geometry, split, 65536, result, error), "four-GPU layout was rejected");
    require(result.committed_cells == 65536, "committed cells were not preserved");
    for (size_t i = 0; i < kQsaLayers.size(); ++i) {
        const int device = i < 2 ? 2 : 3;
        require(result.qsa[i].states == qsa[device].data() && result.qsa[i].device == device &&
                    result.qsa[i].ordinal == static_cast<int64_t>(i + 5), "QSA ownership or ordinal differs");
    }
    require(result.gdn[0].base == &gdn[3] && result.gdn[0].device == 3 &&
                result.gdn[0].offset == 3 * stride, "GDN layer 34 offset differs");
    require(result.gdn[1].base == &gdn[3] && result.gdn[1].device == 3 &&
                result.gdn[1].offset == 6 * stride, "GDN layer 38 offset differs");

    const std::array<TargetStage, 1> single{{{0, 0, 40, 8192, qsa[0].data(), 0, 10, &gdn[0], 0, 30, stride}}};
    require(qwen4_target_state(geometry, single, 8192, result, error), "single-GPU layout was rejected");
    require(result.qsa[4].device == 0 && result.gdn[1].offset == 29 * stride, "single-GPU ownership differs");
    require(!qwen4_target_state(geometry, single, 8193, result, error) && !result.gdn[0].base,
            "context overflowing the session should fail and clear the output");

    // Check the union against the checkpoint's order and the actual GDN boundary layer inputs.
    for (size_t i = 0; i < kAuxTaps.size(); ++i)
        require(kShortBlockInputTaps[kShortAuxSlots[i]] == kAuxTaps[i], "short aux tap provenance differs");
    for (size_t i = 0; i < kGdnLayers.size(); ++i)
        require(kShortBlockInputTaps[kShortGdnBoundarySlots[i]] + 1 == kGdnLayers[i],
                "short GDN boundary tap provenance differs");
    for (size_t i = 1; i < kShortBlockInputTaps.size(); ++i)
        require(kShortBlockInputTaps[i - 1] < kShortBlockInputTaps[i], "split gather needs ordered taps");

    require(qwen4_target_state(geometry, split, 2048, result, error), "short split layout was rejected");
    uint16_t key = 0, value = 0;
    std::array<ShortQsaStorage, kQsaLayers.size()> dense;
    for (size_t i = 0; i < dense.size(); ++i)
        dense[i] = {&key, &value, 4096, 1024, result.qsa[i]};
    ShortTargetPlan probe;
    require(qwen4_short_target_plan(result, dense, 2042, {2042, 6}, probe, error) &&
                probe.cells == 2048 && probe.last_committed_row == 5,
            "full short QSA range or committed row differs");
    require(!qwen4_short_target_plan(result, dense, 2041, {2042, 6}, probe, error) && !probe.cells,
            "a hole in committed rows was accepted");
    require(!qwen4_short_target_plan(result, dense, 2042, {2041, 7}, probe, error),
            "an overlap in committed rows was accepted");
    require(!qwen4_short_target_plan(result, dense, 2042, {2042, 5}, probe, error),
            "a truncated commit was accepted");
    auto missing = dense;
    missing[3].pages = 511;
    require(!qwen4_short_target_plan(result, missing, 2042, {2042, 6}, probe, error),
            "QSA with a missing page was accepted");
    missing = dense;
    missing[4].source.device = 0;
    require(!qwen4_short_target_plan(result, missing, 2042, {2042, 6}, probe, error),
            "QSA on a different device was accepted");
    missing = dense;
    missing[4] = dense[3];
    require(!qwen4_short_target_plan(result, missing, 2042, {2042, 6}, probe, error),
            "QSA from a different layer on the same device was accepted");
    require(qwen4_target_state(geometry, split, 2049, result, error), "ordinary target rejected 2049 cells");
    require(!qwen4_short_target_plan(result, dense, 2042, {2042, 7}, probe, error),
            "short QSA plan was used beyond the checkpoint limit");

    auto bad = split;
    bad[3].layer_lo = 31;
    require(!qwen4_target_state(geometry, bad, 20, result, error), "partition gap was accepted");
    bad = split;
    bad[3].qsa_alloc = 2;
    require(!qwen4_target_state(geometry, bad, 20, result, error), "missing QSA allocation was accepted");
    bad = split;
    bad[3].gdn_state = nullptr;
    require(!qwen4_target_state(geometry, bad, 20, result, error), "unmaterialized GDN state was accepted");
    bad = split;
    bad[3].gdn_stride = stride + 1;
    require(!qwen4_target_state(geometry, bad, 20, result, error), "incompatible GDN stride was accepted");
    require(!qwen4_target_state(ModelGeometry{}, split, 20, result, error), "Flash Next geometry was accepted");
    return 0;
}
