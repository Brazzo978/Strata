#pragma once

#include "strata/core/geometry.hpp"

#include <array>
#include <cstdint>
#include <span>
#include <string>

namespace strata::core {
struct QsaState;
struct SessionState;
}

namespace strata::core::dspine2 {

// Tencent's Qwen4 DSpine2-b8 checkpoint reads block-input taps (the next layer's input).
inline constexpr std::array<int, 5> kAuxTaps{19, 23, 27, 31, 35};
inline constexpr std::array<int, 5> kQsaLayers{23, 27, 31, 35, 39};
inline constexpr std::array<int, 2> kGdnLayers{34, 38};

// One stage of a single committed target session. The caller waits for the verifier commit on
// every owning device before collecting these views. Deferred GDN staging has no view until
// its canonical recurrence has been materialized.
struct TargetStage {
    int device;
    int64_t layer_lo, layer_hi;
    int64_t capacity;
    const QsaState* qsa_states;
    int64_t qsa_ord0, qsa_alloc;
    const float* gdn_state;
    int64_t gdn_ord0, gdn_alloc;
    uint64_t gdn_stride;
};

// A caller must first synchronize completion of the committed target window. A deferred
// or unmapped GDN partition supplies no recurrent view.
TargetStage session_target_stage(const ModelGeometry& geometry, const SessionState& session, int device);
struct QsaView {
    // The QSA pointer is a board-local Strata descriptor, including page table and KV format.
    // In particular, Strata Q4_0 K/V must not be reinterpreted as Tencent FP4 or BF16.
    const QsaState* states = nullptr;
    int64_t ordinal = -1;
    int device = -1;
};

struct GdnView {
    // The native Strata recurrent matrix starts at offset; conv history follows the matrix.
    // The view does not transpose the matrix or hand out writable target state.
    const float* base = nullptr;
    uint64_t offset = 0;
    int device = -1;
};

struct TargetState {
    std::array<QsaView, kQsaLayers.size()> qsa;
    std::array<GdnView, kGdnLayers.size()> gdn;
    int64_t committed_cells = 0;
};

// The sorted union lets Strata's split tap gather preserve this order across stage boundaries.
// In BlockInput mode the tap request for GDN layer L is L - 1.
inline constexpr std::array<int, 7> kShortBlockInputTaps{19, 23, 27, 31, 33, 35, 37};
inline constexpr std::array<size_t, 5> kShortAuxSlots{0, 1, 2, 3, 5};
inline constexpr std::array<size_t, 2> kShortGdnBoundarySlots{4, 6};
inline constexpr int64_t kShortQsaCells = 2048;
inline constexpr int64_t kShortQsaPageSize = 4;
inline constexpr int kVerifyRows = 8;   // anchor plus seven draft positions

struct CommittedRange {
    int64_t first_cell;
    int64_t count;
};

struct ShortQsaStorage {
    const uint16_t* key = nullptr;
    const uint16_t* value = nullptr;
    int64_t capacity = 0;
    int64_t pages = 0;
    QsaView source;
};

// Native address metadata only. Unsupported storage returns an empty view.
// For this probe, a private, fully resident, non-elastic FP16 pool has an identity page table.
ShortQsaStorage short_qsa_storage(const QsaView& view);

struct ShortTargetPlan {
    std::array<ShortQsaStorage, kQsaLayers.size()> qsa;
    int64_t cells = 0;            // QSA uses every logical cell in [0, cells), in order
    int last_committed_row = -1;  // row in the latest verifier window to read final h, aux and boundary
};

// The host supplies the contiguous prefix previously committed and the newly committed range.
// Work only on linear, base-zero sessions. No readback of device buffers or page tables is needed.
inline bool qwen4_short_target_plan(const TargetState& target,
                                    const std::array<ShortQsaStorage, kQsaLayers.size()>& storage,
                                    int64_t previous_cells, CommittedRange window, ShortTargetPlan& out,
                                    std::string& err) {
    out = {};
    if (target.committed_cells <= 0 || target.committed_cells > kShortQsaCells || previous_cells < 0 ||
        previous_cells >= target.committed_cells || window.first_cell != previous_cells ||
        window.count < 1 || window.count > kVerifyRows || window.count != target.committed_cells - previous_cells) {
        err = "DSpine2 short probe: expected a contiguous, base-zero commit of at most 2048 cells";
        return false;
    }
    const int64_t pages = (target.committed_cells + kShortQsaPageSize - 1) / kShortQsaPageSize;
    for (size_t i = 0; i < storage.size(); ++i) {
        if (storage[i].key == nullptr || storage[i].value == nullptr ||
            storage[i].source.states != target.qsa[i].states || storage[i].source.ordinal != target.qsa[i].ordinal ||
            storage[i].source.device != target.qsa[i].device || storage[i].capacity < target.committed_cells ||
            storage[i].pages < pages) {
            err = "DSpine2 short probe: incomplete resident FP16 QSA for layer " + std::to_string(kQsaLayers[i]);
            return false;
        }
    }
    out = {storage, target.committed_cells, static_cast<int>(window.count - 1)};
    err.clear();
    return true;
}

inline bool qwen4_target_state(const ModelGeometry& geometry, std::span<const TargetStage> stages,
                               int64_t committed_cells, TargetState& out, std::string& err) {
    out = {};
    if (geometry.family != ModelFamily::Qwen4Exp || geometry.n_layers != 40 ||
        geometry.n_embd != 2048 || geometry.n_vocab != 248320 || geometry.qsa_interval != 4 ||
        geometry.n_head != 16 || geometry.n_head_kv != 2 || geometry.head_dim != 256 ||
        geometry.n_rot != 64 || geometry.ssm_state_size != 128 || geometry.ssm_v_heads != 32 ||
        geometry.ssm_k_heads != 16 || geometry.ssm_d_conv != 4 || geometry.ssm_conv_channels != 8192) {
        err = "DSpine2 target: expected the Qwen4-35B-A3B trunk geometry";
        return false;
    }
    const auto stride = static_cast<uint64_t>(geometry.ssm_state_size * geometry.ssm_v_heads *
                                              geometry.ssm_state_size + geometry.ssm_conv_channels *
                                              (geometry.ssm_d_conv - 1));
    int64_t next_layer = 0;
    for (const TargetStage& stage : stages) {
        if (stage.device < 0 || stage.layer_lo != next_layer || stage.layer_hi <= stage.layer_lo ||
            stage.layer_hi > geometry.n_layers || committed_cells <= 0 ||
            committed_cells > stage.capacity) {
            err = "DSpine2 target: invalid stage range or committed context length";
            return false;
        }
        next_layer = stage.layer_hi;
    }
    if (next_layer != geometry.n_layers) {
        err = "DSpine2 target: stage ranges do not cover the trunk";
        return false;
    }

    auto owner = [&](int layer) -> const TargetStage& {
        for (const TargetStage& stage : stages)
            if (layer < stage.layer_hi) return stage;
        return stages.back();   // the validated contiguous ranges include all checkpoint layers
    };

    TargetState result;
    result.committed_cells = committed_cells;
    for (size_t i = 0; i < kQsaLayers.size(); ++i) {
        const int layer = kQsaLayers[i];
        const TargetStage& stage = owner(layer);
        const int64_t ordinal = layer / geometry.qsa_interval;
        if (stage.qsa_states == nullptr || stage.qsa_ord0 != stage.layer_lo / geometry.qsa_interval ||
            ordinal - stage.qsa_ord0 >= stage.qsa_alloc) {
            err = "DSpine2 target: missing QSA state for layer " + std::to_string(layer);
            return false;
        }
        result.qsa[i] = {stage.qsa_states, ordinal, stage.device};
    }
    for (size_t i = 0; i < kGdnLayers.size(); ++i) {
        const int layer = kGdnLayers[i];
        const TargetStage& stage = owner(layer);
        const int64_t ordinal = layer - layer / geometry.qsa_interval;
        const int64_t local = ordinal - stage.gdn_ord0;
        if (stage.gdn_state == nullptr || stage.gdn_stride != stride ||
            stage.gdn_ord0 != stage.layer_lo - stage.layer_lo / geometry.qsa_interval ||
            local >= stage.gdn_alloc) {
            err = "DSpine2 target: missing committed GDN state for layer " + std::to_string(layer);
            return false;
        }
        result.gdn[i] = {stage.gdn_state, static_cast<uint64_t>(local) * stride, stage.device};
    }
    out = result;
    err.clear();
    return true;
}

}  // namespace strata::core::dspine2
