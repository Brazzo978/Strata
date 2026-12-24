#pragma once

#include <cstdint>
#include <cuda_runtime_api.h>

namespace strata::kernels {

// One Qwen4 DSpine2 QSP causal spine, after the query and token projections.
// All arrays are device-resident and contiguous in batch, position, channel
// order. uint16_t arrays hold raw BF16 bits and require no BF16 GPU arithmetic.
struct Qwen4DSpine2Spine {
    int batch;
    const uint16_t* hidden;        // [batch, 7, 1536]: query, gate, context
    const uint16_t* embedding;     // [batch, 7, 2048 or 2560]: key, value, adjacent value, gate[, latent]
    const float* previous;        // [batch, 7, 512], optional; may alias next
    const float* alibi;           // [8, 7, 7]
    const float* gate_bias;       // [512]
    const float* recurrence_bias; // [512], required with previous
    float* next;                  // [batch, 7, 512]
    uint16_t* modulated;          // [batch, 7, 512]
    uint16_t* steer;              // [batch, 7, 1024], optional; selects embedding width 2560
};

cudaError_t qwen4_dspine2_spine(const Qwen4DSpine2Spine& data, cudaStream_t stream);

} // namespace strata::kernels
