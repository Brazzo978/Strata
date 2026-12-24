#include "strata/kernels/qwen4_dspine2_spine.hpp"

#include <cuda_runtime.h>
#include <math_constants.h>

namespace strata::kernels {
namespace {

constexpr int proposals = 7;
constexpr int head_width = 64;
constexpr int heads = 8;
constexpr int channels = heads * head_width;
constexpr int hidden_width = 3 * channels;

__device__ float bf16_value(uint16_t bits) {
    return __uint_as_float(static_cast<unsigned int>(bits) << 16);
}

__device__ uint16_t bf16_bits(float value) {
    const unsigned int bits = __float_as_uint(value);
    if ((bits & 0x7fffffffU) > 0x7f800000U) {
        return static_cast<uint16_t>((bits >> 16) | 0x40U);
    }
    const unsigned int tie = (bits >> 16) & 1U;
    return static_cast<uint16_t>((bits + 0x7fffU + tie) >> 16);
}

__device__ float sigmoid(float value) {
    return 1.0F / (1.0F + expf(-value));
}

__device__ float warp_sum(float value) {
    for (int offset = 16; offset > 0; offset /= 2) {
        value += __shfl_down_sync(0xffffffffU, value, offset);
    }
    return value;
}

__global__ void qsp_causal(Qwen4DSpine2Spine data) {
    const int head = static_cast<int>(blockIdx.x);
    const int position = static_cast<int>(blockIdx.y);
    const int sample = static_cast<int>(blockIdx.z);
    const int lane = static_cast<int>(threadIdx.x);
    const int channel = head * head_width + lane;
    const int embedding_width = (data.steer ? 5 : 4) * channels;
    const int row = sample * proposals + position;
    const auto* hidden = data.hidden + row * hidden_width;
    const auto* sequence = data.embedding + sample * proposals * embedding_width;
    const auto* current = sequence + position * embedding_width;
    const float query = bf16_value(hidden[channel]);

    __shared__ float halves[proposals][2];
    __shared__ float weights[proposals];
    for (int source = 0; source <= position; ++source) {
        const auto* token = sequence + source * embedding_width;
        const float total = warp_sum(query * bf16_value(token[channel]));
        if (lane % 32 == 0) {
            halves[source][lane / 32] = total;
        }
    }
    __syncthreads();

    if (lane == 0) {
        float maximum = -CUDART_INF_F;
        for (int source = 0; source <= position; ++source) {
            const int bias = (head * proposals + position) * proposals + source;
            weights[source] = (halves[source][0] + halves[source][1]) * 0.125F + data.alibi[bias];
            maximum = fmaxf(maximum, weights[source]);
        }
        float sum = 0.0F;
        for (int source = 0; source <= position; ++source) {
            weights[source] = expf(weights[source] - maximum);
            sum += weights[source];
        }
        for (int source = 0; source <= position; ++source) {
            weights[source] /= sum;
        }
    }
    __syncthreads();

    float attention = 0.0F;
    for (int source = 0; source <= position; ++source) {
        const auto* token = sequence + source * embedding_width;
        attention += weights[source] * bf16_value(token[channels + channel]);
    }
    const float gate = sigmoid(bf16_value(hidden[channels + channel])
                             + bf16_value(current[3 * channels + channel])
                             + data.gate_bias[channel]);
    float state = gate * (attention + bf16_value(current[2 * channels + channel]));
    const int state_index = row * channels + channel;
    if (data.previous) {
        state += sigmoid(data.recurrence_bias[channel]) * data.previous[state_index];
    }
    data.next[state_index] = state;
    const float modulation = 2.0F * sigmoid(2.0F * bf16_value(hidden[2 * channels + channel]));
    data.modulated[state_index] = bf16_bits(state * modulation);
    if (data.steer) {
        auto* output = data.steer + row * 2 * channels;
        output[channel] = current[4 * channels + channel];
        output[channels + channel] = bf16_bits(state);
    }
}

} // namespace

cudaError_t qwen4_dspine2_spine(const Qwen4DSpine2Spine& data, cudaStream_t stream) {
    if (data.batch < 1 || data.batch > 65535 || !data.hidden || !data.embedding
        || !data.alibi || !data.gate_bias || !data.next || !data.modulated
        || (data.previous && !data.recurrence_bias)) {
        return cudaErrorInvalidValue;
    }
    const dim3 grid(heads, proposals, static_cast<unsigned int>(data.batch));
    qsp_causal<<<grid, head_width, 0, stream>>>(data);
    return cudaGetLastError();
}

} // namespace strata::kernels
