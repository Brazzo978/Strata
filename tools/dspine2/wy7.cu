// Qwen4 DSpine2: one block of seven proposals, on the caller's CUDA stream.
// Build: nvcc -O3 -arch=sm_70 -shared -Xcompiler -fPIC wy7.cu -o libwy7.so
// All pointers are device pointers. The caller supplies a zero state if cold.
// q/k already contain the per-value-head expansion and L2 normalization.
#include <cuda_runtime.h>

namespace {
constexpr int T = 7, H = 32, D = 128, Groups = 4;
constexpr float Scale = 0.08838834764831845f;  // 1 / sqrt(128)

// BF16 round-to-nearest-even, returned as FP32, including on Volta.
__device__ __forceinline__ float rounded_bf16(float x) {
    unsigned int u = __float_as_uint(x);
    if ((u & 0x7fffffffu) > 0x7f800000u) return __uint_as_float(0x7fc00000u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return __uint_as_float(u & 0xffff0000u);
}

__global__ void __launch_bounds__(D * Groups) wy7_kernel(
    const float* __restrict__ q, const float* __restrict__ k,
    const float* __restrict__ v, const float* __restrict__ g,
    const float* __restrict__ beta, const float* __restrict__ state,
    float* __restrict__ out) {
    const int h = blockIdx.x;
    const int tid = threadIdx.x, col = tid % D, group = tid / D;
    __shared__ float qr[T][D], kr[T][D], qb[T][D], kb[T][D];
    __shared__ float partial[Groups][2][T][D];
    __shared__ float cum[T], decay[T], b[T], lower[T][T], causal[T][T];

    for (int n = tid; n < T * D; n += D * Groups) {
        const int row = n / D, d = n % D;
        const int idx = (row * H + h) * D + d;
        const float q0 = q[idx], k0 = k[idx];
        qr[row][d] = q0;
        kr[row][d] = k0;
        qb[row][d] = rounded_bf16(q0);
        kb[row][d] = rounded_bf16(k0);
    }
    if (tid == 0) {
        float c = 0.0f;
#pragma unroll
        for (int i = 0; i < T; ++i) {
            c += g[i * H + h];
            cum[i] = c;
            decay[i] = expf(c);
            b[i] = beta[i * H + h];
        }
    }
    __syncthreads();

    // Both Gram matrices use unrounded inputs. Never exponentiate future rows.
    if (tid < T * T) {
        const int i = tid / T, j = tid % T;
        if (j <= i) {
            float kk = 0.0f, qk = 0.0f;
#pragma unroll 4
            for (int d = 0; d < D; ++d) {
                kk = fmaf(kr[i][d], kr[j][d], kk);
                qk = fmaf(qr[i][d] * Scale, kr[j][d], qk);
            }
            const float e = j < i ? expf(cum[i] - cum[j]) : 1.0f;
            if (j < i) lower[i][j] = (kk * b[i]) * e;
            causal[i][j] = qk * e;
        }
    }

    // Four disjoint K slices. Adjacent lanes read adjacent V columns of
    // Strata's state[K, Hv, V]. The state is never advanced by a draft.
    float rq[T] = {}, rk[T] = {};
#pragma unroll 2
    for (int r = 0; r < D / Groups; ++r) {
        const int d = group * (D / Groups) + r;
        const float s = rounded_bf16(state[(d * H + h) * D + col]);
#pragma unroll
        for (int i = 0; i < T; ++i) {
            rq[i] = fmaf(qb[i][d], s, rq[i]);
            rk[i] = fmaf(kb[i][d], s, rk[i]);
        }
    }
#pragma unroll
    for (int i = 0; i < T; ++i) {
        partial[group][0][i][col] = rq[i];
        partial[group][1][i][col] = rk[i];
    }
    __syncthreads();
    if (group != 0) return;

    // Independent forward substitution for each V column. Only lower and
    // causal entries populated above are read. Return before gated RMSNorm.
    float delta[T];
#pragma unroll
    for (int i = 0; i < T; ++i) {
#pragma unroll
        for (int p = 1; p < Groups; ++p) {
            rq[i] += partial[p][0][i][col];
            rk[i] += partial[p][1][i][col];
        }
        const int idx = (i * H + h) * D + col;
        float x = fmaf(-rk[i], decay[i], v[idx]) * b[i];
#pragma unroll
        for (int j = 0; j < i; ++j) x = fmaf(-lower[i][j], delta[j], x);
        delta[i] = x;
        float y = (rq[i] * Scale) * decay[i];
#pragma unroll
        for (int j = 0; j <= i; ++j) y = fmaf(causal[i][j], delta[j], y);
        out[idx] = y;
    }
}
}  // namespace

extern "C" int strata_wy7(const float* q, const float* k, const float* v,
                         const float* g, const float* beta, const float* state,
                         float* out, void* stream) {
    wy7_kernel<<<H, D * Groups, 0, static_cast<cudaStream_t>(stream)>>>(
        q, k, v, g, beta, state, out);
    return static_cast<int>(cudaPeekAtLastError());
}
