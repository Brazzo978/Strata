#include "strata/kernels/qwen4_dspine2_spine.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check(cudaError_t error) {
    if (error != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(error));
    }
}

template<class T>
std::vector<T> read(std::istream& source, size_t count) {
    std::vector<T> data(count);
    if (count && !source.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(count * sizeof(T)))) {
        throw std::runtime_error("truncated golden fixture");
    }
    return data;
}

template<class T> struct Buffer {
    explicit Buffer(size_t count) : size(count) {
        if (size) check(cudaMalloc(&ptr, size * sizeof(T)));
    }
    explicit Buffer(const std::vector<T>& data) : Buffer(data.size()) {
        if (size) check(cudaMemcpy(ptr, data.data(), size * sizeof(T), cudaMemcpyHostToDevice));
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { if (ptr) cudaFree(ptr); }

    std::vector<T> host() const {
        std::vector<T> data(size);
        if (size) check(cudaMemcpy(data.data(), ptr, size * sizeof(T), cudaMemcpyDeviceToHost));
        return data;
    }

    T* ptr = nullptr;
    size_t size;
};

struct Events {
    Events() {
        check(cudaEventCreate(&start));
        try {
            check(cudaEventCreate(&end));
        } catch (...) {
            cudaEventDestroy(start);
            throw;
        }
    }
    ~Events() {
        cudaEventDestroy(start);
        cudaEventDestroy(end);
    }
    cudaEvent_t start = nullptr, end = nullptr;
};

int bf16_distance(uint16_t a, uint16_t b) {
    const auto ordered = [](uint16_t bits) {
        const int magnitude = bits & 0x7fff;
        return bits & 0x8000 ? -magnitude : magnitude;
    };
    return std::abs(ordered(a) - ordered(b));
}

void verify(const char* fixture) {
    static_assert(std::endian::native == std::endian::little);
    std::ifstream source(fixture, std::ios::binary);
    if (!source) throw std::runtime_error(std::string("cannot read fixture: ") + fixture);
    const auto header = read<uint32_t>(source, 4);
    if (header[0] == 0 || header[0] > 16 || header[2] > 1 || header[3] > 1
        || header[1] != (header[3] ? 2560U : 2048U)) {
        throw std::runtime_error("invalid fixture geometry");
    }
    const size_t rows = header[0] * 7;
    const bool has_previous = header[2] != 0;
    const bool has_steer = header[3] != 0;
    const Buffer<uint16_t> hidden(read<uint16_t>(source, rows * 1536));
    const Buffer<uint16_t> embedding(read<uint16_t>(source, rows * header[1]));
    const Buffer<float> previous(read<float>(source, has_previous ? rows * 512 : 0));
    const Buffer<float> alibi(read<float>(source, 8 * 7 * 7));
    const Buffer<float> gate_bias(read<float>(source, 512));
    const Buffer<float> recurrence_bias(read<float>(source, 512));
    const auto expected_state = read<float>(source, rows * 512);
    const auto expected_modulated = read<uint16_t>(source, rows * 512);
    const auto expected_steer = read<uint16_t>(source, has_steer ? rows * 1024 : 0);
    if (source.peek() != std::char_traits<char>::eof()) {
        throw std::runtime_error("trailing bytes in golden fixture");
    }

    const Buffer<float> next(rows * 512);
    const Buffer<uint16_t> modulated(rows * 512);
    const Buffer<uint16_t> steer(expected_steer.size());
    const strata::kernels::Qwen4DSpine2Spine call{
        static_cast<int>(header[0]), hidden.ptr, embedding.ptr, previous.ptr, alibi.ptr,
        gate_bias.ptr, recurrence_bias.ptr, next.ptr, modulated.ptr, steer.ptr,
    };
    check(strata::kernels::qwen4_dspine2_spine(call, nullptr));
    check(cudaDeviceSynchronize());
    const auto state_result = next.host();
    const auto modulated_result = modulated.host();
    const auto steer_result = steer.host();
    float max_abs = 0.0F;
    int max_mod_ulp = 0, max_steer_ulp = 0;
    size_t mismatches = 0;
    for (size_t i = 0; i < state_result.size(); ++i) {
        const float delta = std::abs(state_result[i] - expected_state[i]);
        max_abs = std::max(max_abs, delta);
        mismatches += !std::isfinite(delta) || delta > 2.0e-6F * (1.0F + std::abs(expected_state[i]));
        max_mod_ulp = std::max(max_mod_ulp, bf16_distance(modulated_result[i], expected_modulated[i]));
    }
    for (size_t i = 0; i < steer_result.size(); ++i) {
        const auto distance = bf16_distance(steer_result[i], expected_steer[i]);
        if (i % 1024 < 512) mismatches += distance != 0;
        else max_steer_ulp = std::max(max_steer_ulp, distance);
    }
    const Events timing;
    check(cudaEventRecord(timing.start));
    constexpr int repeats = 1000;
    for (int i = 0; i < repeats; ++i) {
        check(strata::kernels::qwen4_dspine2_spine(call, nullptr));
    }
    check(cudaEventRecord(timing.end));
    check(cudaEventSynchronize(timing.end));
    float milliseconds = 0.0F;
    check(cudaEventElapsedTime(&milliseconds, timing.start, timing.end));
    std::cout << fixture << " batch=" << header[0] << " previous=" << has_previous
              << " steer=" << has_steer << std::setprecision(8)
              << " max_state_abs=" << max_abs << " max_modulated_bf16_ulp=" << max_mod_ulp
              << " max_steer_bf16_ulp=" << max_steer_ulp << " mismatches=" << mismatches
              << " mean_launch_us=" << milliseconds * 1000.0F / repeats << '\n';
    if (mismatches || max_mod_ulp > 1 || max_steer_ulp > 1) {
        throw std::runtime_error("Qwen4 DSpine2 causal spine differs from golden reference");
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2) throw std::runtime_error("usage: qwen4-dspine2-spine-check fixture.bin [...]");
        cudaDeviceProp property{};
        check(cudaGetDeviceProperties(&property, 0));
        std::cout << property.name << " sm_" << property.major << property.minor << '\n';
        for (int arg = 1; arg < argc; ++arg) verify(argv[arg]);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
