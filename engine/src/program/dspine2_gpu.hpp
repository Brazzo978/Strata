#pragma once

// Included by dspine2_short.hpp under the Linux CUDA guard.
#include <cstddef>
#include <cstdint>

namespace strata::program {
class Dspine2Gpu {
    using TargetState = core::dspine2::TargetState;
    using ShortTargetPlan = core::dspine2::ShortTargetPlan;
    static constexpr int hidden = 2048;
    static constexpr int tap_row = hidden * core::dspine2::kShortBlockInputTaps.size();
    static constexpr int page_size = 4 * 2 * 256;
    static constexpr int pages = core::dspine2::kShortQsaCells / 4;

    struct Memory {
        float head[hidden];
        float boundary[3][tap_row];
        float recurrent[2][128 * 32 * 128];
        uint16_t qsa[5][2][pages][page_size];
        int32_t proposals[7];
        float scratch[3][tap_row];
    };
    Memory* memory_ = nullptr;
    cudaStream_t stream_ = nullptr;
    int device_;
    int socket_ = -1;
    int boundary_rows_ = 0;

    static bool cuda_ok(cudaError_t code, const char* step, std::string& err) {
        if (code == cudaSuccess) return true;
        err = std::string("DSpine2 GPU ") + step + ": " + cudaGetErrorString(code);
        return false;
    }

    bool transfer(const void* data, size_t bytes) const {
        auto* next = static_cast<const char*>(data);
        while (bytes > 0) {
            const ssize_t sent = send(socket_, next, bytes, MSG_NOSIGNAL);
            if (sent < 0 && errno == EINTR) continue;
            if (sent <= 0) return false;
            next += sent;
            bytes -= static_cast<size_t>(sent);
        }
        return true;
    }

    bool acknowledge() const {
        char status = 0;
        ssize_t size;
        do { size = recv(socket_, &status, 1, 0); } while (size < 0 && errno == EINTR);
        return size == 1 && status == 'K';
    }

    bool connect_worker(const char* path, std::string& err) {
        sockaddr_un address{};
        address.sun_family = AF_UNIX;
        if (std::strlen(path) >= sizeof(address.sun_path)) {
            err = "DSpine2 GPU worker socket path is too long";
            return false;
        }
        std::strcpy(address.sun_path, path);
        socket_ = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
        const timeval timeout{30, 0};
        if (socket_ < 0 || setsockopt(socket_, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout)) != 0 ||
            setsockopt(socket_, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout)) != 0 ||
            connect(socket_, reinterpret_cast<sockaddr*>(&address), sizeof(address)) != 0) {
            err = std::string("DSpine2 GPU worker connection: ") + std::strerror(errno);
            return false;
        }
        cudaIpcMemHandle_t handle{};
        if (!cuda_ok(cudaIpcGetMemHandle(&handle, memory_), "export shared allocation", err)) return false;
        static_assert(sizeof(handle) == 64);
        const uint64_t layout[]{sizeof(Memory), offsetof(Memory, head), offsetof(Memory, boundary),
                                offsetof(Memory, recurrent), offsetof(Memory, qsa), offsetof(Memory, proposals)};
        if (!transfer(&handle, sizeof(handle)) || !transfer(layout, sizeof(layout)) || !acknowledge()) {
            err = "DSpine2 GPU worker could not import shared device memory";
            return false;
        }
        return true;
    }

    bool copy(void* dst, const void* src, size_t bytes, int from, std::string& err) const {
        const auto result = from == device_
            ? cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, stream_)
            : cudaMemcpyPeerAsync(dst, device_, src, from, bytes, stream_);
        return cuda_ok(result, "state copy", err);
    }

public:
    explicit Dspine2Gpu(int device) : device_(device) {}
    Dspine2Gpu(const Dspine2Gpu&) = delete;
    Dspine2Gpu& operator=(const Dspine2Gpu&) = delete;

    ~Dspine2Gpu() {
        if (socket_ >= 0) {
            // The worker closes the CUDA IPC import before acknowledging the end of the session.
            const int32_t done[]{-1, 0};
            if (transfer(done, sizeof(done))) (void) acknowledge();
            close(socket_);
        }
        const core::OnDevice on(device_);
        if (stream_) cudaStreamDestroy(stream_);
        if (memory_) cudaFree(memory_);
    }

    bool ready() const { return boundary_rows_ == 3; }
    const int32_t* proposals() const { return memory_ ? memory_->proposals : nullptr; }

    bool record(core::Verifier& ver, int kept, std::string& err) {
        if (!ver.tapping_chain() || ver.tap_total() != 7) {
            err = "DSpine2 GPU target taps are incomplete";
            return false;
        }
        if (!ver.wait_commit(err)) return false;
        const core::OnDevice on(device_);
        if (!memory_ && (!cuda_ok(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "stream", err) ||
                         !cuda_ok(cudaMalloc((void**) &memory_, sizeof(Memory)), "allocate shared state", err))) return false;
        const int rows = std::min(kept, 3);
        const int retain = std::min(boundary_rows_, 3 - rows);
        if (!ver.gather_taps(memory_->scratch[0], device_, kept - rows, rows, 0, stream_, err, true))
            return false;
        for (int i = 0; i < retain; ++i) {
            const int src = boundary_rows_ - retain + i;
            if (src != i && !copy(memory_->boundary[i], memory_->boundary[src], sizeof(memory_->boundary[0]), device_, err))
                return false;
        }
        if (!copy(memory_->boundary[retain], memory_->scratch, rows * sizeof(memory_->scratch[0]), device_, err))
            return false;
        boundary_rows_ = retain + rows;
        return true;
    }

    bool draft(const char* path, const TargetState& state, const ShortTargetPlan& plan,
               const core::Verifier& ver, int head_device, int32_t anchor, int32_t* ids, std::string& err) {
        const core::OnDevice on(device_);
        if (socket_ < 0 && !connect_worker(path, err)) return false;
        const float* head = ver.head_input(plan.last_committed_row);
        if (!head) { err = "DSpine2 GPU target mixer is missing"; return false; }
        if (!copy(memory_->head, head, sizeof(memory_->head), head_device, err)) return false;
        for (size_t i = 0; i < state.gdn.size(); ++i) {
            const auto& gdn = state.gdn[i];
            if (!copy(memory_->recurrent[i], gdn.base + gdn.offset, sizeof(memory_->recurrent[i]), gdn.device, err)) return false;
        }
        const size_t bytes = ((plan.cells + 3) / 4) * page_size * sizeof(uint16_t);
        for (size_t i = 0; i < plan.qsa.size(); ++i) {
            const auto& qsa = plan.qsa[i];
            if (!copy(memory_->qsa[i][0], qsa.key, bytes, qsa.source.device, err) ||
                !copy(memory_->qsa[i][1], qsa.value, bytes, qsa.source.device, err)) return false;
        }
        if (!cuda_ok(cudaStreamSynchronize(stream_), "commit and gather sync", err)) return false;
        const int32_t step[]{anchor, static_cast<int32_t>(plan.cells)};
        if (!transfer(step, sizeof(step)) || !acknowledge()) {
            err = "DSpine2 GPU worker did not complete the proposal window";
            return false;
        }
        // The target's PLE row prefetch and commit still use a seven-ID host mirror.
        // Its verifier embedding reads the device proposals through its own staging buffer.
        if (!cuda_ok(cudaMemcpy(ids, memory_->proposals, sizeof(memory_->proposals), cudaMemcpyDeviceToHost),
                     "read proposal IDs for host PLE and commit", err)) return false;
        if (std::all_of(ids, ids + 7, [](int32_t id) { return id >= 0 && id < 248320; })) return true;
        err = "DSpine2 GPU worker returned an out-of-range token";
        return false;
    }
};
}  // namespace strata::program
