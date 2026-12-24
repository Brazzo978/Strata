#pragma once

// Linux prototype: one serial request, private resident FP16 KV, and a local eager drafter.
#if defined(__linux__) && defined(STRATA_HAVE_DFLASH2) && !defined(STRATA_USE_HIP)
#include "strata/core/dspine2_target.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/verify.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstring>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#include <vector>
#include <memory>
#include "dspine2_gpu.hpp"

namespace strata::program {
class Dspine2Short {
    static constexpr int hidden = 2048;
    static constexpr int tap_row = hidden * core::dspine2::kShortBlockInputTaps.size();
    static constexpr int state_size = 128 * 32 * 128;
    static constexpr int page_size = 4 * 2 * 256;
    static constexpr int32_t magic = 0x32505344;

    std::array<float, 3 * tap_row> boundary_{};
    std::unique_ptr<Dspine2Gpu> gpu_;
    int boundary_rows_ = 0;

    static bool transfer(int fd, void* data, size_t bytes, bool write) {
        auto* next = static_cast<char*>(data);
        while (bytes > 0) {
            const ssize_t count = write ? send(fd, next, bytes, MSG_NOSIGNAL) : recv(fd, next, bytes, 0);
            if (count < 0 && errno == EINTR) continue;
            if (count <= 0) return false;
            next += count;
            bytes -= static_cast<size_t>(count);
        }
        return true;
    }

    static bool read_device(void* host, const void* device, size_t bytes, int gpu, std::string& err) {
        const core::OnDevice on(gpu);
        const auto result = cudaMemcpy(host, device, bytes, cudaMemcpyDeviceToHost);
        if (result == cudaSuccess) return true;
        err = std::string("DSpine2 state readback: ") + cudaGetErrorString(result);
        return false;
    }

public:
    explicit Dspine2Short(int gpu = -1) { if (gpu >= 0) gpu_ = std::make_unique<Dspine2Gpu>(gpu); }
    bool ready() const { return gpu_ ? gpu_->ready() : boundary_rows_ == 3; }
    const int32_t* device_proposals() const { return gpu_ ? gpu_->proposals() : nullptr; }

    bool record(core::Verifier& ver, int kept, std::string& err) {
        if (gpu_) return gpu_->record(ver, kept, err);
        if (!ver.tapping_chain() || ver.tap_total() != 7) { err = "DSpine2 target taps are incomplete"; return false; }
        if (!ver.wait_commit(err)) return false;
        int new_rows = std::min(kept, 3);
        int remaining = std::min(boundary_rows_, 3 - new_rows);
        std::memmove(boundary_.data(), boundary_.data() + (boundary_rows_ - remaining) * tap_row,
                     remaining * tap_row * sizeof(float));
        if (!ver.gather_taps_host(boundary_.data() + remaining * tap_row, kept - new_rows, new_rows, err)) return false;
        boundary_rows_ = remaining + new_rows;
        return true;
    }

    bool draft(const char* path, const core::dspine2::TargetState& state,
               const core::dspine2::ShortTargetPlan& plan, const core::Verifier& ver, int head_device,
               int32_t anchor, int32_t* tokens, std::string& err) {
        if (gpu_) return gpu_->draft(path, state, plan, ver, head_device, anchor, tokens, err);
        std::array<float, hidden> h{};
        auto* input = ver.head_input(plan.last_committed_row);
        if (!input) { err = "DSpine2 target has no final mixer output"; return false; }
        if (!read_device(h.data(), input, sizeof(h), head_device, err)) return false;
        const size_t pages = (plan.cells + 3) / 4;
        std::vector<uint16_t> kv(pages * page_size);
        std::vector<float> gdn(state_size);

        struct Socket {
            int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
            ~Socket() { if (fd >= 0) close(fd); }
        } sock;
        sockaddr_un address{};
        address.sun_family = AF_UNIX;
        if (std::strlen(path) >= sizeof(address.sun_path)) { err = "DSpine2 socket path is too long"; return false; }
        std::strcpy(address.sun_path, path);
        const timeval timeout{30, 0};
        if (sock.fd < 0 || setsockopt(sock.fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout)) != 0 ||
            setsockopt(sock.fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout)) != 0 ||
            connect(sock.fd, reinterpret_cast<sockaddr*>(&address), sizeof(address)) != 0) {
            err = std::string("DSpine2 worker connection: ") + std::strerror(errno);
            return false;
        }
        auto send_data = [&](const void* src, size_t bytes) {
            if (transfer(sock.fd, const_cast<void*>(src), bytes, true)) return true;
            err = "DSpine2 worker closed the state stream";
            return false;
        };
        std::array<int32_t, 3> header{magic, anchor, static_cast<int32_t>(plan.cells)};
        if (!send_data(header.data(), sizeof(header)) || !send_data(h.data(), sizeof(h)) ||
            !send_data(boundary_.data(), sizeof(boundary_))) return false;
        for (const auto& layer : state.gdn)
            if (!read_device(gdn.data(), layer.base + layer.offset, gdn.size() * sizeof(float), layer.device, err) ||
                !send_data(gdn.data(), gdn.size() * sizeof(float))) return false;
        for (const auto& lane : plan.qsa)
            for (const uint16_t* src : {lane.key, lane.value})
                if (!read_device(kv.data(), src, kv.size() * sizeof(uint16_t), lane.source.device, err) ||
                    !send_data(kv.data(), kv.size() * sizeof(uint16_t))) return false;
        constexpr int drafts = core::dspine2::kVerifyRows - 1;
        if (!transfer(sock.fd, tokens, drafts * sizeof(int32_t), false) ||
            !std::all_of(tokens, tokens + drafts, [](int32_t id) { return id >= 0 && id < 248320; })) {
            err = "DSpine2 worker did not return seven valid proposals";
            return false;
        }
        return true;
    }
};
}  // namespace strata::program
#endif
