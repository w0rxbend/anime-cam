#pragma once

#include "server/socket_io.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace acam {

inline constexpr auto kSnapshotFreshnessWindow = std::chrono::milliseconds(500);

// Thread-safe MJPEG video stream and fresh-snapshot broadcaster with bounded
// client slots, scatter-gather framing, single-owner FD cleanup, and idle-frame
// reclamation.
class MjpegChannel {
public:
    enum class AttachResult {
        Attached,
        TooManyClients,
        Closed,
        Failed,
    };

    MjpegChannel() = default;
    ~MjpegChannel() { close_all(); }

    MjpegChannel(const MjpegChannel&) = delete;
    MjpegChannel& operator=(const MjpegChannel&) = delete;

    void reset();
    void publish(std::vector<uint8_t> jpeg);
    bool wants_frame() const;
    [[nodiscard]] AttachResult attach_stream(int client_fd, std::string_view cors_origin, int wake_fd = -1);
    [[nodiscard]] std::shared_ptr<const std::vector<uint8_t>> wait_snapshot(
        std::chrono::milliseconds timeout = kSnapshotFreshnessWindow);
    void reap_finished();
    void close_all();
    int client_count() const;

private:
    struct Client {
        ScopedFd fd;
        int wake_fd = -1;
        std::string origin;
        std::atomic<bool> done{false};
        std::thread worker;
    };

    void client_loop(Client* client);
    void clear_idle_frame_locked(bool only_if_stale = false);
    // True when a non-empty frame newer than `seen_seq` has been published.
    bool has_frame_after_locked(uint64_t seen_seq) const;
    bool latest_frame_is_fresh_locked(std::chrono::steady_clock::time_point now) const;

    // mu_ guards latest_jpeg_, latest_jpeg_at_, jpeg_seq_ and clients_; cv_ signals a new frame
    // or close_all(). The atomics below are also read without the lock (wants_frame()).
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::shared_ptr<const std::vector<uint8_t>> latest_jpeg_;
    std::chrono::steady_clock::time_point latest_jpeg_at_{};
    uint64_t jpeg_seq_ = 0;
    std::vector<std::unique_ptr<Client>> clients_;
    std::atomic<int> active_clients_{0};
    std::atomic<int> pending_snapshots_{0};
    std::atomic<bool> open_{true};
};

} // namespace acam
