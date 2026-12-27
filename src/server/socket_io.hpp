#pragma once

#include <atomic>
#include <chrono>
#include <cstddef>
#include <string_view>
#include <sys/uio.h>
#include <unistd.h>

namespace acam {

inline constexpr auto kSocketSendTimeout = std::chrono::milliseconds(2000);

// Move-only RAII wrapper for POSIX file descriptors.
class ScopedFd {
public:
    ScopedFd() = default;
    explicit ScopedFd(int fd) noexcept : fd_(fd) {}
    ~ScopedFd() { reset(); }

    ScopedFd(const ScopedFd&) = delete;
    ScopedFd& operator=(const ScopedFd&) = delete;

    ScopedFd(ScopedFd&& other) noexcept : fd_(other.release()) {}
    ScopedFd& operator=(ScopedFd&& other) noexcept {
        if (this != &other) {
            reset(other.release());
        }
        return *this;
    }

    int get() const noexcept { return fd_; }
    bool valid() const noexcept { return fd_ >= 0; }

    int release() noexcept {
        const int f = fd_;
        fd_ = -1;
        return f;
    }

    void reset(int fd = -1) noexcept {
        if (fd_ >= 0 && fd_ != fd) {
            ::close(fd_);
        }
        fd_ = fd;
    }

private:
    int fd_ = -1;
};

enum class PollWaitStatus {
    Ready,
    Retry,
    ClosedOrError,
    CancelledOrTimeout,
};

struct SendContext {
    int wake_fd = -1;
    const std::atomic<bool>& running;
    std::chrono::steady_clock::time_point deadline;
};

[[nodiscard]] PollWaitStatus wait_fd_until(int fd, short events, const SendContext& ctx);
[[nodiscard]] bool send_iov_all_until(int fd, iovec* iov, size_t iov_count, const SendContext& ctx);
[[nodiscard]] bool send_all_until(int fd, std::string_view payload, const SendContext& ctx);
[[nodiscard]] bool send_all_cancellable(int fd, std::string_view payload,
                          int wake_fd, const std::atomic<bool>& running,
                          std::chrono::milliseconds timeout = kSocketSendTimeout);
void graceful_close_http_socket(int fd, const std::atomic<bool>& running);
[[nodiscard]] bool peer_disconnected(int fd);

} // namespace acam
