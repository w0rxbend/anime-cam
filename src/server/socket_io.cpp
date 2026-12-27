#include "server/socket_io.hpp"

#include <algorithm>
#include <cerrno>
#include <climits>
#include <limits>
#include <poll.h>
#include <sys/socket.h>

namespace acam {

namespace {

constexpr size_t kGracefulDrainMaxBytes = 16 * 1024;
#if defined(IOV_MAX) && (IOV_MAX > 0)
constexpr size_t kMaxSendMsgIov = static_cast<size_t>(IOV_MAX);
#else
constexpr size_t kMaxSendMsgIov = 1024;
#endif

// Without a wake fd a wait can only notice shutdown by re-checking `running`, so poll in slices.
constexpr int kUnwakeablePollSliceMs = 100;

// poll() events that mean the peer is gone (POLLRDHUP: it shut down its writing half).
constexpr short kPeerGoneEvents = POLLHUP | POLLERR
#ifdef POLLRDHUP
                                  | POLLRDHUP
#endif
    ;

} // namespace

PollWaitStatus wait_fd_until(int fd, short events, const SendContext& ctx) {
    if (fd < 0) {
        return PollWaitStatus::ClosedOrError;
    }
    if (!ctx.running.load(std::memory_order_acquire)) {
        return PollWaitStatus::CancelledOrTimeout;
    }
    const auto now = std::chrono::steady_clock::now();
    if (now >= ctx.deadline) {
        return PollWaitStatus::CancelledOrTimeout;
    }
    using MsRep = std::chrono::milliseconds::rep;
    const MsRep raw_rem_ms =
        std::chrono::ceil<std::chrono::milliseconds>(ctx.deadline - now).count();
    const int rem_ms = static_cast<int>(
        std::clamp<MsRep>(raw_rem_ms, 1, static_cast<MsRep>(std::numeric_limits<int>::max())));
    const int wait_ms = (ctx.wake_fd >= 0) ? rem_ms : std::min(rem_ms, kUnwakeablePollSliceMs);

    pollfd pfds[2]{};
    pfds[0].fd = fd;
    pfds[0].events = events;
    nfds_t nfds = 1;
    if (ctx.wake_fd >= 0) {
        pfds[1].fd = ctx.wake_fd;
        pfds[1].events = POLLIN;
        nfds = 2;
    }

    const int pr = ::poll(pfds, nfds, wait_ms);
    if (pr < 0) {
        return (errno == EINTR) ? PollWaitStatus::Retry : PollWaitStatus::ClosedOrError;
    }
    if (pr == 0) {
        return (std::chrono::steady_clock::now() >= ctx.deadline)
                   ? PollWaitStatus::CancelledOrTimeout
                   : PollWaitStatus::Retry;
    }
    if (nfds == 2 && (pfds[1].revents & (POLLIN | POLLERR | POLLHUP | POLLNVAL))) {
        return PollWaitStatus::CancelledOrTimeout;
    }
    if (pfds[0].revents & (POLLERR | POLLNVAL)) {
        return PollWaitStatus::ClosedOrError;
    }
    const bool poll_out = (events & POLLOUT) != 0;
    const bool poll_in = (events & POLLIN) != 0;
    // Preserve exact POLLHUP semantics: POLLOUT treats POLLHUP as closed, while
    // POLLIN lets recv() drain any buffered request bytes before observing EOF.
    if (poll_out && (pfds[0].revents & POLLHUP)) {
        return PollWaitStatus::ClosedOrError;
    }
    const short ready_mask = static_cast<short>(events | (poll_in ? POLLHUP : 0));
    if (pfds[0].revents & ready_mask) {
        return PollWaitStatus::Ready;
    }
    if (pfds[0].revents & POLLHUP) {
        return PollWaitStatus::ClosedOrError;
    }
    return PollWaitStatus::Retry;
}

bool send_iov_all_until(int fd, iovec* iov, size_t iov_count, const SendContext& ctx) {
    if (fd < 0 || (iov_count > 0 && iov == nullptr)) {
        return false;
    }
    size_t idx = 0;
    while (idx < iov_count && iov[idx].iov_len == 0) {
        ++idx;
    }
    while (idx < iov_count) {
        if (!ctx.running.load(std::memory_order_acquire)) {
            return false;
        }
        msghdr msg{};
        msg.msg_iov = iov + idx;
        msg.msg_iovlen = std::min<size_t>(iov_count - idx, kMaxSendMsgIov);
        const ssize_t n = ::sendmsg(fd, &msg, MSG_NOSIGNAL | MSG_DONTWAIT);
        if (n > 0) {
            size_t rem = static_cast<size_t>(n);
            while (idx < iov_count && rem > 0) {
                if (rem >= iov[idx].iov_len) {
                    rem -= iov[idx].iov_len;
                    ++idx;
                } else {
                    iov[idx].iov_base = static_cast<char*>(iov[idx].iov_base) + rem;
                    iov[idx].iov_len -= rem;
                    rem = 0;
                }
            }
            while (idx < iov_count && iov[idx].iov_len == 0) {
                ++idx;
            }
            continue;
        }
        if (n == 0) {
            return false;
        }
        if (errno == EINTR) {
            continue;
        }
        if (errno != EAGAIN && errno != EWOULDBLOCK) {
            return false;
        }
        const PollWaitStatus wait_status = wait_fd_until(fd, POLLOUT, ctx);
        if (wait_status != PollWaitStatus::Ready && wait_status != PollWaitStatus::Retry) {
            return false;
        }
    }
    return true;
}

bool send_all_until(int fd, std::string_view payload, const SendContext& ctx) {
    if (fd < 0) return false;
    if (payload.empty()) return true;
    iovec iov{const_cast<char*>(payload.data()), payload.size()};
    return send_iov_all_until(fd, &iov, 1, ctx);
}

bool send_all_cancellable(int fd, std::string_view payload,
                          int wake_fd, const std::atomic<bool>& running,
                          std::chrono::milliseconds timeout) {
    const SendContext ctx{wake_fd, running, std::chrono::steady_clock::now() + timeout};
    return send_all_until(fd, payload, ctx);
}

void graceful_close_http_socket(int fd, const std::atomic<bool>& running) {
    if (fd < 0 || !running.load(std::memory_order_acquire)) {
        return;
    }
    // RFC 9112 §9.6: signal EOF and drain unread request bytes (e.g. 431 / POST body)
    // so closing the socket emits a clean FIN instead of TCP RST.
    ::shutdown(fd, SHUT_WR);
    char discard[1024];
    size_t drained = 0;
    while (drained < kGracefulDrainMaxBytes && running.load(std::memory_order_acquire)) {
        const size_t to_read = std::min(sizeof(discard), kGracefulDrainMaxBytes - drained);
        const ssize_t n = ::recv(fd, discard, to_read, MSG_DONTWAIT);
        if (n > 0) {
            drained += static_cast<size_t>(n);
            continue;
        }
        if (n < 0 && errno == EINTR) {
            continue;
        }
        break;
    }
}

bool peer_disconnected(int fd) {
    if (fd < 0) return true;
    pollfd pfd{};
    pfd.fd = fd;
    pfd.events = static_cast<short>(POLLIN | kPeerGoneEvents);
    int r = 0;
    do {
        r = ::poll(&pfd, 1, 0);
    } while (r < 0 && errno == EINTR);
    if (r <= 0) return false;
    if (pfd.revents & (kPeerGoneEvents | POLLNVAL)) return true;
    if (pfd.revents & POLLIN) {
        char tmp = 0;
        ssize_t n = 0;
        do {
            n = ::recv(fd, &tmp, 1, MSG_PEEK | MSG_DONTWAIT);
        } while (n < 0 && errno == EINTR);
        if (n == 0) return true;
        if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK) return true;
    }
    return false;
}

} // namespace acam
