#include "server/mjpeg_channel.hpp"
#include "server/http_protocol.hpp"
#include "server/socket_io.hpp"

#include <array>
#include <chrono>
#include <cstdio>
#include <exception>
#include <new>
#include <sys/socket.h>
#include <sys/uio.h>
#include <utility>

namespace acam {

namespace {

constexpr size_t kMaxMjpegClients = 12;
// How long a stream worker waits for a frame before checking whether its peer went away.
constexpr auto kClientFrameWait = std::chrono::milliseconds(200);

} // namespace

bool MjpegChannel::has_frame_after_locked(uint64_t seen_seq) const {
    return jpeg_seq_ != seen_seq && latest_jpeg_ && !latest_jpeg_->empty();
}

bool MjpegChannel::latest_frame_is_fresh_locked(std::chrono::steady_clock::time_point now) const {
    return latest_jpeg_at_ != std::chrono::steady_clock::time_point{} &&
           (now - latest_jpeg_at_) <= kSnapshotFreshnessWindow;
}

void MjpegChannel::clear_idle_frame_locked(bool only_if_stale) {
    if (active_clients_.load() != 0 || pending_snapshots_.load() != 0) {
        return;
    }
    if (!latest_jpeg_) {
        return;
    }
    if (only_if_stale && latest_frame_is_fresh_locked(std::chrono::steady_clock::now())) {
        return;
    }
    latest_jpeg_.reset();
    latest_jpeg_at_ = {};
}

void MjpegChannel::reset() {
    close_all();
    std::lock_guard<std::mutex> lk(mu_);
    latest_jpeg_.reset();
    latest_jpeg_at_ = {};
    jpeg_seq_ = 0;
    open_.store(true, std::memory_order_release);
    clients_.reserve(kMaxMjpegClients);
}

void MjpegChannel::publish(std::vector<uint8_t> jpeg) {
    if (jpeg.empty() || !open_.load(std::memory_order_acquire)) {
        return;
    }
    auto shared = std::make_shared<const std::vector<uint8_t>>(std::move(jpeg));
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!open_.load(std::memory_order_acquire)) {
            return;
        }
        latest_jpeg_ = std::move(shared);
        latest_jpeg_at_ = std::chrono::steady_clock::now();
        ++jpeg_seq_;
    }
    cv_.notify_all();
}

bool MjpegChannel::wants_frame() const {
    return open_.load(std::memory_order_acquire) &&
           (active_clients_.load() > 0 || pending_snapshots_.load() > 0);
}

int MjpegChannel::client_count() const {
    return active_clients_.load();
}

MjpegChannel::AttachResult MjpegChannel::attach_stream(int client_fd,
                                                       std::string_view cors_origin,
                                                       int wake_fd) {
    if (client_fd < 0) {
        return AttachResult::Failed;
    }

    reap_finished();

    std::lock_guard<std::mutex> lk(mu_);
    if (!open_.load(std::memory_order_acquire)) {
        return AttachResult::Closed;
    }
    if (clients_.size() >= kMaxMjpegClients) {
        return AttachResult::TooManyClients;
    }

    try {
        auto client = std::make_unique<Client>();
        client->wake_fd = wake_fd;
        client->origin = std::string(cors_origin);
        Client* raw = client.get();
        clients_.push_back(std::move(client));
        raw->fd = ScopedFd(client_fd);
        active_clients_.fetch_add(1);
        try {
            raw->worker = std::thread(&MjpegChannel::client_loop, this, raw);
        } catch (const std::exception&) {
            active_clients_.fetch_sub(1);
            raw->fd.release();
            clients_.pop_back();
            clear_idle_frame_locked(false);
            return AttachResult::Failed;
        }
    } catch (const std::exception&) {
        return AttachResult::Failed;
    }
    return AttachResult::Attached;
}

std::shared_ptr<const std::vector<uint8_t>> MjpegChannel::wait_snapshot(
    std::chrono::milliseconds timeout) {
    std::unique_lock<std::mutex> lk(mu_);
    if (!open_.load(std::memory_order_acquire)) {
        return nullptr;
    }

    const auto now = std::chrono::steady_clock::now();
    const bool can_reuse =
        latest_jpeg_ && !latest_jpeg_->empty() && latest_frame_is_fresh_locked(now);
    if (can_reuse) {
        auto jpg = latest_jpeg_;
        clear_idle_frame_locked(false);
        return jpg;
    }

    clear_idle_frame_locked(false);

    std::shared_ptr<const std::vector<uint8_t>> jpg;
    {
        struct PendingGuard {
            std::atomic<int>& counter;
            explicit PendingGuard(std::atomic<int>& c) : counter(c) { counter.fetch_add(1); }
            ~PendingGuard() { counter.fetch_sub(1); }
        } pending_guard(pending_snapshots_);

        const uint64_t start_seq = jpeg_seq_;
        cv_.wait_for(lk, timeout, [&] {
            return !open_.load(std::memory_order_acquire) || has_frame_after_locked(start_seq);
        });
        if (open_.load(std::memory_order_acquire) && has_frame_after_locked(start_seq)) {
            jpg = latest_jpeg_;
        }
    }
    clear_idle_frame_locked(false);
    return jpg;
}

void MjpegChannel::reap_finished() {
    std::array<std::unique_ptr<Client>, kMaxMjpegClients> finished{};
    size_t finished_count = 0;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = clients_.begin();
        while (it != clients_.end() && finished_count < finished.size()) {
            if ((*it)->done.load(std::memory_order_acquire)) {
                finished[finished_count++] = std::move(*it);
                it = clients_.erase(it);
            } else {
                ++it;
            }
        }
        clear_idle_frame_locked(true);
    }
    for (size_t i = 0; i < finished_count; ++i) {
        if (finished[i] && finished[i]->worker.joinable()) {
            finished[i]->worker.join();
        }
    }
}

void MjpegChannel::close_all() {
    std::vector<std::unique_ptr<Client>> to_join;
    {
        std::lock_guard<std::mutex> lk(mu_);
        open_.store(false, std::memory_order_release);
        for (auto& c : clients_) {
            if (c && c->fd.valid()) {
                ::shutdown(c->fd.get(), SHUT_RDWR);
            }
        }
        to_join.swap(clients_);
        latest_jpeg_.reset();
        latest_jpeg_at_ = {};
        jpeg_seq_ = 0;
    }
    cv_.notify_all();

    for (auto& c : to_join) {
        if (c && c->worker.joinable()) {
            c->worker.join();
        }
    }
}

void MjpegChannel::client_loop(Client* client) {
    // Single-owner FD close: only shut down here; close() happens exclusively via ~ScopedFd()
    // after worker.join() in reap_finished() or close_all().
    struct ScopeExit {
        MjpegChannel* ch;
        Client* cli;
        ~ScopeExit() {
            if (cli->fd.valid()) {
                ::shutdown(cli->fd.get(), SHUT_RDWR);
            }
            ch->active_clients_.fetch_sub(1);
            {
                std::lock_guard<std::mutex> lk(ch->mu_);
                ch->clear_idle_frame_locked(false);
            }
            cli->done.store(true, std::memory_order_release);
        }
    } guard{this, client};

    try {
        std::string mjpeg_hdr;
        mjpeg_hdr.reserve(384);
        mjpeg_hdr += "HTTP/1.1 200 OK\r\n"
                     "Content-Type: multipart/x-mixed-replace; boundary=frame\r\n"
                     "Cache-Control: no-store, no-cache, must-revalidate, pre-check=0, post-check=0, max-age=0\r\n"
                     "Pragma: no-cache\r\n";
        mjpeg_hdr += kNoSniffHeader;
        mjpeg_hdr += kCorpSameSite;
        mjpeg_hdr += kVaryOriginHeader;
        append_loopback_cors_header(mjpeg_hdr, client->origin);
        mjpeg_hdr += "Connection: close\r\n\r\n";

        if (!send_all_cancellable(client->fd.get(), mjpeg_hdr, client->wake_fd, open_)) {
            return;
        }

        uint64_t last_seq = 0;
        while (open_.load(std::memory_order_acquire)) {
            std::shared_ptr<const std::vector<uint8_t>> jpg;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait_for(lk, kClientFrameWait, [&] {
                    return !open_.load(std::memory_order_acquire) || has_frame_after_locked(last_seq);
                });
                if (!open_.load(std::memory_order_acquire)) break;
                if (!has_frame_after_locked(last_seq)) {
                    lk.unlock();
                    if (peer_disconnected(client->fd.get())) break;
                    continue;
                }
                last_seq = jpeg_seq_;
                jpg = latest_jpeg_;
            }

            char part_hdr[128];
            const int hdr_len = std::snprintf(
                part_hdr, sizeof(part_hdr),
                "--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %zu\r\n\r\n",
                jpg->size());
            if (hdr_len <= 0 || static_cast<size_t>(hdr_len) >= sizeof(part_hdr)) {
                break;
            }

            static constexpr std::string_view kPartTrailer = "\r\n";
            const SendContext frame_ctx{client->wake_fd, open_,
                                        std::chrono::steady_clock::now() + kSocketSendTimeout};
            iovec iov[3]{
                {part_hdr, static_cast<size_t>(hdr_len)},
                {const_cast<uint8_t*>(jpg->data()), jpg->size()},
                {const_cast<char*>(kPartTrailer.data()), kPartTrailer.size()},
            };
            if (!send_iov_all_until(client->fd.get(), iov, 3, frame_ctx)) break;
        }
    } catch (const std::bad_alloc&) {
    }
}

} // namespace acam
