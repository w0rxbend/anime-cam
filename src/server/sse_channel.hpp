#pragma once

#include "server/socket_io.hpp"

#include <atomic>
#include <cstddef>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace acam {

// Thread-safe Server-Sent Events broadcast channel with bounded client slots,
// non-blocking delivery, backpressure eviction, and RAII FD cleanup.
class SseChannel {
public:
    SseChannel();
    ~SseChannel() { close_all(); }

    SseChannel(const SseChannel&) = delete;
    SseChannel& operator=(const SseChannel&) = delete;

    void reset(std::string initial_json);
    std::string snapshot() const;
    void publish(std::string json);
    [[nodiscard]] bool attach(int client_fd, std::string_view origin, int wake_fd,
                const std::atomic<bool>& running);
    void prune_disconnected();
    void close_all();
    size_t client_count() const;

private:
    struct Client {
        ScopedFd fd;
        std::string pending;
        size_t pending_offset = 0;
        int stall_count = 0;
        bool dirty = false;
    };

    static void close_client(Client& c) noexcept;
    static bool flush_pending_locked(int fd, Client& c);
    static bool send_frame_locked(int fd, Client& c, const std::string& sse_msg);
    void prune_disconnected_locked();
    // Closes and removes every client for which keep(client) returns false.
    template <typename Keep>
    void retain_clients_locked(Keep&& keep);

    // mu_ guards every member below. It is held across the non-blocking send()s to clients
    // (never across a blocking one), so publish() cannot stall on a slow reader.
    mutable std::mutex mu_;
    std::string latest_json_;
    std::vector<Client> clients_;
    bool closed_ = false;
};

} // namespace acam
