#include "server/stream_server.hpp"
#include "server/socket_io.hpp"
#include "server/web/camera_page.hpp"
#include "server/web/help_page.hpp"

#include <algorithm>
#include <arpa/inet.h>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <exception>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <new>
#include <optional>
#include <poll.h>
#include <string>
#include <string_view>
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <sys/uio.h>
#include <system_error>
#include <unistd.h>
#include <utility>

namespace acam {

namespace {

constexpr size_t kMaxHttpHeaderBytes = 8192;
constexpr size_t kHttpWorkerCount = 8;
constexpr size_t kMaxPendingHttpClients = 32;
constexpr int kListenBacklog = 32;
constexpr int kMinTcpPort = 1;
constexpr int kMaxTcpPort = 65535;

// accept_loop() timing: how often dead stream/SSE clients are collected (also the poll timeout,
// so maintenance runs on an idle server), and how long to back off after a failed poll/accept.
constexpr auto kMaintenanceInterval = std::chrono::milliseconds(150);
constexpr auto kAcceptErrorBackoff = std::chrono::milliseconds(20);
constexpr auto kFdExhaustionBackoff = std::chrono::milliseconds(50);

// Bounds applied to ServerConfig::snapshot_wait_ms.
constexpr int kMinSnapshotWaitMs = 50;
constexpr int kMaxSnapshotWaitMs = 60'000;

std::string errno_message(std::string_view what, int err_no) {
    return std::string(what) + " failed: " + std::generic_category().message(err_no);
}

std::string bind_error_message(const ServerConfig& cfg, int err_no) {
    return errno_message("bind(" + cfg.host + ":" + std::to_string(cfg.port) + ")", err_no);
}

bool is_ipv4_loopback(in_addr addr) {
    return (ntohl(addr.s_addr) & 0xFF000000u) == 0x7F000000u;
}

bool probe_ipv4_bindable(in_addr addr, const ServerConfig& cfg, std::string& err) {
    ScopedFd probe_sock(::socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0));
    if (!probe_sock.valid()) {
        err = errno_message("socket()", errno);
        return false;
    }
    sockaddr_in probe_addr{};
    probe_addr.sin_family = AF_INET;
    probe_addr.sin_addr = addr;
    probe_addr.sin_port = 0;
    if (::bind(probe_sock.get(), reinterpret_cast<sockaddr*>(&probe_addr), sizeof(probe_addr)) != 0) {
        err = bind_error_message(cfg, errno);
        return false;
    }
    return true;
}

bool is_ipv4_any(in_addr addr) {
    return addr.s_addr == htonl(INADDR_ANY);
}

// Two listeners on the same port collide when they bind the same address or either is 0.0.0.0.
bool ipv4_binds_overlap(in_addr a, in_addr b) {
    return a.s_addr == b.s_addr || is_ipv4_any(a) || is_ipv4_any(b);
}

// Fills `addr` from cfg.host / cfg.port (the port must already be range-checked). False when
// cfg.host is not a dotted-quad IPv4 address.
bool parse_listen_address(const ServerConfig& cfg, sockaddr_in& addr) {
    addr = {};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(cfg.port));
    return cfg.host.find('\0') == std::string::npos &&
           ::inet_pton(AF_INET, cfg.host.c_str(), &addr.sin_addr) == 1;
}

// Returns a non-blocking socket listening on `addr`, or an invalid ScopedFd with `err` set.
ScopedFd bind_listening_socket(const sockaddr_in& addr, const ServerConfig& cfg, std::string& err) {
    ScopedFd listen_sock(::socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0));
    if (!listen_sock.valid()) {
        err = errno_message("socket()", errno);
        return ScopedFd{};
    }

    // Best effort: without SO_REUSEADDR a quick restart may fail in bind(), which is reported below.
    const int reuse_addr = 1;
    (void)::setsockopt(listen_sock.get(), SOL_SOCKET, SO_REUSEADDR, &reuse_addr, sizeof(reuse_addr));

    if (::bind(listen_sock.get(), reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) != 0) {
        err = bind_error_message(cfg, errno);
        return ScopedFd{};
    }

    if (::listen(listen_sock.get(), kListenBacklog) != 0) {
        err = errno_message("listen()", errno);
        return ScopedFd{};
    }
    return listen_sock;
}

// accept4() failures that say nothing about the listener: the next poll() simply retries.
bool is_transient_accept_error(int err_no) {
    return err_no == EINTR || err_no == EAGAIN || err_no == EWOULDBLOCK || err_no == ECONNABORTED;
}

bool is_fd_exhaustion_error(int err_no) {
    return err_no == EMFILE || err_no == ENFILE;
}

bool is_head_request_prefix(std::string_view raw) {
    return raw.starts_with("HEAD ");
}

bool is_ascii_alnum(char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9');
}

constexpr std::string_view kDefaultInfoJson = R"({"ok":true,"styles":[]})";
constexpr std::string_view kInitialStateJson = "{}";
constexpr size_t kMaxControlNameLen = 64;
constexpr size_t kMaxControlNumberLen = 32;

// Style / background identifiers: [A-Za-z0-9_.-]{1,64}. Registry membership is checked by the caller.
bool is_valid_control_name(std::string_view v) {
    if (v.empty() || v.size() > kMaxControlNameLen) return false;
    for (const char c : v) {
        if (!is_ascii_alnum(c) && c != '_' && c != '.' && c != '-') return false;
    }
    return true;
}

bool parse_control_bool(std::string_view v, bool& out) {
    if (v == "1") {
        out = true;
        return true;
    }
    if (v == "0") {
        out = false;
        return true;
    }
    return false;
}

// Plain decimal only: [-]digits[.digits] or [-].digits. No exponent, hex, inf/nan, whitespace or '+'.
// The parsed value is clamped to 0..1.
bool parse_control_strength(std::string_view v, float& out) {
    if (v.empty() || v.size() > kMaxControlNumberLen) return false;
    size_t i = (v[0] == '-') ? 1 : 0;
    size_t digits = 0;
    size_t dots = 0;
    for (; i < v.size(); ++i) {
        const char c = v[i];
        if (c >= '0' && c <= '9') {
            ++digits;
        } else if (c == '.') {
            ++dots;
        } else {
            return false;
        }
    }
    if (digits == 0 || dots > 1) return false;

    float parsed = 0.0f;
    const char* const first = v.data();
    const char* const last = v.data() + v.size();
    const auto res = std::from_chars(first, last, parsed, std::chars_format::fixed);
    if (res.ec != std::errc{} || res.ptr != last) return false;
    if (!(parsed > 0.0f)) parsed = 0.0f; // also normalises -0.0
    if (parsed > 1.0f) parsed = 1.0f;
    out = parsed;
    return true;
}

bool is_hex_digit(char c) {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}

// "rgb" or "rrggbb".
bool is_hex_color_digits(std::string_view v) {
    return (v.size() == 3 || v.size() == 6) && std::all_of(v.begin(), v.end(), is_hex_digit);
}

// Backdrop value of POST /api/control, normalised into `out`:
//   rgb, rrggbb     bare hex digits -> "#rgb" / "#rrggbb". Checked before the names, so a
//                   backdrop name must never consist of 3 or 6 hex digits.
//   %23rgb, %23rrggbb  the same with a percent-encoded "#"
//   name            [A-Za-z0-9_-]{1,32}  (off, blur, a preset, a colour name, "image")
//   blur:<number>   plain decimal strength
// Nothing that could name a file gets through: no '/', no '.', no other escapes.
bool parse_control_backdrop(std::string_view v, std::string& out) {
    constexpr size_t kMaxBackdropNameLen = 32;
    constexpr std::string_view kEncodedHash = "%23";
    if (v.starts_with(kEncodedHash) || is_hex_color_digits(v)) {
        const std::string_view hex = v.starts_with(kEncodedHash) ? v.substr(kEncodedHash.size()) : v;
        if (!is_hex_color_digits(hex)) return false;
        out = "#" + std::string(hex);
        return true;
    }
    constexpr std::string_view kBlurPrefix = "blur:";
    if (v.starts_with(kBlurPrefix)) {
        float ignored = 0.0f;
        const std::string_view number = v.substr(kBlurPrefix.size());
        if (number.empty() || number[0] == '-' || !parse_control_strength(number, ignored)) return false;
        out = std::string(v);
        return true;
    }
    if (v.empty() || v.size() > kMaxBackdropNameLen) return false;
    for (const char c : v) {
        if (!is_ascii_alnum(c) && c != '_' && c != '-') return false;
    }
    out = std::string(v);
    return true;
}

// Per-parameter setters for parse_control_query(): each fails when the parameter was already
// seen in this query or its value is malformed, and leaves `field` untouched in that case.
bool set_control_name(std::optional<std::string>& field, std::string_view value) {
    if (field || !is_valid_control_name(value)) return false;
    field = std::string(value);
    return true;
}

bool set_control_backdrop(std::optional<std::string>& field, std::string_view value) {
    std::string name;
    if (field || !parse_control_backdrop(value, name)) return false;
    field = std::move(name);
    return true;
}

bool set_control_strength(std::optional<float>& field, std::string_view value) {
    float f = 0.0f;
    if (field || !parse_control_strength(value, f)) return false;
    field = f;
    return true;
}

bool set_control_bool(std::optional<bool>& field, std::string_view value) {
    bool b = false;
    if (field || !parse_control_bool(value, b)) return false;
    field = b;
    return true;
}

bool set_control_param(ControlRequest& req, std::string_view key, std::string_view value) {
    if (key == "style") return set_control_name(req.style, value);
    if (key == "background") return set_control_name(req.background, value);
    if (key == "region") return set_control_name(req.region, value);
    if (key == "backdrop") return set_control_backdrop(req.backdrop, value);
    if (key == "beauty") return set_control_strength(req.beauty, value);
    if (key == "beauty_detail") return set_control_strength(req.beauty_detail, value);
    if (key == "stylize") return set_control_bool(req.stylize, value);
    if (key == "mirror") return set_control_bool(req.mirror, value);
    if (key == "strength") return set_control_strength(req.strength, value);
    return false; // unknown parameter
}

// Field-wise latest-wins merge: fields absent from `from` keep their value in `into`.
void merge_control_request(ControlRequest& into, ControlRequest&& from) {
    if (from.style) into.style = std::move(from.style);
    if (from.stylize) into.stylize = from.stylize;
    if (from.strength) into.strength = from.strength;
    if (from.mirror) into.mirror = from.mirror;
    if (from.background) into.background = std::move(from.background);
    if (from.region) into.region = std::move(from.region);
    if (from.backdrop) into.backdrop = std::move(from.backdrop);
    if (from.beauty) into.beauty = from.beauty;
    if (from.beauty_detail) into.beauty_detail = from.beauty_detail;
}

} // namespace

bool parse_control_query(std::string_view query, ControlRequest& out) {
    ControlRequest parsed;
    size_t pos = 0;
    while (pos < query.size()) {
        const size_t amp = query.find('&', pos);
        const std::string_view pair =
            (amp == std::string_view::npos) ? query.substr(pos) : query.substr(pos, amp - pos);
        pos = (amp == std::string_view::npos) ? query.size() : amp + 1;
        if (pair.empty()) continue;

        const size_t eq = pair.find('=');
        const std::string_view key = (eq == std::string_view::npos) ? pair : pair.substr(0, eq);
        const std::string_view value = (eq == std::string_view::npos) ? std::string_view{} : pair.substr(eq + 1);

        if (!set_control_param(parsed, key, value)) return false;
    }
    if (!parsed.any()) return false;
    out = std::move(parsed);
    return true;
}

// --- StreamServer ---

StreamServer::~StreamServer() {
    stop();
}

bool StreamServer::open_listen_socket(const ServerConfig& cfg, ScopedFd& out_sock, std::string& err) {
    out_sock.reset();
    if (cfg.port < kMinTcpPort || cfg.port > kMaxTcpPort) {
        err = "Invalid port (expected 1..65535): " + std::to_string(cfg.port);
        return false;
    }

    sockaddr_in addr{};
    if (!parse_listen_address(cfg, addr)) {
        err = "Invalid bind IPv4 address: " + cfg.host;
        return false;
    }

    const bool was_running = (listen_fd_ >= 0 || running_.load(std::memory_order_acquire));
    in_addr running_addr{};
    const bool has_running_addr =
        was_running && (::inet_pton(AF_INET, cfg_.host.c_str(), &running_addr) == 1);
    const bool overlapping_running_endpoint =
        has_running_addr && cfg.port == cfg_.port &&
        ipv4_binds_overlap(addr.sin_addr, running_addr);
    if (overlapping_running_endpoint) {
        // Probe unassignable non-loopback targets before tearing down a live 0.0.0.0 listener.
        if (is_ipv4_any(running_addr) &&
            !is_ipv4_any(addr.sin_addr) &&
            !is_ipv4_loopback(addr.sin_addr) &&
            !probe_ipv4_bindable(addr.sin_addr, cfg, err)) {
            return false;
        }
        // The old listener would make bind() fail with EADDRINUSE, so it has to go first.
        stop();
    }

    ScopedFd listen_sock = bind_listening_socket(addr, cfg, err);
    if (!listen_sock.valid()) {
        return false;
    }

    // A non-overlapping old listener is kept alive until the new one is known to work.
    if (!overlapping_running_endpoint) {
        stop();
    }

    out_sock = std::move(listen_sock);
    return true;
}

bool StreamServer::start(const ServerConfig& cfg, std::string& err) {
    // Every cancellable wait (accept poll, request reads, sends, MJPEG workers) relies on the
    // wake eventfd for prompt shutdown, so refuse to start without it. Created before the listen
    // socket so a failure here leaves an already-running server untouched.
    ScopedFd wake_sock(::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC));
    if (!wake_sock.valid()) {
        err = errno_message("eventfd()", errno);
        return false;
    }

    ScopedFd listen_sock;
    if (!open_listen_socket(cfg, listen_sock, err)) {
        return false;
    }

    cfg_ = cfg;
    {
        std::lock_guard<std::mutex> lk(control_mu_);
        pending_control_ = ControlRequest{};
        control_pending_ = false;
    }
    state_sse_.reset(std::string(kInitialStateJson));

    mjpeg_.reset();

    listen_fd_ = listen_sock.release();
    wake_fd_ = wake_sock.release();

    {
        std::lock_guard<std::mutex> lk(http_queue_mu_);
        http_stopping_ = false;
    }
    running_.store(true, std::memory_order_release);

    try {
        http_workers_.reserve(kHttpWorkerCount);
        for (size_t i = 0; i < kHttpWorkerCount; ++i) {
            http_workers_.emplace_back(&StreamServer::http_worker_loop, this);
        }
        accept_thread_ = std::thread(&StreamServer::accept_loop, this);
    } catch (const std::exception& e) {
        stop();
        try {
            err = std::string("Failed to start server threads: ") + e.what();
        } catch (const std::bad_alloc&) {
            err.clear();
        }
        return false;
    }

    return true;
}

void StreamServer::stop() {
    // 1. Signal shutdown, close the SSE channel immediately so in-flight workers
    // cannot attach new SSE clients, and wake HTTP queue workers.
    running_.store(false, std::memory_order_release);

    {
        std::lock_guard<std::mutex> lk(http_queue_mu_);
        http_stopping_ = true;
    }
    http_queue_cv_.notify_all();

    state_sse_.close_all();

    // 2. Wake accept_thread_, HTTP workers, and MJPEG workers waiting in poll() BEFORE closing FDs.
    if (wake_fd_ >= 0) {
        const uint64_t one = 1;
        const ssize_t wr = ::write(wake_fd_, &one, sizeof(one));
        (void)wr;
    }
    if (listen_fd_ >= 0) {
        ::shutdown(listen_fd_, SHUT_RDWR);
    }

    // 3. Close MJPEG channel (unblocks snapshot waiters, rejects new streams, and joins + closes
    // all MJPEG workers while wake_fd_ is still open).
    mjpeg_.close_all();

    // 4. Join accept_thread_ and short-request HTTP workers before closing listen_fd_ and wake_fd_.
    if (accept_thread_.joinable()) {
        accept_thread_.join();
    }
    for (auto& w : http_workers_) {
        if (w.joinable()) {
            w.join();
        }
    }
    http_workers_.clear();

    {
        std::lock_guard<std::mutex> lk(http_queue_mu_);
        http_client_queue_.clear();
    }

    if (listen_fd_ >= 0) {
        ::close(listen_fd_);
        listen_fd_ = -1;
    }

    // 5. Close wake_fd_ only after every thread polling it has been joined.
    if (wake_fd_ >= 0) {
        ::close(wake_fd_);
        wake_fd_ = -1;
    }
}

bool StreamServer::wants_video_frame() const {
    return running_.load(std::memory_order_acquire) && mjpeg_.wants_frame();
}

void StreamServer::publish_video(std::vector<uint8_t> jpeg) {
    if (!running_.load(std::memory_order_acquire) || jpeg.empty()) {
        return;
    }
    mjpeg_.publish(std::move(jpeg));
}

void StreamServer::set_info_json(std::string json) {
    std::lock_guard<std::mutex> lk(info_mu_);
    info_json_ = std::move(json);
}

void StreamServer::publish_state(std::string json) {
    if (!running_.load(std::memory_order_acquire) || json.empty()) {
        return;
    }
    // An SSE event is terminated by a blank line; raw line breaks are only ever insignificant
    // whitespace in JSON, so flatten them rather than let a pretty-printed payload split the event.
    for (char& c : json) {
        if (c == '\n' || c == '\r') c = ' ';
    }
    state_sse_.publish(std::move(json));
}

bool StreamServer::take_control(ControlRequest& out) {
    std::lock_guard<std::mutex> lk(control_mu_);
    if (!control_pending_) {
        return false;
    }
    out = std::move(pending_control_);
    pending_control_ = ControlRequest{};
    control_pending_ = false;
    return true;
}

std::string StreamServer::base_url() const {
    return "http://" + cfg_.host + ":" + std::to_string(cfg_.port) + "/";
}

std::string StreamServer::status_json() const {
    std::lock_guard<std::mutex> lk(info_mu_);
    return info_json_.empty() ? std::string(kDefaultInfoJson) : info_json_;
}

// Out-of-memory in one collector must not skip the other or end the accept thread.
void StreamServer::run_maintenance() {
    try {
        mjpeg_.reap_finished();
    } catch (const std::bad_alloc&) {
    }
    try {
        state_sse_.prune_disconnected();
    } catch (const std::bad_alloc&) {
    }
}

// Hands an accepted connection to the worker pool. When the queue is full, the server is
// stopping or the push runs out of memory, the connection is dropped (closed) instead.
void StreamServer::enqueue_http_client(ScopedFd client_fd) {
    bool queued = false;
    try {
        std::lock_guard<std::mutex> lk(http_queue_mu_);
        if (!http_stopping_ && http_client_queue_.size() < kMaxPendingHttpClients) {
            http_client_queue_.push_back(std::move(client_fd));
            queued = true;
        }
    } catch (const std::bad_alloc&) {
    }
    if (queued) {
        http_queue_cv_.notify_one();
    }
}

void StreamServer::accept_loop() {
    auto last_maintenance = std::chrono::steady_clock::now();
    bool poll_wake_fd = (wake_fd_ >= 0);

    while (running_.load(std::memory_order_acquire)) {
        const auto now = std::chrono::steady_clock::now();
        if (now - last_maintenance >= kMaintenanceInterval) {
            run_maintenance();
            last_maintenance = now;
        }

        pollfd pfds[2]{};
        pfds[0].fd = listen_fd_;
        pfds[0].events = POLLIN;
        nfds_t nfds = 1;
        if (poll_wake_fd && wake_fd_ >= 0) {
            pfds[1].fd = wake_fd_;
            pfds[1].events = POLLIN;
            nfds = 2;
        }

        const int pr = ::poll(pfds, nfds, static_cast<int>(kMaintenanceInterval.count()));
        if (pr < 0) {
            if (errno == EINTR) continue;
            if (!running_.load(std::memory_order_acquire)) break;
            std::this_thread::sleep_for(kAcceptErrorBackoff);
            continue;
        }
        if (pr == 0) {
            continue;
        }
        if (nfds == 2 && (pfds[1].revents & (POLLIN | POLLERR | POLLHUP | POLLNVAL))) {
            if (!running_.load(std::memory_order_acquire)) break;
            if (pfds[1].revents & (POLLERR | POLLHUP | POLLNVAL)) {
                poll_wake_fd = false;
            }
        }
        if (pfds[0].revents & (POLLERR | POLLHUP | POLLNVAL)) {
            if (!running_.load(std::memory_order_acquire)) break;
            std::this_thread::sleep_for(kAcceptErrorBackoff);
            continue;
        }
        if (!(pfds[0].revents & POLLIN)) {
            continue;
        }

        // The peer address is not needed: access control works on the Host / Origin headers.
        const int cfd = ::accept4(listen_fd_, nullptr, nullptr, SOCK_CLOEXEC);
        if (cfd < 0) {
            const int accept_errno = errno;
            if (is_transient_accept_error(accept_errno)) {
                continue;
            }
            if (is_fd_exhaustion_error(accept_errno)) {
                // Collect dead stream/SSE clients right away to get descriptors back.
                run_maintenance();
                std::this_thread::sleep_for(kFdExhaustionBackoff);
            } else {
                if (!running_.load(std::memory_order_acquire)) break;
                std::this_thread::sleep_for(kAcceptErrorBackoff);
            }
            continue;
        }
        enqueue_http_client(ScopedFd(cfd));
    }
}

void StreamServer::http_worker_loop() {
    while (true) {
        ScopedFd client_fd;
        {
            std::unique_lock<std::mutex> lk(http_queue_mu_);
            http_queue_cv_.wait(lk, [&] {
                return http_stopping_ || !http_client_queue_.empty();
            });
            if (http_stopping_) {
                break;
            }
            client_fd = std::move(http_client_queue_.front());
            http_client_queue_.pop_front();
        }

        // Best effort: a response still goes out without TCP_NODELAY, only later.
        const int nodelay = 1;
        (void)::setsockopt(client_fd.get(), IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));

        try {
            handle_client(std::move(client_fd));
        } catch (const std::bad_alloc&) {
        }
    }
}

StreamServer::HttpReadStatus StreamServer::read_http_request(int client_fd, std::string& out) const {
    out.clear();
    out.reserve(1024);

    constexpr auto kFirstByteTimeout = std::chrono::milliseconds(500);
    constexpr auto kTotalTimeout = std::chrono::milliseconds(2000);
    const auto start = std::chrono::steady_clock::now();
    const auto first_byte_deadline = start + kFirstByteTimeout;
    const auto total_deadline = start + kTotalTimeout;

    char chunk[1024];
    while (running_.load(std::memory_order_acquire)) {
        const auto active_deadline = out.empty() ? first_byte_deadline : total_deadline;
        const SendContext read_ctx{wake_fd_, running_, active_deadline};
        const PollWaitStatus wait_status = wait_fd_until(client_fd, POLLIN, read_ctx);
        if (wait_status == PollWaitStatus::Retry) {
            continue;
        }
        if (wait_status != PollWaitStatus::Ready) {
            return HttpReadStatus::ClosedOrTimeout;
        }

        const size_t space = kMaxHttpHeaderBytes - out.size();
        const size_t to_read = std::min(space, sizeof(chunk));
        ssize_t n = 0;
        do {
            n = ::recv(client_fd, chunk, to_read, MSG_DONTWAIT);
        } while (n < 0 && errno == EINTR);

        if (n < 0) {
            if (errno == EAGAIN || errno == EWOULDBLOCK) continue;
            return HttpReadStatus::ClosedOrTimeout;
        }
        if (n == 0) {
            return out.empty() ? HttpReadStatus::ClosedOrTimeout : HttpReadStatus::Malformed;
        }

        const size_t prev_len = out.size();
        out.append(chunk, static_cast<size_t>(n));
        const size_t search_from = (prev_len >= 3) ? (prev_len - 3) : 0;
        if (out.find("\r\n\r\n", search_from) != std::string::npos) {
            return HttpReadStatus::Ok;
        }
        if (out.size() >= kMaxHttpHeaderBytes) {
            return HttpReadStatus::HeadersTooLarge;
        }
    }
    return HttpReadStatus::ClosedOrTimeout;
}

void StreamServer::send_http_response(int fd, const HttpResponseSpec& resp) const {
    std::string hdr;
    hdr.reserve(320);
    hdr += "HTTP/1.1 ";
    hdr += resp.status;
    if (!resp.no_content) {
        // RFC 9110: a 204 response carries neither content nor a Content-Length field.
        hdr += "\r\nContent-Type: ";
        hdr += resp.content_type;
        hdr += "\r\nContent-Length: ";
        hdr += std::to_string(resp.body.size());
    }
    hdr += "\r\nCache-Control: no-store, no-cache\r\n";
    hdr += kNoSniffHeader;
    hdr += kVaryOriginHeader;
    append_loopback_cors_header(hdr, resp.origin);
    hdr += resp.extra_headers;
    hdr += "Connection: close\r\n\r\n";

    const bool omit_body = resp.head_only || resp.no_content;
    const SendContext ctx{wake_fd_, running_, std::chrono::steady_clock::now() + kSocketSendTimeout};
    iovec iov[2]{
        {const_cast<char*>(hdr.data()), hdr.size()},
        {const_cast<char*>(resp.body.data()), (omit_body ? 0 : resp.body.size())},
    };
    const size_t iov_count = (!omit_body && !resp.body.empty()) ? 2 : 1;
    if (send_iov_all_until(fd, iov, iov_count, ctx)) {
        graceful_close_http_socket(fd, running_);
    }
}

void StreamServer::send_options_response(int fd, std::string_view origin) const {
    std::string hdr;
    hdr.reserve(256);
    hdr += "HTTP/1.1 204 No Content\r\n"
           "Allow: GET, POST, OPTIONS\r\n"
           "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
           "Cache-Control: no-store, no-cache\r\n";
    hdr += kNoSniffHeader;
    hdr += kVaryOriginHeader;
    append_loopback_cors_header(hdr, origin);
    hdr += "Connection: close\r\n\r\n";
    if (send_all_cancellable(fd, hdr, wake_fd_, running_)) {
        graceful_close_http_socket(fd, running_);
    }
}

void StreamServer::send_method_not_allowed(int fd, std::string_view allow_header,
                                        std::string_view origin, bool head_only,
                                        std::string_view extra_headers) const {
    std::string extra = "Allow: ";
    extra += allow_header;
    extra += "\r\n";
    extra += extra_headers;
    send_http_response(fd, {.status = "405 Method Not Allowed",
                            .content_type = "text/plain",
                            .body = "Method Not Allowed",
                            .origin = origin,
                            .extra_headers = extra,
                            .head_only = head_only});
}

void StreamServer::send_bad_request(int fd, bool head_only) const {
    send_http_response(fd, {.status = "400 Bad Request",
                            .content_type = "text/plain",
                            .body = "Bad Request",
                            .head_only = head_only});
}

void StreamServer::send_cross_origin_forbidden(int fd,
                                            std::string_view extra_headers,
                                            bool head_only) const {
    send_http_response(fd, {.status = "403 Forbidden",
                            .content_type = "application/json",
                            .body = R"({"ok":false,"error":"cross_origin_forbidden"})",
                            .origin = {},
                            .extra_headers = extra_headers,
                            .head_only = head_only});
}

// The camera page: /, /camera, /camera.html and /camera/<style> for every configured style.
// All of them serve the same document; the page reads its settings from its own address.
bool StreamServer::is_camera_page_target(std::string_view target) const {
    if (target == "/" || target == "/camera" || target == "/camera.html") {
        return true;
    }
    constexpr std::string_view kStylePrefix = "/camera/";
    if (!target.starts_with(kStylePrefix)) {
        return false;
    }
    const std::string_view style = target.substr(kStylePrefix.size());
    return std::find(cfg_.camera_styles.begin(), cfg_.camera_styles.end(), style) != cfg_.camera_styles.end();
}

StreamServer::RouteOutcome StreamServer::handle_page_route(int fd, const HttpRequestContext& req) const {
    const bool is_help = (req.line.target == "/help");
    if (!is_help && !is_camera_page_target(req.line.target)) {
        return RouteOutcome::NotMatched;
    }
    if (!req.is_get && !req.is_head) {
        send_method_not_allowed(fd, "GET, HEAD", req.cors_origin, req.is_head);
        return RouteOutcome::Responded;
    }
    send_http_response(fd, {.status = "200 OK",
                            .content_type = "text/html; charset=utf-8",
                            .body = is_help ? kHelpPageHtml : kCameraPageHtml,
                            .origin = req.cors_origin,
                            .extra_headers = kPageSecurityHeaders,
                            .head_only = req.is_head});
    return RouteOutcome::Responded;
}

StreamServer::RouteOutcome StreamServer::handle_video_route(int fd, const HttpRequestContext& req) {
    const std::string_view target = req.line.target;
    if (target != "/video" && target != "/stream" && target != "/camera.mjpg") {
        return RouteOutcome::NotMatched;
    }
    if (!req.is_get) {
        send_method_not_allowed(fd, "GET", req.cors_origin, req.is_head, kCorpSameSite);
        return RouteOutcome::Responded;
    }
    if (!req.origin_allowed) {
        send_cross_origin_forbidden(fd, kCorpSameSite, false);
        return RouteOutcome::Responded;
    }

    const auto attach = mjpeg_.attach_stream(fd, req.cors_origin, wake_fd_);
    if (attach == MjpegChannel::AttachResult::Attached) {
        return RouteOutcome::OwnershipTransferred;
    }
    if (attach == MjpegChannel::AttachResult::Closed) {
        return RouteOutcome::Responded;
    }
    send_http_response(fd, {.status = "503 Service Unavailable",
                            .content_type = "text/plain",
                            .body = (attach == MjpegChannel::AttachResult::TooManyClients)
                                        ? "Too many video clients"
                                        : "Unable to start video stream",
                            .origin = req.cors_origin,
                            .extra_headers = kCorpSameSite});
    return RouteOutcome::Responded;
}

StreamServer::RouteOutcome StreamServer::handle_snapshot_route(int fd, const HttpRequestContext& req) {
    if (req.line.target != "/snapshot.jpg") {
        return RouteOutcome::NotMatched;
    }
    if (!req.is_get && !req.is_head) {
        send_method_not_allowed(fd, "GET, HEAD", req.cors_origin, req.is_head, kCorpSameSite);
        return RouteOutcome::Responded;
    }
    if (!req.origin_allowed) {
        send_cross_origin_forbidden(fd, kCorpSameSite, req.is_head);
        return RouteOutcome::Responded;
    }

    const auto jpg = mjpeg_.wait_snapshot(std::chrono::milliseconds(
        std::clamp(cfg_.snapshot_wait_ms, kMinSnapshotWaitMs, kMaxSnapshotWaitMs)));
    if (!running_.load(std::memory_order_acquire)) {
        return RouteOutcome::Responded;
    }

    if (jpg && !jpg->empty()) {
        const std::string_view jpg_view(reinterpret_cast<const char*>(jpg->data()), jpg->size());
        send_http_response(fd, {.status = "200 OK",
                                .content_type = "image/jpeg",
                                .body = jpg_view,
                                .origin = req.cors_origin,
                                .extra_headers = kCorpSameSite,
                                .head_only = req.is_head});
    } else {
        send_http_response(fd, {.status = "503 Service Unavailable",
                                .content_type = "text/plain",
                                .body = "No video frame available yet",
                                .origin = req.cors_origin,
                                .extra_headers = kCorpSameSite,
                                .head_only = req.is_head});
    }
    return RouteOutcome::Responded;
}

StreamServer::RouteOutcome StreamServer::handle_sse_route(int fd, const HttpRequestContext& req,
                                                    SseChannel& channel) {
    if (!req.is_get) {
        send_method_not_allowed(fd, "GET", req.cors_origin, req.is_head, kCorpSameSite);
        return RouteOutcome::Responded;
    }
    if (!req.origin_allowed) {
        send_cross_origin_forbidden(fd, kCorpSameSite, false);
        return RouteOutcome::Responded;
    }
    return channel.attach(fd, req.cors_origin, wake_fd_, running_)
               ? RouteOutcome::OwnershipTransferred
               : RouteOutcome::Responded;
}

StreamServer::RouteOutcome StreamServer::handle_state_route(int fd, const HttpRequestContext& req) const {
    if (!req.is_get && !req.is_head) {
        send_method_not_allowed(fd, "GET, HEAD", req.cors_origin, req.is_head, kCorpSameSite);
        return RouteOutcome::Responded;
    }
    if (!req.origin_allowed) {
        send_cross_origin_forbidden(fd, kCorpSameSite, req.is_head);
        return RouteOutcome::Responded;
    }
    const std::string body = state_sse_.snapshot();
    send_http_response(fd, {.status = "200 OK",
                            .content_type = "application/json",
                            .body = body,
                            .origin = req.cors_origin,
                            .extra_headers = kCorpSameSite,
                            .head_only = req.is_head});
    return RouteOutcome::Responded;
}

StreamServer::RouteOutcome StreamServer::handle_api_route(int fd, const HttpRequestContext& req) {
    const std::string_view target = req.line.target;

    if (target == "/health" || target == "/api/status") {
        if (!req.is_get && !req.is_head) {
            send_method_not_allowed(fd, "GET, HEAD", req.cors_origin, req.is_head);
            return RouteOutcome::Responded;
        }
        const std::string body = status_json();
        send_http_response(fd, {.status = "200 OK",
                                .content_type = "application/json",
                                .body = body,
                                .origin = req.cors_origin,
                                .head_only = req.is_head});
        return RouteOutcome::Responded;
    }

    if (target == "/api/state") {
        return handle_state_route(fd, req);
    }
    if (target == "/api/events") {
        return handle_sse_route(fd, req, state_sse_);
    }

    return handle_control_api_route(fd, req);
}

StreamServer::RouteOutcome StreamServer::handle_control_api_route(int fd, const HttpRequestContext& req) {
    if (req.line.target != "/api/control") {
        return RouteOutcome::NotMatched;
    }
    if (!req.is_post) {
        send_method_not_allowed(fd, "POST", req.cors_origin, req.is_head, kCorpSameSite);
        return RouteOutcome::Responded;
    }
    if (!req.origin_allowed) {
        send_cross_origin_forbidden(fd, kCorpSameSite, false);
        return RouteOutcome::Responded;
    }

    ControlRequest parsed;
    if (!parse_control_query(req.line.query, parsed)) {
        send_http_response(fd, {.status = "400 Bad Request",
                                .content_type = "application/json",
                                .body = R"({"ok":false,"error":"invalid_control_params"})",
                                .origin = req.cors_origin,
                                .extra_headers = kCorpSameSite});
        return RouteOutcome::Responded;
    }

    {
        // Merged rather than replaced so a burst of key presses between two pipeline polls
        // never loses an unrelated setting.
        std::lock_guard<std::mutex> lk(control_mu_);
        merge_control_request(pending_control_, std::move(parsed));
        control_pending_ = true;
    }

    send_http_response(fd, {.status = "204 No Content",
                            .origin = req.cors_origin,
                            .extra_headers = kCorpSameSite,
                            .no_content = true});
    return RouteOutcome::Responded;
}

void StreamServer::handle_client(ScopedFd fd) {
    std::string raw_req;
    const HttpReadStatus read_status = read_http_request(fd.get(), raw_req);
    if (read_status == HttpReadStatus::ClosedOrTimeout) {
        return;
    }
    if (read_status == HttpReadStatus::HeadersTooLarge) {
        send_http_response(fd.get(), {.status = "431 Request Header Fields Too Large",
                                      .content_type = "text/plain",
                                      .body = "Request Header Fields Too Large",
                                      .head_only = is_head_request_prefix(raw_req)});
        return;
    }
    if (read_status == HttpReadStatus::Malformed) {
        send_bad_request(fd.get(), is_head_request_prefix(raw_req));
        return;
    }

    const size_t hdr_end = raw_req.find("\r\n\r\n");
    if (hdr_end == std::string::npos) {
        send_bad_request(fd.get(), is_head_request_prefix(raw_req));
        return;
    }
    const std::string_view header_block(raw_req.data(), hdr_end + 2);

    HttpRequestContext req{};
    if (!parse_http_request_line(header_block, req.line) ||
        !validate_http_header_block(header_block)) {
        send_bad_request(fd.get(), is_head_request_prefix(raw_req));
        return;
    }

    const HostHeader host = extract_host_header(header_block);
    const OriginHeader origin = extract_origin_header(header_block);
    const std::string_view sec_fetch_site = extract_sec_fetch_site(header_block);
    req.is_get = (req.line.method == "GET");
    req.is_head = (req.line.method == "HEAD");
    req.is_post = (req.line.method == "POST");

    if (host.duplicate || (!host.present && req.line.version == "HTTP/1.1")) {
        send_bad_request(fd.get(), req.is_head);
        return;
    }
    if (host.present && !is_allowed_host(host.value, cfg_.host, cfg_.port)) {
        send_http_response(fd.get(), {.status = "403 Forbidden",
                                      .content_type = "text/plain",
                                      .body = "Forbidden",
                                      .origin = {},
                                      .head_only = req.is_head});
        return;
    }

    req.origin_allowed = is_allowed_origin_for_request(origin, sec_fetch_site, host.value, cfg_);
    req.cors_origin = req.origin_allowed ? origin.value : std::string_view{};

    if (req.line.method == "OPTIONS") {
        send_options_response(fd.get(), req.cors_origin);
        return;
    }

    auto dispatch = [&](RouteOutcome outcome) -> bool {
        if (outcome == RouteOutcome::OwnershipTransferred) {
            fd.release();
            return true;
        }
        return outcome == RouteOutcome::Responded;
    };

    if (dispatch(handle_page_route(fd.get(), req))) return;
    if (dispatch(handle_video_route(fd.get(), req))) return;
    if (dispatch(handle_snapshot_route(fd.get(), req))) return;
    if (dispatch(handle_api_route(fd.get(), req))) return;

    send_http_response(fd.get(), {.status = "404 Not Found",
                                  .content_type = "text/plain",
                                  .body = "Not Found",
                                  .origin = req.cors_origin,
                                  .head_only = req.is_head});
}

} // namespace acam
