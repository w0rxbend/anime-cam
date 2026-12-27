#pragma once

#include "server/http_protocol.hpp"
#include "server/mjpeg_channel.hpp"
#include "server/socket_io.hpp"
#include "server/sse_channel.hpp"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace acam {

struct ServerConfig {
    std::string host = "127.0.0.1";
    int port = 8788;
    // How long GET /snapshot.jpg waits for a fresh frame before answering 503
    // (clamped to 50..60000). It has to cover one whole frame of the producer:
    // without a viewer the frame is only started by the request itself.
    int snapshot_wait_ms = 500;
    // Style names with a page of their own at GET /camera/<name> (exact, case-sensitive
    // match; anything else under /camera/ is a 404). The server knows no style registry:
    // the caller lists the names, each [A-Za-z0-9_.-]{1,64}.
    std::vector<std::string> camera_styles;
};

// Live control request collected from POST /api/control. Each field is set only when the
// corresponding query parameter was present (and valid) in at least one request since the
// last take_control() call; later requests override earlier ones field by field.
struct ControlRequest {
    std::optional<std::string> style;      // [A-Za-z0-9_.-]{1,64}; not validated against a registry here
    std::optional<bool> stylize;
    std::optional<float> strength;         // clamped to 0..1
    std::optional<bool> mirror;
    std::optional<std::string> background; // [A-Za-z0-9_.-]{1,64}; not validated against a registry here
    std::optional<std::string> region;     // [A-Za-z0-9_.-]{1,64}; not validated against a registry here
    // Virtual background: a name [A-Za-z0-9_-]{1,32} (registry membership is the
    // caller's business), "blur:<decimal>" or "#rgb" / "#rrggbb" (sent as bare hex
    // digits, backdrop=ff8800, or as %23ff8800).
    // Never a file path: '/', '.' outside the blur number and '%' are rejected.
    std::optional<std::string> backdrop;
    std::optional<float> beauty;           // clamped to 0..1
    std::optional<float> beauty_detail;    // clamped to 0..1

    [[nodiscard]] bool any() const {
        return style.has_value() || stylize.has_value() || strength.has_value() ||
               mirror.has_value() || background.has_value() || region.has_value() ||
               backdrop.has_value() || beauty.has_value() || beauty_detail.has_value();
    }
};

// Strict POST /api/control query parser. Returns false (leaving `out` untouched) when any
// recognised parameter is malformed, an unknown parameter is present, a parameter is
// repeated, or no recognised parameter is present at all.
[[nodiscard]] bool parse_control_query(std::string_view query, ControlRequest& out);

inline bool is_allowed_origin_for_request(const OriginHeader& origin, std::string_view sec_fetch_site,
                                          std::string_view host_header, const ServerConfig& cfg) {
    return is_allowed_origin_for_request(origin, sec_fetch_site, host_header, cfg.host, cfg.port);
}

class StreamServer {
public:
    StreamServer() = default;
    ~StreamServer();

    StreamServer(const StreamServer&) = delete;
    StreamServer& operator=(const StreamServer&) = delete;

    [[nodiscard]] bool start(const ServerConfig& cfg, std::string& err);
    void stop();

    void publish_video(std::vector<uint8_t> jpeg);

    // True when at least one /video client or /snapshot.jpg caller needs a frame.
    [[nodiscard]] bool wants_video_frame() const;

    // Static-ish info JSON served verbatim at GET /health and GET /api/status. An empty string
    // restores the built-in default ({"ok":true,"styles":[]}). Survives start()/stop().
    void set_info_json(std::string json);

    // Latest telemetry JSON: stored for GET /api/state and broadcast on SSE GET /api/events.
    // Must be a single-line JSON document (no raw CR/LF). Ignored while the server is stopped.
    void publish_state(std::string json);

    // Returns true and moves out the merged pending control requests if any arrived since the
    // last call; returns false (leaving `out` untouched) otherwise.
    [[nodiscard]] bool take_control(ControlRequest& out);

    int video_client_count() const { return mjpeg_.client_count(); }
    size_t sse_client_count() const { return state_sse_.client_count(); }
    std::string base_url() const;

private:
    enum class HttpReadStatus {
        Ok,
        ClosedOrTimeout,
        Malformed,
        HeadersTooLarge,
    };

    struct HttpResponseSpec {
        const char* status = "200 OK";
        const char* content_type = "text/plain";
        std::string_view body{};
        std::string_view origin{};
        std::string_view extra_headers{};
        bool head_only = false;
        bool no_content = false;
    };

    struct HttpRequestContext {
        HttpRequestLine line{};
        std::string_view cors_origin{};
        bool origin_allowed = false;
        bool is_get = false;
        bool is_head = false;
        bool is_post = false;
    };

    enum class RouteOutcome {
        NotMatched,
        Responded,
        OwnershipTransferred,
    };

    bool open_listen_socket(const ServerConfig& cfg, ScopedFd& out_sock, std::string& err);
    void accept_loop();
    void run_maintenance();
    void enqueue_http_client(ScopedFd client_fd);
    void http_worker_loop();
    HttpReadStatus read_http_request(int client_fd, std::string& out) const;
    void handle_client(ScopedFd fd);
    void send_http_response(int fd, const HttpResponseSpec& resp) const;
    void send_options_response(int fd, std::string_view origin) const;
    void send_method_not_allowed(int fd, std::string_view allow_header,
                                 std::string_view origin, bool head_only,
                                 std::string_view extra_headers = {}) const;
    void send_bad_request(int fd, bool head_only) const;
    void send_cross_origin_forbidden(int fd,
                                     std::string_view extra_headers = {},
                                     bool head_only = false) const;
    bool is_camera_page_target(std::string_view target) const;
    RouteOutcome handle_page_route(int fd, const HttpRequestContext& req) const;
    RouteOutcome handle_video_route(int fd, const HttpRequestContext& req);
    RouteOutcome handle_snapshot_route(int fd, const HttpRequestContext& req);
    RouteOutcome handle_api_route(int fd, const HttpRequestContext& req);
    RouteOutcome handle_state_route(int fd, const HttpRequestContext& req) const;
    RouteOutcome handle_control_api_route(int fd, const HttpRequestContext& req);
    RouteOutcome handle_sse_route(int fd, const HttpRequestContext& req, SseChannel& channel);
    std::string status_json() const;

    // cfg_, listen_fd_ and wake_fd_ are written only by start()/stop() while no server thread
    // exists (before the threads are spawned / after they are joined), so the accept and worker
    // threads read them without a lock. start() and stop() themselves must not be called
    // concurrently with each other.
    ServerConfig cfg_{};

    int listen_fd_ = -1;
    int wake_fd_ = -1;
    std::atomic<bool> running_{false};
    std::thread accept_thread_;

    // Bounded worker pool for short HTTP requests (prevents accept_loop HOL blocking).
    // http_queue_mu_ guards http_client_queue_ and http_stopping_; http_workers_ is touched
    // only by start()/stop().
    std::mutex http_queue_mu_;
    std::condition_variable http_queue_cv_;
    std::deque<ScopedFd> http_client_queue_;
    bool http_stopping_ = false;
    std::vector<std::thread> http_workers_;

    // Info JSON (GET /health, /api/status), guarded by info_mu_
    mutable std::mutex info_mu_;
    std::string info_json_;

    // Pending merged control requests (POST /api/control), guarded by control_mu_
    std::mutex control_mu_;
    ControlRequest pending_control_;
    bool control_pending_ = false;

    // Telemetry SSE & MJPEG channels (internally synchronised)
    SseChannel state_sse_;
    MjpegChannel mjpeg_;
};

} // namespace acam
