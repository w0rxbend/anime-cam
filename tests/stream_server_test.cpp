#include "server/stream_server.hpp"
#include "server/web/camera_page.hpp"
#include "server/web/help_page.hpp"
#include "test_http_helpers.hpp"

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <netinet/tcp.h>
#include <poll.h>
#include <string>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

using namespace acam;

using test_http::count_open_fds;
using test_http::recv_until_double_lf;

bool take_any(StreamServer& srv) {
    ControlRequest c;
    return srv.take_control(c);
}

std::string body_of(const std::string& resp) {
    const size_t sep = resp.find("\r\n\r\n");
    CHECK(sep != std::string::npos);
    return resp.substr(sep + 4);
}

std::string tag_json(const std::string& tag) {
    return "{\"tag\":\"" + tag + "\"}";
}

bool is_bodyless(const std::string& resp) {
    const size_t sep = resp.find("\r\n\r\n");
    return sep != std::string::npos && sep + 4 == resp.size();
}

void test_start_validation() {
    StreamServer srv;
    ServerConfig bad{};
    std::string err;
    bad.port = 0;
    CHECK(!srv.start(bad, err) && !err.empty());
    bad.port = -5;
    CHECK(!srv.start(bad, err) && !err.empty());
    bad.port = 65536;
    CHECK(!srv.start(bad, err) && !err.empty());

    ServerConfig bad_host{};
    bad_host.host = "not.an.ipv4";
    bad_host.port = 21500;
    CHECK(!srv.start(bad_host, err) && !err.empty());

    ServerConfig nul_host{};
    nul_host.host = std::string("127.0.0.1\0extra", 15);
    nul_host.port = 21500;
    err.clear();
    CHECK(!srv.start(nul_host, err) && !err.empty());
}

void test_http_framing_methods_security_and_snapshot() {
    StreamServer srv;
    ServerConfig scfg;
    const int port = start_test_server(srv, scfg, 21100);
    CHECK(srv.base_url() == "http://127.0.0.1:" + std::to_string(port) + "/");

    // Split-packet request across multiple TCP writes
    {
        int fd = connect_local(port);
        CHECK(fd >= 0);
        const char* parts[] = {"GET /hea", "lth HTTP", "/1.1\r\nHost: 127.0.0.1\r\n", "\r\n"};
        for (const char* p : parts) {
            CHECK(::send(fd, p, std::strlen(p), MSG_NOSIGNAL) == static_cast<ssize_t>(std::strlen(p)));
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        std::string resp;
        char buf[2048];
        while (true) {
            const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
            if (n <= 0) break;
            resp.append(buf, static_cast<size_t>(n));
        }
        ::close(fd);
        CHECK(resp.find("200 OK") != std::string::npos);
        CHECK(resp.find("X-Content-Type-Options: nosniff") != std::string::npos);
        CHECK(resp.find("Vary: Origin") != std::string::npos);
        CHECK(resp.find("Access-Control-Allow-Origin:") == std::string::npos);
    }

    // Malformed request -> 400 (bad version, control char, empty \r\n\r\n, truncated half-closed,
    // bare LF, bare CR, obs-fold, whitespace before ':', CTL/NUL)
    {
        const std::string r1 = raw_http_request(port, "GET /health HTTP/9.9\r\nHost: 127.0.0.1\r\n\r\n");
        CHECK(r1.find("400 Bad Request") != std::string::npos);
        const std::string r2 = raw_http_request(port, "GET /bad\x01 HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
        CHECK(r2.find("400 Bad Request") != std::string::npos);
        const std::string r_empty = raw_http_request(port, "\r\n\r\n");
        CHECK(r_empty.find("400 Bad Request") != std::string::npos);
        const std::string r_trunc = raw_http_request(port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1", true);
        CHECK(r_trunc.find("400 Bad Request") != std::string::npos);
        const std::string r_bare_lf_trunc =
            raw_http_request(port, "GET /health HTTP/1.1\nHost: 127.0.0.1\n\n", true);
        CHECK(r_bare_lf_trunc.find("400 Bad Request") != std::string::npos);
        const std::string r_bare_lf_req =
            raw_http_request(port, "GET /health HTTP/1.1\nHost: 127.0.0.1\r\n\r\n");
        CHECK(r_bare_lf_req.find("400 Bad Request") != std::string::npos);
        const std::string r_bare_lf_hdr =
            raw_http_request(port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\nX-Foo: bar\r\n\r\n");
        CHECK(r_bare_lf_hdr.find("400 Bad Request") != std::string::npos);
        const std::string r_bare_cr =
            raw_http_request(port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\rX-Smug: 1\r\n\r\n");
        CHECK(r_bare_cr.find("400 Bad Request") != std::string::npos);
        const std::string r_obs_sp =
            raw_http_request(port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n continued\r\n\r\n");
        CHECK(r_obs_sp.find("400 Bad Request") != std::string::npos);
        const std::string r_obs_tab =
            raw_http_request(port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\tcontinued\r\n\r\n");
        CHECK(r_obs_tab.find("400 Bad Request") != std::string::npos);
        const std::string r_ws_colon =
            raw_http_request(port, "GET /health HTTP/1.1\r\nHost : 127.0.0.1\r\n\r\n");
        CHECK(r_ws_colon.find("400 Bad Request") != std::string::npos);
        const std::string r_ctl =
            raw_http_request(port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Bad: a\x01" "b\r\n\r\n");
        CHECK(r_ctl.find("400 Bad Request") != std::string::npos);
        const std::string r_del =
            raw_http_request(port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Bad: a\x7f" "b\r\n\r\n");
        CHECK(r_del.find("400 Bad Request") != std::string::npos);
        const std::string r_nul = raw_http_request(
            port, std::string("GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Bad: a") + '\0' + "b\r\n\r\n");
        CHECK(r_nul.find("400 Bad Request") != std::string::npos);

        // HTAB (0x09) inside field values remains valid per RFC 9110
        const std::string r_htab_ok =
            raw_http_request(port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Tab: a\tb\r\n\r\n");
        CHECK(r_htab_ok.find("200 OK") != std::string::npos);
    }

    // Exact 8192-byte vs 8193-byte HTTP header boundary -> 200 OK vs 431
    {
        const std::string prefix = "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Pad: ";
        const std::string suffix = "\r\n\r\n";
        const size_t pad_exact = 8192 - prefix.size() - suffix.size();
        const std::string exact_8192 = prefix + std::string(pad_exact, 'a') + suffix;
        CHECK(exact_8192.size() == 8192);
        CHECK(raw_http_request(port, exact_8192).find("200 OK") != std::string::npos);

        const std::string over_8193 = prefix + std::string(pad_exact + 1, 'a') + suffix;
        CHECK(over_8193.size() == 8193);
        CHECK(raw_http_request(port, over_8193).find("431 Request Header Fields Too Large") != std::string::npos);

        std::string huge = "GET /health HTTP/1.1\r\nX-Pad: ";
        huge.append(9000, 'a');
        huge += "\r\n\r\n";
        const std::string r431 = raw_http_request(port, huge);
        CHECK(r431.find("431 Request Header Fields Too Large") != std::string::npos);
    }

    // CORS loopback reflection vs evil origin rejection
    {
        const std::string ok_cors = http_request(port, "GET", "/health", "Origin: http://localhost:8788\r\n");
        CHECK(ok_cors.find("200 OK") != std::string::npos);
        CHECK(ok_cors.find("Access-Control-Allow-Origin: http://localhost:8788\r\n") != std::string::npos);
        CHECK(ok_cors.find("Vary: Origin\r\n") != std::string::npos);

        const std::string ipv6_cors = http_request(port, "GET", "/health", "Origin: http://[::1]:8788\r\n");
        CHECK(ipv6_cors.find("Access-Control-Allow-Origin: http://[::1]:8788\r\n") != std::string::npos);

        const std::string bad_cors = http_request(port, "GET", "/health", "Origin: https://evil.example\r\n");
        CHECK(bad_cors.find("200 OK") != std::string::npos);
        CHECK(bad_cors.find("Access-Control-Allow-Origin:") == std::string::npos);

        const std::string dup_cors = http_request(
            port, "GET", "/health", "Origin: http://localhost:8788\r\nOrigin: http://evil.example\r\n");
        CHECK(dup_cors.find("200 OK") != std::string::npos);
        CHECK(dup_cors.find("Access-Control-Allow-Origin:") == std::string::npos);
    }

    // OPTIONS preflight returns 204 with zero side effects
    {
        const std::string opt = http_request(port, "OPTIONS", "/api/control?stylize=0", "Origin: http://127.0.0.1:8788\r\n");
        CHECK(opt.find("204 No Content") != std::string::npos);
        CHECK(opt.find("Allow: GET, POST, OPTIONS\r\n") != std::string::npos);
        CHECK(opt.find("Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n") != std::string::npos);
        CHECK(opt.find("Access-Control-Allow-Origin: http://127.0.0.1:8788\r\n") != std::string::npos);
        CHECK(!take_any(srv));

        const std::string opt_evil = http_request(port, "OPTIONS", "/api/control?mirror=1",
                                                  "Origin: https://evil.example\r\n");
        CHECK(opt_evil.find("204 No Content") != std::string::npos);
        CHECK(opt_evil.find("Access-Control-Allow-Origin:") == std::string::npos);
        CHECK(!take_any(srv));
    }

    // The mutating endpoint requires POST (GET/HEAD/DELETE/PUT -> 405 Allow: POST, zero side effects)
    {
        const std::string m1 = http_request(port, "GET", "/api/control?stylize=0");
        CHECK(m1.find("405 Method Not Allowed") != std::string::npos);
        CHECK(m1.find("Allow: POST\r\n") != std::string::npos);
        CHECK(!take_any(srv));

        const std::string m2 = http_request(port, "GET", "/api/control");
        CHECK(m2.find("405 Method Not Allowed") != std::string::npos);
        CHECK(m2.find("Allow: POST\r\n") != std::string::npos);
        CHECK(!take_any(srv));

        const std::string h_post = http_request(port, "HEAD", "/api/control?mirror=1");
        CHECK(h_post.find("405 Method Not Allowed") != std::string::npos);
        CHECK(is_bodyless(h_post));
        CHECK(!take_any(srv));

        // DELETE and PUT return 405 across read, streaming, and POST routes with zero side effects
        for (const char* meth : {"DELETE", "PUT"}) {
            for (const char* rp : {"/health", "/api/status", "/", "/camera", "/camera.html",
                                   "/snapshot.jpg", "/api/state"}) {
                const std::string r = http_request(port, meth, rp);
                CHECK(r.find("405 Method Not Allowed") != std::string::npos);
                CHECK(r.find("Allow: GET, HEAD\r\n") != std::string::npos);
            }
            for (const char* sp : {"/video", "/stream", "/camera.mjpg", "/api/events"}) {
                const std::string r = http_request(port, meth, sp);
                CHECK(r.find("405 Method Not Allowed") != std::string::npos);
                CHECK(r.find("Allow: GET\r\n") != std::string::npos);
            }
            for (const char* pp : {"/api/control", "/api/control?style=shinkai"}) {
                const std::string r = http_request(port, meth, pp);
                CHECK(r.find("405 Method Not Allowed") != std::string::npos);
                CHECK(r.find("Allow: POST\r\n") != std::string::npos);
            }
        }
        CHECK(!take_any(srv));
        CHECK(srv.video_client_count() == 0 && srv.sse_client_count() == 0);

        // POST /api/control latches once and answers with a content-free 204
        const std::string ok = http_request(port, "POST", "/api/control?stylize=0");
        CHECK(ok.find("HTTP/1.1 204 No Content\r\n") == 0);
        CHECK(ok.find("Content-Length:") == std::string::npos);
        CHECK(ok.find("Content-Type:") == std::string::npos);
        CHECK(ok.find("X-Content-Type-Options: nosniff\r\n") != std::string::npos);
        CHECK(ok.find("Cross-Origin-Resource-Policy: same-site\r\n") != std::string::npos);
        CHECK(is_bodyless(ok));
        ControlRequest got;
        CHECK(srv.take_control(got));
        CHECK(got.any());
        CHECK(got.stylize.has_value() && !*got.stylize);
        CHECK(!got.style && !got.strength && !got.mirror && !got.background);
        CHECK(!take_any(srv));

        // Exact query param matching on POST /api/control
        const std::string bad_param = http_request(port, "POST", "/api/control?foo_style=shinkai");
        CHECK(bad_param.find("400 Bad Request") != std::string::npos);
        CHECK(!take_any(srv));
    }

    // Non-streaming read routes allow GET and body-less HEAD, reject POST
    {
        const std::string post_health = http_request(port, "POST", "/health");
        CHECK(post_health.find("405 Method Not Allowed") != std::string::npos);

        for (const char* path : {"/health", "/api/status", "/", "/camera", "/camera.html", "/api/state"}) {
            const std::string h = http_request(port, "HEAD", path);
            CHECK(h.find("200 OK") != std::string::npos);
            const size_t sep = h.find("\r\n\r\n");
            CHECK(sep != std::string::npos && sep + 4 == h.size());
        }
    }

    // Streaming routes reject HEAD/POST without spawning MJPEG or SSE
    {
        for (const char* spath : {"/video", "/stream", "/camera.mjpg", "/api/events"}) {
            const std::string h = http_request(port, "HEAD", spath);
            CHECK(h.find("405 Method Not Allowed") != std::string::npos);
            CHECK(h.find("Allow: GET\r\n") != std::string::npos);
            const size_t sep = h.find("\r\n\r\n");
            CHECK(sep != std::string::npos && sep + 4 == h.size());
        }
        CHECK(srv.video_client_count() == 0);
        CHECK(!srv.wants_video_frame());
        CHECK(srv.sse_client_count() == 0);
    }

    // Page CSP/XFO/Referrer headers, CORP on state, open info routes, and 404 for everything else
    // (including every obs-smartcam route that anime-cam does not provide)
    {
        const std::string expected_page_csp =
            "Content-Security-Policy: default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
            "img-src 'self'; connect-src 'self'; object-src 'none'; base-uri 'none'; form-action 'none'; "
            "frame-ancestors 'self'\r\n";
        for (const char* page : {"/", "/camera", "/camera.html"}) {
            const std::string p = http_request(port, "HEAD", page);
            CHECK(p.find("200 OK") != std::string::npos);
            CHECK(p.find(expected_page_csp) != std::string::npos);
            CHECK(p.find("X-Frame-Options: SAMEORIGIN\r\n") != std::string::npos);
            CHECK(p.find("Referrer-Policy: no-referrer\r\n") != std::string::npos);
        }
        {
            const std::string st_resp = http_request(port, "GET", "/api/state");
            CHECK(st_resp.find("200 OK") != std::string::npos);
            CHECK(st_resp.find("Cross-Origin-Resource-Policy: same-site\r\n") != std::string::npos);
        }
        for (const char* open_path : {"/health", "/api/status"}) {
            const std::string op_resp = http_request(port, "GET", open_path);
            CHECK(op_resp.find("200 OK") != std::string::npos);
            CHECK(op_resp.find("Cross-Origin-Resource-Policy:") == std::string::npos);
        }

        for (const char* gone : {"/no-such-route", "/index.html", "/emotion", "/emotion.html",
                                 "/reactions", "/reactions.html", "/mask", "/mask.html", "/frame", "/cam",
                                 "/events", "/emoji/Happiness.svg", "/emoji/.svg",
                                 "/api/emotion/state", "/api/emotion/events",
                                 "/api/framing/state", "/api/framing/events",
                                 "/api/reactions/state", "/api/reactions/events",
                                 "/api", "/api/", "/api/control/", "/api/state/", "/video/", "/camera/"}) {
            const std::string g = http_request(port, "GET", gone);
            CHECK(g.find("404 Not Found") != std::string::npos);
            const std::string h = http_request(port, "HEAD", gone);
            CHECK(h.find("404 Not Found") != std::string::npos);
            CHECK(is_bodyless(h));
        }
        for (const char* gone_post : {"/api/calibrate", "/api/calibrate/reset", "/api/framing/reset",
                                      "/api/reactions/trigger?name=hearts"}) {
            CHECK(http_request(port, "POST", gone_post).find("404 Not Found") != std::string::npos);
        }
        CHECK(!take_any(srv));
        CHECK(srv.video_client_count() == 0 && srv.sse_client_count() == 0);
    }

    // Cross-Origin-Resource-Policy: same-site on /snapshot.jpg (GET + HEAD) and /video
    {
        const auto t0 = std::chrono::steady_clock::now();
        const std::string snap503 = http_request(port, "GET", "/snapshot.jpg");
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now() - t0)
                            .count();
        CHECK(snap503.find("503 Service Unavailable") != std::string::npos);
        CHECK(snap503.find("Cross-Origin-Resource-Policy: same-site\r\n") != std::string::npos);
        CHECK(snap503.find("X-Content-Type-Options: nosniff\r\n") != std::string::npos);
        CHECK(ms >= 350);

        const std::string head_snap503 = http_request(port, "HEAD", "/snapshot.jpg");
        CHECK(head_snap503.find("503 Service Unavailable") != std::string::npos);
        CHECK(head_snap503.find("Cross-Origin-Resource-Policy: same-site\r\n") != std::string::npos);
        const size_t h503_sep = head_snap503.find("\r\n\r\n");
        CHECK(h503_sep != std::string::npos && h503_sep + 4 == head_snap503.size());

        const std::string head_snap403 = http_request(port, "HEAD", "/snapshot.jpg",
                                                      "Origin: http://evil.example\r\n");
        CHECK(head_snap403.find("403 Forbidden") != std::string::npos);
        const size_t h403_sep = head_snap403.find("\r\n\r\n");
        CHECK(h403_sep != std::string::npos && h403_sep + 4 == head_snap403.size());

        // Empty publish_video({}) is a no-op and must not wake /snapshot.jpg with an empty frame
        {
            std::string snap_empty;
            std::thread waiter([&]() { snap_empty = http_request(port, "GET", "/snapshot.jpg"); });
            for (int i = 0; i < 40 && !srv.wants_video_frame(); ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
            CHECK(srv.wants_video_frame());
            srv.publish_video({});
            waiter.join();
            CHECK(snap_empty.find("503 Service Unavailable") != std::string::npos);
            CHECK(!srv.wants_video_frame());
        }

        // GET /snapshot.jpg and HEAD /snapshot.jpg wake immediately when publish_video arrives
        const std::vector<uint8_t> fake_jpg = {0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, 0xFF, 0xD9};
        {
            std::string snap200;
            std::thread waiter([&]() { snap200 = http_request(port, "GET", "/snapshot.jpg"); });
            for (int i = 0; i < 40 && !srv.wants_video_frame(); ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
            CHECK(srv.wants_video_frame());
            srv.publish_video(fake_jpg);
            waiter.join();
            CHECK(snap200.find("200 OK") != std::string::npos);
            CHECK(snap200.find("Content-Type: image/jpeg\r\n") != std::string::npos);
            CHECK(snap200.find("Cross-Origin-Resource-Policy: same-site\r\n") != std::string::npos);
        }
        {
            std::string head_snap200;
            std::thread waiter([&]() { head_snap200 = http_request(port, "HEAD", "/snapshot.jpg"); });
            for (int i = 0; i < 40 && !srv.wants_video_frame(); ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
            CHECK(srv.wants_video_frame());
            srv.publish_video(fake_jpg);
            waiter.join();
            CHECK(head_snap200.find("200 OK") != std::string::npos);
            CHECK(head_snap200.find("Content-Type: image/jpeg\r\n") != std::string::npos);
            CHECK(head_snap200.find("Content-Length: " + std::to_string(fake_jpg.size()) + "\r\n") !=
                  std::string::npos);
            CHECK(head_snap200.find("Cross-Origin-Resource-Policy: same-site\r\n") != std::string::npos);
            const size_t h200_sep = head_snap200.find("\r\n\r\n");
            CHECK(h200_sep != std::string::npos && h200_sep + 4 == head_snap200.size());
        }

        int vfd = connect_local(port);
        CHECK(vfd >= 0);
        const std::string vreq = "GET /video HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: http://localhost:8788\r\n\r\n";
        CHECK(::send(vfd, vreq.data(), vreq.size(), MSG_NOSIGNAL) == static_cast<ssize_t>(vreq.size()));
        std::string vhdr;
        char vbuf[1024];
        const ssize_t vn = ::recv(vfd, vbuf, sizeof(vbuf), 0);
        CHECK(vn > 0);
        vhdr.assign(vbuf, static_cast<size_t>(vn));
        CHECK(vhdr.find("200 OK") != std::string::npos);
        CHECK(vhdr.find("Cross-Origin-Resource-Policy: same-site\r\n") != std::string::npos);
        CHECK(vhdr.find("X-Content-Type-Options: nosniff\r\n") != std::string::npos);
        CHECK(vhdr.find("Access-Control-Allow-Origin: http://localhost:8788\r\n") != std::string::npos);
        ::close(vfd);
    }

    // Head-of-line blocking immunity: idle TCP preconnect + /snapshot.jpg wait must NOT block /health
    {
        int idle1 = connect_local(port);
        int idle2 = connect_local(port);
        CHECK(idle1 >= 0 && idle2 >= 0);

        std::thread snap_waiter([&]() {
            (void)http_request(port, "GET", "/snapshot.jpg");
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(30));

        const auto t0 = std::chrono::steady_clock::now();
        const std::string health = http_request(port, "GET", "/health");
        const auto dt_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                               std::chrono::steady_clock::now() - t0)
                               .count();
        CHECK(health.find("200 OK") != std::string::npos);
        CHECK(dt_ms < 250);

        snap_waiter.join();

        const auto s0 = std::chrono::steady_clock::now();
        srv.stop();
        const auto stop_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                 std::chrono::steady_clock::now() - s0)
                                 .count();
        CHECK(stop_ms < 400);
        ::close(idle1);
        ::close(idle2);
    }
}

void test_sse_live_broadcast_eviction_and_stalls() {
    StreamServer srv;
    ServerConfig scfg;
    const int port = start_test_server(srv, scfg, 21150);

    auto open_sse = [&](const std::string& path) -> int {
        int fd = connect_local(port);
        CHECK(fd >= 0);
        const std::string r = "GET " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: http://localhost:8788\r\n\r\n";
        CHECK(::send(fd, r.data(), r.size(), MSG_NOSIGNAL) == static_cast<ssize_t>(r.size()));
        return fd;
    };

    int sfd = open_sse("/api/events");
    int sfd2 = open_sse("/api/events?debug=1");
    int sfd3 = open_sse("/api/events");

    const std::string first_chunk = recv_until_double_lf(sfd);
    CHECK(first_chunk.find("text/event-stream") != std::string::npos);
    CHECK(first_chunk.find("Cross-Origin-Resource-Policy: same-site\r\n") != std::string::npos);
    CHECK(first_chunk.find("Access-Control-Allow-Origin: http://localhost:8788\r\n") != std::string::npos);
    CHECK(first_chunk.find("data: {}\n\n") != std::string::npos);
    const std::string init2 = recv_until_double_lf(sfd2);
    CHECK(init2.find("Cross-Origin-Resource-Policy: same-site\r\n") != std::string::npos);
    CHECK(init2.find("data: {") != std::string::npos);
    const std::string init3 = recv_until_double_lf(sfd3);
    CHECK(init3.find("Cross-Origin-Resource-Policy: same-site\r\n") != std::string::npos);
    CHECK(init3.find("data: {") != std::string::npos);
    for (int i = 0; i < 40 && srv.sse_client_count() < 3; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    CHECK(srv.sse_client_count() == 3);

    srv.publish_state(R"({"fps":29.9,"stylize_ms":11.5,"face":true,"style":"shinkai","backend":"vulkan"})");

    CHECK(recv_until_double_lf(sfd).find("data: {\"fps\":29.9,") != std::string::npos);
    CHECK(recv_until_double_lf(sfd2).find("\"style\":\"shinkai\"") != std::string::npos);
    CHECK(recv_until_double_lf(sfd3).find("\"backend\":\"vulkan\"}\n\n") != std::string::npos);

    // A late joiner receives the latest published state as its initial event
    {
        int late = open_sse("/api/events");
        const std::string late_init = recv_until_double_lf(late);
        CHECK(late_init.find("text/event-stream") != std::string::npos);
        CHECK(late_init.find("\"style\":\"shinkai\"") != std::string::npos);
        ::close(late);
    }

    // Close clients with no further publishes -> periodic accept_loop pruning must clean them up
    ::close(sfd);
    ::close(sfd2);
    ::close(sfd3);
    for (int i = 0; i < 40 && srv.sse_client_count() > 0; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(25));
    }
    CHECK(srv.sse_client_count() == 0);

    // Attach eviction ordering at 32-client cap
    {
        std::vector<int> sse_fds;
        sse_fds.reserve(34);
        for (int i = 0; i < 32; ++i) {
            int fd = open_sse("/api/events");
            CHECK(recv_until_double_lf(fd).find("text/event-stream") != std::string::npos);
            sse_fds.push_back(fd);
            // A client is registered only after its initial event was sent, on one of several
            // worker threads: wait for each registration so slot order equals open order.
            const size_t want = static_cast<size_t>(i) + 1;
            for (int w = 0; w < 400 && srv.sse_client_count() < want; ++w) {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            CHECK(srv.sse_client_count() == want);
        }
        CHECK(srv.sse_client_count() == 32);

        int fd33 = open_sse("/api/events");
        CHECK(recv_until_double_lf(fd33).find("text/event-stream") != std::string::npos);
        sse_fds.push_back(fd33);
        CHECK(srv.sse_client_count() == 32);

        char eof_buf[64];
        const ssize_t ev = ::recv(sse_fds[0], eof_buf, sizeof(eof_buf), 0);
        CHECK(ev == 0);

        srv.publish_state(tag_json("EVICT_A"));
        CHECK(recv_until_double_lf(fd33).find("\"tag\":\"EVICT_A\"") != std::string::npos);
        CHECK(recv_until_double_lf(sse_fds[1]).find("\"tag\":\"EVICT_A\"") != std::string::npos);

        // Close a middle dead slot (sse_fds[5]) BEFORE 34th attaches -> dead slot is pruned
        ::close(sse_fds[5]);
        sse_fds[5] = -1;
        std::this_thread::sleep_for(std::chrono::milliseconds(20));

        int fd34 = open_sse("/api/events");
        CHECK(recv_until_double_lf(fd34).find("text/event-stream") != std::string::npos);
        sse_fds.push_back(fd34);
        // The periodic prune may drop the dead slot before the 34th client is registered.
        for (int w = 0; w < 400 && srv.sse_client_count() != 32; ++w) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        CHECK(srv.sse_client_count() == 32);

        srv.publish_state(tag_json("EVICT_B"));
        CHECK(recv_until_double_lf(sse_fds[1]).find("\"tag\":\"EVICT_B\"") != std::string::npos);
        CHECK(recv_until_double_lf(fd34).find("\"tag\":\"EVICT_B\"") != std::string::npos);

        for (int fd : sse_fds) {
            if (fd >= 0) ::close(fd);
        }
        for (int i = 0; i < 40 && srv.sse_client_count() > 0; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(25));
        }
        CHECK(srv.sse_client_count() == 0);
    }

    // Stalled client that stops reading must be evicted after bounded EAGAIN stalls
    int stalled = connect_local(port);
    CHECK(stalled >= 0);
    int small_rcv = 4096;
    ::setsockopt(stalled, SOL_SOCKET, SO_RCVBUF, &small_rcv, sizeof(small_rcv));
    const std::string req = "GET /api/events HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: http://localhost:8788\r\n\r\n";
    CHECK(::send(stalled, req.data(), req.size(), MSG_NOSIGNAL) == static_cast<ssize_t>(req.size()));
    for (int i = 0; i < 40 && srv.sse_client_count() == 0; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    CHECK(srv.sse_client_count() == 1);

    const std::string flood_pad(1024, 'H');
    for (int i = 0; i < 4000 && srv.sse_client_count() > 0; ++i) {
        srv.publish_state("{\"pad\":\"" + flood_pad + "\",\"i\":" + std::to_string(i % 1000) + "}");
    }
    CHECK(srv.sse_client_count() == 0);
    ::close(stalled);

    srv.stop();
}

void test_mjpeg_live_cap_reaping_and_restart_stress() {
    StreamServer srv;
    ServerConfig scfg;
    const int port = start_test_server(srv, scfg, 21200);

    std::vector<int> clients;
    const std::string vreq = "GET /video HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
    for (int i = 0; i < 12; ++i) {
        int fd = connect_local(port);
        CHECK(fd >= 0);
        CHECK(::send(fd, vreq.data(), vreq.size(), MSG_NOSIGNAL) == static_cast<ssize_t>(vreq.size()));
        clients.push_back(fd);
    }
    for (int i = 0; i < 50 && srv.video_client_count() < 12; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    CHECK(srv.video_client_count() == 12);

    // 13th client on /video or /stream must get 503 Service Unavailable with CORP without deadlock
    const std::string r503 = http_request(port, "GET", "/video");
    CHECK(r503.find("503 Service Unavailable") != std::string::npos);
    CHECK(r503.find("Cross-Origin-Resource-Policy: same-site\r\n") != std::string::npos);
    const std::string r503_stream = http_request(port, "GET", "/stream");
    CHECK(r503_stream.find("503 Service Unavailable") != std::string::npos);
    CHECK(r503_stream.find("Cross-Origin-Resource-Policy: same-site\r\n") != std::string::npos);

    // Publish a frame and verify scatter-gather MJPEG part framing on client 0
    std::vector<uint8_t> fake_jpg = {0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, 0xFF, 0xD9};
    srv.publish_video(fake_jpg);
    {
        std::string received;
        char buf[1024];
        const std::string expected_part =
            "--frame\r\nContent-Type: image/jpeg\r\nContent-Length: 8\r\n\r\n" +
            std::string(reinterpret_cast<const char*>(fake_jpg.data()), fake_jpg.size()) + "\r\n";
        for (int i = 0; i < 16 && received.find(expected_part) == std::string::npos; ++i) {
            const ssize_t n = ::recv(clients[0], buf, sizeof(buf), 0);
            if (n <= 0) break;
            received.append(buf, static_cast<size_t>(n));
        }
        CHECK(received.find("200 OK") != std::string::npos);
        CHECK(received.find(expected_part) != std::string::npos);
    }

    // Live MJPEG disconnect reaping WITHOUT stopping server
    for (int fd : clients) ::close(fd);
    clients.clear();
    for (int i = 0; i < 60 && (srv.video_client_count() > 0 || srv.wants_video_frame()); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(25));
    }
    CHECK(srv.video_client_count() == 0);
    CHECK(!srv.wants_video_frame());

    // Stale-frame rejection on /snapshot.jpg after MJPEG disconnect
    const std::string stale_snap = http_request(port, "GET", "/snapshot.jpg");
    CHECK(stale_snap.find("503 Service Unavailable") != std::string::npos);
    CHECK(!srv.wants_video_frame());

    // Idle publish_video() freshness window: fresh (<500ms) serves 200 OK, stale (>500ms) expires to 503
    {
        srv.publish_video(fake_jpg);
        const std::string fresh_snap = http_request(port, "GET", "/snapshot.jpg");
        CHECK(fresh_snap.find("200 OK") != std::string::npos);
        CHECK(fresh_snap.find("Content-Type: image/jpeg\r\n") != std::string::npos);

        srv.publish_video(fake_jpg);
        std::this_thread::sleep_for(std::chrono::milliseconds(600));
        const std::string expired_snap = http_request(port, "GET", "/snapshot.jpg");
        CHECK(expired_snap.find("503 Service Unavailable") != std::string::npos);
    }

    // New /video client succeeds with 200 OK after live slot reaping
    {
        int fresh_fd = connect_local(port);
        CHECK(fresh_fd >= 0);
        CHECK(::send(fresh_fd, vreq.data(), vreq.size(), MSG_NOSIGNAL) == static_cast<ssize_t>(vreq.size()));
        char hbuf[1024];
        const ssize_t hn = ::recv(fresh_fd, hbuf, sizeof(hbuf), 0);
        CHECK(hn > 0);
        const std::string fresh_hdr(hbuf, static_cast<size_t>(hn));
        CHECK(fresh_hdr.find("200 OK") != std::string::npos);
        CHECK(fresh_hdr.find("multipart/x-mixed-replace") != std::string::npos);
        srv.publish_video(fake_jpg);
        srv.stop();
        ::close(fresh_fd);
        srv.publish_video(fake_jpg);
    }
    CHECK(srv.video_client_count() == 0);

    // Rapid start/stop cycles (verifies clean FD close ordering and jpeg_seq_ reset)
    for (int iter = 0; iter < 10; ++iter) {
        const int p = start_test_server(srv, scfg, 21250 + iter);
        int fd = connect_local(p);
        CHECK(fd >= 0);
        CHECK(::send(fd, vreq.data(), vreq.size(), MSG_NOSIGNAL) == static_cast<ssize_t>(vreq.size()));
        srv.publish_video(fake_jpg);
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        srv.stop();
        ::close(fd);
        CHECK(srv.video_client_count() == 0);
    }
}

void test_host_csrf_graceful_teardown_and_resync() {
    StreamServer srv;
    ServerConfig scfg;
    const int port = start_test_server(srv, scfg, 21350);

    // Missing Host on HTTP/1.1 -> 400; missing Host on HTTP/1.0 -> 200
    CHECK(raw_http_request(port, "GET /health HTTP/1.1\r\nConnection: close\r\n\r\n")
              .find("400 Bad Request") != std::string::npos);
    CHECK(raw_http_request(port, "GET /health HTTP/1.0\r\n\r\n")
              .find("200 OK") != std::string::npos);

    // Duplicate Host -> 400 (HTTP/1.1 and HTTP/1.0)
    CHECK(raw_http_request(port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nHost: localhost\r\n\r\n")
              .find("400 Bad Request") != std::string::npos);
    CHECK(raw_http_request(port, "GET /health HTTP/1.0\r\nHost: 127.0.0.1\r\nHost: 127.0.0.1\r\n\r\n")
              .find("400 Bad Request") != std::string::npos);

    // DNS-rebinding Host mismatch / wrong port -> 403 Forbidden with zero side effects
    CHECK(raw_http_request(port, "GET /health HTTP/1.1\r\nHost: evil.example\r\n\r\n")
              .find("403 Forbidden") != std::string::npos);
    CHECK(raw_http_request(port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1:9999\r\n\r\n")
              .find("403 Forbidden") != std::string::npos);
    CHECK(raw_http_request(port, "POST /api/control?stylize=0 HTTP/1.1\r\nHost: evil.example\r\n\r\n")
              .find("403 Forbidden") != std::string::npos);
    CHECK(!take_any(srv));

    // Matching Host:port -> 200 OK
    CHECK(raw_http_request(port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1:" + std::to_string(port) + "\r\n\r\n")
              .find("200 OK") != std::string::npos);

    // Cross-origin CSRF protection on POST /api/control
    const char* post_endpoints[] = {
        "/api/control?stylize=0",
        "/api/control?style=shinkai&strength=0.5",
        "/api/control?mirror=1",
        "/api/control",
    };
    const char* forbidden_headers[] = {
        "Origin: http://evil.example\r\n",
        "Sec-Fetch-Site: Cross-Site\r\n",
        "Sec-Fetch-Site: same-origin, cross-site\r\n",
        "Sec-Fetch-Site: unknown-site\r\n",
        "Sec-Fetch-Site: same-origin\r\nSec-Fetch-Site: same-site\r\n",
        "Sec-Fetch-Site: \r\n",
        "Origin: http://localhost:8788\r\nOrigin: http://localhost:8788\r\n",
        "Origin: null\r\n",
    };
    for (const char* ep : post_endpoints) {
        for (const char* hdr : forbidden_headers) {
            const std::string r = http_request(port, "POST", ep, hdr);
            CHECK(r.find("403 Forbidden") != std::string::npos);
            CHECK(r.find(R"({"ok":false,"error":"cross_origin_forbidden"})") != std::string::npos);
        }
    }
    CHECK(!take_any(srv));

    // Positive Fetch Metadata allowlist checks (same-site and none)
    CHECK(http_request(port, "POST", "/api/control?stylize=1", "Sec-Fetch-Site: same-site\r\n")
              .find("204 No Content") != std::string::npos);
    CHECK(take_any(srv));
    CHECK(http_request(port, "POST", "/api/control?stylize=1", "Sec-Fetch-Site: none\r\n")
              .find("204 No Content") != std::string::npos);
    CHECK(take_any(srv));

    // Cross-site resource-slot protection on /video, /stream, /camera.mjpg, /snapshot.jpg, and all SSE routes
    for (const char* vpath : {"/video", "/stream", "/camera.mjpg"}) {
        for (const char* hdr : forbidden_headers) {
            const std::string r = http_request(port, "GET", vpath, hdr);
            CHECK(r.find("403 Forbidden") != std::string::npos);
            CHECK(r.find(R"({"ok":false,"error":"cross_origin_forbidden"})") != std::string::npos);
        }
    }
    CHECK(srv.video_client_count() == 0);
    CHECK(!srv.wants_video_frame());

    {
        const auto t0 = std::chrono::steady_clock::now();
        const std::string r_snap_origin = http_request(port, "GET", "/snapshot.jpg", "Origin: http://evil.example\r\n");
        const std::string r_snap_sfs = http_request(port, "GET", "/snapshot.jpg", "Sec-Fetch-Site: CROSS-SITE\r\n");
        const auto dt_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                               std::chrono::steady_clock::now() - t0)
                               .count();
        CHECK(r_snap_origin.find("403 Forbidden") != std::string::npos);
        CHECK(r_snap_origin.find(R"({"ok":false,"error":"cross_origin_forbidden"})") != std::string::npos);
        CHECK(r_snap_sfs.find("403 Forbidden") != std::string::npos);
        CHECK(dt_ms < 250);
        CHECK(!srv.wants_video_frame());
    }

    for (const char* sse_path : {"/api/events", "/api/events?debug=1"}) {
        for (const char* hdr : forbidden_headers) {
            const std::string r = http_request(port, "GET", sse_path, hdr);
            CHECK(r.find("403 Forbidden") != std::string::npos);
            CHECK(r.find("Cross-Origin-Resource-Policy: same-site\r\n") != std::string::npos);
            CHECK(r.find(R"({"ok":false,"error":"cross_origin_forbidden"})") != std::string::npos);
        }
    }
    CHECK(srv.sse_client_count() == 0);

    // Cross-origin read hardening on state endpoints (GET + bodyless HEAD -> 403 + CORP)
    for (const char* state_path : {"/api/state", "/api/state?t=1"}) {
        for (const char* hdr : forbidden_headers) {
            const std::string r = http_request(port, "GET", state_path, hdr);
            CHECK(r.find("403 Forbidden") != std::string::npos);
            CHECK(r.find("Cross-Origin-Resource-Policy: same-site\r\n") != std::string::npos);
            CHECK(r.find(R"({"ok":false,"error":"cross_origin_forbidden"})") != std::string::npos);
        }
        const std::string rh = http_request(port, "HEAD", state_path, "Origin: http://evil.example\r\n");
        CHECK(rh.find("403 Forbidden") != std::string::npos);
        CHECK(rh.find("Cross-Origin-Resource-Policy: same-site\r\n") != std::string::npos);
        const size_t rh_sep = rh.find("\r\n\r\n");
        CHECK(rh_sep != std::string::npos && rh_sep + 4 == rh.size());
    }
    for (const char* open_path : {"/health", "/api/status"}) {
        const std::string r1 = http_request(port, "GET", open_path, "Origin: http://evil.example\r\n");
        CHECK(r1.find("200 OK") != std::string::npos);
        CHECK(r1.find("Access-Control-Allow-Origin:") == std::string::npos);
        const std::string r2 = http_request(port, "GET", open_path, "Sec-Fetch-Site: cross-site\r\n");
        CHECK(r2.find("200 OK") != std::string::npos);
    }

    // Graceful HTTP teardown (RFC 9112 §9.6): POST with unread >4 KiB (8192B) body receives a clean 204 without ECONNRESET
    {
        std::string body(8192, 'x');
        std::string req = "POST /api/control?mirror=1 HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 8192\r\n"
                          "Connection: close\r\n\r\n" +
                          body;
        int recv_err = -1;
        const std::string resp = raw_http_request(port, req, false, &recv_err);
        CHECK(recv_err == 0);
        CHECK(resp.find("204 No Content") != std::string::npos);
        ControlRequest got;
        CHECK(srv.take_control(got));
        CHECK(got.mirror.has_value() && *got.mirror);
    }

    // SSE dirty resync after transient backpressure (recovers latest state without a new publish)
    {
        int sfd = connect_local(port);
        CHECK(sfd >= 0);
        int small_rcv = 4096;
        ::setsockopt(sfd, SOL_SOCKET, SO_RCVBUF, &small_rcv, sizeof(small_rcv));
        const std::string sreq = "GET /api/events HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
        CHECK(::send(sfd, sreq.data(), sreq.size(), MSG_NOSIGNAL) == static_cast<ssize_t>(sreq.size()));
        for (int i = 0; i < 40 && srv.sse_client_count() == 0; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        CHECK(srv.sse_client_count() == 1);

        const std::string fill_pad(1024, 'R');
        int prev_avail = -1;
        int plateau = 0;
        for (int i = 0; i < 2000 && plateau < 3; ++i) {
            srv.publish_state("{\"pad\":\"" + fill_pad + "\",\"i\":" + std::to_string(i % 500) + "}");
            int avail = 0;
            ::ioctl(sfd, FIONREAD, &avail);
            if (avail > 0 && avail == prev_avail) {
                ++plateau;
            } else {
                plateau = 0;
                prev_avail = avail;
            }
        }
        CHECK(srv.sse_client_count() == 1);

        srv.publish_state(tag_json("FINAL_RESYNC_STATE"));
        CHECK(srv.sse_client_count() == 1);

        timeval tv{0, 100000};
        ::setsockopt(sfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        std::string received;
        char buf[8192];
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(900);
        while (std::chrono::steady_clock::now() < deadline &&
               received.find("FINAL_RESYNC_STATE") == std::string::npos) {
            const ssize_t n = ::recv(sfd, buf, sizeof(buf), 0);
            if (n > 0) {
                received.append(buf, static_cast<size_t>(n));
            }
        }
        CHECK(received.find("FINAL_RESYNC_STATE") != std::string::npos);
        ::close(sfd);
    }

    // Cancellable shutdown with stalled MJPEG client & waiting /snapshot.jpg caller
    {
        int stalled_mjpeg = connect_local(port);
        CHECK(stalled_mjpeg >= 0);
        int small_rcv = 4096;
        ::setsockopt(stalled_mjpeg, SOL_SOCKET, SO_RCVBUF, &small_rcv, sizeof(small_rcv));
        const std::string vreq = "GET /video HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
        CHECK(::send(stalled_mjpeg, vreq.data(), vreq.size(), MSG_NOSIGNAL) == static_cast<ssize_t>(vreq.size()));
        for (int i = 0; i < 40 && srv.video_client_count() == 0; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        CHECK(srv.video_client_count() == 1);

        std::vector<uint8_t> big_jpg(64 * 1024, 0xAB);
        for (int i = 0; i < 32; ++i) {
            srv.publish_video(big_jpg);
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }

        std::thread snap_waiter([&]() {
            (void)http_request(port, "GET", "/snapshot.jpg");
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(20));

        const auto s0 = std::chrono::steady_clock::now();
        srv.stop();
        const auto stop_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                 std::chrono::steady_clock::now() - s0)
                                 .count();
        CHECK(stop_ms < 500);
        snap_waiter.join();
        ::close(stalled_mjpeg);
    }
}

void test_wildcard_lan_host_and_origin() {
    // Live server bound to 0.0.0.0 accepts LAN Host headers & matching Origin, rejects mismatched Origin / bad Host
    StreamServer lan_srv;
    ServerConfig lan_cfg;
    lan_cfg.host = "0.0.0.0";
    const int lan_port = start_test_server(lan_srv, lan_cfg, 21410);

    const std::string lan_host = "192.168.1.50:" + std::to_string(lan_port);
    CHECK(raw_http_request(lan_port, "GET /health HTTP/1.1\r\nHost: " + lan_host + "\r\nConnection: close\r\n\r\n")
              .find("200 OK") != std::string::npos);
    CHECK(raw_http_request(lan_port, "GET /health HTTP/1.1\r\nHost: obs.lan:" + std::to_string(lan_port) +
                                         "\r\nConnection: close\r\n\r\n")
              .find("200 OK") != std::string::npos);
    CHECK(raw_http_request(lan_port, "GET /health HTTP/1.1\r\nHost: bad/host\r\nConnection: close\r\n\r\n")
              .find("403 Forbidden") != std::string::npos);

    const std::string lan_post_ok = raw_http_request(
        lan_port, "POST /api/control?stylize=0 HTTP/1.1\r\nHost: " + lan_host + "\r\nOrigin: http://" + lan_host +
                      "\r\nConnection: close\r\n\r\n");
    CHECK(lan_post_ok.find("204 No Content") != std::string::npos);
    CHECK(lan_post_ok.find("Access-Control-Allow-Origin:") == std::string::npos);
    CHECK(take_any(lan_srv));

    const std::string lan_post_bad = raw_http_request(
        lan_port, "POST /api/control?stylize=0 HTTP/1.1\r\nHost: " + lan_host +
                      "\r\nOrigin: http://evil.example:" + std::to_string(lan_port) +
                      "\r\nConnection: close\r\n\r\n");
    CHECK(lan_post_bad.find("403 Forbidden") != std::string::npos);
    CHECK(!take_any(lan_srv));

    // The video and snapshot routes are always available (there is no feature switch to disable them)
    const std::string lan_snap = raw_http_request(
        lan_port, "GET /snapshot.jpg HTTP/1.1\r\nHost: " + lan_host + "\r\nConnection: close\r\n\r\n");
    CHECK(lan_snap.find("503 Service Unavailable") != std::string::npos);
    CHECK(lan_snap.find("No video frame available yet") != std::string::npos);
    lan_srv.stop();
}

void test_snapshot_concurrency_sse_delta_and_route_edge_cases() {
    // Concurrent /snapshot.jpg waiters sharing ONE publish_video() wakeup + post-stop publish rejection
    {
        StreamServer srv;
        ServerConfig scfg;
        const int port = start_test_server(srv, scfg, 21510);

        const std::vector<uint8_t> shared_jpg = {0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, 0x42, 0x43, 0xFF, 0xD9};
        const std::string expected_body(reinterpret_cast<const char*>(shared_jpg.data()), shared_jpg.size());

        std::string resps[3];
        std::thread waiters[3];
        for (int i = 0; i < 3; ++i) {
            waiters[i] = std::thread([&, i]() {
                resps[i] = http_request(port, "GET", "/snapshot.jpg");
            });
        }
        for (int i = 0; i < 50 && !srv.wants_video_frame(); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        CHECK(srv.wants_video_frame());
        std::this_thread::sleep_for(std::chrono::milliseconds(60));
        srv.publish_video(shared_jpg);

        for (auto& t : waiters) t.join();
        for (int i = 0; i < 3; ++i) {
            CHECK(resps[i].find("200 OK") != std::string::npos);
            CHECK(resps[i].find("Content-Type: image/jpeg\r\n") != std::string::npos);
            const size_t sep = resps[i].find("\r\n\r\n");
            CHECK(sep != std::string::npos && resps[i].substr(sep + 4) == expected_body);
        }
        CHECK(!srv.wants_video_frame());

        CHECK(http_request(port, "GET", "/snapshot.jpg").find("503 Service Unavailable") != std::string::npos);

        srv.stop();
        srv.publish_video(shared_jpg);
        const int port2 = start_test_server(srv, scfg, 21530);
        CHECK(http_request(port2, "GET", "/snapshot.jpg").find("503 Service Unavailable") != std::string::npos);
        srv.stop();
    }

    // SSE live broadcast + attach delta delivery +
    // already-disconnected incoming peer not evicting healthy client at 32-client cap
    {
        StreamServer srv;
        ServerConfig scfg;
        const int port = start_test_server(srv, scfg, 21560);

        auto open_sse = [&](const std::string& path) -> int {
            int fd = connect_local(port);
            CHECK(fd >= 0);
            const std::string r = "GET " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
            CHECK(::send(fd, r.data(), r.size(), MSG_NOSIGNAL) == static_cast<ssize_t>(r.size()));
            return fd;
        };

        // /api/events live broadcast
        {
            int ev_fd = open_sse("/api/events");
            const std::string init = recv_until_double_lf(ev_fd);
            CHECK(init.find("200 OK") != std::string::npos);
            CHECK(init.find("text/event-stream") != std::string::npos);
            CHECK(init.find("Cross-Origin-Resource-Policy: same-site\r\n") != std::string::npos);
            CHECK(init.find("data: {") != std::string::npos);

            srv.publish_state(tag_json("LIVE_EVENTS_OK"));

            const std::string live = recv_until_double_lf(ev_fd);
            CHECK(live.find("\"tag\":\"LIVE_EVENTS_OK\"") != std::string::npos);
            ::close(ev_fd);
            for (int i = 0; i < 40 && srv.sse_client_count() > 0; ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
            }
            CHECK(srv.sse_client_count() == 0);
        }

        // SSE attach delta delivery while initial snapshot send is paused
        {
            srv.publish_state("{\"pad\":\"" + std::string(6 * 1024 * 1024, 'A') + "\"}");

            int dfd = ::socket(AF_INET, SOCK_STREAM, 0);
            CHECK(dfd >= 0);
            int tiny_rcv = 4096;
            ::setsockopt(dfd, SOL_SOCKET, SO_RCVBUF, &tiny_rcv, sizeof(tiny_rcv));
            timeval tv_init{2, 0};
            ::setsockopt(dfd, SOL_SOCKET, SO_RCVTIMEO, &tv_init, sizeof(tv_init));
            ::setsockopt(dfd, SOL_SOCKET, SO_SNDTIMEO, &tv_init, sizeof(tv_init));
            sockaddr_in daddr{};
            daddr.sin_family = AF_INET;
            daddr.sin_port = htons(static_cast<uint16_t>(port));
            ::inet_pton(AF_INET, "127.0.0.1", &daddr.sin_addr);
            CHECK(::connect(dfd, reinterpret_cast<sockaddr*>(&daddr), sizeof(daddr)) == 0);

            const std::string req = "GET /api/events HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
            CHECK(::send(dfd, req.data(), req.size(), MSG_NOSIGNAL) == static_cast<ssize_t>(req.size()));

            int avail = 0;
            for (int i = 0; i < 100 && avail == 0; ++i) {
                ::ioctl(dfd, FIONREAD, &avail);
                if (avail == 0) std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            CHECK(avail > 0);
            CHECK(srv.sse_client_count() == 0);

            srv.publish_state(tag_json("ATTACH_DELTA_OK"));

            int big_rcv = 2 * 1024 * 1024;
            ::setsockopt(dfd, SOL_SOCKET, SO_RCVBUF, &big_rcv, sizeof(big_rcv));
            timeval tv{0, 200000};
            ::setsockopt(dfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
            std::string window;
            std::vector<char> buf(65536);
            bool saw_init = false;
            bool found_delta = false;
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(2500);
            while (std::chrono::steady_clock::now() < deadline && !found_delta) {
                int qa = 1;
                ::setsockopt(dfd, IPPROTO_TCP, TCP_QUICKACK, &qa, sizeof(qa));
                const ssize_t n = ::recv(dfd, buf.data(), buf.size(), 0);
                if (n > 0) {
                    window.append(buf.data(), static_cast<size_t>(n));
                    if (!saw_init && window.find("AAAAAAAAAAAAAAAA") != std::string::npos) {
                        saw_init = true;
                    }
                    if (window.find("\"tag\":\"ATTACH_DELTA_OK\"") != std::string::npos) {
                        found_delta = true;
                    }
                    if (window.size() > 128) {
                        window.erase(0, window.size() - 128);
                    }
                } else if (n == 0) {
                    break;
                }
            }
            CHECK(saw_init);
            CHECK(found_delta);
            ::close(dfd);
            for (int i = 0; i < 40 && srv.sse_client_count() > 0; ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
            }
            CHECK(srv.sse_client_count() == 0);
        }

        // Already-disconnected incoming peer must NOT evict healthy oldest client at 32-client cap
        {
            std::vector<int> healthy;
            healthy.reserve(32);
            for (int i = 0; i < 32; ++i) {
                int fd = open_sse("/api/events");
                CHECK(recv_until_double_lf(fd).find("text/event-stream") != std::string::npos);
                healthy.push_back(fd);
            }
            for (int i = 0; i < 40 && srv.sse_client_count() < 32; ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
            CHECK(srv.sse_client_count() == 32);

            int dead_in = connect_local(port);
            CHECK(dead_in >= 0);
            // Cork the request so it leaves together with the FIN: the server must never be able to
            // read the complete request before the half-close is visible, however the test is scheduled.
            int cork = 1;
            CHECK(::setsockopt(dead_in, IPPROTO_TCP, TCP_CORK, &cork, sizeof(cork)) == 0);
            const std::string req = "GET /api/events HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
            CHECK(::send(dead_in, req.data(), req.size(), MSG_NOSIGNAL) == static_cast<ssize_t>(req.size()));
            CHECK(::shutdown(dead_in, SHUT_WR) == 0);

            char drain[1024];
            while (::recv(dead_in, drain, sizeof(drain), 0) > 0) {
            }
            ::close(dead_in);

            CHECK(srv.sse_client_count() == 32);
            srv.publish_state(tag_json("CAP_CHECK"));
            CHECK(recv_until_double_lf(healthy[0]).find("\"tag\":\"CAP_CHECK\"") != std::string::npos);
            CHECK(recv_until_double_lf(healthy[31]).find("\"tag\":\"CAP_CHECK\"") != std::string::npos);

            for (int fd : healthy) ::close(fd);
        }

        srv.stop();
    }

    // HTTP accept-queue saturation (>40 simultaneous idle sockets) -> clean FD closure & /health recovery
    {
        StreamServer srv;
        ServerConfig scfg;
        const int port = start_test_server(srv, scfg, 21610);

        constexpr int kTotalIdle = 48; // exceeds 8 workers + 32 queue = 40
        std::vector<int> idle_fds;
        idle_fds.reserve(kTotalIdle);
        for (int i = 0; i < kTotalIdle; ++i) {
            int fd = connect_local(port, 1);
            if (fd >= 0) {
                idle_fds.push_back(fd);
            }
        }
        CHECK(idle_fds.size() >= 44);

        int closed_overflow = 0;
        const auto poll_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
        while (std::chrono::steady_clock::now() < poll_deadline && closed_overflow == 0) {
            for (int fd : idle_fds) {
                pollfd pfd{fd, POLLIN | POLLHUP | POLLERR, 0};
                if (::poll(&pfd, 1, 0) > 0) {
                    char b = 0;
                    const ssize_t n = ::recv(fd, &b, 1, MSG_PEEK | MSG_DONTWAIT);
                    if (n == 0 || (pfd.revents & (POLLHUP | POLLERR))) {
                        ++closed_overflow;
                    }
                }
            }
            if (closed_overflow == 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
        }
        CHECK(closed_overflow >= 1);

        for (int fd : idle_fds) ::close(fd);
        idle_fds.clear();

        const auto t0 = std::chrono::steady_clock::now();
        const std::string health = http_request(port, "GET", "/health");
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now() - t0)
                            .count();
        CHECK(health.find("200 OK") != std::string::npos);
        CHECK(ms < 500);
        srv.stop();
    }

    // Live OPTIONS *, query stripping on page/info routes, and positive
    // same-origin/same-site/none checks on the state endpoint
    {
        StreamServer srv;
        ServerConfig scfg;
        const int port = start_test_server(srv, scfg, 21660);

        const std::string opt_star = raw_http_request(
            port, "OPTIONS * HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: http://127.0.0.1:8788\r\nConnection: close\r\n\r\n");
        CHECK(opt_star.find("204 No Content") != std::string::npos);
        CHECK(opt_star.find("Allow: GET, POST, OPTIONS\r\n") != std::string::npos);
        CHECK(opt_star.find("Access-Control-Allow-Origin: http://127.0.0.1:8788\r\n") != std::string::npos);

        // Path traversal attempts never reach a filesystem: nothing but fixed routes exists
        for (const char* trav_path : {"/../../../etc/passwd", "/camera/../../etc/passwd",
                                      "/%2e%2e/%2e%2e/etc/passwd", "/models/dctnet_artstyle_h.ncnn.bin"}) {
            const std::string trav = http_request(port, "GET", trav_path);
            CHECK(trav.find("404 Not Found") != std::string::npos);
            CHECK(trav.find("root:") == std::string::npos);
        }

        const std::string cam_plain = http_request(port, "GET", "/camera");
        const std::string cam_query = http_request(port, "GET", "/camera?debug=1&mirror=1&fit=contain");
        CHECK(cam_query.find("200 OK") != std::string::npos);
        CHECK(body_of(cam_query) == body_of(cam_plain));
        CHECK(body_of(cam_query) == std::string(kCameraPageHtml));
        CHECK(body_of(http_request(port, "GET", "/")) == body_of(cam_plain));
        CHECK(body_of(http_request(port, "GET", "/camera.html")) == body_of(cam_plain));

        for (const char* ok_hdr : {"Origin: http://localhost:8788\r\nSec-Fetch-Site: same-origin\r\n",
                                   "Sec-Fetch-Site: same-site\r\n",
                                   "Sec-Fetch-Site: none\r\n"}) {
            const std::string r = http_request(port, "GET", "/api/state", ok_hdr);
            CHECK(r.find("200 OK") != std::string::npos);
            CHECK(r.find("Cross-Origin-Resource-Policy: same-site\r\n") != std::string::npos);
        }

        srv.stop();
    }
}

void test_snapshot_freshness_bind_atomicity_and_cors_corp() {
    // /snapshot.jpg unconditional 500ms freshness window even with active MJPEG client
    {
        StreamServer srv;
        ServerConfig scfg;
        const int port = start_test_server(srv, scfg, 21710);

        int vfd = connect_local(port);
        CHECK(vfd >= 0);
        const std::string vreq = "GET /video HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
        CHECK(::send(vfd, vreq.data(), vreq.size(), MSG_NOSIGNAL) == static_cast<ssize_t>(vreq.size()));
        for (int i = 0; i < 40 && srv.video_client_count() == 0; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        CHECK(srv.video_client_count() == 1);

        const std::vector<uint8_t> frame1 = {0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, 0x11, 0xFF, 0xD9};
        srv.publish_video(frame1);

        const std::string fresh = http_request(port, "GET", "/snapshot.jpg");
        CHECK(fresh.find("200 OK") != std::string::npos);

        std::this_thread::sleep_for(std::chrono::milliseconds(600));
        CHECK(srv.video_client_count() == 1);
        const std::string stalled = http_request(port, "GET", "/snapshot.jpg");
        CHECK(stalled.find("503 Service Unavailable") != std::string::npos);

        const std::vector<uint8_t> frame2 = {0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, 0x22, 0xFF, 0xD9};
        const std::string frame2_body(reinterpret_cast<const char*>(frame2.data()), frame2.size());
        std::string snap_a;
        std::string snap_b;
        std::thread ta([&]() { snap_a = http_request(port, "GET", "/snapshot.jpg"); });
        std::thread tb([&]() { snap_b = http_request(port, "GET", "/snapshot.jpg"); });
        std::this_thread::sleep_for(std::chrono::milliseconds(60));
        srv.publish_video(frame2);
        ta.join();
        tb.join();
        CHECK(snap_a.find("200 OK") != std::string::npos && snap_a.find(frame2_body) != std::string::npos);
        CHECK(snap_b.find("200 OK") != std::string::npos && snap_b.find(frame2_body) != std::string::npos);

        srv.stop();
        ::close(vfd);
    }

    // StreamServer::start() bind atomicity & publish_state() running_ guard
    {
        StreamServer blocker;
        ServerConfig bcfg;
        const int busy_port = start_test_server(blocker, bcfg, 21750);

        StreamServer srv;
        const std::string orig_url = srv.base_url();
        CHECK(orig_url == "http://127.0.0.1:8788/");
        std::string err;

        ServerConfig bad_port{};
        bad_port.port = 0;
        CHECK(!srv.start(bad_port, err) && !err.empty());
        CHECK(srv.base_url() == orig_url);

        ServerConfig bad_ip{};
        bad_ip.host = "999.999.999.999";
        bad_ip.port = 21760;
        CHECK(!srv.start(bad_ip, err) && !err.empty());
        CHECK(srv.base_url() == orig_url);

        ServerConfig busy_cfg{};
        busy_cfg.host = "127.0.0.1";
        busy_cfg.port = busy_port;
        CHECK(!srv.start(busy_cfg, err) && !err.empty());
        CHECK(srv.base_url() == orig_url);

        // Telemetry published while stopped is dropped, and so is a control poll
        srv.publish_state(tag_json("BEFORE_START"));
        CHECK(!take_any(srv));
        CHECK(!srv.wants_video_frame());

        ServerConfig live_cfg{};
        const int live_port = start_test_server(srv, live_cfg, 21770);
        CHECK(body_of(http_request(live_port, "GET", "/api/state")) == "{}");
        CHECK(!srv.start(bad_port, err));
        CHECK(http_request(live_port, "GET", "/health").find("200 OK") != std::string::npos);

        srv.publish_state(tag_json("LIVE"));
        CHECK(body_of(http_request(live_port, "GET", "/api/state")) == tag_json("LIVE"));

        srv.stop();
        srv.publish_state(tag_json("AFTER_STOP"));

        // A restart begins from a clean telemetry document
        const int live_port2 = start_test_server(srv, live_cfg, 21790);
        CHECK(body_of(http_request(live_port2, "GET", "/api/state")) == "{}");
        srv.stop();

        blocker.stop();
    }

    // CORS reflection omission on 400/403/cross-site OPTIONS, CORP on all POST API responses,
    // non-OPTIONS asterisk-form 400, and case-insensitive RFC 3986 loopback Origin
    {
        StreamServer srv;
        ServerConfig scfg;
        const int port = start_test_server(srv, scfg, 21810);

        const std::string spoof_hdr = "Origin: http://localhost:8788\r\nSec-Fetch-Site: cross-site\r\n";
        for (const char* get_path : {"/video", "/snapshot.jpg", "/api/events", "/api/state"}) {
            const std::string r = http_request(port, "GET", get_path, spoof_hdr);
            CHECK(r.find("403 Forbidden") != std::string::npos);
            CHECK(r.find("Access-Control-Allow-Origin:") == std::string::npos);
            CHECK(r.find("Cross-Origin-Resource-Policy: same-site\r\n") != std::string::npos);
        }
        for (const char* post_path : {"/api/control?stylize=0", "/api/control?style=shinkai",
                                      "/api/control", "/api/control?bogus=1"}) {
            const std::string r = http_request(port, "POST", post_path, spoof_hdr);
            CHECK(r.find("403 Forbidden") != std::string::npos);
            CHECK(r.find("Access-Control-Allow-Origin:") == std::string::npos);
            CHECK(r.find("Cross-Origin-Resource-Policy: same-site\r\n") != std::string::npos);
        }
        CHECK(!take_any(srv));

        const std::string h400_missing = raw_http_request(
            port, "GET /health HTTP/1.1\r\nOrigin: http://localhost:8788\r\nConnection: close\r\n\r\n");
        CHECK(h400_missing.find("400 Bad Request") != std::string::npos);
        CHECK(h400_missing.find("Access-Control-Allow-Origin:") == std::string::npos);

        const std::string h400_dup = raw_http_request(
            port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nHost: localhost\r\n"
                  "Origin: http://localhost:8788\r\nConnection: close\r\n\r\n");
        CHECK(h400_dup.find("400 Bad Request") != std::string::npos);
        CHECK(h400_dup.find("Access-Control-Allow-Origin:") == std::string::npos);

        const std::string h403_evil = raw_http_request(
            port, "GET /health HTTP/1.1\r\nHost: evil.example\r\n"
                  "Origin: http://localhost:8788\r\nConnection: close\r\n\r\n");
        CHECK(h403_evil.find("403 Forbidden") != std::string::npos);
        CHECK(h403_evil.find("Access-Control-Allow-Origin:") == std::string::npos);

        const std::string opt_xsite = http_request(port, "OPTIONS", "/api/control?stylize=0", spoof_hdr);
        CHECK(opt_xsite.find("204 No Content") != std::string::npos);
        CHECK(opt_xsite.find("Access-Control-Allow-Origin:") == std::string::npos);

        const std::string opt_ok = http_request(
            port, "OPTIONS", "/api/control?stylize=0",
            "Origin: http://127.0.0.1:8788\r\nSec-Fetch-Site: same-origin\r\n");
        CHECK(opt_ok.find("204 No Content") != std::string::npos);
        CHECK(opt_ok.find("Access-Control-Allow-Origin: http://127.0.0.1:8788\r\n") != std::string::npos);
        CHECK(!take_any(srv));

        for (const char* post_path : {"/api/control?stylize=0", "/api/control?style=shinkai",
                                      "/api/control?strength=0.5&mirror=1", "/api/control?background=soft"}) {
            const std::string r204 = http_request(port, "POST", post_path);
            CHECK(r204.find("204 No Content") != std::string::npos);
            CHECK(r204.find("Cross-Origin-Resource-Policy: same-site\r\n") != std::string::npos);

            const std::string r405 = http_request(port, "GET", post_path);
            CHECK(r405.find("405 Method Not Allowed") != std::string::npos);
            CHECK(r405.find("Cross-Origin-Resource-Policy: same-site\r\n") != std::string::npos);
        }
        CHECK(take_any(srv));
        const std::string r400_ctl = http_request(port, "POST", "/api/control?stylize=maybe");
        CHECK(r400_ctl.find("400 Bad Request") != std::string::npos);
        CHECK(r400_ctl.find("Cross-Origin-Resource-Policy: same-site\r\n") != std::string::npos);
        CHECK(r400_ctl.find(R"({"ok":false,"error":"invalid_control_params"})") != std::string::npos);
        CHECK(!take_any(srv));

        CHECK(http_request(port, "GET", "/health").find("Cross-Origin-Resource-Policy:") == std::string::npos);
        CHECK(http_request(port, "GET", "/api/status").find("Cross-Origin-Resource-Policy:") == std::string::npos);

        CHECK(raw_http_request(port, "GET * HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
                  .find("400 Bad Request") != std::string::npos);
        CHECK(raw_http_request(port, "POST * HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
                  .find("400 Bad Request") != std::string::npos);
        CHECK(raw_http_request(port, "OPTIONS * HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
                  .find("204 No Content") != std::string::npos);

        for (const char* upper_orig : {"HTTP://LOCALHOST:8788", "http://LOCALHOST", "HTTP://127.0.0.1"}) {
            const std::string hdr = std::string("Origin: ") + upper_orig + "\r\n";
            const std::string upper_origin = http_request(port, "POST", "/api/control?stylize=1", hdr);
            CHECK(upper_origin.find("204 No Content") != std::string::npos);
            CHECK(upper_origin.find(std::string("Access-Control-Allow-Origin: ") + upper_orig + "\r\n") !=
                  std::string::npos);
            CHECK(take_any(srv));
        }

        srv.stop();
    }
}

void test_head_errors_route_aliases_eaddrinuse_and_stress() {
    // Body-less HEAD error responses (400 malformed/missing/dup Host, 403 bad Host, 404, 503 no frame yet)
    {
        StreamServer srv;
        ServerConfig scfg;
        const int port = start_test_server(srv, scfg, 21860);

        auto check_bodyless_head = [](const std::string& resp, const char* expected_status) {
            CHECK(resp.find(expected_status) != std::string::npos);
            const size_t sep = resp.find("\r\n\r\n");
            CHECK(sep != std::string::npos && sep + 4 == resp.size());
        };

        check_bodyless_head(
            raw_http_request(port, "HEAD /health HTTP/1.1\r\nHost: 127.0.0.1\r\nBad : header\r\n\r\n"),
            "400 Bad Request");
        check_bodyless_head(
            raw_http_request(port, "HEAD /health HTTP/1.1\r\nConnection: close\r\n\r\n"),
            "400 Bad Request");
        check_bodyless_head(
            raw_http_request(port, "HEAD /health HTTP/1.1\r\nHost: 127.0.0.1\r\nHost: localhost\r\n"
                                   "Connection: close\r\n\r\n"),
            "400 Bad Request");
        check_bodyless_head(
            raw_http_request(port, "HEAD /health HTTP/1.1\r\nHost: evil.example\r\nConnection: close\r\n\r\n"),
            "403 Forbidden");
        check_bodyless_head(
            http_request(port, "HEAD", "/no-such-route"),
            "404 Not Found");
        check_bodyless_head(http_request(port, "HEAD", "/snapshot.jpg"), "503 Service Unavailable");
        srv.stop();
    }

    // Page route aliases (/, /camera, /camera.html), /camera.mjpg, and live /api/state
    {
        StreamServer srv;
        ServerConfig scfg;
        const int port = start_test_server(srv, scfg, 21900);

        for (const char* alias : {"/", "/camera", "/camera.html"}) {
            const std::string g = http_request(port, "GET", alias);
            CHECK(g.find("200 OK") != std::string::npos);
            CHECK(g.find("Content-Type: text/html; charset=utf-8\r\n") != std::string::npos);
            CHECK(g.find("<title>anime-cam</title>") != std::string::npos);
            CHECK(g.find("/api/events") != std::string::npos);
            CHECK(g.find("beforeunload") == std::string::npos);
            CHECK(g.find("Content-Length: " + std::to_string(kCameraPageHtml.size()) + "\r\n") !=
                  std::string::npos);
            const std::string h = http_request(port, "HEAD", alias);
            CHECK(h.find("200 OK") != std::string::npos);
            CHECK(h.find("Content-Length: " + std::to_string(kCameraPageHtml.size()) + "\r\n") !=
                  std::string::npos);
            const size_t sep = h.find("\r\n\r\n");
            CHECK(sep != std::string::npos && sep + 4 == h.size());
        }

        srv.publish_state(R"({"fps":30.0,"style":"shinkai","face":true})");
        const std::string live_state = http_request(port, "GET", "/api/state");
        CHECK(live_state.find("200 OK") != std::string::npos);
        CHECK(live_state.find("Content-Type: application/json\r\n") != std::string::npos);
        CHECK(live_state.find("Cross-Origin-Resource-Policy: same-site\r\n") != std::string::npos);
        CHECK(live_state.find("\"style\":\"shinkai\"") != std::string::npos);


        int mfd = connect_local(port);
        CHECK(mfd >= 0);
        const std::string mreq = "GET /camera.mjpg HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
        CHECK(::send(mfd, mreq.data(), mreq.size(), MSG_NOSIGNAL) == static_cast<ssize_t>(mreq.size()));
        for (int i = 0; i < 40 && srv.video_client_count() == 0; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        CHECK(srv.video_client_count() == 1);
        const std::vector<uint8_t> mjpg = {0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, 0x55, 0xFF, 0xD9};
        srv.publish_video(mjpg);
        const std::string expected_part =
            "--frame\r\nContent-Type: image/jpeg\r\nContent-Length: 9\r\n\r\n" +
            std::string(reinterpret_cast<const char*>(mjpg.data()), mjpg.size()) + "\r\n";
        std::string mrecv;
        char mbuf[1024];
        for (int i = 0; i < 16 && mrecv.find(expected_part) == std::string::npos; ++i) {
            const ssize_t n = ::recv(mfd, mbuf, sizeof(mbuf), 0);
            if (n <= 0) break;
            mrecv.append(mbuf, static_cast<size_t>(n));
        }
        CHECK(mrecv.find("200 OK") != std::string::npos);
        CHECK(mrecv.find("multipart/x-mixed-replace; boundary=frame") != std::string::npos);
        CHECK(mrecv.find("Cross-Origin-Resource-Policy: same-site\r\n") != std::string::npos);
        CHECK(mrecv.find(expected_part) != std::string::npos);
        ::close(mfd);
        srv.stop();
    }

    // Explicit EADDRINUSE start() failure verifying false return, untouched state, and clean stop()
    {
        StreamServer blocker;
        ServerConfig bcfg;
        const int occupied_port = start_test_server(blocker, bcfg, 21930);

        StreamServer srv;
        ServerConfig ecfg;
        ecfg.host = "127.0.0.1";
        ecfg.port = occupied_port;
        std::string err;
        CHECK(!srv.start(ecfg, err));
        CHECK(!err.empty() && err.find("bind(") != std::string::npos);
        CHECK(!srv.wants_video_frame());
        srv.stop();
        srv.stop();
        CHECK(http_request(occupied_port, "GET", "/health").find("200 OK") != std::string::npos);

        blocker.stop();
    }

    // Bounded (~200 ms) multi-producer / multi-client concurrency stress test + clean stop()
    {
        StreamServer srv;
        ServerConfig scfg;
        const int port = start_test_server(srv, scfg, 21960);

        std::atomic<bool> stop_stress{false};
        const std::vector<uint8_t> frame_jpg = {0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, 0x33, 0x44, 0xFF, 0xD9};

        std::thread prod_state([&]() {
            uint64_t seq = 0;
            while (!stop_stress.load(std::memory_order_relaxed)) {
                srv.publish_state("{\"fps\":30.0,\"face\":" + std::string(seq % 2 == 0 ? "true" : "false") +
                                  ",\"seq\":" + std::to_string(seq) + "}");
                if (seq % 16 == 0) {
                    srv.set_info_json("{\"ok\":true,\"styles\":[\"shinkai\"],\"seq\":" + std::to_string(seq) + "}");
                }
                ++seq;
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
        });

        std::thread prod_video([&]() {
            while (!stop_stress.load(std::memory_order_relaxed)) {
                srv.publish_video(frame_jpg);
                (void)take_any(srv);
                std::this_thread::sleep_for(std::chrono::milliseconds(4));
            }
        });

        std::thread http_client([&]() {
            const char* get_paths[] = {"/health", "/api/status", "/api/state", "/camera", "/snapshot.jpg"};
            size_t idx = 0;
            while (!stop_stress.load(std::memory_order_relaxed)) {
                const std::string resp = http_request(port, "GET", get_paths[idx % 5]);
                CHECK(resp.find("200 OK") != std::string::npos ||
                      resp.find("503 Service Unavailable") != std::string::npos);
                if (idx % 3 == 0) {
                    const std::string pr = http_request(port, "POST", "/api/control?strength=0.5&mirror=1");
                    CHECK(pr.find("204 No Content") != std::string::npos);
                }
                ++idx;
            }
        });

        std::thread stream_client([&]() {
            while (!stop_stress.load(std::memory_order_relaxed)) {
                int sfd = connect_local(port, 1);
                if (sfd >= 0) {
                    const std::string req = "GET /api/events HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
                    if (::send(sfd, req.data(), req.size(), MSG_NOSIGNAL) == static_cast<ssize_t>(req.size())) {
                        char buf[1024];
                        (void)::recv(sfd, buf, sizeof(buf), 0);
                    }
                    ::close(sfd);
                }
                int vfd = connect_local(port, 1);
                if (vfd >= 0) {
                    const std::string vreq = "GET /video HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
                    if (::send(vfd, vreq.data(), vreq.size(), MSG_NOSIGNAL) == static_cast<ssize_t>(vreq.size())) {
                        char buf[1024];
                        (void)::recv(vfd, buf, sizeof(buf), 0);
                    }
                    ::close(vfd);
                }
            }
        });

        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        stop_stress.store(true, std::memory_order_relaxed);
        http_client.join();
        stream_client.join();
        prod_state.join();
        prod_video.join();

        const auto s0 = std::chrono::steady_clock::now();
        srv.stop();
        const auto stop_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                 std::chrono::steady_clock::now() - s0)
                                 .count();
        CHECK(stop_ms < 1000);
        CHECK(srv.video_client_count() == 0);
        CHECK(srv.sse_client_count() == 0);
    }
}

void test_cross_site_acao_rebind_and_header_timeouts() {
    // Cross-site loopback-Origin ACAO omission on 405/404/open routes & CORP on protected GET 405s
    {
        StreamServer srv;
        ServerConfig scfg;
        const int port = start_test_server(srv, scfg, 21980);

        const std::string xsite_hdr = "Origin: http://localhost:8788\r\nSec-Fetch-Site: cross-site\r\n";
        const std::string same_hdr = "Origin: http://localhost:8788\r\nSec-Fetch-Site: same-origin\r\n";

        for (const char* open_path : {"/health", "/api/status", "/", "/camera", "/camera.html"}) {
            const std::string rx = http_request(port, "GET", open_path, xsite_hdr);
            CHECK(rx.find("200 OK") != std::string::npos);
            CHECK(rx.find("Access-Control-Allow-Origin:") == std::string::npos);

            const std::string rs = http_request(port, "GET", open_path, same_hdr);
            CHECK(rs.find("200 OK") != std::string::npos);
            CHECK(rs.find("Access-Control-Allow-Origin: http://localhost:8788\r\n") != std::string::npos);

            const std::string r405x = http_request(port, "POST", open_path, xsite_hdr);
            CHECK(r405x.find("405 Method Not Allowed") != std::string::npos);
            CHECK(r405x.find("Access-Control-Allow-Origin:") == std::string::npos);
            CHECK(r405x.find("Cross-Origin-Resource-Policy:") == std::string::npos);
        }

        {
            const std::string r404x = http_request(port, "GET", "/does-not-exist", xsite_hdr);
            CHECK(r404x.find("404 Not Found") != std::string::npos);
            CHECK(r404x.find("Access-Control-Allow-Origin:") == std::string::npos);

            const std::string r404s = http_request(port, "GET", "/does-not-exist", same_hdr);
            CHECK(r404s.find("404 Not Found") != std::string::npos);
            CHECK(r404s.find("Access-Control-Allow-Origin: http://localhost:8788\r\n") != std::string::npos);
        }

        for (const char* prot_get : {"/video", "/stream", "/camera.mjpg", "/snapshot.jpg",
                                     "/api/events", "/api/state"}) {
            const std::string r405x = http_request(port, "POST", prot_get, xsite_hdr);
            CHECK(r405x.find("405 Method Not Allowed") != std::string::npos);
            CHECK(r405x.find("Cross-Origin-Resource-Policy: same-site\r\n") != std::string::npos);
            CHECK(r405x.find("Access-Control-Allow-Origin:") == std::string::npos);

            const std::string r405s = http_request(port, "POST", prot_get, same_hdr);
            CHECK(r405s.find("405 Method Not Allowed") != std::string::npos);
            CHECK(r405s.find("Cross-Origin-Resource-Policy: same-site\r\n") != std::string::npos);
            CHECK(r405s.find("Access-Control-Allow-Origin: http://localhost:8788\r\n") != std::string::npos);
        }
        srv.stop();
    }

    // Live-server EADDRINUSE preservation when rebinding to a busy different port,
    // plus successful rebind to a free different port and exact same-port restart
    {
        StreamServer blocker;
        ServerConfig bcfg;
        const int busy_port = start_test_server(blocker, bcfg, 22010);

        StreamServer srv;
        ServerConfig live_cfg;
        const int live_port = start_test_server(srv, live_cfg, busy_port + 2);
        CHECK(http_request(live_port, "GET", "/health").find("200 OK") != std::string::npos);
        srv.publish_state(tag_json("SURVIVES_FAILED_REBIND"));

        ServerConfig busy_rebind = live_cfg;
        busy_rebind.port = busy_port;
        std::string err;
        CHECK(!srv.start(busy_rebind, err));
        CHECK(err.find("bind(") != std::string::npos);
        CHECK(srv.base_url() == "http://127.0.0.1:" + std::to_string(live_port) + "/");
        CHECK(http_request(live_port, "GET", "/health").find("200 OK") != std::string::npos);
        CHECK(body_of(http_request(live_port, "GET", "/api/state")) == tag_json("SURVIVES_FAILED_REBIND"));

        ServerConfig new_cfg = live_cfg;
        const int new_port = start_test_server(srv, new_cfg, live_port + 2);
        CHECK(new_port != live_port);
        CHECK(http_request(new_port, "GET", "/health").find("200 OK") != std::string::npos);

        new_cfg.port = new_port;
        CHECK(srv.start(new_cfg, err));
        CHECK(http_request(new_port, "GET", "/health").find("200 OK") != std::string::npos);

        srv.stop();
        blocker.stop();
    }

    // Body-less HEAD 431, mid-header EOF 400, HEAD * HTTP/1.1 400, and 500ms first-byte idle timeout
    {
        StreamServer srv;
        ServerConfig scfg;
        const int port = start_test_server(srv, scfg, 22040);

        auto check_zero_body_head = [](const std::string& resp, const char* expected_status) {
            CHECK(resp.find(expected_status) != std::string::npos);
            const size_t sep = resp.find("\r\n\r\n");
            CHECK(sep != std::string::npos && sep + 4 == resp.size());
        };

        std::string huge_head = "HEAD /health HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Pad: ";
        huge_head.append(9000, 'h');
        huge_head += "\r\n\r\n";
        check_zero_body_head(raw_http_request(port, huge_head), "431 Request Header Fields Too Large");

        check_zero_body_head(
            raw_http_request(port, "HEAD /health HTTP/1.1\r\nHost: 127.0.0.1", true),
            "400 Bad Request");

        check_zero_body_head(
            raw_http_request(port, "HEAD * HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n"),
            "400 Bad Request");

        const std::string heads_bad =
            raw_http_request(port, "HEADS * HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
        CHECK(heads_bad.find("400 Bad Request") != std::string::npos);
        CHECK(heads_bad.find("\r\n\r\nBad Request") != std::string::npos);

        {
            int idle_fd = connect_local(port);
            CHECK(idle_fd >= 0);
            const auto t0 = std::chrono::steady_clock::now();
            char b = 0;
            const ssize_t n = ::recv(idle_fd, &b, 1, 0);
            const auto idle_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                     std::chrono::steady_clock::now() - t0)
                                     .count();
            CHECK(n == 0);
            CHECK(idle_ms >= 400 && idle_ms < 1200);
            ::close(idle_fd);
        }

        {
            int slow_fd = connect_local(port);
            CHECK(slow_fd >= 0);
            const char part1[] = "GET /hea";
            const char part2[] = "lth HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
            CHECK(::send(slow_fd, part1, sizeof(part1) - 1, MSG_NOSIGNAL) ==
                  static_cast<ssize_t>(sizeof(part1) - 1));
            std::this_thread::sleep_for(std::chrono::milliseconds(650));
            CHECK(::send(slow_fd, part2, sizeof(part2) - 1, MSG_NOSIGNAL) ==
                  static_cast<ssize_t>(sizeof(part2) - 1));
            std::string resp;
            char buf[1024];
            while (true) {
                const ssize_t n = ::recv(slow_fd, buf, sizeof(buf), 0);
                if (n <= 0) break;
                resp.append(buf, static_cast<size_t>(n));
            }
            ::close(slow_fd);
            CHECK(resp.find("200 OK") != std::string::npos);
        }

        srv.stop();
    }
}

void test_wildcard_rebind_slow_loris_and_publisher_guards() {
    // Live 127.0.0.1:P <-> 0.0.0.0:P rebind + non-loopback EADDRNOTAVAIL probe preservation
    {
        StreamServer srv;
        ServerConfig cfg;
        cfg.host = "127.0.0.1";
        const int port = start_test_server(srv, cfg, 22100);
        CHECK(srv.base_url() == "http://127.0.0.1:" + std::to_string(port) + "/");
        CHECK(http_request(port, "GET", "/health").find("200 OK") != std::string::npos);

        std::string err;
        cfg.host = "0.0.0.0";
        cfg.port = port;
        CHECK(srv.start(cfg, err));
        CHECK(srv.base_url() == "http://0.0.0.0:" + std::to_string(port) + "/");
        CHECK(raw_http_request(port, "GET /health HTTP/1.1\r\nHost: 192.168.1.50:" + std::to_string(port) +
                                         "\r\nConnection: close\r\n\r\n")
                  .find("200 OK") != std::string::npos);

        ServerConfig bad_ip_cfg = cfg;
        bad_ip_cfg.host = "192.0.2.1";
        err.clear();
        CHECK(!srv.start(bad_ip_cfg, err));
        CHECK(err.find("bind(192.0.2.1:" + std::to_string(port) + ") failed:") != std::string::npos);
        CHECK(srv.base_url() == "http://0.0.0.0:" + std::to_string(port) + "/");
        CHECK(raw_http_request(port, "GET /health HTTP/1.1\r\nHost: 192.168.1.50:" + std::to_string(port) +
                                         "\r\nConnection: close\r\n\r\n")
                  .find("200 OK") != std::string::npos);

        cfg.host = "127.0.0.1";
        err.clear();
        CHECK(srv.start(cfg, err));
        CHECK(srv.base_url() == "http://127.0.0.1:" + std::to_string(port) + "/");
        CHECK(http_request(port, "GET", "/health").find("200 OK") != std::string::npos);
        CHECK(raw_http_request(port, "GET /health HTTP/1.1\r\nHost: 192.168.1.50:" + std::to_string(port) +
                                         "\r\nConnection: close\r\n\r\n")
                  .find("403 Forbidden") != std::string::npos);

        srv.stop();
    }

    // 2000ms total-header slow-loris timeout closing incomplete header without blocking /health
    {
        StreamServer srv;
        ServerConfig scfg;
        const int port = start_test_server(srv, scfg, 22140);

        int slow_fd = connect_local(port, 4);
        CHECK(slow_fd >= 0);
        const auto t0 = std::chrono::steady_clock::now();
        const char part1[] = "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Slow: a";
        CHECK(::send(slow_fd, part1, sizeof(part1) - 1, MSG_NOSIGNAL) ==
              static_cast<ssize_t>(sizeof(part1) - 1));

        {
            const auto h0 = std::chrono::steady_clock::now();
            CHECK(http_request(port, "GET", "/health").find("200 OK") != std::string::npos);
            const auto h_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                  std::chrono::steady_clock::now() - h0)
                                  .count();
            CHECK(h_ms < 250);
        }

        std::this_thread::sleep_for(std::chrono::milliseconds(700));
        const char trickle = 'b';
        CHECK(::send(slow_fd, &trickle, 1, MSG_NOSIGNAL) == 1);
        CHECK(http_request(port, "GET", "/health").find("200 OK") != std::string::npos);

        char buf[64];
        const ssize_t n = ::recv(slow_fd, buf, sizeof(buf), 0);
        const auto total_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                  std::chrono::steady_clock::now() - t0)
                                  .count();
        CHECK(n == 0);
        CHECK(total_ms >= 1850 && total_ms < 3500);
        ::close(slow_fd);

        CHECK(http_request(port, "GET", "/health").find("200 OK") != std::string::npos);
        srv.stop();
    }

    // HTTP/1.0 missing-Host + non-loopback Origin on a 0.0.0.0 server returning 403 Forbidden
    {
        StreamServer srv;
        ServerConfig scfg;
        scfg.host = "0.0.0.0";
        const int port = start_test_server(srv, scfg, 22180);

        const std::string bad_origin = "Origin: http://192.168.1.50:" + std::to_string(port) + "\r\n";

        const std::string post_resp = raw_http_request(
            port, "POST /api/control?stylize=0 HTTP/1.0\r\n" + bad_origin + "\r\n");
        CHECK(post_resp.find("403 Forbidden") != std::string::npos);
        CHECK(post_resp.find(R"({"ok":false,"error":"cross_origin_forbidden"})") != std::string::npos);
        CHECK(post_resp.find("Cross-Origin-Resource-Policy: same-site\r\n") != std::string::npos);
        CHECK(post_resp.find("Access-Control-Allow-Origin:") == std::string::npos);
        CHECK(!take_any(srv));

        const std::string state_resp = raw_http_request(
            port, "GET /api/state HTTP/1.0\r\n" + bad_origin + "\r\n");
        CHECK(state_resp.find("403 Forbidden") != std::string::npos);
        CHECK(state_resp.find(R"({"ok":false,"error":"cross_origin_forbidden"})") != std::string::npos);
        CHECK(state_resp.find("Cross-Origin-Resource-Policy: same-site\r\n") != std::string::npos);
        CHECK(state_resp.find("Access-Control-Allow-Origin:") == std::string::npos);

        const std::string snap_resp = raw_http_request(
            port, "GET /snapshot.jpg HTTP/1.0\r\nOrigin: http://evil.example\r\n\r\n");
        CHECK(snap_resp.find("403 Forbidden") != std::string::npos);
        CHECK(snap_resp.find(R"({"ok":false,"error":"cross_origin_forbidden"})") != std::string::npos);
        CHECK(snap_resp.find("Cross-Origin-Resource-Policy: same-site\r\n") != std::string::npos);
        CHECK(snap_resp.find("Access-Control-Allow-Origin:") == std::string::npos);

        srv.stop();
    }

    // Body-less HEAD 405 responses with Allow: POST and CORP on POST /api/control
    {
        StreamServer srv;
        ServerConfig scfg;
        const int port = start_test_server(srv, scfg, 22220);

        for (const char* post_path : {"/api/control", "/api/control?stylize=0",
                                      "/api/control?style=shinkai", "/api/control?bogus"}) {
            const std::string h405 = http_request(port, "HEAD", post_path);
            CHECK(h405.find("405 Method Not Allowed") != std::string::npos);
            CHECK(h405.find("Allow: POST\r\n") != std::string::npos);
            CHECK(h405.find("Cross-Origin-Resource-Policy: same-site\r\n") != std::string::npos);
            const size_t sep = h405.find("\r\n\r\n");
            CHECK(sep != std::string::npos && sep + 4 == h405.size());
        }
        CHECK(!take_any(srv));

        srv.stop();
    }

    // Publisher lifecycle guards: nothing published while stopped is retained or served
    {
        StreamServer srv;
        ServerConfig scfg;
        const int port = start_test_server(srv, scfg, 22260);

        srv.publish_state({});
        CHECK(body_of(http_request(port, "GET", "/api/state")) == "{}");

        srv.publish_state(tag_json("RUNNING"));
        CHECK(body_of(http_request(port, "GET", "/api/state")) == tag_json("RUNNING"));

        // A control request left pending across a restart must not leak into the next run
        CHECK(http_request(port, "POST", "/api/control?stylize=0").find("204 No Content") != std::string::npos);

        srv.stop();
        CHECK(!srv.wants_video_frame());
        srv.publish_state(tag_json("STOPPED"));
        srv.publish_video({0xFF, 0xD8, 0xFF, 0xD9});
        CHECK(srv.video_client_count() == 0 && srv.sse_client_count() == 0);

        const int port2 = start_test_server(srv, scfg, 22280);
        CHECK(!take_any(srv));
        CHECK(body_of(http_request(port2, "GET", "/api/state")) == "{}");
        CHECK(http_request(port2, "GET", "/snapshot.jpg").find("503 Service Unavailable") != std::string::npos);
        srv.stop();
    }
}

void test_burst_saturation_and_stop_drain() {
    const size_t fds_before = count_open_fds();

    StreamServer srv;
    ServerConfig scfg;
    const int port = start_test_server(srv, scfg, 22300);

    constexpr size_t kPinWorkers = 8;
    constexpr size_t kBurstClients = 48; // 8 pinned + 48 burst = 56 > 40 (8 workers + 32 queue)
    const std::string partial_req = "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n";
    const std::string full_req =
        "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";

    std::vector<int> blockers;
    blockers.reserve(kPinWorkers);
    for (size_t i = 0; i < kPinWorkers; ++i) {
        const int fd = connect_local(port, 3);
        CHECK(fd >= 0);
        CHECK(::send(fd, partial_req.data(), partial_req.size(), MSG_NOSIGNAL) ==
              static_cast<ssize_t>(partial_req.size()));
        blockers.push_back(fd);
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(40));

    std::vector<int> burst_fds;
    burst_fds.reserve(kBurstClients);
    for (size_t i = 0; i < kBurstClients; ++i) {
        const int fd = connect_local(port, 3);
        CHECK(fd >= 0);
        (void)::send(fd, full_req.data(), full_req.size(), MSG_NOSIGNAL);
        burst_fds.push_back(fd);
    }

    // Time-bounded (not iteration-bounded): poll() returns immediately once the first overflow
    // socket is closed, so an iteration cap would expire before a loaded accept loop drains the burst.
    size_t dropped_early = 0;
    const auto drop_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(1000);
    while (dropped_early < 12 && std::chrono::steady_clock::now() < drop_deadline) {
        std::vector<pollfd> pfds(burst_fds.size());
        for (size_t i = 0; i < burst_fds.size(); ++i) {
            pfds[i] = {burst_fds[i], POLLIN, 0};
        }
        (void)::poll(pfds.data(), static_cast<nfds_t>(pfds.size()), 10);
        dropped_early = 0;
        for (const auto& p : pfds) {
            if ((p.revents & (POLLIN | POLLHUP | POLLERR)) != 0) {
                ++dropped_early;
            }
        }
        if (dropped_early < 12) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
    }
    CHECK(dropped_early >= 8);

    for (int fd : blockers) {
        const char end_hdr[] = "\r\n";
        CHECK(::send(fd, end_hdr, 2, MSG_NOSIGNAL) == 2);
    }
    for (int fd : blockers) {
        std::string resp;
        char buf[1024];
        while (true) {
            const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
            if (n > 0) {
                resp.append(buf, static_cast<size_t>(n));
            } else if (n < 0 && errno == EINTR) {
                continue;
            } else {
                break;
            }
        }
        ::close(fd);
        CHECK(resp.find("200 OK") != std::string::npos);
    }
    blockers.clear();

    size_t burst_ok = 0;
    size_t burst_dropped = 0;
    for (int fd : burst_fds) {
        std::string resp;
        char buf[1024];
        while (true) {
            const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
            if (n > 0) {
                resp.append(buf, static_cast<size_t>(n));
            } else if (n < 0 && errno == EINTR) {
                continue;
            } else {
                break;
            }
        }
        ::close(fd);
        if (resp.empty()) {
            ++burst_dropped;
        } else {
            CHECK(resp.find("200 OK") != std::string::npos);
            ++burst_ok;
        }
    }
    burst_fds.clear();
    CHECK(burst_ok + burst_dropped == kBurstClients);
    CHECK(burst_dropped >= 8);
    CHECK(burst_ok >= 24);

    for (int i = 0; i < 4; ++i) {
        CHECK(http_request(port, "GET", "/health").find("200 OK") != std::string::npos);
    }

    for (size_t i = 0; i < kPinWorkers; ++i) {
        const int fd = connect_local(port, 3);
        CHECK(fd >= 0);
        CHECK(::send(fd, partial_req.data(), partial_req.size(), MSG_NOSIGNAL) ==
              static_cast<ssize_t>(partial_req.size()));
        blockers.push_back(fd);
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(30));

    constexpr size_t kDrainClients = 24;
    std::vector<int> drain_fds;
    drain_fds.reserve(kDrainClients);
    for (size_t i = 0; i < kDrainClients; ++i) {
        const int fd = connect_local(port, 3);
        CHECK(fd >= 0);
        (void)::send(fd, full_req.data(), full_req.size(), MSG_NOSIGNAL);
        drain_fds.push_back(fd);
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(30));

    const auto s0 = std::chrono::steady_clock::now();
    srv.stop();
    const auto stop_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                             std::chrono::steady_clock::now() - s0)
                             .count();
    CHECK(stop_ms < 1000);

    auto close_after_eof = [](const std::vector<int>& fds) {
        char buf[256];
        for (int fd : fds) {
            while (true) {
                const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
                if (n > 0) continue;
                if (n < 0 && errno == EINTR) continue;
                break;
            }
            ::close(fd);
        }
    };
    close_after_eof(blockers);
    close_after_eof(drain_fds);

    CHECK(count_open_fds() == fds_before);
}

void test_info_json_status_routes() {
    StreamServer srv;
    ServerConfig scfg;

    // Info set before start() is retained and served
    const std::string info =
        R"({"ok":true,"name":"anime-cam","version":"0.1.0","styles":["shinkai","hayao"],"backend":"vulkan"})";
    srv.set_info_json(info);
    const int port = start_test_server(srv, scfg, 22340);

    for (const char* path : {"/health", "/api/status", "/api/status?t=1"}) {
        const std::string r = http_request(port, "GET", path);
        CHECK(r.find("200 OK") != std::string::npos);
        CHECK(r.find("Content-Type: application/json\r\n") != std::string::npos);
        CHECK(r.find("Content-Length: " + std::to_string(info.size()) + "\r\n") != std::string::npos);
        CHECK(r.find("Cache-Control: no-store, no-cache\r\n") != std::string::npos);
        CHECK(body_of(r) == info);

        const std::string h = http_request(port, "HEAD", path);
        CHECK(h.find("200 OK") != std::string::npos);
        CHECK(h.find("Content-Length: " + std::to_string(info.size()) + "\r\n") != std::string::npos);
        CHECK(is_bodyless(h));
    }

    // Live update, then empty -> built-in default
    srv.set_info_json(R"({"ok":true,"styles":["a"]})");
    CHECK(body_of(http_request(port, "GET", "/api/status")) == R"({"ok":true,"styles":["a"]})");
    srv.set_info_json({});
    CHECK(body_of(http_request(port, "GET", "/health")) == R"({"ok":true,"styles":[]})");

    // Info survives a stop()/start() cycle (unlike telemetry)
    srv.set_info_json(info);
    srv.publish_state(tag_json("TELEMETRY"));
    srv.stop();
    const int port2 = start_test_server(srv, scfg, 22360);
    CHECK(body_of(http_request(port2, "GET", "/api/status")) == info);
    CHECK(body_of(http_request(port2, "GET", "/api/state")) == "{}");
    srv.stop();

    // A never-configured server serves the default document
    StreamServer fresh;
    const int port3 = start_test_server(fresh, scfg, 22380);
    CHECK(body_of(http_request(port3, "GET", "/api/status")) == R"({"ok":true,"styles":[]})");
    fresh.stop();
}

void test_state_and_events_routes() {
    StreamServer srv;
    ServerConfig scfg;
    const int port = start_test_server(srv, scfg, 22400);

    // Initial state document
    {
        const std::string r = http_request(port, "GET", "/api/state");
        CHECK(r.find("200 OK") != std::string::npos);
        CHECK(r.find("Content-Type: application/json\r\n") != std::string::npos);
        CHECK(r.find("Cross-Origin-Resource-Policy: same-site\r\n") != std::string::npos);
        CHECK(body_of(r) == "{}");
        const std::string h = http_request(port, "HEAD", "/api/state");
        CHECK(h.find("200 OK") != std::string::npos);
        CHECK(h.find("Content-Length: 2\r\n") != std::string::npos);
        CHECK(is_bodyless(h));
    }

    const std::string st1 =
        R"({"fps":29.97,"stylize_ms":12.4,"face":true,"style":"shinkai","backend":"vulkan","stylize":true,"strength":1.0,"mirror":false})";
    srv.publish_state(st1);
    CHECK(body_of(http_request(port, "GET", "/api/state")) == st1);
    CHECK(body_of(http_request(port, "GET", "/api/state?debug=1")) == st1);

    // SSE: headers, initial snapshot event, live events in order, exact framing
    int sfd = connect_local(port);
    CHECK(sfd >= 0);
    const std::string sreq = "GET /api/events HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
    CHECK(::send(sfd, sreq.data(), sreq.size(), MSG_NOSIGNAL) == static_cast<ssize_t>(sreq.size()));
    const std::string init = recv_until_double_lf(sfd);
    CHECK(init.find("HTTP/1.1 200 OK\r\n") == 0);
    CHECK(init.find("Content-Type: text/event-stream") != std::string::npos);
    CHECK(init.find("X-Content-Type-Options: nosniff\r\n") != std::string::npos);
    CHECK(init.find("Cross-Origin-Resource-Policy: same-site\r\n") != std::string::npos);
    CHECK(init.find("Access-Control-Allow-Origin:") == std::string::npos);
    CHECK(init.find("data: " + st1 + "\n\n") != std::string::npos);
    for (int i = 0; i < 40 && srv.sse_client_count() == 0; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    CHECK(srv.sse_client_count() == 1);

    srv.publish_state(tag_json("EV_1"));
    CHECK(recv_until_double_lf(sfd) == "data: " + tag_json("EV_1") + "\n\n");

    // Raw line breaks would terminate the SSE event early: they are flattened to spaces
    srv.publish_state("{\n  \"tag\": \"MULTI\",\r\n  \"n\": 2\n}");
    const std::string flat = "{   \"tag\": \"MULTI\",    \"n\": 2 }";
    CHECK(recv_until_double_lf(sfd) == "data: " + flat + "\n\n");
    CHECK(body_of(http_request(port, "GET", "/api/state")) == flat);

    // Empty publishes are ignored (the last document is kept and nothing is broadcast)
    srv.publish_state({});
    CHECK(body_of(http_request(port, "GET", "/api/state")) == flat);
    srv.publish_state(tag_json("EV_2"));
    CHECK(recv_until_double_lf(sfd) == "data: " + tag_json("EV_2") + "\n\n");

    // stop() closes the stream promptly
    const auto s0 = std::chrono::steady_clock::now();
    srv.stop();
    const auto stop_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                             std::chrono::steady_clock::now() - s0)
                             .count();
    CHECK(stop_ms < 500);
    char eof_buf[64];
    CHECK(::recv(sfd, eof_buf, sizeof(eof_buf), 0) == 0);
    ::close(sfd);
    CHECK(srv.sse_client_count() == 0);
}

void test_control_query_parser() {
    ControlRequest c;
    CHECK(!c.any());

    CHECK(parse_control_query("style=shinkai", c));
    CHECK(c.any() && c.style && *c.style == "shinkai");
    CHECK(!c.stylize && !c.strength && !c.mirror && !c.background && !c.region);

    CHECK(parse_control_query("region=eyes", c));
    CHECK(c.any() && c.region && *c.region == "eyes");
    CHECK(!c.style && !c.stylize && !c.strength && !c.mirror && !c.background);
    CHECK(parse_control_query("region=face&style=3d", c));
    CHECK(c.region && *c.region == "face" && c.style && *c.style == "3d");
    // Like style and background, the name is only checked for syntax here.
    CHECK(parse_control_query("region=whatever", c));
    CHECK(c.region && *c.region == "whatever");

    CHECK(parse_control_query("style=Hayao_v2.1-fp16&stylize=1&strength=0.35&mirror=0&background=soft", c));
    CHECK(c.style && *c.style == "Hayao_v2.1-fp16");
    CHECK(c.stylize && *c.stylize);
    CHECK(c.strength && *c.strength > 0.3499f && *c.strength < 0.3501f);
    CHECK(c.mirror && !*c.mirror);
    CHECK(c.background && *c.background == "soft");

    // A successful parse replaces the whole output (no stale fields survive)
    CHECK(parse_control_query("mirror=1", c));
    CHECK(c.mirror && *c.mirror);
    CHECK(!c.style && !c.stylize && !c.strength && !c.background && !c.region);

    // Empty pairs are tolerated
    CHECK(parse_control_query("&stylize=0&&", c));
    CHECK(c.stylize && !*c.stylize);

    // Name charset and length limits: [A-Za-z0-9_.-]{1,64}
    CHECK(parse_control_query("style=" + std::string(64, 'a'), c));
    CHECK(c.style && c.style->size() == 64);
    CHECK(parse_control_query("background=A-Z_a.z-0.9", c));

    // Strength: strict plain decimal, clamped to 0..1
    struct StrengthCase {
        const char* text;
        float expected;
    };
    for (const StrengthCase sc : {StrengthCase{"0", 0.0f}, StrengthCase{"1", 1.0f}, StrengthCase{"0.5", 0.5f},
                                  StrengthCase{".5", 0.5f}, StrengthCase{"1.", 1.0f}, StrengthCase{"0.0", 0.0f},
                                  StrengthCase{"1.5", 1.0f}, StrengthCase{"7", 1.0f}, StrengthCase{"-0.1", 0.0f},
                                  StrengthCase{"-3", 0.0f}, StrengthCase{"-0", 0.0f},
                                  StrengthCase{"99999999999999999999999999999", 1.0f},
                                  StrengthCase{"0.00000000000000000000000001", 0.0f}}) {
        ControlRequest s;
        CHECK(parse_control_query(std::string("strength=") + sc.text, s));
        CHECK(s.strength.has_value());
        CHECK(*s.strength >= sc.expected - 1e-6f && *s.strength <= sc.expected + 1e-6f);
        CHECK(!std::signbit(*s.strength));
    }

    // Rejections leave the output untouched
    ControlRequest keep;
    CHECK(parse_control_query("style=keep&strength=0.25", keep));
    const std::string too_long = "style=" + std::string(65, 'a');
    const std::string long_number = "strength=0." + std::string(40, '1');
    // Virtual background and face smoothing.
    {
        ControlRequest b;
        CHECK(parse_control_query("backdrop=sakura", b));
        CHECK(b.any() && b.backdrop && *b.backdrop == "sakura" && !b.beauty && !b.beauty_detail && !b.style);
        b = ControlRequest{};
        CHECK(parse_control_query("backdrop=off&beauty=0.5&beauty_detail=0.2", b));
        CHECK(*b.backdrop == "off" && *b.beauty == 0.5f && *b.beauty_detail > 0.19f && *b.beauty_detail < 0.21f);
        // '#' cannot travel in a query: colours arrive percent-encoded and are
        // handed on as "#...".
        b = ControlRequest{};
        CHECK(parse_control_query("backdrop=%2300FF7f", b));
        CHECK(*b.backdrop == "#00FF7f");
        b = ControlRequest{};
        CHECK(parse_control_query("backdrop=%23abc", b));
        CHECK(*b.backdrop == "#abc");
        // The form for hand-written URLs: bare hex digits, no '#' to escape.
        b = ControlRequest{};
        CHECK(parse_control_query("backdrop=ff8800", b));
        CHECK(*b.backdrop == "#ff8800");
        b = ControlRequest{};
        CHECK(parse_control_query("backdrop=F80&style=3d", b));
        CHECK(*b.backdrop == "#F80" && *b.style == "3d");
        // Other lengths of hex digits, and words, stay names for the pipeline to look up.
        for (const char* name : {"ff", "ff88", "ff880", "ff88001", "sakura", "green", "blur", "none", "off",
                                 "image", "f8g"}) {
            b = ControlRequest{};
            CHECK(parse_control_query(std::string("backdrop=") + name, b));
            CHECK(*b.backdrop == name);
        }
        b = ControlRequest{};
        CHECK(parse_control_query("backdrop=blur:2.5", b));
        CHECK(*b.backdrop == "blur:2.5");
        b = ControlRequest{};
        CHECK(parse_control_query("backdrop=image&beauty=7", b));
        CHECK(*b.backdrop == "image" && *b.beauty == 1.0f); // clamped like strength
        b = ControlRequest{};
        CHECK(parse_control_query("beauty=-3", b));
        CHECK(*b.beauty == 0.0f);
        // Nothing that could name a file, and no other escapes.
        for (const char* bad :
             {"backdrop", "backdrop=", "backdrop=room.jpg", "backdrop=/etc/passwd", "backdrop=../room",
              "backdrop=a/b", "backdrop=..", "backdrop=.", "backdrop=%2e%2e%2fx", "backdrop=%2Fetc",
              "backdrop=%23", "backdrop=%2312", "backdrop=%231234", "backdrop=%2300ff0g", "backdrop=%2300ff000",
              "backdrop=%2300ff00.jpg", "backdrop=#00ff00", "backdrop=hex:ff8800", "backdrop=ff8800.jpg",
              "backdrop=blur%3A2", "backdrop=a b", "backdrop=a%20b", "backdrop=a\\b",
              "backdrop=blur:", "backdrop=blur:x", "backdrop=blur:-1", "backdrop=blur:1e3", "backdrop=blur:1:2",
              "backdrop=blur:../x", "backdrop=sky:1", "backdrop=~", "backdrop=a.b",
              "backdrop=aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", "backdrop=a&backdrop=b", "Backdrop=sakura",
              "beauty", "beauty=", "beauty=high", "beauty=1e-1", "beauty=nan", "beauty=0.1&beauty=0.2",
              "beauty_detail=", "beauty_detail=x", "beauty-detail=0.5"}) {
            ControlRequest untouched;
            CHECK(!parse_control_query(bad, untouched));
            CHECK(!untouched.any());
        }
    }

    for (const std::string& bad :
         {std::string(""), std::string("&"), std::string("&&&"), std::string("style"), std::string("style="),
          too_long, std::string("style=a b"), std::string("style=a%20b"), std::string("style=a/b"),
          std::string("style=../x"), std::string("style=a+b"), std::string("style=a,b"),
          std::string("style=\xD1\x8F"), std::string("style=a\"b"), std::string("style=<x>"),
          std::string("background="), std::string("background=so ft"), std::string("background=a;b"),
          std::string("region"), std::string("region="), std::string("region=e yes"),
          std::string("region=eyes&region=face"), std::string("Region=eyes"),
          std::string("stylize"), std::string("stylize="), std::string("stylize=2"),
          std::string("stylize=true"), std::string("stylize=on"), std::string("stylize=01"),
          std::string("stylize=-1"), std::string("stylize= 1"), std::string("mirror=yes"),
          std::string("mirror=10"), std::string("mirror="), std::string("strength"),
          std::string("strength="), std::string("strength=."), std::string("strength=-"),
          std::string("strength=-."), std::string("strength=+0.5"), std::string("strength=0.5.1"),
          std::string("strength=1e-1"), std::string("strength=0x1"), std::string("strength=nan"),
          std::string("strength=inf"), std::string("strength=-inf"), std::string("strength=0,5"),
          std::string("strength= 0.5"), std::string("strength=0.5 "), std::string("strength=0.5f"),
          std::string("strength=--1"), std::string("strength=1-"), long_number,
          std::string("style=a&style=b"), std::string("style=a&style=a"),
          std::string("stylize=1&stylize=1"), std::string("mirror=0&mirror=1"),
          std::string("strength=0.1&strength=0.2"), std::string("background=a&background=b"),
          std::string("bogus=1"), std::string("style=a&bogus=1"), std::string("Style=a"),
          std::string("STYLIZE=1"), std::string("style=ok&stylize=maybe"), std::string("=1"),
          std::string("style=a=b"), std::string("style=a&=")}) {
        CHECK(!parse_control_query(bad, keep));
        CHECK(keep.style && *keep.style == "keep");
        CHECK(keep.strength && *keep.strength > 0.2499f && *keep.strength < 0.2501f);
        CHECK(!keep.stylize && !keep.mirror && !keep.background && !keep.region);
    }
}

// GET /camera/<style>: one page address per configured style, and GET /help.
void test_style_page_routes() {
    StreamServer srv;
    ServerConfig scfg;
    scfg.camera_styles = {"3d", "artstyle", "hand-drawn_v2.1"};
    const int port = start_test_server(srv, scfg, 22380);
    const std::string page(kCameraPageHtml);

    // Known styles serve the camera page itself, with the page security headers; the query
    // belongs to the page and never changes the document.
    for (const char* known : {"/camera/3d", "/camera/artstyle", "/camera/hand-drawn_v2.1",
                              "/camera/artstyle?backdrop=sakura&beauty=0.5&region=face&strength=0.8&fit=cover",
                              "/camera/3d?backdrop=%23ff8800&debug=1", "/camera/3d?bogus=1&style=x"}) {
        const std::string g = http_request(port, "GET", known);
        CHECK(g.find("200 OK") != std::string::npos);
        CHECK(g.find("Content-Type: text/html; charset=utf-8\r\n") != std::string::npos);
        CHECK(g.find("Content-Security-Policy: default-src 'none';") != std::string::npos);
        CHECK(g.find("X-Frame-Options: SAMEORIGIN\r\n") != std::string::npos);
        CHECK(body_of(g) == page);
        const std::string h = http_request(port, "HEAD", known);
        CHECK(h.find("200 OK") != std::string::npos);
        CHECK(h.find("Content-Length: " + std::to_string(page.size()) + "\r\n") != std::string::npos);
        CHECK(is_bodyless(h));
    }

    // Everything else under /camera/ is a 404: unknown names, another case, a trailing
    // slash, nested or escaped paths, the empty name.
    for (const char* unknown : {"/camera/", "/camera/anime", "/camera/design", "/camera/ghibli", "/camera/nope",
                                "/camera/ArtStyle", "/camera/ARTSTYLE", "/camera/3D", "/camera/artstyle/",
                                "/camera/3d/", "/camera//3d", "/camera/3d/x", "/camera/artstyle.html",
                                "/camera/%33d", "/camera/art%73tyle", "/camera/3d%20", "/camera/../camera/3d",
                                "/camera.html/3d", "/camera3d", "/Camera/3d", "/3d", "/camera/hand-drawn"}) {
        const std::string g = http_request(port, "GET", unknown);
        CHECK(g.find("404 Not Found") != std::string::npos);
        CHECK(body_of(g) == "Not Found"); // nothing of the request is echoed
        CHECK(is_bodyless(http_request(port, "HEAD", unknown)));
    }

    // A page is only read: no state-changing method on it, and loading it queues no control.
    for (const char* method : {"POST", "PUT", "DELETE"}) {
        const std::string r = http_request(port, method, "/camera/artstyle?style=3d&mirror=1");
        CHECK(r.find("405 Method Not Allowed") != std::string::npos);
        CHECK(r.find("Allow: GET, HEAD\r\n") != std::string::npos);
    }
    CHECK(!take_any(srv));

    // The page then performs the POST itself, with exactly the values of its address.
    CHECK(http_request(port, "POST",
                       "/api/control?backdrop=sakura&beauty=0.5&region=face&strength=0.8&style=artstyle")
              .find("204 No Content") != std::string::npos);
    ControlRequest c;
    CHECK(srv.take_control(c));
    CHECK(c.style && *c.style == "artstyle" && c.backdrop && *c.backdrop == "sakura");
    CHECK(c.region && *c.region == "face" && c.beauty && *c.beauty == 0.5f);
    CHECK(c.strength && *c.strength > 0.79f && *c.strength < 0.81f);

    // GET /help: the URL list / parameter table page.
    {
        const std::string g = http_request(port, "GET", "/help");
        CHECK(g.find("200 OK") != std::string::npos);
        CHECK(g.find("Content-Security-Policy: default-src 'none';") != std::string::npos);
        CHECK(body_of(g) == std::string(kHelpPageHtml));
        CHECK(is_bodyless(http_request(port, "HEAD", "/help?x=1")));
        CHECK(http_request(port, "POST", "/help").find("405 Method Not Allowed") != std::string::npos);
        for (const char* gone : {"/help/", "/help.html", "/Help"}) {
            CHECK(http_request(port, "GET", gone).find("404 Not Found") != std::string::npos);
        }
    }
    srv.stop();

    // Without configured styles only the plain page addresses exist.
    StreamServer plain;
    ServerConfig plain_cfg;
    const int plain_port = start_test_server(plain, plain_cfg, 22400);
    CHECK(http_request(plain_port, "GET", "/camera").find("200 OK") != std::string::npos);
    for (const char* none : {"/camera/3d", "/camera/artstyle", "/camera/"}) {
        CHECK(http_request(plain_port, "GET", none).find("404 Not Found") != std::string::npos);
    }
    plain.stop();
}

void test_control_validation_and_merge() {
    StreamServer srv;
    ServerConfig scfg;
    const int port = start_test_server(srv, scfg, 22420);

    ControlRequest untouched;
    untouched.style = "sentinel";
    CHECK(!srv.take_control(untouched));
    CHECK(untouched.style && *untouched.style == "sentinel");

    // 400 on every malformed request, with a JSON error body and zero side effects
    for (const char* bad : {"/api/control", "/api/control?", "/api/control?style=", "/api/control?style=a%20b",
                            "/api/control?style=../../etc/passwd", "/api/control?stylize=2",
                            "/api/control?stylize=true", "/api/control?mirror=yes", "/api/control?strength=abc",
                            "/api/control?strength=1e3", "/api/control?strength=nan", "/api/control?strength=",
                            "/api/control?background=a/b", "/api/control?bogus=1",
                            "/api/control?region=", "/api/control?region=a%20b",
                            "/api/control?backdrop=room.jpg", "/api/control?backdrop=/etc/passwd",
                            "/api/control?backdrop=..%2Froom", "/api/control?backdrop=%2300ff0",
                            "/api/control?beauty=lots", "/api/control?beauty_detail=",
                            "/api/control?style=ok&bogus=1", "/api/control?style=a&style=b",
                            "/api/control?style=ok&stylize=maybe", "/api/control?name=hearts"}) {
        const std::string r = http_request(port, "POST", bad);
        CHECK(r.find("400 Bad Request") != std::string::npos);
        CHECK(r.find("Content-Type: application/json\r\n") != std::string::npos);
        CHECK(body_of(r) == R"({"ok":false,"error":"invalid_control_params"})");
        CHECK(!take_any(srv));
    }
    {
        const std::string long_style = "/api/control?style=" + std::string(65, 'a');
        CHECK(http_request(port, "POST", long_style).find("400 Bad Request") != std::string::npos);
        CHECK(!take_any(srv));
    }

    // A partially valid request applies nothing
    CHECK(http_request(port, "POST", "/api/control?mirror=1&strength=oops").find("400 Bad Request") !=
          std::string::npos);
    CHECK(!take_any(srv));

    // Every parameter in one request
    {
        const std::string r = http_request(
            port, "POST", "/api/control?style=shinkai&stylize=0&strength=0.3&mirror=1&background=soft&region=eyes");
        CHECK(r.find("204 No Content") != std::string::npos);
        ControlRequest c;
        CHECK(srv.take_control(c));
        CHECK(c.style && *c.style == "shinkai");
        CHECK(c.stylize && !*c.stylize);
        CHECK(c.strength && *c.strength > 0.2999f && *c.strength < 0.3001f);
        CHECK(c.mirror && *c.mirror);
        CHECK(c.background && *c.background == "soft");
        CHECK(c.region && *c.region == "eyes");
        CHECK(!take_any(srv));
    }

    // Strength is clamped, not rejected
    {
        CHECK(http_request(port, "POST", "/api/control?strength=7.5").find("204 No Content") != std::string::npos);
        ControlRequest c;
        CHECK(srv.take_control(c));
        CHECK(c.strength && *c.strength == 1.0f);
        CHECK(http_request(port, "POST", "/api/control?strength=-2").find("204 No Content") != std::string::npos);
        CHECK(srv.take_control(c));
        CHECK(c.strength && *c.strength == 0.0f);
        CHECK(!c.style && !c.stylize && !c.mirror && !c.background);
    }

    // Merge semantics: requests between two polls merge field-wise, the latest value wins per field,
    // and fields that were never sent stay unset
    {
        for (const char* q : {"/api/control?style=hayao", "/api/control?strength=0.2",
                              "/api/control?mirror=1", "/api/control?strength=0.4&style=shinkai",
                              "/api/control?region=eyes", "/api/control?region=face",
                              "/api/control?mirror=0", "/api/control?strength=0.6"}) {
            CHECK(http_request(port, "POST", q).find("204 No Content") != std::string::npos);
        }
        // A rejected request in the middle of a burst must not disturb what is already pending
        CHECK(http_request(port, "POST", "/api/control?style=paprika&stylize=x").find("400 Bad Request") !=
              std::string::npos);

        ControlRequest c;
        c.background = "stale";
        c.stylize = true;
        CHECK(srv.take_control(c));
        CHECK(c.any());
        CHECK(c.style && *c.style == "shinkai");
        CHECK(c.strength && *c.strength > 0.5999f && *c.strength < 0.6001f);
        CHECK(c.mirror && !*c.mirror);
        CHECK(c.region && *c.region == "face");
        CHECK(!c.stylize.has_value());
        CHECK(!c.background.has_value());

        // Taking drains: the next poll reports nothing and a later request starts from scratch
        CHECK(!take_any(srv));
        CHECK(http_request(port, "POST", "/api/control?background=stylized").find("204 No Content") !=
              std::string::npos);
        ControlRequest next;
        CHECK(srv.take_control(next));
        CHECK(next.background && *next.background == "stylized");
        CHECK(!next.style && !next.stylize && !next.strength && !next.mirror && !next.region);
    }

    // Concurrent posters and a polling taker: no request is lost and nothing is torn
    {
        constexpr int kPosters = 4;
        constexpr int kPerPoster = 12;
        std::atomic<bool> done{false};
        std::atomic<int> seen_true{0};
        std::atomic<int> polls_with_data{0};
        std::thread taker([&]() {
            while (true) {
                const bool finished = done.load(std::memory_order_acquire);
                ControlRequest c;
                if (srv.take_control(c)) {
                    CHECK(c.any());
                    CHECK(c.style && (*c.style == "p0" || *c.style == "p1" || *c.style == "p2" || *c.style == "p3"));
                    CHECK(c.mirror && *c.mirror);
                    CHECK(!c.background && !c.strength && !c.stylize);
                    seen_true.fetch_add(1, std::memory_order_relaxed);
                    polls_with_data.fetch_add(1, std::memory_order_relaxed);
                } else if (finished) {
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        });
        std::vector<std::thread> posters;
        std::atomic<int> accepted{0};
        for (int p = 0; p < kPosters; ++p) {
            posters.emplace_back([&, p]() {
                for (int i = 0; i < kPerPoster; ++i) {
                    const std::string r =
                        http_request(port, "POST", "/api/control?mirror=1&style=p" + std::to_string(p));
                    CHECK(r.find("204 No Content") != std::string::npos);
                    accepted.fetch_add(1, std::memory_order_relaxed);
                }
            });
        }
        for (auto& t : posters) t.join();
        done.store(true, std::memory_order_release);
        taker.join();
        CHECK(accepted.load() == kPosters * kPerPoster);
        CHECK(polls_with_data.load() >= 1 && polls_with_data.load() <= kPosters * kPerPoster);
        CHECK(!take_any(srv));
    }

    srv.stop();
}

} // namespace

int main() {
    test_start_validation();
    test_http_framing_methods_security_and_snapshot();
    test_sse_live_broadcast_eviction_and_stalls();
    test_mjpeg_live_cap_reaping_and_restart_stress();
    test_host_csrf_graceful_teardown_and_resync();
    test_wildcard_lan_host_and_origin();
    test_snapshot_concurrency_sse_delta_and_route_edge_cases();
    test_snapshot_freshness_bind_atomicity_and_cors_corp();
    test_head_errors_route_aliases_eaddrinuse_and_stress();
    test_cross_site_acao_rebind_and_header_timeouts();
    test_wildcard_rebind_slow_loris_and_publisher_guards();
    test_burst_saturation_and_stop_drain();
    test_info_json_status_routes();
    test_state_and_events_routes();
    test_control_query_parser();
    test_style_page_routes();
    test_control_validation_and_merge();

    std::cout << "All StreamServer concurrency, HTTP/SSE/CORS, and control API tests passed!\n";
    return 0;
}
