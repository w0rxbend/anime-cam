#include "server/http_protocol.hpp"
#include "server/mjpeg_channel.hpp"
#include "server/stream_server.hpp"
#include "server/socket_io.hpp"
#include "server/sse_channel.hpp"
#include "server/web/camera_page.hpp"
#include "server/web/help_page.hpp"
#include "test_http_helpers.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <iostream>
#include <optional>
#include <poll.h>
#include <string>
#include <string_view>
#include <sys/eventfd.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

using namespace acam;

using test_http::count_open_fds;
using test_http::recv_until_double_lf;

size_t count_substring_occurrences(std::string_view haystack, std::string_view needle) {
    if (needle.empty()) return 0;
    size_t count = 0;
    size_t pos = 0;
    while ((pos = haystack.find(needle, pos)) != std::string_view::npos) {
        ++count;
        pos += needle.size();
    }
    return count;
}

void test_http_protocol_helpers() {
    // Request-line parsing
    HttpRequestLine rl{};
    CHECK(parse_http_request_line("GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n", rl));
    CHECK(rl.method == "GET" && rl.target == "/health" && rl.query.empty() && rl.version == "HTTP/1.1");

    CHECK(parse_http_request_line("POST /api/control?stylize=1&style=shinkai HTTP/1.0\n", rl));
    CHECK(rl.method == "POST" && rl.target == "/api/control" &&
          rl.query == "stylize=1&style=shinkai" && rl.version == "HTTP/1.0");

    CHECK(parse_http_request_line("OPTIONS * HTTP/1.1\r\n", rl));
    CHECK(rl.method == "OPTIONS" && rl.target == "*" && rl.query.empty() && rl.version == "HTTP/1.1");
    CHECK(!parse_http_request_line("GET * HTTP/1.1\r\n", rl));
    CHECK(!parse_http_request_line("POST * HTTP/1.1\r\n", rl));
    CHECK(!parse_http_request_line("HEAD * HTTP/1.1\r\n", rl));
    CHECK(!parse_http_request_line("DELETE * HTTP/1.1\r\n", rl));

    CHECK(parse_http_request_line("GET /camera?fit=contain&debug=1 HTTP/1.1\r\nHost: localhost\r\n\r\n", rl));
    CHECK(rl.method == "GET" && rl.target == "/camera" && rl.query == "fit=contain&debug=1");
    CHECK(parse_http_request_line("HEAD /snapshot.jpg HTTP/1.0\n", rl));
    CHECK(rl.method == "HEAD" && rl.target == "/snapshot.jpg" && rl.version == "HTTP/1.0");
    CHECK(parse_http_request_line("GET /?empty_q= HTTP/1.1", rl));
    CHECK(rl.target == "/" && rl.query == "empty_q=");

    // Reject malformed lines, control chars, bad versions, and cross-line space scanning
    CHECK(!parse_http_request_line("", rl));
    CHECK(!parse_http_request_line("\r\n", rl));
    CHECK(!parse_http_request_line("   ", rl));
    CHECK(!parse_http_request_line(" GET / HTTP/1.1\r\n", rl));
    CHECK(!parse_http_request_line("GET  / HTTP/1.1\r\n", rl));
    CHECK(!parse_http_request_line("GET / HTTP/1.1 extra\r\n", rl));
    CHECK(!parse_http_request_line("ABCDEFGHIJKLMNOPQ / HTTP/1.1\r\n", rl)); // method len > 16
    CHECK(!parse_http_request_line("GET /health\r\nHost: foo bar\r\n", rl));
    CHECK(!parse_http_request_line("get /health HTTP/1.1\r\n", rl));
    CHECK(!parse_http_request_line("GET health HTTP/1.1\r\n", rl));
    CHECK(!parse_http_request_line("GET /health HTTP/2.0\r\n", rl));
    CHECK(!parse_http_request_line("GET /a /b HTTP/1.1\r\n", rl));
    CHECK(!parse_http_request_line("GET /bad\tpath HTTP/1.1\r\n", rl));
    CHECK(!parse_http_request_line("GET /bad\rpath HTTP/1.1\r\n", rl));
    CHECK(!parse_http_request_line("GET /bad\x01path HTTP/1.1\r\n", rl));
    CHECK(!parse_http_request_line("GET /bad\x7fpath HTTP/1.1\r\n", rl));
    const std::string with_nul = std::string("GET /a") + '\0' + "b HTTP/1.1\r\n";
    CHECK(!parse_http_request_line(with_nul, rl));

    // Strict HTTP header block framing validation (RFC 9110 / 9112)
    CHECK(validate_http_header_block("GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n"));
    CHECK(validate_http_header_block("GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n"));
    CHECK(validate_http_header_block("GET /health HTTP/1.0\r\n"));
    CHECK(validate_http_header_block("GET /health HTTP/1.0\r\n\r\n"));
    CHECK(validate_http_header_block("GET / HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Tab: a\tb\r\n"));
    CHECK(validate_http_header_block("GET / HTTP/1.1\r\nX-!#$%&'*+-.^_`|~9: ok\r\n"));
    CHECK(!validate_http_header_block(""));
    CHECK(!validate_http_header_block("\r\n"));
    CHECK(!validate_http_header_block("\r\n\r\n"));
    CHECK(!validate_http_header_block("GET /health HTTP/1.1\r\nHost: 127.0.0.1"));
    CHECK(!validate_http_header_block("GET /health HTTP/1.1\nHost: 127.0.0.1\r\n"));
    CHECK(!validate_http_header_block("GET /health HTTP/1.1\r\nHost: 127.0.0.1\nX-A: 1\r\n"));
    CHECK(!validate_http_header_block("GET /health HTTP/1.1\r\nHost: 127.0.0.1\rX-A: 1\r\n"));
    CHECK(!validate_http_header_block("GET /health HTTP/1.1\r\n\r\nHost: 127.0.0.1\r\n"));
    CHECK(!validate_http_header_block("GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n\r\n"));
    CHECK(!validate_http_header_block("GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n obs-fold\r\n"));
    CHECK(!validate_http_header_block("GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\tobs-fold\r\n"));
    CHECK(!validate_http_header_block("GET /health HTTP/1.1\r\nHost : 127.0.0.1\r\n"));
    CHECK(!validate_http_header_block("GET /health HTTP/1.1\r\nHost\t: 127.0.0.1\r\n"));
    CHECK(!validate_http_header_block("GET /health HTTP/1.1\r\n: empty-name\r\n"));
    CHECK(!validate_http_header_block("GET /health HTTP/1.1\r\nNoColonLine\r\n"));
    CHECK(!validate_http_header_block("GET /health HTTP/1.1\r\nBad(Name): 1\r\n"));
    CHECK(!validate_http_header_block("GET /health HTTP/1.1\r\nX-Ctl: a\x01" "b\r\n"));
    CHECK(!validate_http_header_block("GET /health HTTP/1.1\r\nX-Del: a\x7f" "b\r\n"));
    const std::string hdr_with_nul =
        std::string("GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Nul: a") + '\0' + "b\r\n";
    CHECK(!validate_http_header_block(hdr_with_nul));

    // Exact '&'-delimited query parameter matching including R10-06 edge delimiters
    CHECK(find_query_param("username=foo&name=hearts", "name") == std::optional<std::string_view>("hearts"));
    CHECK(find_query_param("name=fireworks&other=1", "name") == std::optional<std::string_view>("fireworks"));
    CHECK(find_query_param("a=1&name=first&name=second", "name") == std::optional<std::string_view>("first"));
    CHECK(find_query_param("flag&name=lasers", "flag") == std::optional<std::string_view>(""));
    CHECK(find_query_param("flag&name=lasers", "name") == std::optional<std::string_view>("lasers"));
    CHECK(find_query_param("a=1&name=&b=2", "name") == std::optional<std::string_view>(""));
    CHECK(find_query_param("&name=hearts", "name") == std::optional<std::string_view>("hearts"));
    CHECK(find_query_param("name=hearts&", "name") == std::optional<std::string_view>("hearts"));
    CHECK(find_query_param("a=1&&name=hearts", "name") == std::optional<std::string_view>("hearts"));
    CHECK(find_query_param("name=a=b", "name") == std::optional<std::string_view>("a=b"));
    CHECK(find_query_param("name=a=b=c&other=1", "name") == std::optional<std::string_view>("a=b=c"));
    CHECK(find_query_param("a=1&flag", "flag") == std::optional<std::string_view>(""));
    CHECK(find_query_param("a=1&flag", "a") == std::optional<std::string_view>("1"));
    CHECK(find_query_param("a=1&flag&b=2", "flag") == std::optional<std::string_view>(""));
    CHECK(find_query_param("a=1&name=hearts&", "name") == std::optional<std::string_view>("hearts"));
    CHECK(!find_query_param("&&&", "name").has_value());
    CHECK(!find_query_param("=val", "val").has_value());
    CHECK(!find_query_param("foo_name=hearts", "name").has_value());
    CHECK(!find_query_param("name_foo=hearts", "name").has_value());
    CHECK(!find_query_param("", "name").has_value());
    CHECK(!find_query_param("name=hearts", "").has_value());

    // Loopback-only origin validation (case-insensitive RFC 3986 scheme & host)
    CHECK(is_loopback_origin("http://127.0.0.1"));
    CHECK(is_loopback_origin("http://127.0.0.1:1"));
    CHECK(is_loopback_origin("http://127.0.0.1:8787"));
    CHECK(is_loopback_origin("HTTP://127.0.0.1:8787"));
    CHECK(is_loopback_origin("http://localhost"));
    CHECK(is_loopback_origin("http://localhost:8080"));
    CHECK(is_loopback_origin("HtTp://LoCaLhOsT:8080"));
    CHECK(is_loopback_origin("HTTP://LOCALHOST"));
    CHECK(is_loopback_origin("http://[::1]"));
    CHECK(is_loopback_origin("http://[::1]:65535"));
    CHECK(is_loopback_origin("HTTP://[::1]:8787"));
    CHECK(!is_loopback_origin("HTTPS://LOCALHOST:8787"));
    CHECK(!is_loopback_origin(""));
    CHECK(!is_loopback_origin("null"));
    CHECK(!is_loopback_origin("https://localhost:8787"));
    CHECK(!is_loopback_origin("http://evil.example"));
    CHECK(!is_loopback_origin("http://127.0.0.1.evil.com"));
    CHECK(!is_loopback_origin("http://localhost.evil.com:8787"));
    CHECK(!is_loopback_origin("http://127.0.0.1:080"));
    CHECK(!is_loopback_origin("http://localhost:0"));
    CHECK(!is_loopback_origin("http://localhost:65536"));
    CHECK(!is_loopback_origin("http://localhost:"));
    CHECK(!is_loopback_origin("http://localhost:8787/"));
    CHECK(!is_loopback_origin("http://localhost:8787/path"));
    CHECK(!is_loopback_origin("http://localhost:8787\r\nX-Evil: 1"));

    // Host / Origin / Sec-Fetch-Site header extraction & validation helpers
    const HostHeader h_none = extract_host_header("GET /health HTTP/1.1\r\nUser-Agent: test\r\n\r\n");
    CHECK(!h_none.present && !h_none.duplicate && h_none.value.empty());

    const HostHeader h_ok = extract_host_header("GET /health HTTP/1.1\r\nhOsT: \t 127.0.0.1:8787 \t\r\n\r\n");
    CHECK(h_ok.present && !h_ok.duplicate && h_ok.value == "127.0.0.1:8787");

    const HostHeader h_dup = extract_host_header(
        "GET /health HTTP/1.1\r\nHost: 127.0.0.1:8787\r\nHost: localhost:8787\r\n\r\n");
    CHECK(h_dup.present && h_dup.duplicate && h_dup.value.empty());

    const HostHeader h_space_before_colon =
        extract_host_header("GET /health HTTP/1.1\r\nHost : 127.0.0.1:8787\r\n\r\n");
    CHECK(!h_space_before_colon.present);

    // is_allowed_host on default loopback bind
    CHECK(is_allowed_host("127.0.0.1:8787", "127.0.0.1", 8787));
    CHECK(is_allowed_host("127.0.0.1", "127.0.0.1", 8787));
    CHECK(is_allowed_host("localhost:8787", "127.0.0.1", 8787));
    CHECK(is_allowed_host("LOCALHOST:8787", "127.0.0.1", 8787));
    CHECK(is_allowed_host("localhost", "127.0.0.1", 8787));
    CHECK(is_allowed_host("[::1]:8787", "127.0.0.1", 8787));
    CHECK(is_allowed_host("[::1]", "127.0.0.1", 8787));
    CHECK(!is_allowed_host("127.0.0.1:9999", "127.0.0.1", 8787));
    CHECK(!is_allowed_host("localhost:9999", "127.0.0.1", 8787));
    CHECK(!is_allowed_host("[::1]:9999", "127.0.0.1", 8787));
    CHECK(!is_allowed_host("evil.example:8787", "127.0.0.1", 8787));
    CHECK(!is_allowed_host("evil.example", "127.0.0.1", 8787));
    CHECK(!is_allowed_host("127.0.0.1.evil.com:8787", "127.0.0.1", 8787));
    CHECK(!is_allowed_host("127.0.0.1:", "127.0.0.1", 8787));
    CHECK(!is_allowed_host("127.0.0.1:0", "127.0.0.1", 8787));
    CHECK(!is_allowed_host("127.0.0.1:08787", "127.0.0.1", 8787));
    CHECK(!is_allowed_host("127.0.0.1:65536", "127.0.0.1", 8787));
    CHECK(!is_allowed_host("", "127.0.0.1", 8787));
    CHECK(!is_allowed_host("127.0.0.1/path", "127.0.0.1", 8787));
    CHECK(!is_allowed_host("user@127.0.0.1", "127.0.0.1", 8787));
    CHECK(!is_allowed_host("::1", "127.0.0.1", 8787));

    // is_allowed_host on custom LAN IP bind
    CHECK(is_allowed_host("192.168.1.50:8787", "192.168.1.50", 8787));
    CHECK(is_allowed_host("192.168.1.50", "192.168.1.50", 8787));
    CHECK(is_allowed_host("localhost:8787", "192.168.1.50", 8787));
    CHECK(!is_allowed_host("192.168.1.50:9999", "192.168.1.50", 8787));
    CHECK(!is_allowed_host("192.168.1.51:8787", "192.168.1.50", 8787));

    // is_allowed_host on wildcard 0.0.0.0 bind
    CHECK(is_allowed_host("192.168.1.50:8787", "0.0.0.0", 8787));
    CHECK(is_allowed_host("192.168.1.50", "0.0.0.0", 8787));
    CHECK(is_allowed_host("obs.lan:9000", "0.0.0.0", 8787));
    CHECK(is_allowed_host("[fe80::1]:8787", "0.0.0.0", 8787));
    CHECK(!is_allowed_host("", "0.0.0.0", 8787));
    CHECK(!is_allowed_host("bad/host", "0.0.0.0", 8787));
    CHECK(!is_allowed_host("user@host", "0.0.0.0", 8787));
    CHECK(!is_allowed_host("host:0", "0.0.0.0", 8787));
    CHECK(!is_allowed_host("host:99999", "0.0.0.0", 8787));
    CHECK(!is_allowed_host("..bad", "0.0.0.0", 8787));
    CHECK(!is_allowed_host("[invalid]", "0.0.0.0", 8787));

    // extract_origin_header & extract_sec_fetch_site
    const OriginHeader o_none = extract_origin_header("GET / HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
    CHECK(!o_none.present && !o_none.ambiguous && o_none.value.empty());

    const OriginHeader o_one = extract_origin_header(
        "GET / HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin:  http://localhost:8787 \r\n\r\n");
    CHECK(o_one.present && !o_one.ambiguous && o_one.value == "http://localhost:8787");

    const OriginHeader o_dup = extract_origin_header(
        "GET / HTTP/1.1\r\nOrigin: http://localhost:8787\r\nOrigin: http://localhost:8787\r\n\r\n");
    CHECK(o_dup.present && o_dup.ambiguous && o_dup.value.empty());

    CHECK(extract_sec_fetch_site("GET / HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n").empty());
    CHECK(extract_sec_fetch_site("GET / HTTP/1.1\r\nSec-Fetch-Site: Cross-Site\r\n\r\n") == "Cross-Site");
    CHECK(extract_sec_fetch_site(
              "GET / HTTP/1.1\r\nSec-Fetch-Site: same-origin\r\nSec-Fetch-Site: cross-site\r\n\r\n") ==
          "cross-site");
    CHECK(extract_sec_fetch_site(
              "GET / HTTP/1.1\r\nSec-Fetch-Site: same-origin\r\nSec-Fetch-Site: same-site\r\n\r\n") ==
          "cross-site");
    CHECK(!extract_sec_fetch_site("GET / HTTP/1.1\r\nSec-Fetch-Site: \r\n\r\n").empty());

    // is_allowed_origin_for_request (fail-closed W3C Fetch Metadata allowlist)
    ServerConfig local_cfg{};
    local_cfg.host = "127.0.0.1";
    local_cfg.port = 8787;
    CHECK(is_allowed_origin_for_request(o_none, "", "127.0.0.1:8787", local_cfg));
    CHECK(is_allowed_origin_for_request(o_none, "same-origin", "127.0.0.1:8787", local_cfg));
    CHECK(is_allowed_origin_for_request(o_none, "Same-Origin", "127.0.0.1:8787", local_cfg));
    CHECK(is_allowed_origin_for_request(o_none, "same-site", "127.0.0.1:8787", local_cfg));
    CHECK(is_allowed_origin_for_request(o_none, "SAME-SITE", "127.0.0.1:8787", local_cfg));
    CHECK(is_allowed_origin_for_request(o_none, "none", "127.0.0.1:8787", local_cfg));
    CHECK(is_allowed_origin_for_request(o_none, "NONE", "127.0.0.1:8787", local_cfg));
    CHECK(!is_allowed_origin_for_request(o_none, "cross-site", "127.0.0.1:8787", local_cfg));
    CHECK(!is_allowed_origin_for_request(o_none, "CROSS-SITE", "127.0.0.1:8787", local_cfg));
    CHECK(!is_allowed_origin_for_request(o_none, "same-origin, cross-site", "127.0.0.1:8787", local_cfg));
    CHECK(!is_allowed_origin_for_request(o_none, "same-origin, same-site", "127.0.0.1:8787", local_cfg));
    CHECK(!is_allowed_origin_for_request(o_none, "unknown-token", "127.0.0.1:8787", local_cfg));
    CHECK(is_allowed_origin_for_request(o_one, "same-origin", "127.0.0.1:8787", local_cfg));
    CHECK(!is_allowed_origin_for_request(o_one, "Cross-Site", "127.0.0.1:8787", local_cfg));
    CHECK(!is_allowed_origin_for_request(o_dup, "", "127.0.0.1:8787", local_cfg));
    CHECK(!is_allowed_origin_for_request(OriginHeader{true, false, "null"}, "", "127.0.0.1:8787", local_cfg));
    CHECK(!is_allowed_origin_for_request(OriginHeader{true, false, "http://evil.example"}, "",
                                         "127.0.0.1:8787", local_cfg));

    ServerConfig lan_cfg{};
    lan_cfg.host = "192.168.1.50";
    lan_cfg.port = 8787;
    CHECK(is_allowed_origin_for_request(OriginHeader{true, false, "http://192.168.1.50:8787"}, "",
                                        "192.168.1.50:8787", lan_cfg));
    CHECK(is_allowed_origin_for_request(OriginHeader{true, false, "HTTP://192.168.1.50:8787"}, "",
                                        "192.168.1.50:8787", lan_cfg));
    CHECK(is_allowed_origin_for_request(OriginHeader{true, false, "http://192.168.1.50"}, "",
                                        "192.168.1.50", lan_cfg));
    CHECK(!is_allowed_origin_for_request(OriginHeader{true, false, "http://192.168.1.50:9999"}, "",
                                         "192.168.1.50:8787", lan_cfg));
    CHECK(!is_allowed_origin_for_request(OriginHeader{true, false, "https://192.168.1.50:8787"}, "",
                                         "192.168.1.50:8787", lan_cfg));
    CHECK(!is_allowed_origin_for_request(OriginHeader{true, false, "HTTPS://192.168.1.50:8787"}, "",
                                         "192.168.1.50:8787", lan_cfg));

    ServerConfig any_cfg{};
    any_cfg.host = "0.0.0.0";
    any_cfg.port = 8787;
    CHECK(is_allowed_origin_for_request(OriginHeader{true, false, "http://192.168.1.50:8787"}, "",
                                        "192.168.1.50:8787", any_cfg));
    CHECK(is_allowed_origin_for_request(OriginHeader{true, false, "HtTp://192.168.1.50:8787"}, "",
                                        "192.168.1.50:8787", any_cfg));
    CHECK(is_allowed_origin_for_request(OriginHeader{true, false, "http://192.168.1.50:8787"}, "",
                                        "192.168.1.50:8787", "0.0.0.0", 8787));
    CHECK(!is_allowed_origin_for_request(OriginHeader{true, false, "http://evil.example:8787"}, "",
                                         "192.168.1.50:8787", any_cfg));
    CHECK(!is_allowed_origin_for_request(OriginHeader{true, false, "http://evil.example"}, "", "", any_cfg));

    // Centralized CORS/CORP header helpers in http_protocol.hpp
    CHECK(kNoSniffHeader == "X-Content-Type-Options: nosniff\r\n");
    CHECK(kCorpSameSite == "Cross-Origin-Resource-Policy: same-site\r\n");
    CHECK(kVaryOriginHeader == "Vary: Origin\r\n");

    std::string hdr = "Vary: Origin\r\n";
    append_loopback_cors_header(hdr, "http://127.0.0.1:8787");
    CHECK(hdr == "Vary: Origin\r\nAccess-Control-Allow-Origin: http://127.0.0.1:8787\r\n");

    hdr.clear();
    append_loopback_cors_header(hdr, "http://localhost:8787");
    CHECK(hdr == "Access-Control-Allow-Origin: http://localhost:8787\r\n");

    hdr.clear();
    append_loopback_cors_header(hdr, "HTTP://LOCALHOST:8787");
    CHECK(hdr == "Access-Control-Allow-Origin: HTTP://LOCALHOST:8787\r\n");

    hdr.clear();
    append_loopback_cors_header(hdr, "http://[::1]:9000");
    CHECK(hdr == "Access-Control-Allow-Origin: http://[::1]:9000\r\n");

    hdr.clear();
    append_loopback_cors_header(hdr, "http://evil.example");
    append_loopback_cors_header(hdr, "https://localhost:8787");
    append_loopback_cors_header(hdr, "http://localhost:8787\r\nX-Inject: 1");
    append_loopback_cors_header(hdr, "http://192.168.1.10:8787");
    append_loopback_cors_header(hdr, "");
    CHECK(hdr.empty());

    // R10-02: is_allowed_host() and is_allowed_origin_for_request() fail closed on invalid bind_port
    {
        const OriginHeader absent{false, false, {}};
        const OriginHeader loopback{true, false, "http://127.0.0.1:8787"};
        const OriginHeader loopback_noport{true, false, "http://localhost"};
        const OriginHeader lan_noport{true, false, "http://192.168.1.50"};
        const OriginHeader lan_port{true, false, "http://192.168.1.50:8787"};

        for (int bad_port : {-8787, -1, 0, 65536, 100000}) {
            // is_allowed_host() rejects invalid bind_port across loopback, LAN, and 0.0.0.0
            CHECK(!is_allowed_host("127.0.0.1:8787", "127.0.0.1", bad_port));
            CHECK(!is_allowed_host("127.0.0.1", "127.0.0.1", bad_port));
            CHECK(!is_allowed_host("localhost:8787", "127.0.0.1", bad_port));
            CHECK(!is_allowed_host("localhost", "127.0.0.1", bad_port));
            CHECK(!is_allowed_host("[::1]", "127.0.0.1", bad_port));
            CHECK(!is_allowed_host("192.168.1.50:8787", "192.168.1.50", bad_port));
            CHECK(!is_allowed_host("192.168.1.50", "192.168.1.50", bad_port));
            CHECK(!is_allowed_host("192.168.1.50:8787", "0.0.0.0", bad_port));
            CHECK(!is_allowed_host("192.168.1.50", "0.0.0.0", bad_port));
            CHECK(!is_allowed_host("obs.lan:9000", "0.0.0.0", bad_port));
            CHECK(!is_allowed_host("[fe80::1]:8787", "0.0.0.0", bad_port));

            // is_allowed_origin_for_request() rejects invalid bind_port across loopback, LAN, absent-origin, and 0.0.0.0
            CHECK(!is_allowed_origin_for_request(absent, "", "127.0.0.1:8787", "127.0.0.1", bad_port));
            CHECK(!is_allowed_origin_for_request(absent, "same-origin", "127.0.0.1:8787", "127.0.0.1", bad_port));
            CHECK(!is_allowed_origin_for_request(absent, "same-site", "192.168.1.50:8787", "192.168.1.50", bad_port));
            CHECK(!is_allowed_origin_for_request(absent, "none", "192.168.1.50:8787", "0.0.0.0", bad_port));
            CHECK(!is_allowed_origin_for_request(loopback, "", "127.0.0.1:8787", "127.0.0.1", bad_port));
            CHECK(!is_allowed_origin_for_request(loopback_noport, "", "localhost", "127.0.0.1", bad_port));
            CHECK(!is_allowed_origin_for_request(lan_noport, "", "192.168.1.50", "192.168.1.50", bad_port));
            CHECK(!is_allowed_origin_for_request(lan_port, "", "192.168.1.50:8787", "192.168.1.50", bad_port));
            CHECK(!is_allowed_origin_for_request(lan_port, "", "192.168.1.50:8787", "0.0.0.0", bad_port));
            CHECK(!is_allowed_origin_for_request(loopback, "", "127.0.0.1:8787", "0.0.0.0", bad_port));
            CHECK(!is_allowed_origin_for_request(absent, "", "192.168.1.50:8787", "0.0.0.0", bad_port));
        }

        // Boundary valid ports 1 and 65535 remain accepted
        CHECK(is_allowed_host("127.0.0.1:1", "127.0.0.1", 1));
        CHECK(is_allowed_host("127.0.0.1:65535", "127.0.0.1", 65535));
        CHECK(is_allowed_host("192.168.1.50:1", "192.168.1.50", 1));
        CHECK(is_allowed_host("192.168.1.50:65535", "0.0.0.0", 65535));
        CHECK(is_allowed_origin_for_request(absent, "", "127.0.0.1:1", "127.0.0.1", 1));
        CHECK(is_allowed_origin_for_request(loopback, "", "127.0.0.1:65535", "127.0.0.1", 65535));
        CHECK(is_allowed_origin_for_request(OriginHeader{true, false, "http://192.168.1.50:65535"}, "",
                                            "192.168.1.50:65535", "192.168.1.50", 65535));
        CHECK(is_allowed_origin_for_request(OriginHeader{true, false, "http://192.168.1.50:1"}, "",
                                            "192.168.1.50:1", "0.0.0.0", 1));
    }
}

void test_embedded_camera_page_contract() {
    const std::string_view html = kCameraPageHtml;
    CHECK(html.starts_with("<!doctype html>"));
    CHECK(html.find("<title>anime-cam</title>") != std::string_view::npos);
    CHECK(html.find("</html>") != std::string_view::npos);
    CHECK(html.size() < 64 * 1024);

    // CSP (kPageSecurityHeaders): inline script/style only, same-origin images and connections,
    // no external resources, no inline event-handler attributes or javascript: URLs needed.
    for (std::string_view forbidden : {"http://", "https://", "//cdn", "<link", "<iframe", "<object", "<embed",
                                       "@import", "url(", "eval(", "new Function", "javascript:",
                                       "<script src", "innerHTML", "document.write", "WebSocket",
                                       "onclick=", "onload=", "onerror="}) {
        CHECK(html.find(forbidden) == std::string_view::npos);
    }
    CHECK(count_substring_occurrences(html, "<script>") == 1);
    CHECK(count_substring_occurrences(html, "</script>") == 1);
    CHECK(count_substring_occurrences(html, "<style>") == 1);
    CHECK(kPageSecurityHeaders.find("script-src 'unsafe-inline'") != std::string_view::npos);
    CHECK(kPageSecurityHeaders.find("img-src 'self'") != std::string_view::npos);
    CHECK(kPageSecurityHeaders.find("connect-src 'self'") != std::string_view::npos);

    // Only routes the server actually provides
    CHECK(html.find("\"/video?t=\"") != std::string_view::npos);
    CHECK(html.find("new EventSource(\"/api/events\")") != std::string_view::npos);
    CHECK(html.find("fetch(\"/api/status\"") != std::string_view::npos);
    CHECK(html.find("fetch(\"/api/control?\"") != std::string_view::npos);
    CHECK(html.find("method: \"POST\"") != std::string_view::npos);
    for (std::string_view gone : {"/api/framing", "/api/emotion", "/api/reactions", "/api/calibrate", "/emoji/",
                                  "/mask"}) {
        CHECK(html.find(gone) == std::string_view::npos);
    }

    // The region toggle: 'e' posts region=face|eyes and the HUD shows it.
    CHECK(html.find("sendControl(\"region\", ctl.region)") != std::string_view::npos);
    CHECK(html.find("e.key === \"e\"") != std::string_view::npos);
    CHECK(html.find("region ${ctl.region}") != std::string_view::npos);
    CHECK(html.find("st.region === \"face\" || st.region === \"eyes\"") != std::string_view::npos);

    // Virtual background ('b' cycles the names of /api/status) and face smoothing ('g').
    CHECK(html.find("e.key === \"b\"") != std::string_view::npos);
    CHECK(html.find("sendControl(\"backdrop\", ctl.backdrop)") != std::string_view::npos);
    CHECK(html.find("Array.isArray(info.backdrops)") != std::string_view::npos);
    CHECK(html.find("e.key === \"g\"") != std::string_view::npos);
    CHECK(html.find("sendControl(\"beauty\", next.toFixed(1))") != std::string_view::npos);
    CHECK(html.find("backdrop ${ctl.backdrop}") != std::string_view::npos);
    CHECK(html.find("typeof st.beauty === \"number\"") != std::string_view::npos);
    CHECK(html.find("b backdrop · g smoothing") != std::string_view::npos);

    // Transparent OBS Browser Source layout and URL parameters
    CHECK(html.find("background: transparent !important;") != std::string_view::npos);
    CHECK(html.find("object-fit: cover;") != std::string_view::npos);
    CHECK(html.find("#cam.contain { object-fit: contain; }") != std::string_view::npos);
    CHECK(html.find("#cam.flip { transform: scaleX(-1); }") != std::string_view::npos);
    CHECK(html.find("params.get(\"fit\") === \"contain\"") != std::string_view::npos);
    // ?mirror= is a pipeline setting now (sent to /api/control); the CSS flip is ?flip=1.
    CHECK(html.find("params.get(\"flip\") === \"1\"") != std::string_view::npos);
    CHECK(html.find("params.get(\"mirror\")") == std::string_view::npos);
    CHECK(html.find("params.get(\"debug\") === \"1\"") != std::string_view::npos);

    // Generation-guarded MJPEG reconnect/backoff and hidden-tab pause
    CHECK(html.find("function stopStream()") != std::string_view::npos);
    CHECK(html.find("function scheduleStreamRetry(myGen)") != std::string_view::npos);
    CHECK(html.find("function startStream(forceRestart = false)") != std::string_view::npos);
    CHECK(html.find("myGen !== streamGen") != std::string_view::npos);
    CHECK(html.find("cam.getAttribute(\"src\") !== expectedSrc") != std::string_view::npos);
    CHECK(html.find("streamDelayMs = Math.min(3000, streamDelayMs * 2);") != std::string_view::npos);
    CHECK(html.find("cam.src = \"\";") != std::string_view::npos);
    CHECK(html.find("cam.removeAttribute(\"src\");") != std::string_view::npos);
    CHECK(html.find("cam.onabort = onStreamFail;") != std::string_view::npos);
    CHECK(html.find("document.addEventListener(\"visibilitychange\"") != std::string_view::npos);
    CHECK(html.find("window.addEventListener(\"pagehide\"") != std::string_view::npos);
    CHECK(html.find("window.addEventListener(\"pageshow\"") != std::string_view::npos);
    CHECK(html.find("window.addEventListener(\"online\"") != std::string_view::npos);
    CHECK(html.find("beforeunload") == std::string_view::npos);

    // Generation-guarded SSE reconnect/backoff
    CHECK(html.find("es !== src") != std::string_view::npos);
    CHECK(html.find("myGen !== connGen") != std::string_view::npos);
    CHECK(html.find("sseDelayMs = Math.min(5000, sseDelayMs * 2);") != std::string_view::npos);
    CHECK(html.find("startStream(true);") != std::string_view::npos);

    // HUD telemetry fields and text-only rendering
    for (std::string_view field : {"st.fps", "st.stylize_ms", "st.face", "st.backend", "st.style", "st.stylize",
                                   "st.strength", "st.mirror"}) {
        CHECK(html.find(field) != std::string_view::npos);
    }
    CHECK(html.find("hud.textContent") != std::string_view::npos);

    // Keyboard controls -> POST /api/control parameters accepted by the server
    for (std::string_view key : {"e.key === \"s\"", "e.key === \"m\"", "e.key === \"o\"", "e.key === \"[\"",
                                 "e.key === \"]\""}) {
        CHECK(html.find(key) != std::string_view::npos);
    }
    CHECK(html.find("e.ctrlKey || e.metaKey || e.altKey") != std::string_view::npos);
    for (std::string_view call : {"sendControl(\"style\", next)", "sendControl(\"mirror\", ctl.mirror ? \"1\" : \"0\")",
                                  "sendControl(\"stylize\", ctl.stylize ? \"1\" : \"0\")",
                                  "sendControl(\"strength\", ctl.strength.toFixed(1))"}) {
        CHECK(html.find(call) != std::string_view::npos);
    }
    CHECK(html.find("info.styles") != std::string_view::npos);
    CHECK(html.find("/^[A-Za-z0-9_.-]{1,64}$/") != std::string_view::npos);
}

// The camera page configures the pipeline from its own address.
void test_camera_page_url_settings_contract() {
    const std::string_view html = kCameraPageHtml;

    // Every POST /api/control parameter can be given in the URL, under the same name.
    const size_t keys_at = html.find("const CONTROL_KEYS = [");
    CHECK(keys_at != std::string_view::npos);
    const std::string_view keys = html.substr(keys_at, html.find("];", keys_at) - keys_at);
    size_t listed = 0;
    for (std::string_view key : {"style", "region", "strength", "stylize", "background", "backdrop", "beauty",
                                 "beauty_detail", "mirror"}) {
        CHECK(keys.find("\"" + std::string(key) + "\"") != std::string_view::npos);
        ControlRequest parsed;
        CHECK(parse_control_query(std::string(key) + "=1", parsed)); // "1" is valid for every one of them
        ++listed;
    }
    CHECK(count_substring_occurrences(keys, "\"") == 2 * listed); // and nothing the server would refuse
    // Page-only options, with their allowed values.
    CHECK(html.find("[\"fit\", [\"cover\", \"contain\"]]") != std::string_view::npos);
    CHECK(html.find("[\"flip\", [\"0\", \"1\"]]") != std::string_view::npos);
    CHECK(html.find("[\"debug\", [\"0\", \"1\"]]") != std::string_view::npos);

    // /camera/<style> is the style setting; read from the address by the page itself.
    CHECK(html.find("/^\\/camera\\/([A-Za-z0-9_.-]{1,64})$/.exec(window.location.pathname)") !=
          std::string_view::npos);
    CHECK(html.find("urlSettings.set(\"style\", pathStyle[1]);") != std::string_view::npos);

    // Values travel to the one validator unchanged, escaped; only ':' stays literal.
    CHECK(html.find("encodeURIComponent(value).replace(/%3A/g, \":\")") != std::string_view::npos);
    CHECK(html.find("function applyUrlSettings()") != std::string_view::npos);
    CHECK(html.find("return postControl(pairs);") != std::string_view::npos);
    CHECK(html.find("postControl([pair])") != std::string_view::npos); // per-value retry after a 400

    // Sent once per server run (load, restart), never on a timer: no loop between two sources.
    CHECK(html.find("typeof info.instance === \"string\"") != std::string_view::npos);
    CHECK(html.find("if (instance === appliedInstance) return;") != std::string_view::npos);
    CHECK(count_substring_occurrences(html, "applyUrlSettings()") == 2); // definition + that one call
    CHECK(html.find("setInterval") == std::string_view::npos);

    // Problems are shown in the debug HUD only, as text.
    CHECK(html.find("urlNotes.map((note) => `url: ${note}\\n`)") != std::string_view::npos);
    CHECK(html.find("ignored (invalid value)") != std::string_view::npos);
    CHECK(html.find("serverNote = st.rejected_note;") != std::string_view::npos);
    CHECK(html.find("st.loading === true ? \" (loading)\" : \"\"") != std::string_view::npos);
    CHECK(html.find("unknown parameter") != std::string_view::npos);
}

void test_embedded_help_page_contract() {
    const std::string_view html = kHelpPageHtml;
    CHECK(html.starts_with("<!doctype html>"));
    CHECK(html.find("</html>") != std::string_view::npos);
    CHECK(html.size() < 64 * 1024);
    for (std::string_view forbidden : {"http://", "https://", "//cdn", "<link", "<iframe", "<object", "<embed",
                                       "@import", "url(", "eval(", "new Function", "javascript:",
                                       "<script src", "innerHTML", "document.write", "WebSocket",
                                       "onclick=", "onload=", "onerror=", "method: \"POST\""}) {
        CHECK(html.find(forbidden) == std::string_view::npos);
    }
    CHECK(count_substring_occurrences(html, "<script>") == 1);
    CHECK(count_substring_occurrences(html, "<style>") == 1);

    // Style addresses are built from /api/status and the page's own origin.
    CHECK(html.find("fetch(\"/api/status\"") != std::string_view::npos);
    CHECK(html.find("origin + \"/camera/\" + style") != std::string_view::npos);
    CHECK(html.find("input.value = url;") != std::string_view::npos);

    // The table names every URL parameter of the camera page.
    for (std::string_view param : {"style", "region", "strength", "stylize", "background", "backdrop", "beauty",
                                   "beauty_detail", "mirror", "fit", "flip", "debug"}) {
        CHECK(html.find("<td class=\"name\"><code>" + std::string(param) + "</code></td>") !=
              std::string_view::npos);
    }
    CHECK(count_substring_occurrences(html, "<td class=\"name\">") == 12);
}

void test_socket_io_primitives() {
    // (a) ScopedFd move/reset/self-reset/release RAII semantics
    {
        ScopedFd empty_fd;
        CHECK(!empty_fd.valid() && empty_fd.get() == -1);

        int pfd[2]{-1, -1};
        CHECK(::pipe(pfd) == 0);
        const int rfd = pfd[0];
        const int wfd = pfd[1];
        {
            ScopedFd a(rfd);
            CHECK(a.valid() && a.get() == rfd);
            a.reset(rfd); // self-reset must not close
            CHECK(::fcntl(rfd, F_GETFD) != -1);

            ScopedFd b(std::move(a));
            CHECK(!a.valid() && b.get() == rfd);

            ScopedFd c(wfd);
            c = std::move(b); // closes wfd, takes rfd
            CHECK(::fcntl(wfd, F_GETFD) == -1 && errno == EBADF);
            CHECK(c.get() == rfd && !b.valid());
        }
        CHECK(::fcntl(rfd, F_GETFD) == -1 && errno == EBADF);
    }

    std::atomic<bool> running{true};

    // (b) Negative FD & nullptr guards
    {
        const SendContext ok_ctx{-1, running, std::chrono::steady_clock::now() + std::chrono::seconds(1)};
        CHECK(peer_disconnected(-1));
        CHECK(!send_iov_all_until(-1, nullptr, 0, ok_ctx));
        CHECK(!send_iov_all_until(-1, nullptr, 1, ok_ctx));
        CHECK(!send_all_until(-1, "", ok_ctx));
        CHECK(!send_all_until(-1, "abc", ok_ctx));
        CHECK(!send_all_cancellable(-1, "abc", -1, running));
        graceful_close_http_socket(-1, running);

        int sp[2]{-1, -1};
        CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, sp) == 0);
        CHECK(!send_iov_all_until(sp[0], nullptr, 1, ok_ctx));
        CHECK(send_iov_all_until(sp[0], nullptr, 0, ok_ctx));
        CHECK(send_all_until(sp[0], "", ok_ctx));
        ::close(sp[0]);
        ::close(sp[1]);
    }

    // (c) Multi-iovec partial writes + leading/middle/trailing zero-length iovecs + huge deadline
    {
        int pair[2]{-1, -1};
        CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, pair) == 0);
        int small_buf = 4096;
        ::setsockopt(pair[0], SOL_SOCKET, SO_SNDBUF, &small_buf, sizeof(small_buf));
        ::setsockopt(pair[1], SOL_SOCKET, SO_RCVBUF, &small_buf, sizeof(small_buf));

        std::string p1(24 * 1024, 'A');
        std::string p2(24 * 1024, 'B');
        std::string p3(16 * 1024, 'C');
        const std::string expected = p1 + p2 + p3;

        std::string got;
        got.reserve(expected.size());
        std::thread reader([&]() {
            char buf[2048];
            while (got.size() < expected.size()) {
                const ssize_t n = ::recv(pair[1], buf, sizeof(buf), 0);
                if (n <= 0) break;
                got.append(buf, static_cast<size_t>(n));
            }
        });

        iovec iovs[6]{
            {nullptr, 0},
            {p1.data(), p1.size()},
            {nullptr, 0},
            {p2.data(), p2.size()},
            {p3.data(), p3.size()},
            {nullptr, 0},
        };
        const SendContext huge_ctx{
            -1, running, std::chrono::steady_clock::now() + std::chrono::hours(24LL * 365 * 100)};
        CHECK(send_iov_all_until(pair[0], iovs, 6, huge_ctx));
        ::shutdown(pair[0], SHUT_WR);
        reader.join();
        CHECK(got == expected);
        ::close(pair[0]);
        ::close(pair[1]);
    }

    // (d) R10-05: send_iov_all_until() sending > IOV_MAX iovecs (1030 and 2500) cleanly over a socketpair
    for (size_t num_iovs : {size_t{1030}, size_t{2500}}) {
        int pair[2]{-1, -1};
        CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, pair) == 0);
        int small_buf = 4096;
        ::setsockopt(pair[0], SOL_SOCKET, SO_SNDBUF, &small_buf, sizeof(small_buf));
        ::setsockopt(pair[1], SOL_SOCKET, SO_RCVBUF, &small_buf, sizeof(small_buf));

        std::vector<std::string> chunks;
        chunks.reserve(num_iovs);
        std::vector<iovec> iovs(num_iovs);
        std::string expected;
        expected.reserve(num_iovs * 8);

        for (size_t i = 0; i < num_iovs; ++i) {
            if (i == 0 || i == 1023 || i == 1024 || i == 2048 || i == num_iovs - 1) {
                chunks.emplace_back();
                iovs[i] = {nullptr, 0};
            } else {
                std::string chunk(7, static_cast<char>('A' + (i % 26)));
                expected += chunk;
                chunks.push_back(std::move(chunk));
                iovs[i] = {chunks.back().data(), chunks.back().size()};
            }
        }

        std::string got;
        got.reserve(expected.size());
        std::thread reader([&]() {
            char buf[2048];
            while (got.size() < expected.size()) {
                const ssize_t n = ::recv(pair[1], buf, sizeof(buf), 0);
                if (n > 0) {
                    got.append(buf, static_cast<size_t>(n));
                } else if (n < 0 && errno == EINTR) {
                    continue;
                } else {
                    break;
                }
            }
        });

        const SendContext ctx{-1, running, std::chrono::steady_clock::now() + std::chrono::seconds(5)};
        CHECK(send_iov_all_until(pair[0], iovs.data(), iovs.size(), ctx));
        ::shutdown(pair[0], SHUT_WR);
        reader.join();
        CHECK(got == expected);
        ::close(pair[0]);
        ::close(pair[1]);
    }

    // (e) wake_fd cancellation (eventfd POLLIN), wake_fd error (POLLNVAL), vs deadline expiry
    {
        int pair[2]{-1, -1};
        CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, pair) == 0);
        int small_buf = 4096;
        ::setsockopt(pair[0], SOL_SOCKET, SO_SNDBUF, &small_buf, sizeof(small_buf));
        ::setsockopt(pair[1], SOL_SOCKET, SO_RCVBUF, &small_buf, sizeof(small_buf));

        const std::string fill_chunk(4096, 'F');
        while (::send(pair[0], fill_chunk.data(), fill_chunk.size(), MSG_NOSIGNAL | MSG_DONTWAIT) > 0) {
        }

        int efd = ::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
        CHECK(efd >= 0);
        std::thread waker([&]() {
            std::this_thread::sleep_for(std::chrono::milliseconds(40));
            const uint64_t one = 1;
            CHECK(::write(efd, &one, sizeof(one)) == static_cast<ssize_t>(sizeof(one)));
        });
        const auto t0 = std::chrono::steady_clock::now();
        CHECK(!send_all_cancellable(pair[0], "blocked", efd, running, std::chrono::milliseconds(5000)));
        const auto cancel_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                   std::chrono::steady_clock::now() - t0)
                                   .count();
        waker.join();
        CHECK(cancel_ms < 500);

        const int invalid_wake_fd = efd;
        ::close(efd);
        const auto t_nval = std::chrono::steady_clock::now();
        CHECK(!send_all_cancellable(pair[0], "blocked", invalid_wake_fd, running,
                                    std::chrono::milliseconds(5000)));
        const auto nval_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                 std::chrono::steady_clock::now() - t_nval)
                                 .count();
        CHECK(nval_ms < 250);

        int efd2 = ::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
        CHECK(efd2 >= 0);
        const auto t_exp = std::chrono::steady_clock::now();
        CHECK(!send_all_cancellable(pair[0], "blocked", efd2, running, std::chrono::milliseconds(60)));
        const auto exp_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                std::chrono::steady_clock::now() - t_exp)
                                .count();
        CHECK(exp_ms >= 45 && exp_ms < 500);
        ::close(efd2);
        ::close(pair[0]);
        ::close(pair[1]);
    }

    // (f) peer_disconnected(): MSG_PEEK non-destructive unread data vs SHUT_WR
    {
        int pair[2]{-1, -1};
        CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, pair) == 0);
        CHECK(!peer_disconnected(pair[0]));

        const char msg[] = "peek-safe";
        CHECK(::send(pair[1], msg, sizeof(msg) - 1, MSG_NOSIGNAL) ==
              static_cast<ssize_t>(sizeof(msg) - 1));
        CHECK(!peer_disconnected(pair[0]));

        char verify[32]{};
        const ssize_t rn = ::recv(pair[0], verify, sizeof(verify), MSG_DONTWAIT);
        CHECK(rn == static_cast<ssize_t>(sizeof(msg) - 1));
        CHECK(std::string_view(verify, static_cast<size_t>(rn)) == "peek-safe");

        CHECK(::shutdown(pair[1], SHUT_WR) == 0);
        CHECK(peer_disconnected(pair[0]));
        ::close(pair[0]);
        ::close(pair[1]);
    }

    // (g) graceful_close_http_socket(): SHUT_WR EOF + 16 KiB drain cap + running=false no-op
    {
        int pair[2]{-1, -1};
        CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, pair) == 0);
        int big_buf = 64 * 1024;
        ::setsockopt(pair[0], SOL_SOCKET, SO_RCVBUF, &big_buf, sizeof(big_buf));
        ::setsockopt(pair[1], SOL_SOCKET, SO_SNDBUF, &big_buf, sizeof(big_buf));

        std::atomic<bool> stopped{false};
        const std::string payload(24 * 1024, 'D');
        CHECK(::send(pair[1], payload.data(), payload.size(), MSG_NOSIGNAL) ==
              static_cast<ssize_t>(payload.size()));
        graceful_close_http_socket(pair[0], stopped);
        int avail_before = 0;
        ::ioctl(pair[0], FIONREAD, &avail_before);
        CHECK(avail_before == 24 * 1024);

        graceful_close_http_socket(pair[0], running);
        char eof_buf = 0;
        CHECK(::recv(pair[1], &eof_buf, 1, MSG_DONTWAIT) == 0);

        int avail_after = 0;
        ::ioctl(pair[0], FIONREAD, &avail_after);
        CHECK(avail_after == 8 * 1024);
        ::close(pair[0]);
        ::close(pair[1]);
    }

    // (h) Shared wait_fd_until() POLLHUP/POLLIN/POLLOUT, cancellation, and deadline semantics
    {
        const auto far_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);

        CHECK(wait_fd_until(-1, POLLIN, SendContext{-1, running, far_deadline}) ==
              PollWaitStatus::ClosedOrError);

        std::atomic<bool> stopped{false};
        int sp[2]{-1, -1};
        CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, sp) == 0);
        CHECK(wait_fd_until(sp[0], POLLIN, SendContext{-1, stopped, far_deadline}) ==
              PollWaitStatus::CancelledOrTimeout);

        const auto past = std::chrono::steady_clock::now() - std::chrono::milliseconds(1);
        CHECK(wait_fd_until(sp[0], POLLIN, SendContext{-1, running, past}) ==
              PollWaitStatus::CancelledOrTimeout);

        const auto short_deadline =
            std::chrono::steady_clock::now() + std::chrono::milliseconds(25);
        PollWaitStatus timeout_status = PollWaitStatus::Retry;
        for (int tries = 0; tries < 5 && timeout_status == PollWaitStatus::Retry; ++tries) {
            timeout_status = wait_fd_until(sp[0], POLLIN, SendContext{-1, running, short_deadline});
        }
        CHECK(timeout_status == PollWaitStatus::CancelledOrTimeout);

        ScopedFd wake(::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC));
        CHECK(wake.valid());
        const uint64_t one = 1;
        CHECK(::write(wake.get(), &one, sizeof(one)) == static_cast<ssize_t>(sizeof(one)));
        CHECK(wait_fd_until(sp[0], POLLIN, SendContext{wake.get(), running, far_deadline}) ==
              PollWaitStatus::CancelledOrTimeout);

        CHECK(wait_fd_until(sp[0], POLLOUT, SendContext{-1, running, far_deadline}) ==
              PollWaitStatus::Ready);
        const char ping = 'x';
        CHECK(::send(sp[1], &ping, 1, MSG_NOSIGNAL) == 1);
        CHECK(wait_fd_until(sp[0], POLLIN, SendContext{-1, running, far_deadline}) ==
              PollWaitStatus::Ready);
        char pong = 0;
        CHECK(::recv(sp[0], &pong, 1, MSG_DONTWAIT) == 1 && pong == 'x');

        const char msg[] = "buffered";
        CHECK(::send(sp[1], msg, sizeof(msg) - 1, MSG_NOSIGNAL) ==
              static_cast<ssize_t>(sizeof(msg) - 1));
        ::close(sp[1]);
        sp[1] = -1;

        CHECK(wait_fd_until(sp[0], POLLOUT, SendContext{-1, running, far_deadline}) ==
              PollWaitStatus::ClosedOrError);
        CHECK(wait_fd_until(sp[0], POLLIN, SendContext{-1, running, far_deadline}) ==
              PollWaitStatus::Ready);

        char drain[32]{};
        const ssize_t n = ::recv(sp[0], drain, sizeof(drain), MSG_DONTWAIT);
        CHECK(n == static_cast<ssize_t>(sizeof(msg) - 1));
        CHECK(std::string_view(drain, static_cast<size_t>(n)) == "buffered");
        CHECK(wait_fd_until(sp[0], POLLIN, SendContext{-1, running, far_deadline}) ==
              PollWaitStatus::Ready);
        CHECK(::recv(sp[0], drain, sizeof(drain), MSG_DONTWAIT) == 0);
        ::close(sp[0]);
    }
}

void test_sse_channel_unit() {
    auto make_constrained_pair = [](int sp[2], int& out_sndbuf) {
        CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, sp) == 0);
        int small_buf = 4096;
        ::setsockopt(sp[0], SOL_SOCKET, SO_SNDBUF, &small_buf, sizeof(small_buf));
        ::setsockopt(sp[1], SOL_SOCKET, SO_RCVBUF, &small_buf, sizeof(small_buf));
        socklen_t optlen = sizeof(out_sndbuf);
        out_sndbuf = 4096;
        ::getsockopt(sp[0], SOL_SOCKET, SO_SNDBUF, &out_sndbuf, &optlen);
        timeval tv{1, 0};
        ::setsockopt(sp[1], SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    };

    auto drain_nonblock_str = [](int fd, std::string& out) {
        char buf[4096];
        while (true) {
            const ssize_t n = ::recv(fd, buf, sizeof(buf), MSG_DONTWAIT);
            if (n > 0) {
                out.append(buf, static_cast<size_t>(n));
                continue;
            }
            break;
        }
    };

    auto drain_nonblock_discard = [](int fd) {
        char buf[16384];
        while (::recv(fd, buf, sizeof(buf), MSG_DONTWAIT) > 0) {
        }
    };

    // (a) SseChannel::~SseChannel() closes attached client FDs without explicit close_all()
    {
        int sp[2]{-1, -1};
        CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, sp) == 0);
        std::atomic<bool> running{true};
        {
            SseChannel ch;
            ch.reset(R"({"ok":true})");
            CHECK(ch.attach(sp[0], "", -1, running));
            CHECK(ch.client_count() == 1);
            const std::string init = recv_until_double_lf(sp[1]);
            CHECK(init.find("data: {\"ok\":true}") != std::string::npos);
        }
        timeval tv{1, 0};
        ::setsockopt(sp[1], SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        char eof_buf[32];
        CHECK(::recv(sp[1], eof_buf, sizeof(eof_buf), 0) == 0);
        ::close(sp[1]);
    }

    // (b) kMaxSsePendingBytes (>64 KiB) overflow eviction on single oversized partial-write frame
    {
        int sp[2]{-1, -1};
        int sndbuf = 0;
        make_constrained_pair(sp, sndbuf);
        std::atomic<bool> running{true};
        SseChannel ch;
        ch.reset(R"({"step":0})");
        CHECK(ch.attach(sp[0], "", -1, running));
        CHECK(ch.client_count() == 1);
        CHECK(recv_until_double_lf(sp[1]).find("\"step\":0") != std::string::npos);

        const std::string huge_json =
            std::string(R"({"blob":")") + std::string(512 * 1024, 'P') + "\"}";
        ch.publish(huge_json);
        CHECK(ch.client_count() == 0);

        std::string partial;
        char buf[8192];
        ssize_t last_n = -1;
        while ((last_n = ::recv(sp[1], buf, sizeof(buf), 0)) > 0) {
            partial.append(buf, static_cast<size_t>(last_n));
        }
        CHECK(last_n == 0);
        CHECK(!partial.empty() && partial.size() < huge_json.size());
        ::close(sp[1]);
    }

    // (c) Partial-write pending_offset drain + dirty resync
    {
        int sp[2]{-1, -1};
        int sndbuf = 0;
        make_constrained_pair(sp, sndbuf);
        std::atomic<bool> running{true};
        SseChannel ch;
        ch.reset(R"({"init":1})");
        CHECK(ch.attach(sp[0], "", -1, running));
        CHECK(ch.client_count() == 1);
        CHECK(recv_until_double_lf(sp[1]).find("\"init\":1") != std::string::npos);

        const size_t body_len = std::clamp<size_t>(static_cast<size_t>(sndbuf) + 4096, 8192, 48 * 1024);
        size_t total_published = 0;
        int avail = 0;
        for (int i = 0; i < 8; ++i) {
            const std::string msg =
                std::string(R"({"k":)") + std::to_string(i) + R"(,"d":")" + std::string(body_len, 'M') + "\"}";
            total_published += msg.size() + 8;
            ch.publish(msg);
            CHECK(ch.client_count() == 1);
            avail = 0;
            ::ioctl(sp[1], FIONREAD, &avail);
            if (static_cast<size_t>(avail) < total_published) {
                break;
            }
        }
        CHECK(static_cast<size_t>(avail) < total_published);

        ch.publish(R"({"resync":"PARTIAL_RESYNC_OK"})");
        CHECK(ch.client_count() == 1);

        std::string received;
        char small_chunk[512];
        const ssize_t r1 = ::recv(sp[1], small_chunk, sizeof(small_chunk), MSG_DONTWAIT);
        CHECK(r1 > 0);
        received.append(small_chunk, static_cast<size_t>(r1));
        ch.prune_disconnected();
        CHECK(ch.client_count() == 1);

        for (int step = 0; step < 64 && received.find("\"resync\":\"PARTIAL_RESYNC_OK\"") == std::string::npos;
             ++step) {
            drain_nonblock_str(sp[1], received);
            ch.prune_disconnected();
            drain_nonblock_str(sp[1], received);
        }
        CHECK(ch.client_count() == 1);
        CHECK(received.find("\"resync\":\"PARTIAL_RESYNC_OK\"") != std::string::npos);
        ch.close_all();
        ::close(sp[1]);
    }

    // (d) kMaxSseStalls (16) eviction on sustained EAGAIN with small frames
    {
        int sp[2]{-1, -1};
        int sndbuf = 0;
        make_constrained_pair(sp, sndbuf);
        std::atomic<bool> running{true};
        SseChannel ch;
        ch.reset(R"({"s":0})");
        CHECK(ch.attach(sp[0], "", -1, running));
        CHECK(ch.client_count() == 1);
        CHECK(recv_until_double_lf(sp[1]).find("\"s\":0") != std::string::npos);

        const std::string pad(256, 'S');
        int stalls_observed = 0;
        int prev_avail = -1;
        for (int i = 0; i < 1000 && ch.client_count() > 0; ++i) {
            ch.publish(std::string(R"({"n":)") + std::to_string(i) + R"(,"p":")" + pad + "\"}");
            int avail = 0;
            ::ioctl(sp[1], FIONREAD, &avail);
            if (avail == prev_avail) {
                ++stalls_observed;
            } else {
                prev_avail = avail;
            }
        }
        CHECK(ch.client_count() == 0);
        CHECK(stalls_observed >= 1 && stalls_observed <= 20);

        char buf[4096];
        ssize_t n = 0;
        while ((n = ::recv(sp[1], buf, sizeof(buf), 0)) > 0) {
        }
        CHECK(n == 0);
        ::close(sp[1]);
    }

    // (e) Direct socketpair attach() delta delivery while initial snapshot send is paused,
    //     post-close_all() rejection, & reset() recovery
    {
        int sp[2]{-1, -1};
        int sndbuf = 0;
        make_constrained_pair(sp, sndbuf);
        std::atomic<bool> running{true};
        SseChannel ch;
        ch.reset(std::string(R"({"init":")") + std::string(128 * 1024, 'I') + "\"}");

        std::atomic<bool> attach_ok{false};
        std::thread attacher([&]() {
            attach_ok.store(ch.attach(sp[0], "http://localhost:8787", -1, running));
        });

        int avail = 0;
        for (int i = 0; i < 100 && avail == 0; ++i) {
            ::ioctl(sp[1], FIONREAD, &avail);
            if (avail == 0) std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        CHECK(avail > 0);
        CHECK(ch.client_count() == 0);

        ch.publish(R"({"delta":"SOCKETPAIR_DELTA_OK"})");

        const std::string expected_delta = "data: {\"delta\":\"SOCKETPAIR_DELTA_OK\"}\n\n";
        std::string stream;
        char buf[16384];
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(2000);
        while (std::chrono::steady_clock::now() < deadline &&
               stream.find(expected_delta) == std::string::npos) {
            const ssize_t n = ::recv(sp[1], buf, sizeof(buf), MSG_DONTWAIT);
            if (n > 0) {
                stream.append(buf, static_cast<size_t>(n));
            } else {
                // attach() sends the delta without blocking: when the send buffer was
                // still full it only marks the client dirty, and the delta then goes
                // out with the next publish / prune, as in production. Drive that here
                // instead of depending on how fast the buffer happened to drain.
                ch.prune_disconnected();
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
        }
        attacher.join();
        CHECK(attach_ok.load());
        CHECK(ch.client_count() == 1);
        CHECK(stream.find("Access-Control-Allow-Origin: http://localhost:8787\r\n") != std::string::npos);
        CHECK(stream.find("IIIIIIIIIIIIIIII") != std::string::npos);
        CHECK(stream.find(expected_delta) != std::string::npos);

        ch.close_all();
        CHECK(ch.client_count() == 0);
        ::close(sp[1]);

        int sp2[2]{-1, -1};
        CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, sp2) == 0);
        CHECK(!ch.attach(sp2[0], "", -1, running));
        CHECK(ch.client_count() == 0);
        ::close(sp2[0]);
        ::close(sp2[1]);

        ch.reset(R"({"reopened":true})");
        int sp3[2]{-1, -1};
        CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, sp3) == 0);
        CHECK(ch.attach(sp3[0], "", -1, running));
        CHECK(ch.client_count() == 1);
        CHECK(recv_until_double_lf(sp3[1]).find("\"reopened\":true") != std::string::npos);
        ch.close_all();
        ::close(sp3[1]);
    }

    // (f) SseChannel::attach() delta-delivery failure at cap 32 -> zero healthy-slot eviction
    //     and caller retains sole FD ownership
    {
        const size_t fds_before = count_open_fds();
        std::atomic<bool> running{true};
        SseChannel ch;
        ch.reset(R"({"init":0})");

        std::vector<int> healthy_peers;
        healthy_peers.reserve(32);
        for (int i = 0; i < 32; ++i) {
            int sp[2]{-1, -1};
            CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, sp) == 0);
            int large_buf = 512 * 1024;
            ::setsockopt(sp[0], SOL_SOCKET, SO_SNDBUF, &large_buf, sizeof(large_buf));
            ::setsockopt(sp[1], SOL_SOCKET, SO_RCVBUF, &large_buf, sizeof(large_buf));
            timeval tv{1, 0};
            ::setsockopt(sp[1], SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
            CHECK(ch.attach(sp[0], "", -1, running));
            CHECK(recv_until_double_lf(sp[1]).find("\"init\":0") != std::string::npos);
            healthy_peers.push_back(sp[1]);
        }
        CHECK(ch.client_count() == 32);

        int sp33[2]{-1, -1};
        CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, sp33) == 0);
        int tiny_buf = 4096;
        ::setsockopt(sp33[0], SOL_SOCKET, SO_SNDBUF, &tiny_buf, sizeof(tiny_buf));
        ::setsockopt(sp33[1], SOL_SOCKET, SO_RCVBUF, &tiny_buf, sizeof(tiny_buf));

        ch.publish(std::string(R"({"init":")") + std::string(24 * 1024, 'I') + "\"}");
        CHECK(ch.client_count() == 32);
        for (int pfd : healthy_peers) {
            drain_nonblock_discard(pfd);
        }

        std::atomic<bool> attach_ok{true};
        std::thread attacher([&]() {
            attach_ok.store(ch.attach(sp33[0], "", -1, running));
        });

        int avail = 0;
        for (int i = 0; i < 100 && avail == 0; ++i) {
            ::ioctl(sp33[1], FIONREAD, &avail);
            if (avail == 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
        }
        CHECK(avail > 0);
        CHECK(ch.client_count() == 32);

        ch.publish(std::string(R"({"delta":")") + std::string(200 * 1024, 'D') + "\"}");
        CHECK(ch.client_count() == 32);

        int mid_buf = 32 * 1024;
        ::setsockopt(sp33[0], SOL_SOCKET, SO_SNDBUF, &mid_buf, sizeof(mid_buf));
        char wake_buf[4096];
        CHECK(::recv(sp33[1], wake_buf, sizeof(wake_buf), 0) > 0);

        attacher.join();
        CHECK(!attach_ok.load());
        // Failed attach() must NOT close sp33[0]; caller remains sole owner
        CHECK(::fcntl(sp33[0], F_GETFD) >= 0);
        ::close(sp33[0]);
        ::close(sp33[1]);

        CHECK(ch.client_count() == 32);
        for (int pfd : healthy_peers) {
            drain_nonblock_discard(pfd);
        }
        ch.publish(R"({"verify":"ALL_32_PRESERVED"})");
        for (int pfd : healthy_peers) {
            CHECK(recv_until_double_lf(pfd).find("\"verify\":\"ALL_32_PRESERVED\"") != std::string::npos);
        }
        ch.close_all();
        for (int pfd : healthy_peers) {
            ::close(pfd);
        }
        CHECK(count_open_fds() == fds_before);
    }

    // (g) SseChannel::prune_disconnected() evicting stalled pending-buffer client after kMaxSseStalls
    {
        int sp[2]{-1, -1};
        int sndbuf = 0;
        make_constrained_pair(sp, sndbuf);

        std::atomic<bool> running{true};
        SseChannel ch;
        ch.reset(R"({"p":0})");
        CHECK(ch.attach(sp[0], "", -1, running));
        CHECK(ch.client_count() == 1);
        CHECK(recv_until_double_lf(sp[1]).find("\"p\":0") != std::string::npos);

        const size_t body_len = std::clamp<size_t>(static_cast<size_t>(sndbuf) + 4096, 8192, 48 * 1024);
        size_t total_published = 0;
        int avail = 0;
        for (int i = 0; i < 8; ++i) {
            const std::string msg =
                std::string(R"({"i":)") + std::to_string(i) + R"(,"d":")" + std::string(body_len, 'P') + "\"}";
            total_published += msg.size() + 8;
            ch.publish(msg);
            CHECK(ch.client_count() == 1);
            avail = 0;
            ::ioctl(sp[1], FIONREAD, &avail);
            if (static_cast<size_t>(avail) < total_published) {
                break;
            }
        }
        CHECK(static_cast<size_t>(avail) < total_published);

        for (int tick = 0; tick < 14; ++tick) {
            ch.prune_disconnected();
            CHECK(ch.client_count() == 1);
        }
        ch.prune_disconnected();
        CHECK(ch.client_count() == 0);

        char drain[4096];
        ssize_t n = 0;
        while ((n = ::recv(sp[1], drain, sizeof(drain), 0)) > 0) {
        }
        CHECK(n == 0);
        ::close(sp[1]);
    }

    // (h) SseChannel 32-client capacity eviction ordering (oldest healthy evicted, dead middle slot pruned first)
    //     + RAII ScopedFd single-ownership on failed attach() (zero double-close, zero FD leaks)
    {
        const size_t fds_before = count_open_fds();
        std::atomic<bool> running{true};

        // 1) Capacity eviction at 32-client cap
        {
            SseChannel ch;
            ch.reset(R"({"cap":0})");
            std::vector<int> peers;
            peers.reserve(34);
            for (int i = 0; i < 32; ++i) {
                int sp[2]{-1, -1};
                CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, sp) == 0);
                timeval tv{1, 0};
                ::setsockopt(sp[1], SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
                CHECK(ch.attach(sp[0], "", -1, running));
                CHECK(recv_until_double_lf(sp[1]).find("\"cap\":0") != std::string::npos);
                peers.push_back(sp[1]);
            }
            CHECK(ch.client_count() == 32);

            // 33rd healthy client evicts oldest slot (peers[0]) cleanly
            int sp33[2]{-1, -1};
            CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, sp33) == 0);
            timeval tv{1, 0};
            ::setsockopt(sp33[1], SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
            CHECK(ch.attach(sp33[0], "", -1, running));
            CHECK(recv_until_double_lf(sp33[1]).find("\"cap\":0") != std::string::npos);
            peers.push_back(sp33[1]);
            CHECK(ch.client_count() == 32);

            char eof_buf[32];
            CHECK(::recv(peers[0], eof_buf, sizeof(eof_buf), 0) == 0);
            ::close(peers[0]);
            peers[0] = -1;

            ch.publish(R"({"cap":1})");
            CHECK(recv_until_double_lf(peers[1]).find("\"cap\":1") != std::string::npos);
            CHECK(recv_until_double_lf(sp33[1]).find("\"cap\":1") != std::string::npos);
            for (size_t i = 2; i < 32; ++i) {
                drain_nonblock_discard(peers[i]);
            }

            // Close dead middle slot (peers[5]) -> 34th attaches by pruning dead slot without evicting peers[1]
            ::close(peers[5]);
            peers[5] = -1;

            int sp34[2]{-1, -1};
            CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, sp34) == 0);
            ::setsockopt(sp34[1], SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
            CHECK(ch.attach(sp34[0], "", -1, running));
            CHECK(recv_until_double_lf(sp34[1]).find("\"cap\":1") != std::string::npos);
            peers.push_back(sp34[1]);
            CHECK(ch.client_count() == 32);

            ch.publish(R"({"cap":2})");
            CHECK(recv_until_double_lf(peers[1]).find("\"cap\":2") != std::string::npos);
            CHECK(recv_until_double_lf(sp34[1]).find("\"cap\":2") != std::string::npos);

            ch.close_all();
            CHECK(ch.client_count() == 0);
            for (int pfd : peers) {
                if (pfd >= 0) ::close(pfd);
            }
        }

        // 2) Closed channel: attach() returns false and caller remains sole owner of client_fd
        {
            SseChannel ch;
            ch.reset(R"({"ok":true})");
            ch.close_all();

            int sp[2]{-1, -1};
            CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, sp) == 0);
            ScopedFd client_fd(sp[0]);
            ScopedFd peer_fd(sp[1]);

            CHECK(!ch.attach(client_fd.get(), {}, -1, running));
            CHECK(::fcntl(client_fd.get(), F_GETFD) >= 0);
            CHECK(ch.client_count() == 0);
        }

        // 3) Disconnected peer during attach(): returns false and caller remains sole owner
        {
            SseChannel ch;
            ch.reset(R"({"ok":true})");

            int sp[2]{-1, -1};
            CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, sp) == 0);
            ScopedFd client_fd(sp[0]);
            ::close(sp[1]);

            CHECK(!ch.attach(client_fd.get(), {}, -1, running));
            CHECK(::fcntl(client_fd.get(), F_GETFD) >= 0);
            CHECK(ch.client_count() == 0);
        }

        // 4) Reset closes all attached ScopedFds cleanly without leak
        {
            SseChannel ch;
            ch.reset(R"({"n":1})");

            int sp[2]{-1, -1};
            CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, sp) == 0);
            ScopedFd client_fd(sp[0]);
            ScopedFd peer_fd(sp[1]);

            CHECK(ch.attach(client_fd.get(), {}, -1, running));
            client_fd.release();
            CHECK(ch.client_count() == 1);

            ch.reset(R"({"n":2})");
            CHECK(ch.client_count() == 0);
        }

        CHECK(count_open_fds() == fds_before);
    }
}

void test_mjpeg_channel_unit() {
    const size_t fds_before = count_open_fds();

    // (a) Scatter-gather framing, loopback ACAO vs empty origin, and idle-frame reclamation on disconnect
    {
        MjpegChannel ch;
        ch.reset();
        CHECK(!ch.wants_frame());
        CHECK(ch.client_count() == 0);
        CHECK(ch.attach_stream(-1, "") == MjpegChannel::AttachResult::Failed);

        int sp[2]{-1, -1};
        CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, sp) == 0);
        timeval tv{1, 0};
        ::setsockopt(sp[1], SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

        CHECK(ch.attach_stream(sp[0], "http://localhost:8787") == MjpegChannel::AttachResult::Attached);
        CHECK(ch.client_count() == 1);
        CHECK(ch.wants_frame());

        std::string stream_data;
        char buf[2048];
        while (stream_data.find("\r\n\r\n") == std::string::npos) {
            const ssize_t n = ::recv(sp[1], buf, sizeof(buf), 0);
            CHECK(n > 0);
            stream_data.append(buf, static_cast<size_t>(n));
        }
        CHECK(stream_data.find("200 OK") != std::string::npos);
        CHECK(stream_data.find("multipart/x-mixed-replace; boundary=frame") != std::string::npos);
        CHECK(stream_data.find("Cross-Origin-Resource-Policy: same-site\r\n") != std::string::npos);
        CHECK(stream_data.find("Access-Control-Allow-Origin: http://localhost:8787\r\n") != std::string::npos);

        const std::vector<uint8_t> jpg1 = {0xFF, 0xD8, 0x11, 0x22, 0xFF, 0xD9};
        const std::vector<uint8_t> jpg2 = {0xFF, 0xD8, 0x33, 0x44, 0x55, 0xFF, 0xD9};
        const std::string exp1 =
            "--frame\r\nContent-Type: image/jpeg\r\nContent-Length: 6\r\n\r\n" +
            std::string(reinterpret_cast<const char*>(jpg1.data()), jpg1.size()) + "\r\n";
        const std::string exp2 =
            "--frame\r\nContent-Type: image/jpeg\r\nContent-Length: 7\r\n\r\n" +
            std::string(reinterpret_cast<const char*>(jpg2.data()), jpg2.size()) + "\r\n";

        ch.publish(jpg1);
        for (int i = 0; i < 32 && stream_data.find(exp1) == std::string::npos; ++i) {
            const ssize_t n = ::recv(sp[1], buf, sizeof(buf), 0);
            if (n <= 0) break;
            stream_data.append(buf, static_cast<size_t>(n));
        }
        CHECK(stream_data.find(exp1) != std::string::npos);

        ch.publish(jpg2);
        for (int i = 0; i < 32 && stream_data.find(exp2) == std::string::npos; ++i) {
            const ssize_t n = ::recv(sp[1], buf, sizeof(buf), 0);
            if (n <= 0) break;
            stream_data.append(buf, static_cast<size_t>(n));
        }
        CHECK(stream_data.find(exp2) != std::string::npos);

        ::close(sp[1]);
        for (int i = 0; i < 40 && ch.client_count() > 0; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
        }
        CHECK(ch.client_count() == 0);
        ch.reap_finished();
        CHECK(!ch.wants_frame());
        CHECK(ch.wait_snapshot(std::chrono::milliseconds(40)) == nullptr);
        ch.close_all();
    }

    // (b) Stalled-peer wake_fd cancellation
    {
        MjpegChannel ch;
        ch.reset();
        int sp[2]{-1, -1};
        CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, sp) == 0);
        int small_buf = 4096;
        ::setsockopt(sp[0], SOL_SOCKET, SO_SNDBUF, &small_buf, sizeof(small_buf));
        ::setsockopt(sp[1], SOL_SOCKET, SO_RCVBUF, &small_buf, sizeof(small_buf));

        int efd = ::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
        CHECK(efd >= 0);

        CHECK(ch.attach_stream(sp[0], "", efd) == MjpegChannel::AttachResult::Attached);
        CHECK(ch.client_count() == 1);

        std::vector<uint8_t> big_jpg(256 * 1024, 0xAB);
        ch.publish(big_jpg);
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        CHECK(ch.client_count() == 1);

        const auto t0 = std::chrono::steady_clock::now();
        const uint64_t one = 1;
        CHECK(::write(efd, &one, sizeof(one)) == static_cast<ssize_t>(sizeof(one)));
        for (int i = 0; i < 50 && ch.client_count() > 0; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        const auto dt_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                               std::chrono::steady_clock::now() - t0)
                               .count();
        CHECK(ch.client_count() == 0);
        CHECK(dt_ms < 500);
        ch.reap_finished();
        ch.close_all();
        ::close(efd);
        ::close(sp[1]);
    }

    // (c) Snapshot freshness, concurrent sibling waiter races, idle-frame reclamation,
    //     client cap (12), and close_all() / reset() lifecycle
    {
        MjpegChannel ch;
        ch.reset();

        const std::vector<uint8_t> f_idle = {0xFF, 0xD8, 0x01, 0xFF, 0xD9};
        ch.publish(f_idle);
        auto s1 = ch.wait_snapshot(std::chrono::milliseconds(50));
        CHECK(s1 != nullptr && *s1 == f_idle);
        CHECK(ch.wait_snapshot(std::chrono::milliseconds(40)) == nullptr);

        ch.publish(f_idle);
        std::this_thread::sleep_for(std::chrono::milliseconds(530));
        ch.reap_finished();
        CHECK(ch.wait_snapshot(std::chrono::milliseconds(40)) == nullptr);

        std::shared_ptr<const std::vector<uint8_t>> w1;
        std::shared_ptr<const std::vector<uint8_t>> w2;
        std::atomic<int> entered{0};
        std::thread t1([&]() {
            entered.fetch_add(1, std::memory_order_release);
            w1 = ch.wait_snapshot(std::chrono::milliseconds(500));
        });
        std::thread t2([&]() {
            entered.fetch_add(1, std::memory_order_release);
            w2 = ch.wait_snapshot(std::chrono::milliseconds(500));
        });
        for (int i = 0; i < 40 && (entered.load(std::memory_order_acquire) < 2 || !ch.wants_frame()); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        CHECK(ch.wants_frame());
        const std::vector<uint8_t> f_race = {0xFF, 0xD8, 0x77, 0x88, 0xFF, 0xD9};
        ch.publish(f_race);
        t1.join();
        t2.join();
        CHECK(w1 != nullptr && *w1 == f_race);
        CHECK(w2 != nullptr && *w2 == f_race);
        CHECK(!ch.wants_frame());

        std::shared_ptr<const std::vector<uint8_t>> w_closed;
        const auto tc0 = std::chrono::steady_clock::now();
        std::thread t_wait([&]() { w_closed = ch.wait_snapshot(std::chrono::milliseconds(2000)); });
        for (int i = 0; i < 40 && !ch.wants_frame(); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        ch.close_all();
        t_wait.join();
        const auto close_wake_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                       std::chrono::steady_clock::now() - tc0)
                                       .count();
        CHECK(w_closed == nullptr);
        CHECK(close_wake_ms < 500);

        int sp_rej[2]{-1, -1};
        CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, sp_rej) == 0);
        CHECK(ch.attach_stream(sp_rej[0], "") == MjpegChannel::AttachResult::Closed);
        ::close(sp_rej[0]);
        ::close(sp_rej[1]);

        ch.reset();
        std::vector<int> peer_fds;
        peer_fds.reserve(12);
        for (int i = 0; i < 12; ++i) {
            int p[2]{-1, -1};
            CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, p) == 0);
            CHECK(ch.attach_stream(p[0], "") == MjpegChannel::AttachResult::Attached);
            peer_fds.push_back(p[1]);
        }
        CHECK(ch.client_count() == 12);
        int extra[2]{-1, -1};
        CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, extra) == 0);
        CHECK(ch.attach_stream(extra[0], "") == MjpegChannel::AttachResult::TooManyClients);
        ::close(extra[0]);
        ::close(extra[1]);

        ch.close_all();
        CHECK(ch.client_count() == 0);
        for (int pfd : peer_fds) ::close(pfd);
    }

    // (d) publish({}) no-op: does not wake a blocked snapshot waiter or emit a 0-byte frame part
    {
        MjpegChannel ch;
        ch.reset();

        int sp[2]{-1, -1};
        CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, sp) == 0);
        ScopedFd peer_fd(sp[1]);
        timeval tv{1, 0};
        ::setsockopt(peer_fd.get(), SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

        CHECK(ch.attach_stream(sp[0], "") == MjpegChannel::AttachResult::Attached);
        std::string stream_data;
        char buf[2048];
        while (stream_data.find("\r\n\r\n") == std::string::npos) {
            const ssize_t n = ::recv(peer_fd.get(), buf, sizeof(buf), 0);
            CHECK(n > 0);
            stream_data.append(buf, static_cast<size_t>(n));
        }

        std::shared_ptr<const std::vector<uint8_t>> snap;
        std::atomic<bool> waiter_entered{false};
        long long waiter_ms = 0;
        std::thread t_snap([&]() {
            waiter_entered.store(true, std::memory_order_release);
            const auto t0 = std::chrono::steady_clock::now();
            snap = ch.wait_snapshot(std::chrono::milliseconds(120));
            waiter_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now() - t0)
                            .count();
        });
        for (int i = 0; i < 40 && !waiter_entered.load(std::memory_order_acquire); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(15));

        ch.publish({});
        t_snap.join();
        CHECK(snap == nullptr);
        CHECK(waiter_ms >= 90);

        pollfd pfd{};
        pfd.fd = peer_fd.get();
        pfd.events = POLLIN;
        CHECK(::poll(&pfd, 1, 30) == 0);

        const std::vector<uint8_t> valid_jpg = {0xFF, 0xD8, 0xAA, 0xBB, 0xFF, 0xD9};
        const std::string exp_valid =
            "--frame\r\nContent-Type: image/jpeg\r\nContent-Length: 6\r\n\r\n" +
            std::string(reinterpret_cast<const char*>(valid_jpg.data()), valid_jpg.size()) + "\r\n";
        ch.publish(valid_jpg);
        for (int i = 0; i < 32 && stream_data.find(exp_valid) == std::string::npos; ++i) {
            const ssize_t n = ::recv(peer_fd.get(), buf, sizeof(buf), 0);
            if (n <= 0) break;
            stream_data.append(buf, static_cast<size_t>(n));
        }
        const size_t hdr_end = stream_data.find("\r\n\r\n");
        CHECK(hdr_end != std::string::npos);
        CHECK(stream_data.find("Content-Length: 0") == std::string::npos);
        CHECK(stream_data.substr(hdr_end + 4) == exp_valid);

        ch.close_all();
        CHECK(ch.client_count() == 0);
    }

    // (e) attach_stream() with pre-closed peer: immediate worker exit, clean reap_finished(), zero FD leaks
    {
        const size_t fds_sub = count_open_fds();
        MjpegChannel ch;
        ch.reset();

        int sp[2]{-1, -1};
        CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, sp) == 0);
        ::close(sp[1]);

        const auto t0 = std::chrono::steady_clock::now();
        CHECK(ch.attach_stream(sp[0], "") == MjpegChannel::AttachResult::Attached);
        for (int i = 0; i < 50 && ch.client_count() > 0; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        const auto exit_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                 std::chrono::steady_clock::now() - t0)
                                 .count();
        CHECK(ch.client_count() == 0);
        CHECK(exit_ms < 500);

        for (int i = 0; i < 20 && count_open_fds() != fds_sub; ++i) {
            ch.reap_finished();
            if (count_open_fds() != fds_sub) {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
        }
        CHECK(count_open_fds() == fds_sub);
        CHECK(!ch.wants_frame());
        ch.close_all();
    }

    // (f) Non-loopback origin omits Access-Control-Allow-Origin while preserving CORP/Vary/nosniff
    {
        MjpegChannel ch;
        ch.reset();

        int sp[2]{-1, -1};
        CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, sp) == 0);
        ScopedFd peer_fd(sp[1]);
        timeval tv{1, 0};
        ::setsockopt(peer_fd.get(), SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

        CHECK(ch.attach_stream(sp[0], "https://evil.example") == MjpegChannel::AttachResult::Attached);
        std::string hdrs;
        char buf[2048];
        while (hdrs.find("\r\n\r\n") == std::string::npos) {
            const ssize_t n = ::recv(peer_fd.get(), buf, sizeof(buf), 0);
            CHECK(n > 0);
            hdrs.append(buf, static_cast<size_t>(n));
        }
        CHECK(hdrs.find("200 OK") != std::string::npos);
        CHECK(hdrs.find("Access-Control-Allow-Origin:") == std::string::npos);
        CHECK(hdrs.find("Cross-Origin-Resource-Policy: same-site\r\n") != std::string::npos);
        CHECK(hdrs.find("Vary: Origin\r\n") != std::string::npos);
        CHECK(hdrs.find("X-Content-Type-Options: nosniff\r\n") != std::string::npos);

        ch.close_all();
        CHECK(ch.client_count() == 0);
    }

    // (g) Simultaneously disconnecting all 12 (kMaxMjpegClients) clients and reaping in one call
    {
        const size_t fds_sub = count_open_fds();
        MjpegChannel ch;
        ch.reset();

        std::vector<int> peer_fds;
        peer_fds.reserve(12);
        timeval tv{1, 0};
        for (int i = 0; i < 12; ++i) {
            int sp[2]{-1, -1};
            CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, sp) == 0);
            ::setsockopt(sp[1], SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
            CHECK(ch.attach_stream(sp[0], "") == MjpegChannel::AttachResult::Attached);
            peer_fds.push_back(sp[1]);
        }
        CHECK(ch.client_count() == 12);

        char buf[2048];
        for (int pfd : peer_fds) {
            std::string hdrs;
            while (hdrs.find("\r\n\r\n") == std::string::npos) {
                const ssize_t n = ::recv(pfd, buf, sizeof(buf), 0);
                CHECK(n > 0);
                hdrs.append(buf, static_cast<size_t>(n));
            }
        }

        for (int pfd : peer_fds) {
            ::close(pfd);
        }
        peer_fds.clear();

        for (int i = 0; i < 100 && ch.client_count() > 0; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        CHECK(ch.client_count() == 0);
        // Allow all 12 workers to complete ScopeExit::done.store(true) before the single reap call.
        std::this_thread::sleep_for(std::chrono::milliseconds(50));

        ch.reap_finished();
        CHECK(count_open_fds() == fds_sub);
        CHECK(!ch.wants_frame());

        for (int i = 0; i < 12; ++i) {
            int sp[2]{-1, -1};
            CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, sp) == 0);
            CHECK(ch.attach_stream(sp[0], "") == MjpegChannel::AttachResult::Attached);
            peer_fds.push_back(sp[1]);
        }
        CHECK(ch.client_count() == 12);

        ch.close_all();
        CHECK(ch.client_count() == 0);
        for (int pfd : peer_fds) ::close(pfd);
        CHECK(count_open_fds() == fds_sub);
    }

    CHECK(count_open_fds() == fds_before);
}

} // namespace

int main() {
    test_http_protocol_helpers();
    test_embedded_camera_page_contract();
    test_camera_page_url_settings_contract();
    test_embedded_help_page_contract();
    test_socket_io_primitives();
    test_sse_channel_unit();
    test_mjpeg_channel_unit();

    std::cout << "All fast server unit tests passed!\n";
    return 0;
}
