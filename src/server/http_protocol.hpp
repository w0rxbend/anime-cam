#pragma once

#include <optional>
#include <string>
#include <string_view>

namespace acam {

// Shared HTTP security / CORP / CORS header policy across StreamServer, SseChannel, and MjpegChannel.
inline constexpr std::string_view kNoSniffHeader = "X-Content-Type-Options: nosniff\r\n";
inline constexpr std::string_view kCorpSameSite = "Cross-Origin-Resource-Policy: same-site\r\n";
inline constexpr std::string_view kVaryOriginHeader = "Vary: Origin\r\n";
inline constexpr std::string_view kPageSecurityHeaders =
    "Content-Security-Policy: default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
    "img-src 'self'; connect-src 'self'; object-src 'none'; base-uri 'none'; form-action 'none'; "
    "frame-ancestors 'self'\r\n"
    "X-Frame-Options: SAMEORIGIN\r\n"
    "Referrer-Policy: no-referrer\r\n";

struct HttpRequestLine {
    std::string_view method;
    std::string_view target;
    std::string_view query;
    std::string_view version;
};

struct HostHeader {
    bool present = false;
    bool duplicate = false;
    std::string_view value{};
};

struct OriginHeader {
    bool present = false;
    bool ambiguous = false;
    std::string_view value{};
};

// Pure RFC 9110/9112 HTTP parsing and Host/Origin/Sec-Fetch-Site validation helpers.
[[nodiscard]] bool parse_http_request_line(std::string_view raw, HttpRequestLine& out);
[[nodiscard]] bool validate_http_header_block(std::string_view header_block);
std::optional<std::string_view> find_query_param(std::string_view query, std::string_view key);
[[nodiscard]] bool is_loopback_origin(std::string_view origin);
void append_loopback_cors_header(std::string& hdr, std::string_view origin);
HostHeader extract_host_header(std::string_view header_block);
[[nodiscard]] bool is_allowed_host(std::string_view host_header, std::string_view bind_host, int bind_port);
OriginHeader extract_origin_header(std::string_view header_block);
std::string_view extract_sec_fetch_site(std::string_view header_block);
bool is_allowed_origin_for_request(const OriginHeader& origin, std::string_view sec_fetch_site,
                                   std::string_view host_header, std::string_view bind_host,
                                   int bind_port);

} // namespace acam
