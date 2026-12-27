#include "server/http_protocol.hpp"

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>

namespace acam {

namespace {

constexpr int kMaxTcpPort = 65535;
constexpr size_t kMaxPortDigits = 5;
constexpr size_t kMaxMethodLen = 16;
constexpr size_t kMaxDnsNameLen = 253; // RFC 1035

struct ParsedAuthority {
    std::string_view host;
    std::optional<int> port;
};

bool is_valid_tcp_port(int port) {
    return port >= 1 && port <= kMaxTcpPort;
}

bool is_ascii_digit(char c) {
    return c >= '0' && c <= '9';
}

bool is_ascii_alpha(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}

bool is_ascii_hex_digit(char c) {
    return is_ascii_digit(c) || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}

// C0 controls (including bare CR, NUL and tab) or DEL.
bool is_ctl_char(char c) {
    const unsigned char uc = static_cast<unsigned char>(c);
    return uc < 0x20 || uc == 0x7F;
}

// Printable ASCII without the space: everything else is illegal in a request target or authority.
bool is_visible_ascii(char c) {
    const unsigned char uc = static_cast<unsigned char>(c);
    return uc > 0x20 && uc < 0x7F;
}

bool contains_ctl_char(std::string_view s) {
    for (char c : s) {
        if (is_ctl_char(c)) return true;
    }
    return false;
}

char ascii_lower(char c) {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

bool ascii_iequals(std::string_view a, std::string_view b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (ascii_lower(a[i]) != ascii_lower(b[i])) return false;
    }
    return true;
}

std::string_view trim_ows(std::string_view s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) {
        s.remove_prefix(1);
    }
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t')) {
        s.remove_suffix(1);
    }
    return s;
}

std::optional<int> parse_http_port(std::string_view s) {
    if (s.empty() || s.size() > kMaxPortDigits || s.front() == '0') return std::nullopt;
    int port = 0;
    for (char c : s) {
        if (!is_ascii_digit(c)) return std::nullopt;
        port = port * 10 + (c - '0');
    }
    if (!is_valid_tcp_port(port)) return std::nullopt;
    return port;
}

std::optional<ParsedAuthority> parse_host_authority(std::string_view authority) {
    if (authority.empty()) return std::nullopt;
    for (char c : authority) {
        if (!is_visible_ascii(c) || c == '/' || c == '\\' || c == '@' || c == '?' || c == '#') {
            return std::nullopt;
        }
    }

    if (authority.front() == '[') {
        const size_t rb = authority.find(']');
        if (rb == std::string_view::npos) return std::nullopt;
        const std::string_view host = authority.substr(0, rb + 1);
        const std::string_view rest = authority.substr(rb + 1);
        if (rest.empty()) {
            return ParsedAuthority{host, std::nullopt};
        }
        if (rest.front() != ':') return std::nullopt;
        const auto port = parse_http_port(rest.substr(1));
        if (!port.has_value()) return std::nullopt;
        return ParsedAuthority{host, port};
    }

    const size_t colon = authority.find(':');
    if (colon == std::string_view::npos) {
        return ParsedAuthority{authority, std::nullopt};
    }
    if (authority.find(':', colon + 1) != std::string_view::npos) {
        return std::nullopt;
    }
    const std::string_view host = authority.substr(0, colon);
    if (host.empty()) return std::nullopt;
    const auto port = parse_http_port(authority.substr(colon + 1));
    if (!port.has_value()) return std::nullopt;
    return ParsedAuthority{host, port};
}

bool is_valid_wildcard_hostname(std::string_view host) {
    if (host.empty()) return false;
    if (host.front() == '[') {
        if (host.back() != ']' || host.size() < 4) return false;
        const std::string_view inner = host.substr(1, host.size() - 2);
        bool has_colon = false;
        for (char c : inner) {
            if (c == ':') {
                has_colon = true;
            } else if (!is_ascii_hex_digit(c) && c != '.') {
                return false;
            }
        }
        return has_colon;
    }

    if (host.size() > kMaxDnsNameLen) return false;
    if (host.front() == '.' || host.back() == '.' || host.front() == '-' || host.back() == '-') {
        return false;
    }
    char prev = '\0';
    for (char c : host) {
        const bool is_alnum = is_ascii_digit(c) || is_ascii_alpha(c);
        if (!is_alnum && c != '-' && c != '.') return false;
        if (c == '.' && prev == '.') return false;
        prev = c;
    }
    return true;
}

template <typename Fn>
void for_each_http_header(std::string_view header_block, Fn&& visitor) {
    const size_t first_nl = header_block.find('\n');
    if (first_nl == std::string_view::npos) return;

    size_t pos = first_nl + 1;
    while (pos < header_block.size()) {
        const size_t nl = header_block.find('\n', pos);
        const size_t end = (nl == std::string_view::npos) ? header_block.size() : nl;
        std::string_view line = header_block.substr(pos, end - pos);
        if (!line.empty() && line.back() == '\r') {
            line.remove_suffix(1);
        }
        if (line.empty()) break;

        const size_t colon = line.find(':');
        if (colon != std::string_view::npos) {
            const std::string_view name = line.substr(0, colon);
            const std::string_view val = trim_ows(line.substr(colon + 1));
            if (!visitor(name, val)) break;
        }
        if (nl == std::string_view::npos) break;
        pos = nl + 1;
    }
}

// A header that must appear at most once. A repeated field leaves `value` empty.
struct SingleHeader {
    bool present = false;
    bool repeated = false;
    std::string_view value{};
};

SingleHeader find_single_header(std::string_view header_block, std::string_view lowercase_name) {
    SingleHeader out{};
    for_each_http_header(header_block, [&](std::string_view name, std::string_view val) {
        if (!ascii_iequals(name, lowercase_name)) return true;
        if (out.present) {
            out.repeated = true;
            out.value = {};
            return false;
        }
        out.present = true;
        out.value = val;
        return true;
    });
    return out;
}

bool is_http_tchar(char c) {
    if (is_ascii_alpha(c) || is_ascii_digit(c)) {
        return true;
    }
    switch (c) {
        case '!': case '#': case '$': case '%': case '&': case '\'': case '*':
        case '+': case '-': case '.': case '^': case '_': case '`': case '|': case '~':
            return true;
        default:
            return false;
    }
}

} // namespace

bool parse_http_request_line(std::string_view raw, HttpRequestLine& out) {
    out = HttpRequestLine{};
    if (raw.empty()) return false;

    const size_t lf = raw.find('\n');
    std::string_view line = (lf == std::string_view::npos) ? raw : raw.substr(0, lf);
    if (lf != std::string_view::npos && !line.empty() && line.back() == '\r') {
        line.remove_suffix(1);
    }
    if (line.empty()) return false;

    // Reject control chars (including bare CR, NUL, tabs, DEL) anywhere in the request line.
    if (contains_ctl_char(line)) return false;

    const size_t sp1 = line.find(' ');
    if (sp1 == std::string_view::npos || sp1 == 0) return false;
    const size_t sp2 = line.find(' ', sp1 + 1);
    if (sp2 == std::string_view::npos || sp2 == sp1 + 1) return false;

    const std::string_view method = line.substr(0, sp1);
    const std::string_view full_target = line.substr(sp1 + 1, sp2 - sp1 - 1);
    const std::string_view version = line.substr(sp2 + 1);

    if (method.size() > kMaxMethodLen) return false;
    for (char c : method) {
        if (c < 'A' || c > 'Z') return false;
    }

    if (full_target.empty()) return false;
    if (!(full_target[0] == '/' || (full_target == "*" && method == "OPTIONS"))) return false;
    for (char c : full_target) {
        if (!is_visible_ascii(c)) return false;
    }

    if (version != "HTTP/1.1" && version != "HTTP/1.0") return false;

    std::string_view target = full_target;
    std::string_view query;
    const size_t qpos = full_target.find('?');
    if (qpos != std::string_view::npos) {
        target = full_target.substr(0, qpos);
        query = full_target.substr(qpos + 1);
    }

    out.method = method;
    out.target = target;
    out.query = query;
    out.version = version;
    return true;
}

bool validate_http_header_block(std::string_view header_block) {
    if (header_block.empty()) return false;

    const size_t first_lf = header_block.find('\n');
    if (first_lf == std::string_view::npos || first_lf == 0 || header_block[first_lf - 1] != '\r') {
        return false;
    }
    const std::string_view req_line = header_block.substr(0, first_lf - 1);
    if (req_line.empty() || contains_ctl_char(req_line)) return false;

    size_t pos = first_lf + 1;
    while (pos < header_block.size()) {
        const size_t lf = header_block.find('\n', pos);
        if (lf == std::string_view::npos || lf == pos || header_block[lf - 1] != '\r') {
            return false;
        }
        const std::string_view line = header_block.substr(pos, (lf - 1) - pos);
        pos = lf + 1;

        if (line.empty()) {
            return pos == header_block.size();
        }
        if (line.front() == ' ' || line.front() == '\t') {
            return false;
        }

        const size_t colon = line.find(':');
        if (colon == std::string_view::npos || colon == 0) {
            return false;
        }
        const std::string_view name = line.substr(0, colon);
        for (char c : name) {
            if (!is_http_tchar(c)) return false;
        }

        const std::string_view val = line.substr(colon + 1);
        for (char c : val) {
            if (c != '\t' && is_ctl_char(c)) {
                return false;
            }
        }
    }
    return true;
}

std::optional<std::string_view> find_query_param(std::string_view query, std::string_view key) {
    if (key.empty() || query.empty()) return std::nullopt;
    size_t pos = 0;
    while (pos <= query.size()) {
        const size_t amp = query.find('&', pos);
        const std::string_view pair =
            (amp == std::string_view::npos) ? query.substr(pos) : query.substr(pos, amp - pos);
        const size_t eq = pair.find('=');
        const std::string_view k = (eq == std::string_view::npos) ? pair : pair.substr(0, eq);
        if (k == key) {
            return (eq == std::string_view::npos) ? std::string_view{} : pair.substr(eq + 1);
        }
        if (amp == std::string_view::npos) break;
        pos = amp + 1;
    }
    return std::nullopt;
}

bool is_loopback_origin(std::string_view origin) {
    constexpr std::string_view kPrefixes[] = {
        "http://127.0.0.1",
        "http://localhost",
        "http://[::1]",
    };
    std::string_view rest;
    bool matched = false;
    for (std::string_view prefix : kPrefixes) {
        if (origin.size() >= prefix.size() && ascii_iequals(origin.substr(0, prefix.size()), prefix)) {
            rest = origin.substr(prefix.size());
            matched = true;
            break;
        }
    }
    if (!matched) return false;
    if (rest.empty()) return true;
    if (rest.front() != ':') return false;
    return parse_http_port(rest.substr(1)).has_value();
}

void append_loopback_cors_header(std::string& hdr, std::string_view origin) {
    if (is_loopback_origin(origin)) {
        hdr += "Access-Control-Allow-Origin: ";
        hdr.append(origin.data(), origin.size());
        hdr += "\r\n";
    }
}

HostHeader extract_host_header(std::string_view header_block) {
    const SingleHeader host = find_single_header(header_block, "host");
    return HostHeader{.present = host.present, .duplicate = host.repeated, .value = host.value};
}

bool is_allowed_host(std::string_view host_header, std::string_view bind_host, int bind_port) {
    if (!is_valid_tcp_port(bind_port)) return false;
    const auto parsed = parse_host_authority(host_header);
    if (!parsed.has_value()) return false;

    if (bind_host == "0.0.0.0") {
        return is_valid_wildcard_hostname(parsed->host);
    }

    if (parsed->port.has_value() && *parsed->port != bind_port) {
        return false;
    }
    if (parsed->host == "127.0.0.1" || parsed->host == "[::1]" || ascii_iequals(parsed->host, "localhost")) {
        return true;
    }
    return !bind_host.empty() && ascii_iequals(parsed->host, bind_host);
}

OriginHeader extract_origin_header(std::string_view header_block) {
    const SingleHeader origin = find_single_header(header_block, "origin");
    return OriginHeader{.present = origin.present, .ambiguous = origin.repeated, .value = origin.value};
}

std::string_view extract_sec_fetch_site(std::string_view header_block) {
    std::string_view found;
    bool seen = false;
    for_each_http_header(header_block, [&](std::string_view name, std::string_view val) {
        if (!ascii_iequals(name, "sec-fetch-site")) return true;
        if (val.empty()) {
            found = "cross-site";
            return false;
        }
        if (ascii_iequals(val, "cross-site")) {
            found = val;
            return false;
        }
        if (seen && !ascii_iequals(found, val)) {
            found = "cross-site";
            return false;
        }
        seen = true;
        found = val;
        return true;
    });
    return found;
}

bool is_allowed_origin_for_request(const OriginHeader& origin, std::string_view sec_fetch_site,
                                   std::string_view host_header, std::string_view bind_host,
                                   int bind_port) {
    if (!is_valid_tcp_port(bind_port)) return false;
    if (!sec_fetch_site.empty() &&
        !ascii_iequals(sec_fetch_site, "same-origin") &&
        !ascii_iequals(sec_fetch_site, "same-site") &&
        !ascii_iequals(sec_fetch_site, "none")) {
        return false;
    }
    if (origin.ambiguous) {
        return false;
    }
    if (!origin.present) {
        return true;
    }
    if (is_loopback_origin(origin.value)) {
        return true;
    }

    constexpr std::string_view kHttpPrefix = "http://";
    if (origin.value.size() <= kHttpPrefix.size() ||
        !ascii_iequals(origin.value.substr(0, kHttpPrefix.size()), kHttpPrefix)) {
        return false;
    }
    const std::string_view origin_authority = origin.value.substr(kHttpPrefix.size());

    if (bind_host == "0.0.0.0") {
        return !host_header.empty() &&
               is_allowed_host(host_header, bind_host, bind_port) &&
               ascii_iequals(origin_authority, host_header);
    }

    const auto parsed = parse_host_authority(origin_authority);
    if (!parsed.has_value()) {
        return false;
    }
    if (parsed->port.has_value() && *parsed->port != bind_port) {
        return false;
    }
    return !bind_host.empty() && ascii_iequals(parsed->host, bind_host);
}

} // namespace acam
