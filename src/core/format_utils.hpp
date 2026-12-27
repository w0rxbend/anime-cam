#pragma once

// Generic, dependency-free string / number helpers shared by every module:
// strict locale-independent parsers, finite-value sanitizers, and a minimal
// JSON string writer. Nothing in here may depend on vision or geometry types.

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>

namespace acam {

inline std::string trim(std::string_view sv) {
    size_t a = 0;
    while (a < sv.size() && std::isspace(static_cast<unsigned char>(sv[a]))) {
        ++a;
    }
    size_t b = sv.size();
    while (b > a && std::isspace(static_cast<unsigned char>(sv[b - 1]))) {
        --b;
    }
    return std::string(sv.substr(a, b - a));
}

inline std::string to_lower(std::string_view sv) {
    std::string out(sv);
    for (char& c : out) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return out;
}

inline float sanitize_finite(float v, float fallback = 0.0f) {
    if (!std::isfinite(v)) {
        return fallback;
    }
    return (v == 0.0f) ? 0.0f : v;
}

inline float clamp_finite(float v, float lo, float hi, float fallback) {
    if (!std::isfinite(v)) {
        return std::clamp(fallback, lo, hi);
    }
    return std::clamp(v, lo, hi);
}

inline int64_t saturating_add_i64(int64_t a, int64_t b) {
    if (b > 0 && a > std::numeric_limits<int64_t>::max() - b) {
        return std::numeric_limits<int64_t>::max();
    }
    if (b < 0 && a < std::numeric_limits<int64_t>::min() - b) {
        return std::numeric_limits<int64_t>::min();
    }
    return a + b;
}

inline int64_t saturating_sub_i64(int64_t a, int64_t b) {
    if (b < 0 && a > std::numeric_limits<int64_t>::max() + b) {
        return std::numeric_limits<int64_t>::max();
    }
    if (b > 0 && a < std::numeric_limits<int64_t>::min() + b) {
        return std::numeric_limits<int64_t>::min();
    }
    return a - b;
}

inline std::ostringstream make_json_stream(int precision = 4) {
    std::ostringstream os;
    os.imbue(std::locale::classic());
    os << std::fixed << std::setprecision(precision);
    return os;
}

// Length (2..4) of the well-formed UTF-8 sequence that starts at sv[i] with a
// lead byte >= 0x80, or 0 when there is none (stray continuation byte, overlong
// form, surrogate, beyond U+10FFFF, truncated).
inline size_t utf8_sequence_length(std::string_view sv, size_t i) {
    const auto at = [&](size_t k) { return static_cast<unsigned char>(sv[k]); };
    const auto tail = [&](size_t k) { return k < sv.size() && (at(k) & 0xC0) == 0x80; };
    const unsigned char b0 = at(i);
    if (b0 >= 0xC2 && b0 <= 0xDF) {
        return tail(i + 1) ? 2 : 0;
    }
    if (b0 >= 0xE0 && b0 <= 0xEF) {
        if (!tail(i + 1) || !tail(i + 2)) {
            return 0;
        }
        const unsigned char b1 = at(i + 1);
        if ((b0 == 0xE0 && b1 < 0xA0) || (b0 == 0xED && b1 > 0x9F)) {
            return 0;
        }
        return 3;
    }
    if (b0 >= 0xF0 && b0 <= 0xF4) {
        if (!tail(i + 1) || !tail(i + 2) || !tail(i + 3)) {
            return 0;
        }
        const unsigned char b1 = at(i + 1);
        if ((b0 == 0xF0 && b1 < 0x90) || (b0 == 0xF4 && b1 > 0x8F)) {
            return 0;
        }
        return 4;
    }
    return 0;
}

// Writes `sv` as a JSON string. The result is always valid UTF-8 JSON: bytes
// that are not part of a well-formed UTF-8 sequence (file names are arbitrary
// bytes on Linux) become U+FFFD.
inline void write_json_string(std::ostringstream& os, std::string_view sv) {
    static constexpr char kHex[] = "0123456789abcdef";
    os << '"';
    for (size_t i = 0; i < sv.size(); ++i) {
        const char c = sv[i];
        const unsigned char uc = static_cast<unsigned char>(c);
        if (uc >= 0x80) {
            const size_t len = utf8_sequence_length(sv, i);
            if (len == 0) {
                os << "\\ufffd";
            } else {
                os << sv.substr(i, len);
                i += len - 1;
            }
            continue;
        }
        switch (uc) {
            case '"': os << "\\\""; break;
            case '\\': os << "\\\\"; break;
            case '\n': os << "\\n"; break;
            case '\r': os << "\\r"; break;
            case '\t': os << "\\t"; break;
            default:
                if (uc < 0x20) {
                    os << "\\u00" << kHex[(uc >> 4) & 0x0F] << kHex[uc & 0x0F];
                } else {
                    os << c;
                }
                break;
        }
    }
    os << '"';
}

namespace format_detail {

template <class Int>
[[nodiscard]] bool parse_strict_decimal(std::string_view val, Int& out) {
    if (val.empty()) {
        return false;
    }
    Int parsed = 0;
    const char* const begin = val.data();
    const char* const end = begin + val.size();
    const auto [ptr, ec] = std::from_chars(begin, end, parsed, 10);
    if (ec != std::errc{} || ptr != end) {
        return false;
    }
    out = parsed;
    return true;
}

} // namespace format_detail

// Strict parsers: the whole string must be consumed, no leading '+' or
// whitespace, no locale dependence. `out` is untouched on failure.
[[nodiscard]] inline bool parse_strict_int(std::string_view val, int& out) {
    return format_detail::parse_strict_decimal(val, out);
}

[[nodiscard]] inline bool parse_strict_int64(std::string_view val, int64_t& out) {
    return format_detail::parse_strict_decimal(val, out);
}

[[nodiscard]] inline bool parse_strict_float(std::string_view val, float& out) {
    if (val.empty()) {
        return false;
    }
    float parsed = 0.0f;
    const char* const begin = val.data();
    const char* const end = begin + val.size();
    const auto [ptr, ec] = std::from_chars(begin, end, parsed, std::chars_format::general);
    if (ec != std::errc{} || ptr != end || !std::isfinite(parsed)) {
        return false;
    }
    out = parsed;
    return true;
}

// Strict boolean for query/CLI values: exactly "0" or "1".
[[nodiscard]] inline bool parse_strict_bool01(std::string_view val, bool& out) {
    if (val == "1") {
        out = true;
        return true;
    }
    if (val == "0") {
        out = false;
        return true;
    }
    return false;
}

inline constexpr size_t kMaxNameTokenLen = 64;

// Identifier shared by the CLI and the HTTP control endpoint for style and
// background names: [A-Za-z0-9_.-]{1,64}. Safe to echo into JSON, logs and
// file names without escaping.
inline bool is_name_token(std::string_view sv) {
    if (sv.empty() || sv.size() > kMaxNameTokenLen) {
        return false;
    }
    for (char c : sv) {
        const bool ok = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
                        (c >= '0' && c <= '9') || c == '_' || c == '.' || c == '-';
        if (!ok) {
            return false;
        }
    }
    return true;
}

} // namespace acam
