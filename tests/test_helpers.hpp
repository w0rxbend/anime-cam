#pragma once

// Small helpers shared by several test binaries (each test is its own executable).

#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string_view>
#include <vector>

namespace test_helpers {

// Non-finite inputs for the "bad numbers are rejected" checks.
inline constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
inline constexpr float kInf = std::numeric_limits<float>::infinity();

inline bool near(double a, double b, double tol) {
    return std::fabs(a - b) <= tol;
}

inline bool contains(std::string_view haystack, std::string_view needle) {
    return haystack.find(needle) != std::string_view::npos;
}

// Reads a whole file; false when it is missing, empty or unreadable.
inline bool read_file_bytes(const std::filesystem::path& path, std::vector<unsigned char>& out) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) return false;
    const auto sz = ifs.tellg();
    if (sz <= 0) return false;
    out.resize(static_cast<size_t>(sz));
    ifs.seekg(0, std::ios::beg);
    return static_cast<bool>(ifs.read(reinterpret_cast<char*>(out.data()), sz));
}

} // namespace test_helpers
