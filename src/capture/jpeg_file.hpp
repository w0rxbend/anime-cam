#pragma once

#include "capture/v4l2_camera.hpp"

#include <string>

namespace acam {

// Decode a JPEG image file from disk into RGB24 (used by the one-shot --image mode).
// Only regular files up to 64 MiB are accepted; on failure `out` is left untouched.
[[nodiscard]] bool load_jpeg_file(const std::string& path, FrameRGB& out, std::string& err);

// Encode an RGB24 frame as a 4:4:4 JPEG and write it to `path` (created or truncated,
// mode 0644). `quality` is clamped to 1..100. A failed write removes the partial file.
[[nodiscard]] bool save_jpeg_file(const std::string& path, const FrameRGB& frame, int quality, std::string& err);

} // namespace acam
