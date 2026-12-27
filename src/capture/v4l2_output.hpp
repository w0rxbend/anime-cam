#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace acam {

// Convert packed RGB24 to packed YUYV 4:2:2 (BT.601, limited range: Y 16..235, Cb/Cr 16..240).
// Chroma of each horizontal pixel pair is computed from the rounded average of both pixels.
// Each output row is ((width + 1) / 2) * 4 bytes: for an odd width the last pixel is
// replicated into the second luma sample of the trailing macropixel. No-op on null
// pointers or non-positive dimensions.
void rgb24_to_yuyv(const uint8_t* rgb, int width, int height, uint8_t* yuyv);

// Writer for a V4L2 output node, i.e. a v4l2loopback virtual camera (/dev/videoN).
// Frames are pushed with plain write(); consumers (OBS, browsers, ...) read the same
// node as an ordinary capture device.
class V4L2Output {
public:
    V4L2Output() = default;
    ~V4L2Output();

    V4L2Output(const V4L2Output&) = delete;
    V4L2Output& operator=(const V4L2Output&) = delete;

    // Opens the node and negotiates YUYV at exactly width x height (width must be even).
    // Fails if the driver substitutes another size or pixel format (v4l2loopback does
    // this when a consumer already pinned a different format on the node).
    [[nodiscard]] bool open(const std::string& device_path, int width, int height, int fps, std::string& err);
    bool is_open() const { return fd_ >= 0; }

    // Converts one RGB24 frame to YUYV and write()s it as a single full frame.
    // width/height must equal the opened size.
    [[nodiscard]] bool write_rgb(const uint8_t* rgb, int width, int height, std::string& err);

    void close();

    int width() const { return width_; }
    int height() const { return height_; }
    const std::string& path() const { return path_; }

private:
    int fd_ = -1;
    int width_ = 0;
    int height_ = 0;
    size_t stride_ = 0; // bytes per output row (>= width * 2)
    std::string path_;
    std::vector<uint8_t> yuyv_;
};

} // namespace acam
