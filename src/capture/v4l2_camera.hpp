#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

struct v4l2_buffer;

namespace acam {

struct VideoDeviceInfo {
    int index = 0;
    std::string path;
    std::string name;
    std::string driver;
    std::string bus_info;
    std::vector<std::string> formats;
    // True for v4l2loopback nodes (driver "v4l2 loopback"). Such a node may be this
    // application's own virtual-camera output, so it must never be auto-selected as
    // the capture source; it stays listed so the user can still pick it explicitly.
    bool is_loopback = false;
};

struct FrameRGB {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> data; // RGB24, width * height * 3 bytes
};

// Enumerate Linux V4L2 video capture devices (skips metadata-only nodes).
// v4l2loopback nodes that currently expose a capture stream are listed with
// is_loopback = true; callers doing auto-selection must skip those.
std::vector<VideoDeviceInfo> list_video_devices();

// True when a VIDIOC_QUERYCAP driver name identifies a v4l2loopback device.
bool is_v4l2_loopback_driver(std::string_view driver);

// JPEG file helpers (load_jpeg_file / save_jpeg_file) live in capture/jpeg_file.hpp.

// Decode an MJPEG/JPEG byte buffer into RGB24.
// - If tj_handle is null, a temporary TurboJPEG decompressor is created for this call.
// - If expected_w > 0 and expected_h > 0, rejects frames whose decoded dimensions differ.
// - If expected_w == 0 and expected_h == 0, accepts any valid dimensions in 1..8192.
// - On failure, `out` is left completely untouched.
[[nodiscard]] bool decode_mjpeg_frame(void* tj_handle, const uint8_t* src, size_t len,
                        int expected_w, int expected_h, FrameRGB& out, std::string& err);

// Decode a packed YUYV 4:2:2 frame with explicit row stride (bytesperline) into RGB24.
// Returns false if dimensions are invalid or len < height * max(bytesperline, width * 2).
[[nodiscard]] bool decode_yuyv_frame(const uint8_t* src, size_t len, int width, int height,
                       size_t bytesperline, FrameRGB& out);

class V4L2Camera {
public:
    V4L2Camera() = default;
    ~V4L2Camera();

    V4L2Camera(const V4L2Camera&) = delete;
    V4L2Camera& operator=(const V4L2Camera&) = delete;

    [[nodiscard]] bool open(const std::string& device_path, int req_width, int req_height, int req_fps, std::string& err);
    void close();

    // Grab the latest frame (blocking up to timeout_ms) and decode to RGB24.
    [[nodiscard]] bool grab_rgb(FrameRGB& out, int timeout_ms, std::string& err);

    int width() const { return width_; }
    int height() const { return height_; }
    int fps() const { return fps_; }
    size_t bytesperline() const { return bytesperline_; }
    bool disconnected() const { return disconnected_; }
    std::string pixel_format() const { return pixfmt_str_; }

private:
    struct MmapBuffer {
        void* start = nullptr;
        size_t length = 0;
    };

    // RAII guard that requeues a held V4L2 buffer on scope exit unless released,
    // marking disconnected_ if the fallback requeue fails.
    struct RequeueGuard {
        V4L2Camera* cam = nullptr;
        uint32_t index = 0;
        bool armed = false;

        explicit RequeueGuard(V4L2Camera* camera) noexcept : cam(camera) {}
        RequeueGuard(V4L2Camera* camera, uint32_t idx) noexcept
            : cam(camera), index(idx), armed(camera != nullptr) {}
        ~RequeueGuard();

        RequeueGuard(const RequeueGuard&) = delete;
        RequeueGuard& operator=(const RequeueGuard&) = delete;

        void hold(uint32_t idx) noexcept {
            index = idx;
            armed = (cam != nullptr);
        }
        void release() noexcept {
            armed = false;
        }
    };

    bool negotiate_format(const std::string& device_path, int req_width, int req_height, std::string& err);
    void negotiate_fps(int req_fps);
    bool map_capture_buffers(std::string& err);
    bool decode_mjpeg(const uint8_t* src, size_t len, FrameRGB& out, std::string& err);
    bool decode_yuyv(const uint8_t* src, size_t len, FrameRGB& out) const;
    bool wait_for_frame(int timeout_ms, std::string& err);
    bool drain_latest_buffer(v4l2_buffer& out_latest, std::string& err);
    bool requeue_buffer(uint32_t index, int* out_errno = nullptr);

    int fd_ = -1;
    int width_ = 0;
    int height_ = 0;
    int fps_ = 30;
    uint32_t pixfmt_ = 0;
    std::string pixfmt_str_;
    size_t bytesperline_ = 0;
    bool streaming_ = false;
    bool disconnected_ = false;
    std::vector<MmapBuffer> buffers_;
    void* tj_handle_ = nullptr;
    std::vector<uint8_t> decode_scratch_;
};

} // namespace acam
