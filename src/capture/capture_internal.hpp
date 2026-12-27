#pragma once

// Helpers shared by the capture translation units (V4L2 camera, V4L2 output, JPEG file
// I/O). Internal to src/capture: not part of any public interface.

#include <cerrno>
#include <cstdint>
#include <string>
#include <sys/ioctl.h>
#include <system_error>
#include <unistd.h>

struct v4l2_capability;

namespace acam::capture_detail {

inline constexpr int kMaxImageDim = 8192;
inline constexpr int kMinFps = 1;
inline constexpr int kMaxFps = 1000;

// Closes the descriptor on scope exit (close() errors are ignored: read-only use, or the
// owner is already on an error path).
struct FdGuard {
    int fd = -1;
    explicit FdGuard(int f) noexcept : fd(f) {}
    ~FdGuard() {
        if (fd >= 0) {
            ::close(fd);
        }
    }
    FdGuard(const FdGuard&) = delete;
    FdGuard& operator=(const FdGuard&) = delete;
};

// Calls close() on the object at scope exit unless commit() was reached, so a multi-step
// open() can return early from any failure and still leave the object closed.
template <class T>
class CloseUnlessCommitted {
public:
    explicit CloseUnlessCommitted(T& obj) noexcept : obj_(obj) {}
    ~CloseUnlessCommitted() {
        if (!committed_) {
            obj_.close();
        }
    }
    CloseUnlessCommitted(const CloseUnlessCommitted&) = delete;
    CloseUnlessCommitted& operator=(const CloseUnlessCommitted&) = delete;

    void commit() noexcept { committed_ = true; }

private:
    T& obj_;
    bool committed_ = false;
};

// ioctl() that retries when interrupted by a signal.
inline int xioctl(int fd, unsigned long req, void* arg) {
    int r;
    do {
        r = ::ioctl(fd, req, arg);
    } while (r == -1 && errno == EINTR);
    return r;
}

inline std::string format_errno(int err_no) {
    return std::generic_category().message(err_no);
}

// V4L2 fourcc code as text, e.g. "MJPG" / "YUYV".
inline std::string fourcc_to_string(uint32_t fmt) {
    const char s[5] = {
        static_cast<char>(fmt & 0xFF),
        static_cast<char>((fmt >> 8) & 0xFF),
        static_cast<char>((fmt >> 16) & 0xFF),
        static_cast<char>((fmt >> 24) & 0xFF),
        '\0',
    };
    return std::string(s);
}

// Opens the V4L2 character device `device_path` read-write and non-blocking and queries
// its capabilities into `cap`. Returns the descriptor (owned by the caller), or -1 with
// `err` set when the node cannot be opened, is not a character device or is not V4L2.
// Defined in v4l2_camera.cpp.
[[nodiscard]] int open_v4l2_char_device(const std::string& device_path, v4l2_capability& cap,
                                        std::string& err);

// The capability bits of the opened node itself (not of the whole physical device, which
// is what `capabilities` describes on drivers that fill in `device_caps`).
// Defined in v4l2_camera.cpp.
[[nodiscard]] uint32_t v4l2_node_caps(const v4l2_capability& cap);

} // namespace acam::capture_detail
