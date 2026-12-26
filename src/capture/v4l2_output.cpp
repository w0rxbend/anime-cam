#include "capture/v4l2_output.hpp"

#include <algorithm>
#include <cerrno>
#include <fcntl.h>
#include <limits>
#include <linux/videodev2.h>
#include <new>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <system_error>
#include <unistd.h>

namespace acam {

namespace {

constexpr int kMaxImageDim = 8192;
constexpr int kMinFps = 1;
constexpr int kMaxFps = 1000;

int xioctl(int fd, unsigned long req, void* arg) {
    int r;
    do {
        r = ::ioctl(fd, req, arg);
    } while (r == -1 && errno == EINTR);
    return r;
}

std::string format_errno(int err_no) {
    return std::generic_category().message(err_no);
}

std::string fourcc_to_string(uint32_t fmt) {
    char s[5] = {
        static_cast<char>(fmt & 0xFF),
        static_cast<char>((fmt >> 8) & 0xFF),
        static_cast<char>((fmt >> 16) & 0xFF),
        static_cast<char>((fmt >> 24) & 0xFF),
        '\0',
    };
    return std::string(s);
}

// BT.601 limited-range integer approximation (8-bit fixed point, round to nearest).
// Results are provably within 16..235 (luma) and 16..240 (chroma) for 0..255 inputs.
inline uint8_t luma601(int r, int g, int b) {
    return static_cast<uint8_t>(((66 * r + 129 * g + 25 * b + 128) >> 8) + 16);
}
inline uint8_t cb601(int r, int g, int b) {
    return static_cast<uint8_t>(((-38 * r - 74 * g + 112 * b + 128) >> 8) + 128);
}
inline uint8_t cr601(int r, int g, int b) {
    return static_cast<uint8_t>(((112 * r - 94 * g - 18 * b + 128) >> 8) + 128);
}

void rgb24_row_to_yuyv(const uint8_t* src, int width, uint8_t* dst) {
    const int pairs = width / 2;
    for (int i = 0; i < pairs; ++i) {
        const int r0 = src[0], g0 = src[1], b0 = src[2];
        const int r1 = src[3], g1 = src[4], b1 = src[5];
        const int ra = (r0 + r1 + 1) >> 1;
        const int ga = (g0 + g1 + 1) >> 1;
        const int ba = (b0 + b1 + 1) >> 1;
        dst[0] = luma601(r0, g0, b0);
        dst[1] = cb601(ra, ga, ba);
        dst[2] = luma601(r1, g1, b1);
        dst[3] = cr601(ra, ga, ba);
        src += 6;
        dst += 4;
    }
    if ((width & 1) != 0) {
        const int r = src[0], g = src[1], b = src[2];
        const uint8_t y = luma601(r, g, b);
        dst[0] = y;
        dst[1] = cb601(r, g, b);
        dst[2] = y;
        dst[3] = cr601(r, g, b);
    }
}

} // namespace

void rgb24_to_yuyv(const uint8_t* rgb, int width, int height, uint8_t* yuyv) {
    if (!rgb || !yuyv || width <= 0 || height <= 0) {
        return;
    }
    const size_t src_stride = static_cast<size_t>(width) * 3;
    const size_t dst_stride = (static_cast<size_t>(width) + 1) / 2 * 4;
    for (int y = 0; y < height; ++y) {
        rgb24_row_to_yuyv(rgb + static_cast<size_t>(y) * src_stride, width,
                          yuyv + static_cast<size_t>(y) * dst_stride);
    }
}

V4L2Output::~V4L2Output() {
    close();
}

bool V4L2Output::open(const std::string& device_path, int width, int height, int fps, std::string& err) {
    close();

    if (width <= 0 || height <= 0 || width > kMaxImageDim || height > kMaxImageDim) {
        err = "Invalid virtual camera frame size (width and height must be 1..8192)";
        return false;
    }
    if ((width & 1) != 0) {
        err = "Virtual camera width must be even for YUYV output";
        return false;
    }
    if (device_path.empty()) {
        err = "Empty virtual camera device path";
        return false;
    }

    struct OpenCleanupGuard {
        V4L2Output* out = nullptr;
        bool committed = false;
        ~OpenCleanupGuard() {
            if (out && !committed) {
                out->close();
            }
        }
    };
    OpenCleanupGuard cleanup{this, false};

    // O_NONBLOCK only guards the open() itself against FIFOs / odd nodes; it is cleared
    // below once the node is known to be a V4L2 output so write() pushes whole frames.
    fd_ = ::open(device_path.c_str(), O_RDWR | O_NONBLOCK | O_CLOEXEC | O_NOCTTY);
    if (fd_ < 0) {
        const int err_no = errno;
        err = "Cannot open " + device_path + ": " + format_errno(err_no);
        return false;
    }

    struct stat st{};
    if (::fstat(fd_, &st) != 0) {
        const int err_no = errno;
        err = "fstat failed on " + device_path + ": " + format_errno(err_no);
        return false;
    }
    if (!S_ISCHR(st.st_mode)) {
        err = "Device is not a character device: " + device_path;
        return false;
    }

    v4l2_capability cap{};
    if (xioctl(fd_, VIDIOC_QUERYCAP, &cap) != 0) {
        const int err_no = errno;
        err = "VIDIOC_QUERYCAP failed on " + device_path + ": " + format_errno(err_no);
        return false;
    }
    const uint32_t caps = (cap.capabilities & V4L2_CAP_DEVICE_CAPS) ? cap.device_caps
                                                                    : cap.capabilities;
    if ((caps & V4L2_CAP_VIDEO_OUTPUT) == 0) {
        err = "Device does not support V4L2 video output (not a v4l2loopback node?): " + device_path;
        return false;
    }

    const int fl = ::fcntl(fd_, F_GETFL);
    if (fl < 0 || ::fcntl(fd_, F_SETFL, fl & ~O_NONBLOCK) != 0) {
        const int err_no = errno;
        err = "fcntl failed on " + device_path + ": " + format_errno(err_no);
        return false;
    }

    v4l2_format fmt{};
    fmt.type = V4L2_BUF_TYPE_VIDEO_OUTPUT;
    fmt.fmt.pix.width = static_cast<uint32_t>(width);
    fmt.fmt.pix.height = static_cast<uint32_t>(height);
    fmt.fmt.pix.pixelformat = V4L2_PIX_FMT_YUYV;
    fmt.fmt.pix.field = V4L2_FIELD_NONE;
    fmt.fmt.pix.bytesperline = static_cast<uint32_t>(width) * 2;
    fmt.fmt.pix.sizeimage = static_cast<uint32_t>(width) * 2 * static_cast<uint32_t>(height);
    fmt.fmt.pix.colorspace = V4L2_COLORSPACE_SMPTE170M;
    if (xioctl(fd_, VIDIOC_S_FMT, &fmt) != 0) {
        const int err_no = errno;
        err = "VIDIOC_S_FMT (YUYV " + std::to_string(width) + "x" + std::to_string(height) +
              ") failed on " + device_path + ": " + format_errno(err_no);
        return false;
    }
    if (fmt.fmt.pix.pixelformat != V4L2_PIX_FMT_YUYV) {
        err = "Virtual camera " + device_path + " did not accept YUYV (driver chose " +
              fourcc_to_string(fmt.fmt.pix.pixelformat) + ")";
        return false;
    }
    if (fmt.fmt.pix.width != static_cast<uint32_t>(width) ||
        fmt.fmt.pix.height != static_cast<uint32_t>(height)) {
        err = "Virtual camera " + device_path + " did not accept " + std::to_string(width) + "x" +
              std::to_string(height) + " (driver chose " + std::to_string(fmt.fmt.pix.width) + "x" +
              std::to_string(fmt.fmt.pix.height) +
              "; another application may have pinned the format)";
        return false;
    }

    const size_t min_stride = static_cast<size_t>(width) * 2;
    const size_t stride = std::max<size_t>(fmt.fmt.pix.bytesperline, min_stride);
    const size_t uh = static_cast<size_t>(height);
    // Bound the driver-reported stride so a bogus value cannot trigger a huge allocation.
    if (stride > min_stride * 2 || uh > std::numeric_limits<size_t>::max() / stride) {
        err = "Virtual camera " + device_path + " reported an invalid row stride";
        return false;
    }
    try {
        yuyv_.assign(stride * uh, uint8_t{0});
    } catch (const std::bad_alloc&) {
        err = "Virtual camera frame buffer OOM";
        return false;
    }

    // Frame rate is advisory for consumers; drivers that reject it still work.
    v4l2_streamparm parm{};
    parm.type = V4L2_BUF_TYPE_VIDEO_OUTPUT;
    parm.parm.output.timeperframe.numerator = 1;
    parm.parm.output.timeperframe.denominator =
        static_cast<uint32_t>(std::clamp(fps, kMinFps, kMaxFps));
    (void)xioctl(fd_, VIDIOC_S_PARM, &parm);

    width_ = width;
    height_ = height;
    stride_ = stride;
    path_ = device_path;
    cleanup.committed = true;
    return true;
}

bool V4L2Output::write_rgb(const uint8_t* rgb, int width, int height, std::string& err) {
    if (fd_ < 0) {
        err = "Virtual camera not open";
        return false;
    }
    if (!rgb) {
        err = "Null RGB frame for virtual camera";
        return false;
    }
    if (width != width_ || height != height_) {
        err = "Virtual camera frame size mismatch (got " + std::to_string(width) + "x" +
              std::to_string(height) + ", opened as " + std::to_string(width_) + "x" +
              std::to_string(height_) + ")";
        return false;
    }

    if (stride_ == static_cast<size_t>(width_) * 2) {
        rgb24_to_yuyv(rgb, width_, height_, yuyv_.data());
    } else {
        const size_t src_stride = static_cast<size_t>(width_) * 3;
        for (int y = 0; y < height_; ++y) {
            rgb24_row_to_yuyv(rgb + static_cast<size_t>(y) * src_stride, width_,
                              yuyv_.data() + static_cast<size_t>(y) * stride_);
        }
    }

    // One write() == one frame for V4L2 output nodes; never split a frame across writes.
    ssize_t n;
    do {
        n = ::write(fd_, yuyv_.data(), yuyv_.size());
    } while (n < 0 && errno == EINTR);
    if (n < 0) {
        const int err_no = errno;
        err = "Virtual camera write failed on " + path_ + ": " + format_errno(err_no);
        return false;
    }
    if (static_cast<size_t>(n) != yuyv_.size()) {
        err = "Virtual camera short write on " + path_ + " (" + std::to_string(n) + " of " +
              std::to_string(yuyv_.size()) + " bytes)";
        return false;
    }
    return true;
}

void V4L2Output::close() {
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    width_ = 0;
    height_ = 0;
    stride_ = 0;
    path_.clear();
    std::vector<uint8_t>{}.swap(yuyv_);
}

} // namespace acam
