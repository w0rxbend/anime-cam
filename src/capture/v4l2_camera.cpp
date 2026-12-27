#include "capture/v4l2_camera.hpp"

#include "capture/capture_internal.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <limits>
#include <linux/videodev2.h>
#include <new>
#include <optional>
#include <poll.h>
#include <string_view>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <system_error>
#include <turbojpeg.h>
#include <unistd.h>

namespace acam {

namespace {

using namespace capture_detail;

constexpr uint32_t kRequestedV4L2Buffers = 4;
constexpr uint32_t kMinV4L2Buffers = 2;
constexpr uint32_t kMaxV4L2Buffers = 32;
constexpr uint32_t kMaxV4L2Formats = 256;
constexpr int kDefaultFps = 30; // matches the fps_ member initialiser

struct TjDecompressGuard {
    tjhandle handle = nullptr;
    explicit TjDecompressGuard(tjhandle h) : handle(h) {}
    ~TjDecompressGuard() {
        if (handle) {
            tjDestroy(handle);
        }
    }
    TjDecompressGuard(const TjDecompressGuard&) = delete;
    TjDecompressGuard& operator=(const TjDecompressGuard&) = delete;
};

bool contains_icase(std::string_view haystack, std::string_view needle) {
    if (needle.empty()) return false;
    const auto same_letter = [](char a, char b) {
        return std::tolower(static_cast<unsigned char>(a)) == std::tolower(static_cast<unsigned char>(b));
    };
    return std::search(haystack.begin(), haystack.end(), needle.begin(), needle.end(), same_letter) !=
           haystack.end();
}

// Text of the last error or warning of a TurboJPEG handle.
std::string tj_error_text(tjhandle handle) {
    const char* raw = tjGetErrorStr2(handle);
    return raw ? raw : "unknown TurboJPEG error";
}

bool is_tj_eoi_padding_warning(tjhandle handle, std::string& msg_out) {
    const int code = tjGetErrorCode(handle);
    msg_out = tj_error_text(handle);
    // Decode-stage: allowlist ONLY trailing UVC padding immediately before EOI (0xd9);
    // fail closed on restart markers (0xd0..0xd7) or any other warning.
    return code == TJERR_WARNING &&
           contains_icase(msg_out, "extraneous bytes before marker 0xd9");
}

inline bool is_jpeg_pixfmt(uint32_t pixfmt) {
    return pixfmt == V4L2_PIX_FMT_MJPEG || pixfmt == V4L2_PIX_FMT_JPEG;
}

uint32_t round_v4l2_fps(uint32_t numerator, uint32_t denominator) {
    if (numerator == 0 || denominator == 0) {
        return 0;
    }
    const uint64_t num = numerator;
    const uint64_t den = denominator;
    const uint64_t rounded = (den + num / 2) / num;
    return static_cast<uint32_t>(std::clamp<uint64_t>(
        rounded, static_cast<uint64_t>(kMinFps), static_cast<uint64_t>(kMaxFps)));
}

bool is_valid_v4l2_buffer(const v4l2_buffer& buf, size_t mapped_len, std::string& reason) {
    if ((buf.flags & V4L2_BUF_FLAG_ERROR) != 0) {
        reason = "V4L2 buffer flagged with V4L2_BUF_FLAG_ERROR";
        return false;
    }
    if (buf.bytesused == 0) {
        reason = "V4L2 buffer is empty (bytesused == 0)";
        return false;
    }
    if (buf.bytesused > mapped_len) {
        reason = "V4L2 buffer bytesused exceeds mapped buffer length";
        return false;
    }
    return true;
}

bool has_v4l2_streaming_capture_caps(const v4l2_capability& cap) {
    const uint32_t caps = v4l2_node_caps(cap);
    return (caps & V4L2_CAP_VIDEO_CAPTURE) != 0 &&
           (caps & V4L2_CAP_STREAMING) != 0;
}

bool decode_mjpeg_into_scratch(void* tj_handle, const uint8_t* src, size_t len,
                               int expected_w, int expected_h,
                               std::vector<uint8_t>& scratch,
                               FrameRGB& out, std::string& err) {
    if (!src || len == 0 ||
        len > static_cast<size_t>(std::numeric_limits<unsigned long>::max())) {
        err = "Empty or invalid MJPEG buffer";
        return false;
    }
    if (expected_w < 0 || expected_h < 0 ||
        (expected_w == 0) != (expected_h == 0) ||
        expected_w > kMaxImageDim || expected_h > kMaxImageDim) {
        err = "Invalid expected MJPEG frame dimensions";
        return false;
    }

    TjDecompressGuard temp_tj(tj_handle ? nullptr : tjInitDecompress());
    tjhandle active_tj = tj_handle ? static_cast<tjhandle>(tj_handle) : temp_tj.handle;
    if (!active_tj) {
        err = "tjInitDecompress failed";
        return false;
    }

    int jw = 0, jh = 0, subsamp = 0, colorspace = 0;
    if (tjDecompressHeader3(active_tj, src, static_cast<unsigned long>(len),
                            &jw, &jh, &subsamp, &colorspace) != 0) {
        err = "JPEG header error: " + tj_error_text(active_tj);
        return false;
    }
    if (jw <= 0 || jh <= 0 || jw > kMaxImageDim || jh > kMaxImageDim) {
        err = "JPEG dimensions out of supported range (1..8192)";
        return false;
    }
    if (expected_w > 0 && (jw != expected_w || jh != expected_h)) {
        err = "MJPEG frame dimensions mismatch";
        return false;
    }

    try {
        scratch.resize(static_cast<size_t>(jw) * static_cast<size_t>(jh) * 3);
    } catch (const std::bad_alloc&) {
        err = "JPEG decode OOM";
        return false;
    }
    int decode_flags = TJFLAG_FASTDCT;
#ifdef TJFLAG_LIMITSCANS
    decode_flags |= TJFLAG_LIMITSCANS;
#endif
    int strict_flags = decode_flags;
#ifdef TJFLAG_STOPONWARNING
    strict_flags |= TJFLAG_STOPONWARNING;
#endif
    // Pass 1 stops on the first warning so earlier scan corruption cannot be masked
    // by trailing 0xd9 padding. Only retry when pass 1 stops specifically on 0xd9 padding.
    if (tjDecompress2(active_tj, src, static_cast<unsigned long>(len),
                      scratch.data(), jw, 0, jh, TJPF_RGB, strict_flags) != 0) {
        std::string tj_msg;
        if (!is_tj_eoi_padding_warning(active_tj, tj_msg)) {
            err = "JPEG decode error: " + tj_msg;
            return false;
        }
        // Zero-fill scratch before retry to prevent stale-frame pixel carry-over.
        std::fill(scratch.begin(), scratch.end(), uint8_t{0});
        if (tjDecompress2(active_tj, src, static_cast<unsigned long>(len),
                          scratch.data(), jw, 0, jh, TJPF_RGB, decode_flags) != 0) {
            std::string retry_msg;
            if (!is_tj_eoi_padding_warning(active_tj, retry_msg)) {
                err = "JPEG decode error: " + retry_msg;
                return false;
            }
        }
    }
    out.width = jw;
    out.height = jh;
    out.data.swap(scratch);
    return true;
}

template <size_t N>
std::string bounded_v4l2_string(const uint8_t (&arr)[N]) {
    const char* p = reinterpret_cast<const char*>(arr);
    return std::string(p, ::strnlen(p, N));
}

inline bool is_disconnect_errno(int e) {
    return e == ENODEV || e == ENXIO || e == ESHUTDOWN;
}

inline uint8_t clamp_u8(int v) {
    return static_cast<uint8_t>(v < 0 ? 0 : (v > 255 ? 255 : v));
}

bool parse_video_device_number(std::string_view name, uint64_t& out_num) {
    constexpr std::string_view kPrefix = "video";
    if (!name.starts_with(kPrefix) || name.size() == kPrefix.size()) {
        return false;
    }
    const std::string_view suffix = name.substr(kPrefix.size());
    for (char c : suffix) {
        if (c < '0' || c > '9') {
            return false;
        }
    }
    uint64_t num = 0;
    const char* begin = suffix.data();
    const char* end = begin + suffix.size();
    const auto [ptr, res_ec] = std::from_chars(begin, end, num);
    if (res_ec != std::errc{} || ptr != end) {
        return false;
    }
    out_num = num;
    return true;
}

} // namespace

namespace capture_detail {

uint32_t v4l2_node_caps(const v4l2_capability& cap) {
    return (cap.capabilities & V4L2_CAP_DEVICE_CAPS) ? cap.device_caps : cap.capabilities;
}

int open_v4l2_char_device(const std::string& device_path, v4l2_capability& cap, std::string& err) {
    const int raw_fd = ::open(device_path.c_str(), O_RDWR | O_NONBLOCK | O_CLOEXEC | O_NOCTTY);
    if (raw_fd < 0) {
        const int err_no = errno;
        err = "Cannot open " + device_path + ": " + format_errno(err_no);
        return -1;
    }
    FdGuard fd(raw_fd);

    struct stat st{};
    if (::fstat(fd.fd, &st) != 0) {
        const int err_no = errno;
        err = "fstat failed on " + device_path + ": " + format_errno(err_no);
        return -1;
    }
    if (!S_ISCHR(st.st_mode)) {
        err = "Device is not a character device: " + device_path;
        return -1;
    }
    if (xioctl(fd.fd, VIDIOC_QUERYCAP, &cap) != 0) {
        const int err_no = errno;
        err = "VIDIOC_QUERYCAP failed on " + device_path + ": " + format_errno(err_no);
        return -1;
    }
    fd.fd = -1; // success: the caller owns the descriptor
    return raw_fd;
}

} // namespace capture_detail

bool is_v4l2_loopback_driver(std::string_view driver) {
    // v4l2loopback reports cap.driver == "v4l2 loopback" (older/forked builds: "v4l2loopback").
    return contains_icase(driver, "v4l2 loopback") || contains_icase(driver, "v4l2loopback");
}

namespace {

// Paths of all /dev/videoN nodes, ordered by N.
std::vector<std::string> sorted_video_node_paths() {
    struct VideoNode {
        uint64_t dev_num = 0;
        std::string path;
    };
    std::vector<VideoNode> nodes;
    std::error_code ec;
    std::filesystem::directory_iterator it("/dev", ec);
    const std::filesystem::directory_iterator end;
    for (; !ec && it != end; it.increment(ec)) {
        const auto name = it->path().filename().string();
        uint64_t dev_num = 0;
        if (parse_video_device_number(name, dev_num)) {
            nodes.push_back({dev_num, it->path().string()});
        }
    }
    std::sort(nodes.begin(), nodes.end(), [](const VideoNode& a, const VideoNode& b) {
        if (a.dev_num != b.dev_num) {
            return a.dev_num < b.dev_num;
        }
        return a.path < b.path;
    });

    std::vector<std::string> paths;
    paths.reserve(nodes.size());
    for (auto& node : nodes) {
        paths.push_back(std::move(node.path));
    }
    return paths;
}

// Describes `dev_path` when it is a streaming V4L2 capture device with at least one pixel
// format; nullopt for anything else (unopenable, not a char device, metadata-only node, ...).
// `index` is left for the caller to assign.
std::optional<VideoDeviceInfo> probe_capture_device(const std::string& dev_path) {
    int raw_fd = ::open(dev_path.c_str(), O_RDWR | O_NONBLOCK | O_CLOEXEC | O_NOCTTY);
    if (raw_fd < 0) {
        raw_fd = ::open(dev_path.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC | O_NOCTTY);
        if (raw_fd < 0) return std::nullopt;
    }
    const FdGuard fd(raw_fd);

    struct stat st{};
    if (::fstat(fd.fd, &st) != 0 || !S_ISCHR(st.st_mode)) {
        return std::nullopt;
    }

    v4l2_capability cap{};
    if (xioctl(fd.fd, VIDIOC_QUERYCAP, &cap) != 0 || !has_v4l2_streaming_capture_caps(cap)) {
        return std::nullopt;
    }

    VideoDeviceInfo info;
    info.path = dev_path;
    info.name = bounded_v4l2_string(cap.card);
    info.driver = bounded_v4l2_string(cap.driver);
    info.bus_info = bounded_v4l2_string(cap.bus_info);
    info.is_loopback = is_v4l2_loopback_driver(info.driver);

    for (uint32_t idx = 0; idx < kMaxV4L2Formats; ++idx) {
        v4l2_fmtdesc fmtdesc{};
        fmtdesc.index = idx;
        fmtdesc.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        if (xioctl(fd.fd, VIDIOC_ENUM_FMT, &fmtdesc) != 0) {
            break;
        }
        info.formats.push_back(fourcc_to_string(fmtdesc.pixelformat));
    }
    if (info.formats.empty()) {
        return std::nullopt;
    }
    return info;
}

} // namespace

std::vector<VideoDeviceInfo> list_video_devices() {
    std::vector<VideoDeviceInfo> result;
    for (const std::string& dev_path : sorted_video_node_paths()) {
        std::optional<VideoDeviceInfo> info = probe_capture_device(dev_path);
        if (!info) continue;
        info->index = static_cast<int>(result.size());
        result.push_back(std::move(*info));
    }
    return result;
}

bool decode_mjpeg_frame(void* tj_handle, const uint8_t* src, size_t len,
                        int expected_w, int expected_h, FrameRGB& out, std::string& err) {
    std::vector<uint8_t> scratch;
    return decode_mjpeg_into_scratch(tj_handle, src, len, expected_w, expected_h,
                                     scratch, out, err);
}

bool decode_yuyv_frame(const uint8_t* src, size_t len, int width, int height,
                       size_t bytesperline, FrameRGB& out) {
    if (!src || width <= 0 || height <= 0 || width > kMaxImageDim || height > kMaxImageDim) {
        return false;
    }
    const size_t min_row_bytes = static_cast<size_t>(width) * 2;
    const size_t stride = std::max(bytesperline, min_row_bytes);
    const size_t uh = static_cast<size_t>(height);
    if (uh > std::numeric_limits<size_t>::max() / stride) {
        return false;
    }
    const size_t required = uh * stride;
    if (len < required) {
        return false;
    }

    try {
        out.data.resize(static_cast<size_t>(width) * uh * 3);
    } catch (const std::bad_alloc&) {
        return false;
    }
    out.width = width;
    out.height = height;

    const size_t pairs_per_row = static_cast<size_t>(width) / 2;
    const size_t dst_row_bytes = static_cast<size_t>(width) * 3;
    for (int y = 0; y < height; ++y) {
        const uint8_t* row_src = src + static_cast<size_t>(y) * stride;
        uint8_t* row_dst = out.data.data() + static_cast<size_t>(y) * dst_row_bytes;
        for (size_t i = 0; i < pairs_per_row; ++i) {
            const int y0 = row_src[4 * i + 0];
            const int u = row_src[4 * i + 1] - 128;
            const int y1 = row_src[4 * i + 2];
            const int v = row_src[4 * i + 3] - 128;

            const int r_off = (359 * v) >> 8;
            const int g_off = (88 * u + 183 * v) >> 8;
            const int b_off = (454 * u) >> 8;

            row_dst[6 * i + 0] = clamp_u8(y0 + r_off);
            row_dst[6 * i + 1] = clamp_u8(y0 - g_off);
            row_dst[6 * i + 2] = clamp_u8(y0 + b_off);
            row_dst[6 * i + 3] = clamp_u8(y1 + r_off);
            row_dst[6 * i + 4] = clamp_u8(y1 - g_off);
            row_dst[6 * i + 5] = clamp_u8(y1 + b_off);
        }
        if ((width & 1) != 0) {
            const size_t x = pairs_per_row * 2;
            const int y0 = row_src[2 * x];
            const int u = row_src[2 * x + 1] - 128;
            const int g_off = (88 * u) >> 8;
            const int b_off = (454 * u) >> 8;
            row_dst[3 * x + 0] = clamp_u8(y0);
            row_dst[3 * x + 1] = clamp_u8(y0 - g_off);
            row_dst[3 * x + 2] = clamp_u8(y0 + b_off);
        }
    }
    return true;
}

V4L2Camera::~V4L2Camera() {
    close();
}

bool V4L2Camera::negotiate_format(const std::string& device_path, int req_width, int req_height, std::string& err) {
    // Prefer MJPEG/JPEG for high-FPS USB webcams, fallback to YUYV.
    const uint32_t candidates[] = {V4L2_PIX_FMT_MJPEG, V4L2_PIX_FMT_JPEG, V4L2_PIX_FMT_YUYV};
    v4l2_format active_fmt{};
    bool fmt_ok = false;
    for (uint32_t cand : candidates) {
        v4l2_format fmt{};
        fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        fmt.fmt.pix.width = static_cast<uint32_t>(req_width);
        fmt.fmt.pix.height = static_cast<uint32_t>(req_height);
        fmt.fmt.pix.pixelformat = cand;
        fmt.fmt.pix.field = V4L2_FIELD_ANY;
        if (xioctl(fd_, VIDIOC_S_FMT, &fmt) == 0 && fmt.fmt.pix.pixelformat == cand) {
            active_fmt = fmt;
            fmt_ok = true;
            break;
        }
    }
    if (!fmt_ok) {
        v4l2_format fmt{};
        fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        if (xioctl(fd_, VIDIOC_G_FMT, &fmt) != 0) {
            const int err_no = errno;
            err = "Failed to negotiate V4L2 format on " + device_path + ": " + format_errno(err_no);
            return false;
        }
        active_fmt = fmt;
        if (!is_jpeg_pixfmt(active_fmt.fmt.pix.pixelformat) &&
            active_fmt.fmt.pix.pixelformat != V4L2_PIX_FMT_YUYV) {
            err = "Unsupported V4L2 pixel format: " + fourcc_to_string(active_fmt.fmt.pix.pixelformat);
            return false;
        }
    }

    if (active_fmt.fmt.pix.width == 0 || active_fmt.fmt.pix.height == 0 ||
        active_fmt.fmt.pix.width > static_cast<uint32_t>(kMaxImageDim) ||
        active_fmt.fmt.pix.height > static_cast<uint32_t>(kMaxImageDim)) {
        err = "Invalid negotiated V4L2 dimensions on " + device_path;
        return false;
    }

    width_ = static_cast<int>(active_fmt.fmt.pix.width);
    height_ = static_cast<int>(active_fmt.fmt.pix.height);
    pixfmt_ = active_fmt.fmt.pix.pixelformat;
    pixfmt_str_ = fourcc_to_string(pixfmt_);
    if (pixfmt_ == V4L2_PIX_FMT_YUYV) {
        bytesperline_ = std::max<size_t>(active_fmt.fmt.pix.bytesperline, static_cast<size_t>(width_) * 2);
    } else {
        bytesperline_ = active_fmt.fmt.pix.bytesperline;
    }
    return true;
}

void V4L2Camera::negotiate_fps(int req_fps) {
    const int clamped_req_fps = std::clamp(req_fps, kMinFps, kMaxFps);
    v4l2_streamparm parm{};
    parm.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    parm.parm.capture.timeperframe.numerator = 1;
    parm.parm.capture.timeperframe.denominator = static_cast<uint32_t>(clamped_req_fps);
    if (xioctl(fd_, VIDIOC_S_PARM, &parm) == 0 &&
        parm.parm.capture.timeperframe.numerator > 0 &&
        parm.parm.capture.timeperframe.denominator > 0) {
        fps_ = static_cast<int>(round_v4l2_fps(
            parm.parm.capture.timeperframe.numerator,
            parm.parm.capture.timeperframe.denominator));
    } else {
        fps_ = clamped_req_fps;
    }
}

bool V4L2Camera::map_capture_buffers(std::string& err) {
    v4l2_requestbuffers req{};
    req.count = kRequestedV4L2Buffers;
    req.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    req.memory = V4L2_MEMORY_MMAP;
    if (xioctl(fd_, VIDIOC_REQBUFS, &req) != 0) {
        const int err_no = errno;
        err = "VIDIOC_REQBUFS failed: " + format_errno(err_no);
        return false;
    }
    if (req.count < kMinV4L2Buffers || req.count > kMaxV4L2Buffers) {
        err = "VIDIOC_REQBUFS allocated invalid buffer count (" + std::to_string(req.count) +
              ", expected " + std::to_string(kMinV4L2Buffers) + ".." +
              std::to_string(kMaxV4L2Buffers) + ")";
        return false;
    }

    buffers_.resize(req.count);
    for (uint32_t i = 0; i < req.count; ++i) {
        v4l2_buffer buf{};
        buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        buf.memory = V4L2_MEMORY_MMAP;
        buf.index = i;
        if (xioctl(fd_, VIDIOC_QUERYBUF, &buf) != 0) {
            const int err_no = errno;
            err = "VIDIOC_QUERYBUF failed: " + format_errno(err_no);
            return false;
        }
        if (buf.length == 0) {
            err = "VIDIOC_QUERYBUF returned empty buffer length";
            return false;
        }
        if (pixfmt_ == V4L2_PIX_FMT_YUYV) {
            const size_t uh = static_cast<size_t>(height_);
            if (bytesperline_ == 0 ||
                uh > std::numeric_limits<size_t>::max() / bytesperline_ ||
                static_cast<size_t>(buf.length) < uh * bytesperline_) {
                err = "VIDIOC_QUERYBUF buffer length smaller than YUYV frame size";
                return false;
            }
        }
        void* ptr = ::mmap(nullptr, buf.length, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, buf.m.offset);
        if (ptr == MAP_FAILED) {
            const int err_no = errno;
            err = "mmap failed: " + format_errno(err_no);
            return false;
        }
        buffers_[i] = {ptr, buf.length};
    }
    return true;
}

bool V4L2Camera::open(const std::string& device_path, int req_width, int req_height, int req_fps, std::string& err) {
    close();

    if (req_width <= 0 || req_height <= 0 || req_fps <= 0) {
        err = "Invalid requested camera parameters (width, height, and fps must be > 0)";
        return false;
    }

    CloseUnlessCommitted<V4L2Camera> cleanup(*this);

    v4l2_capability cap{};
    fd_ = open_v4l2_char_device(device_path, cap, err);
    if (fd_ < 0) {
        return false;
    }
    if (!has_v4l2_streaming_capture_caps(cap)) {
        err = "Device does not support V4L2 streaming video capture: " + device_path;
        return false;
    }

    if (!negotiate_format(device_path, req_width, req_height, err)) {
        return false;
    }
    negotiate_fps(req_fps);
    if (!map_capture_buffers(err)) {
        return false;
    }

    for (uint32_t i = 0; i < static_cast<uint32_t>(buffers_.size()); ++i) {
        int q_err = 0;
        if (!requeue_buffer(i, &q_err)) {
            err = "VIDIOC_QBUF failed: " + format_errno(q_err);
            return false;
        }
    }

    v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    if (xioctl(fd_, VIDIOC_STREAMON, &type) != 0) {
        const int err_no = errno;
        err = "VIDIOC_STREAMON failed: " + format_errno(err_no);
        return false;
    }
    streaming_ = true;

    if (is_jpeg_pixfmt(pixfmt_)) {
        tj_handle_ = tjInitDecompress();
        if (!tj_handle_) {
            err = "tjInitDecompress failed";
            return false;
        }
    }

    cleanup.commit();
    return true;
}

void V4L2Camera::close() {
    if (tj_handle_) {
        tjDestroy(tj_handle_);
        tj_handle_ = nullptr;
    }
    if (fd_ >= 0 && streaming_) {
        v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        // Best effort: the descriptor is closed below either way.
        (void)xioctl(fd_, VIDIOC_STREAMOFF, &type);
        streaming_ = false;
    }
    for (auto& b : buffers_) {
        if (b.start && b.start != MAP_FAILED) {
            ::munmap(b.start, b.length);
        }
    }
    buffers_.clear();
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    width_ = 0;
    height_ = 0;
    fps_ = kDefaultFps;
    pixfmt_ = 0;
    pixfmt_str_.clear();
    bytesperline_ = 0;
    disconnected_ = false;
    std::vector<uint8_t>{}.swap(decode_scratch_);
}

bool V4L2Camera::requeue_buffer(uint32_t index, int* out_errno) {
    v4l2_buffer buf{};
    buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    buf.memory = V4L2_MEMORY_MMAP;
    buf.index = index;
    if (xioctl(fd_, VIDIOC_QBUF, &buf) != 0) {
        const int q_err = errno;
        if (out_errno) *out_errno = q_err;
        if (is_disconnect_errno(q_err)) {
            disconnected_ = true;
        }
        return false;
    }
    return true;
}

bool V4L2Camera::decode_mjpeg(const uint8_t* src, size_t len, FrameRGB& out, std::string& err) {
    if (!tj_handle_) {
        err = "MJPEG decompressor not initialized";
        return false;
    }
    return decode_mjpeg_into_scratch(tj_handle_, src, len, width_, height_,
                                     decode_scratch_, out, err);
}

bool V4L2Camera::decode_yuyv(const uint8_t* src, size_t len, FrameRGB& out) const {
    return decode_yuyv_frame(src, len, width_, height_, bytesperline_, out);
}

bool V4L2Camera::wait_for_frame(int timeout_ms, std::string& err) {
    pollfd pfd{};
    pfd.fd = fd_;
    pfd.events = POLLIN;
    const int pr = ::poll(&pfd, 1, std::max(0, timeout_ms));
    if (pr == 0) {
        err = "Camera poll timeout";
        return false;
    }
    if (pr < 0) {
        const int err_no = errno;
        err = "Camera poll error: " + format_errno(err_no);
        return false;
    }
    if ((pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) != 0) {
        disconnected_ = true;
        err = "Camera disconnected or poll error";
        return false;
    }
    if ((pfd.revents & POLLIN) == 0) {
        err = "Camera poll returned without POLLIN";
        return false;
    }
    return true;
}

V4L2Camera::RequeueGuard::~RequeueGuard() {
    if (cam && armed) {
        if (!cam->requeue_buffer(index)) {
            cam->disconnected_ = true;
        }
    }
}

bool V4L2Camera::drain_latest_buffer(v4l2_buffer& out_latest, std::string& err) {
    // Drain up to buffers_.size() queued buffers to grab the freshest valid frame without livelocking.
    v4l2_buffer latest{};
    RequeueGuard latest_guard(this);
    std::string last_bad_reason;
    const size_t max_drain = buffers_.size();
    // A failed requeue loses a buffer for good, so the stream is treated as gone.
    const auto requeue_while_draining = [&](uint32_t index) {
        int q_err = 0;
        if (requeue_buffer(index, &q_err)) return true;
        disconnected_ = true;
        err = "VIDIOC_QBUF failed while draining: " + format_errno(q_err);
        return false;
    };
    for (size_t drained = 0; drained < max_drain; ++drained) {
        v4l2_buffer buf{};
        buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        buf.memory = V4L2_MEMORY_MMAP;
        if (xioctl(fd_, VIDIOC_DQBUF, &buf) != 0) {
            const int dq_err = errno;
            if (dq_err == EAGAIN) break;
            if (is_disconnect_errno(dq_err)) {
                disconnected_ = true;
            }
            err = "VIDIOC_DQBUF failed: " + format_errno(dq_err);
            return false;
        }
        if (buf.index >= buffers_.size()) {
            disconnected_ = true;
            err = "V4L2 returned out-of-range buffer index";
            return false;
        }
        if (latest_guard.armed && buf.index == latest.index) {
            disconnected_ = true;
            err = "V4L2 returned duplicate dequeued buffer index";
            return false;
        }
        // Validate newly dequeued buffer BEFORE requeuing `latest` so a bad newer buffer
        // cannot discard an already-valid `latest` frame.
        if (!is_valid_v4l2_buffer(buf, buffers_[buf.index].length, last_bad_reason)) {
            if (!requeue_while_draining(buf.index)) return false;
            continue;
        }
        const bool had_latest = latest_guard.armed;
        const uint32_t prev_index = latest.index;
        latest_guard.hold(buf.index);
        if (had_latest && !requeue_while_draining(prev_index)) return false;
        latest = buf;
    }

    if (!latest_guard.armed) {
        err = last_bad_reason.empty() ? "No frame ready" : last_bad_reason;
        return false;
    }

    out_latest = latest;
    latest_guard.release();
    return true;
}

bool V4L2Camera::grab_rgb(FrameRGB& out, int timeout_ms, std::string& err) {
    if (fd_ < 0 || !streaming_) {
        err = "Camera not open";
        return false;
    }
    if (disconnected_) {
        err = "Camera disconnected; reopen required";
        return false;
    }

    if (!wait_for_frame(timeout_ms, err)) {
        return false;
    }

    v4l2_buffer latest{};
    if (!drain_latest_buffer(latest, err)) {
        return false;
    }
    RequeueGuard guard(this, latest.index);

    const auto& mbuf = buffers_[latest.index];
    const auto* src = static_cast<const uint8_t*>(mbuf.start);
    const size_t bytes = latest.bytesused;
    bool ok = false;
    if (is_jpeg_pixfmt(pixfmt_)) {
        ok = decode_mjpeg(src, bytes, out, err);
    } else {
        ok = decode_yuyv(src, bytes, out);
        if (!ok) {
            err = "Truncated or invalid YUYV frame";
        }
    }

    guard.release();
    int q_err = 0;
    if (!requeue_buffer(latest.index, &q_err)) {
        disconnected_ = true;
        err = "VIDIOC_QBUF failed: " + format_errno(q_err);
        return false;
    }
    return ok;
}

} // namespace acam
