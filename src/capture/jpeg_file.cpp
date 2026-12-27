#include "capture/jpeg_file.hpp"

#include "capture/capture_internal.hpp"
#include "capture/jpeg_encoder.hpp"

#include <cerrno>
#include <cstdint>
#include <fcntl.h>
#include <new>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace acam {

namespace {

using namespace capture_detail;

constexpr off_t kMaxJpegFileBytes = 64 * 1024 * 1024; // 64 MiB
constexpr mode_t kJpegFileMode = 0644;

// Writes all of `data`, retrying on EINTR. Returns 0 on success, else the errno of the
// failed write (EIO when write() makes no progress).
int write_all(int fd, const uint8_t* data, size_t size) {
    size_t total = 0;
    while (total < size) {
        const ssize_t n = ::write(fd, data + total, size - total);
        if (n < 0) {
            if (errno == EINTR) continue;
            return errno;
        }
        if (n == 0) {
            return EIO;
        }
        total += static_cast<size_t>(n);
    }
    return 0;
}

} // namespace

bool load_jpeg_file(const std::string& path, FrameRGB& out, std::string& err) {
    FdGuard fd(::open(path.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC | O_NOCTTY));
    if (fd.fd < 0) {
        const int err_no = errno;
        err = "Failed to open JPEG file: " + path + " (" + format_errno(err_no) + ")";
        return false;
    }
    struct stat st{};
    if (::fstat(fd.fd, &st) != 0) {
        const int err_no = errno;
        err = "Failed to stat JPEG file: " + path + " (" + format_errno(err_no) + ")";
        return false;
    }
    if (!S_ISREG(st.st_mode)) {
        err = "JPEG path is not a regular file: " + path;
        return false;
    }
    if (st.st_size <= 0) {
        err = "Empty or unreadable JPEG file: " + path;
        return false;
    }
    if (st.st_size > kMaxJpegFileBytes) {
        err = "JPEG file exceeds 64 MiB limit: " + path;
        return false;
    }

    std::vector<uint8_t> buf;
    try {
        buf.resize(static_cast<size_t>(st.st_size));
    } catch (const std::bad_alloc&) {
        err = "JPEG read OOM";
        return false;
    }
    size_t total_read = 0;
    while (total_read < buf.size()) {
        const ssize_t n = ::read(fd.fd, buf.data() + total_read, buf.size() - total_read);
        if (n < 0) {
            const int err_no = errno;
            if (err_no == EINTR) continue;
            err = "Failed to read JPEG file: " + path + " (" + format_errno(err_no) + ")";
            return false;
        }
        if (n == 0) {
            err = "Failed to read complete JPEG file: " + path;
            return false;
        }
        total_read += static_cast<size_t>(n);
    }

    return decode_mjpeg_frame(nullptr, buf.data(), buf.size(), 0, 0, out, err);
}

bool save_jpeg_file(const std::string& path, const FrameRGB& frame, int quality, std::string& err) {
    if (path.empty()) {
        err = "Empty JPEG output path";
        return false;
    }
    if (frame.width <= 0 || frame.height <= 0 ||
        frame.data.size() / 3 / static_cast<size_t>(frame.width) < static_cast<size_t>(frame.height)) {
        err = "Invalid RGB frame for JPEG output: " + path;
        return false;
    }

    // Encode fully before touching the filesystem so an encode failure cannot
    // truncate an existing file.
    std::vector<uint8_t> jpeg;
    JpegEncoder enc;
    if (!enc.encode_rgb(frame.data.data(), frame.width, frame.height, quality, jpeg, err,
                        JpegSubsampling::S444)) {
        return false;
    }

    const int raw_fd =
        ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC | O_NOCTTY, kJpegFileMode);
    if (raw_fd < 0) {
        const int err_no = errno;
        err = "Failed to open JPEG output file: " + path + " (" + format_errno(err_no) + ")";
        return false;
    }

    // The descriptor is closed by hand (no FdGuard) because the result of close() matters:
    // it can report deferred write errors (e.g. ENOSPC on network filesystems).
    int write_errno = write_all(raw_fd, jpeg.data(), jpeg.size());
    if (::close(raw_fd) != 0 && write_errno == 0) {
        write_errno = errno;
    }
    if (write_errno != 0) {
        // Remove the partial file; best effort, the write error is what gets reported.
        struct stat st{};
        if (::lstat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode)) {
            (void)::unlink(path.c_str());
        }
        err = "Failed to write JPEG output file: " + path + " (" + format_errno(write_errno) + ")";
        return false;
    }
    return true;
}

} // namespace acam
