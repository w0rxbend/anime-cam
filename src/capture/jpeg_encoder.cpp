#include "capture/jpeg_encoder.hpp"

#include "capture/capture_internal.hpp"

#include <algorithm>
#include <limits>
#include <new>
#include <turbojpeg.h>

namespace acam {

namespace {

using capture_detail::kMaxImageDim;

int to_tj_subsamp(JpegSubsampling s) {
    switch (s) {
        case JpegSubsampling::S420: return TJSAMP_420;
        case JpegSubsampling::S422: return TJSAMP_422;
        case JpegSubsampling::S444: return TJSAMP_444;
    }
    return TJSAMP_444;
}

} // namespace

JpegEncoder::~JpegEncoder() {
    reset();
}

void JpegEncoder::reset() {
    if (buf_) {
        tjFree(buf_);
        buf_ = nullptr;
        buf_cap_ = 0;
    }
    if (tj_handle_) {
        tjDestroy(tj_handle_);
        tj_handle_ = nullptr;
    }
}

bool JpegEncoder::encode_rgb(const uint8_t* rgb, int width, int height, int quality,
                             std::vector<uint8_t>& out, std::string& err,
                             JpegSubsampling subsampling) {
    if (!rgb || width <= 0 || height <= 0 || width > kMaxImageDim || height > kMaxImageDim) {
        err = "Invalid RGB frame dimensions for JPEG encoding";
        return false;
    }
    if (!tj_handle_) {
        tj_handle_ = tjInitCompress();
        if (!tj_handle_) {
            err = "tjInitCompress failed";
            return false;
        }
    }

    const int q = std::clamp(quality, 1, 100);
    const int tj_subsamp = to_tj_subsamp(subsampling);
    const unsigned long needed = tjBufSize(width, height, tj_subsamp);
    if (needed == 0 ||
        needed == static_cast<unsigned long>(-1) ||
        needed > static_cast<unsigned long>(std::numeric_limits<int>::max())) {
        err = "tjBufSize failed or overflowed for requested dimensions";
        return false;
    }
    if (needed > buf_cap_) {
        unsigned char* next = tjAlloc(static_cast<int>(needed));
        if (!next) {
            err = "tjAlloc failed";
            return false;
        }
        if (buf_) tjFree(buf_);
        buf_ = next;
        buf_cap_ = needed;
    }

    unsigned long jpeg_size = buf_cap_;
    unsigned char* dst = buf_;
    if (tjCompress2(tj_handle_, rgb, width, 0, height, TJPF_RGB,
                    &dst, &jpeg_size, tj_subsamp, q,
                    TJFLAG_FASTDCT | TJFLAG_NOREALLOC) != 0) {
        const char* tj_err = tjGetErrorStr2(tj_handle_);
        err = std::string("JPEG encode error: ") + (tj_err ? tj_err : "unknown TurboJPEG error");
        if (dst && dst != buf_) {
            tjFree(dst);
        }
        return false;
    }
    if (dst != buf_) {
        if (dst) {
            tjFree(dst);
        }
        err = "JPEG encoder unexpectedly reallocated output buffer";
        return false;
    }
    if (jpeg_size == 0 || jpeg_size > buf_cap_) {
        err = "JPEG encoder produced invalid output size";
        return false;
    }

    const size_t sz = static_cast<size_t>(jpeg_size);
    try {
        out.assign(buf_, buf_ + sz);
    } catch (const std::bad_alloc&) {
        err = "JPEG encode OOM";
        return false;
    }
    return true;
}

} // namespace acam
