#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace acam {

// Chroma subsampling of the encoded JPEG. S444 keeps full chroma resolution, which
// avoids colour bleeding around flat-shaded anime line art; S420 is the smallest.
enum class JpegSubsampling { S420, S422, S444 };

class JpegEncoder {
public:
    JpegEncoder() = default;
    ~JpegEncoder();

    JpegEncoder(const JpegEncoder&) = delete;
    JpegEncoder& operator=(const JpegEncoder&) = delete;

    // Release internal TurboJPEG compressor and output buffer.
    void reset();

    // Encode an RGB24 frame into a JPEG byte vector. Reuses internal TurboJPEG compressor & buffer.
    // `quality` is clamped to 1..100. On failure `out` is left untouched.
    [[nodiscard]] bool encode_rgb(const uint8_t* rgb, int width, int height, int quality,
                    std::vector<uint8_t>& out, std::string& err,
                    JpegSubsampling subsampling = JpegSubsampling::S444);

private:
    void* tj_handle_ = nullptr;
    unsigned char* buf_ = nullptr;
    unsigned long buf_cap_ = 0;
};

} // namespace acam
