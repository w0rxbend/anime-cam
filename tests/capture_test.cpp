#include "capture/capture_health.hpp"
#include "capture/jpeg_encoder.hpp"
#include "capture/jpeg_file.hpp"
#include "capture/v4l2_camera.hpp"
#include "capture/v4l2_output.hpp"
#include "test_macros.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <sys/stat.h>
#include <turbojpeg.h>
#include <unistd.h>
#include <vector>

namespace {

using namespace acam;

bool has_jpeg_markers(const std::vector<uint8_t>& j) {
    return j.size() > 64 && j[0] == 0xFF && j[1] == 0xD8 &&
           j[j.size() - 2] == 0xFF && j[j.size() - 1] == 0xD9;
}

// Reads the chroma subsampling a JPEG was actually encoded with (TJSAMP_* or -1).
int jpeg_subsamp(const std::vector<uint8_t>& j, int& w, int& h) {
    tjhandle tj = tjInitDecompress();
    CHECK(tj != nullptr);
    int subsamp = -1, colorspace = 0;
    const int rc = tjDecompressHeader3(tj, j.data(), static_cast<unsigned long>(j.size()),
                                       &w, &h, &subsamp, &colorspace);
    tjDestroy(tj);
    return rc == 0 ? subsamp : -1;
}

std::filesystem::path temp_file(const char* tag) {
    return std::filesystem::temp_directory_path() /
           ("animecam_capture_" + std::string(tag) + "_" + std::to_string(::getpid()));
}

void test_jpeg_encoder_and_camera_decode() {
    // 1. JpegEncoder bounds, error preservation, and resize grow/shrink reuse
    {
        JpegEncoder enc;
        std::vector<uint8_t> out = {1, 2, 3};
        const std::vector<uint8_t> sentinel = out;
        std::string err;

        CHECK(!enc.encode_rgb(nullptr, 64, 64, 85, out, err));
        CHECK(out == sentinel);
        CHECK(!enc.encode_rgb(out.data(), 0, 64, 85, out, err));
        CHECK(out == sentinel);
        CHECK(!enc.encode_rgb(out.data(), 64, -1, 85, out, err));
        CHECK(out == sentinel);
        // Dimensions that exceed 8192 ceiling or overflow tjBufSize / int max preserve `out`
        std::vector<uint8_t> tiny(16, 0);
        CHECK(!enc.encode_rgb(tiny.data(), 8193, 64, 85, out, err));
        CHECK(out == sentinel);
        CHECK(!enc.encode_rgb(tiny.data(), 64, 8193, 85, out, err));
        CHECK(out == sentinel);
        CHECK(!enc.encode_rgb(tiny.data(), 100000, 100000, 85, out, err));
        CHECK(out == sentinel);

        // Valid encode + resize grow & shrink buffer reuse + error preservation after valid encode
        std::vector<uint8_t> rgb_small(32 * 24 * 3, 128);
        CHECK(enc.encode_rgb(rgb_small.data(), 32, 24, 80, out, err));
        CHECK(out.size() > 100);
        CHECK(out[0] == 0xFF && out[1] == 0xD8);
        CHECK(out[out.size() - 2] == 0xFF && out[out.size() - 1] == 0xD9);
        const size_t small_sz = out.size();

        std::vector<uint8_t> rgb_large(320 * 240 * 3, 0);
        for (size_t i = 0; i < rgb_large.size(); ++i) {
            rgb_large[i] = static_cast<uint8_t>((i * 29) & 0xFF);
        }
        CHECK(enc.encode_rgb(rgb_large.data(), 320, 240, 90, out, err));
        CHECK(out.size() > small_sz && out[0] == 0xFF && out[1] == 0xD8 &&
              out[out.size() - 2] == 0xFF && out[out.size() - 1] == 0xD9);

        CHECK(enc.encode_rgb(rgb_small.data(), 32, 24, 85, out, err));
        CHECK(out.size() > 100 && out[0] == 0xFF && out[1] == 0xD8 &&
              out[out.size() - 2] == 0xFF && out[out.size() - 1] == 0xD9);

        const std::vector<uint8_t> saved_valid = out;
        CHECK(!enc.encode_rgb(rgb_small.data(), 9000, 24, 85, out, err));
        CHECK(out == saved_valid);

        // JpegEncoder::reset() (idempotent) releases compressor/buffer and permits clean encode_rgb() reuse
        enc.reset();
        enc.reset();
        std::vector<uint8_t> post_reset_jpg;
        std::vector<uint8_t> rgb_color(48 * 32 * 3, 0);
        for (size_t i = 0; i < rgb_color.size(); i += 3) {
            rgb_color[i + 0] = 220;
            rgb_color[i + 1] = 40;
            rgb_color[i + 2] = 30;
        }
        err.clear();
        CHECK(enc.encode_rgb(rgb_color.data(), 48, 32, 92, post_reset_jpg, err));
        CHECK(post_reset_jpg.size() > 100);
        CHECK(post_reset_jpg[0] == 0xFF && post_reset_jpg[1] == 0xD8);
        CHECK(post_reset_jpg[post_reset_jpg.size() - 2] == 0xFF &&
              post_reset_jpg[post_reset_jpg.size() - 1] == 0xD9);
        FrameRGB decoded_after_reset;
        CHECK(decode_mjpeg_frame(nullptr, post_reset_jpg.data(), post_reset_jpg.size(),
                                 48, 32, decoded_after_reset, err));
        CHECK(decoded_after_reset.width == 48 && decoded_after_reset.height == 32);
        CHECK(decoded_after_reset.data[0] > 180 &&
              decoded_after_reset.data[1] < 80 &&
              decoded_after_reset.data[2] < 80);
    }

    // 2. V4L2Camera open/close validation, decode_yuyv_frame stride/truncation, and load_jpeg_file safety
    {
        V4L2Camera cam;
        std::string err;
        CHECK(!cam.open("/dev/nonexistent_animecam_video", 0, 480, 30, err));
        CHECK(!cam.open("/dev/nonexistent_animecam_video", 640, 0, 30, err));
        CHECK(!cam.open("/dev/nonexistent_animecam_video", 640, 480, 0, err));
        CHECK(!cam.open("/dev/nonexistent_animecam_video", 640, 480, 30, err));
        CHECK(err.find("Cannot open /dev/nonexistent_animecam_video:") != std::string::npos);
        CHECK(!cam.open("/dev/null", 640, 480, 30, err));
        CHECK(err.find("VIDIOC_QUERYCAP") != std::string::npos);
        CHECK(!cam.disconnected());
        CHECK(cam.width() == 0 && cam.height() == 0 && cam.bytesperline() == 0);

        // list_video_devices() is non-throwing, deterministic across calls, filters strictly to /dev/video<digits>, and sorts numerically
        {
            const auto devs = list_video_devices();
            const auto devs2 = list_video_devices();
            CHECK(devs.size() == devs2.size());
            uint64_t prev_num = 0;
            std::string prev_path;
            for (size_t i = 0; i < devs.size(); ++i) {
                CHECK(devs[i].index == static_cast<int>(i));
                CHECK(devs[i].index == devs2[i].index);
                CHECK(devs[i].path == devs2[i].path);
                CHECK(!devs[i].name.empty());
                const auto fname = std::filesystem::path(devs[i].path).filename().string();
                CHECK(fname.rfind("video", 0) == 0 && fname.size() > 5);
                uint64_t num = 0;
                for (size_t k = 5; k < fname.size(); ++k) {
                    CHECK(fname[k] >= '0' && fname[k] <= '9');
                    num = num * 10 + static_cast<uint64_t>(fname[k] - '0');
                }
                if (i > 0) {
                    CHECK(num > prev_num || (num == prev_num && devs[i].path > prev_path));
                }
                prev_num = num;
                prev_path = devs[i].path;
            }
        }

        FrameRGB frame;
        CHECK(!cam.grab_rgb(frame, 10, err));
        CHECK(err == "Camera not open");
        CHECK(!cam.disconnected());

        // YUYV padded row stride decoding (4x2 image, width*2 = 8 bytes, bytesperline = 16 bytes)
        const int yw = 4, yh = 2;
        const size_t stride = 16;
        std::vector<uint8_t> yuyv(yh * stride, 0xAA); // padding filled with 0xAA
        // Row 0: pure neutral gray Y=200, U=128, V=128
        for (int pair = 0; pair < 2; ++pair) {
            yuyv[pair * 4 + 0] = 200;
            yuyv[pair * 4 + 1] = 128;
            yuyv[pair * 4 + 2] = 200;
            yuyv[pair * 4 + 3] = 128;
        }
        // Row 1 (at byte offset 16): pure neutral dark gray Y=40, U=128, V=128
        for (int pair = 0; pair < 2; ++pair) {
            yuyv[stride + pair * 4 + 0] = 40;
            yuyv[stride + pair * 4 + 1] = 128;
            yuyv[stride + pair * 4 + 2] = 40;
            yuyv[stride + pair * 4 + 3] = 128;
        }

        // Truncated buffer rejected
        CHECK(!decode_yuyv_frame(yuyv.data(), yh * stride - 1, yw, yh, stride, frame));
        CHECK(!decode_yuyv_frame(nullptr, yuyv.size(), yw, yh, stride, frame));
        CHECK(!decode_yuyv_frame(yuyv.data(), yuyv.size(), 0, yh, stride, frame));
        CHECK(!decode_yuyv_frame(yuyv.data(), yuyv.size(), 9000, 2, 18000, frame));

        // Valid padded buffer decodes row-by-row accurately
        CHECK(decode_yuyv_frame(yuyv.data(), yuyv.size(), yw, yh, stride, frame));
        CHECK(frame.width == yw && frame.height == yh);
        CHECK(frame.data.size() == static_cast<size_t>(yw * yh * 3));
        for (int x = 0; x < yw; ++x) {
            CHECK(frame.data[x * 3 + 0] == 200);
            CHECK(frame.data[x * 3 + 1] == 200);
            CHECK(frame.data[x * 3 + 2] == 200);
            const size_t r1 = static_cast<size_t>(yw + x) * 3;
            CHECK(frame.data[r1 + 0] == 40);
            CHECK(frame.data[r1 + 1] == 40);
            CHECK(frame.data[r1 + 2] == 40);
        }

        // Odd-width YUYV (5x2 with compact stride=10 and padded stride=16) & saturated-chroma clamping
        {
            const int ow = 5, oh = 2;
            for (size_t odd_stride : {size_t{10}, size_t{16}}) {
                std::vector<uint8_t> odd_yuyv(oh * odd_stride, 0x55);
                for (int y = 0; y < oh; ++y) {
                    uint8_t* r = odd_yuyv.data() + static_cast<size_t>(y) * odd_stride;
                    // Pair 0 (x=0,1): saturated chroma (Y=180, U=0, V=255 -> R overflows to 255, B underflows to 0)
                    r[0] = 180; r[1] = 0; r[2] = 180; r[3] = 255;
                    // Pair 1 (x=2,3): saturated chroma (Y=0, U=255, V=0 -> R underflows to 0, B rises > 200)
                    r[4] = 0; r[5] = 255; r[6] = 0; r[7] = 0;
                    // Trailing odd pixel (x=4): Y=180, U=128
                    r[8] = 180; r[9] = 128;
                }
                FrameRGB odd_out;
                CHECK(decode_yuyv_frame(odd_yuyv.data(), odd_yuyv.size(), ow, oh, odd_stride, odd_out));
                CHECK(odd_out.width == ow && odd_out.height == oh);
                CHECK(odd_out.data.size() == static_cast<size_t>(ow * oh * 3));
                for (int y = 0; y < oh; ++y) {
                    const uint8_t* row = odd_out.data.data() + static_cast<size_t>(y * ow * 3);
                    // x=0: R clamped to 255, B clamped to 0
                    CHECK(row[0] == 255 && row[2] == 0);
                    // x=2: R clamped to 0, B saturated > 200
                    CHECK(row[6] == 0 && row[8] > 200);
                    // x=4 (odd trailing pixel): neutral Y=180, U=128 -> RGB=(180,180,180)
                    CHECK(row[12] == 180 && row[13] == 180 && row[14] == 180);
                }
            }
            // Extreme chroma corners (0,0,0) and (255,255,255)
            std::vector<uint8_t> sat_yuyv = {
                0, 0, 0, 0,
                255, 255, 255, 255,
            };
            FrameRGB sat_out;
            CHECK(decode_yuyv_frame(sat_yuyv.data(), sat_yuyv.size(), 4, 1, 8, sat_out));
            CHECK(sat_out.data[0] == 0 && sat_out.data[2] == 0);
            CHECK(sat_out.data[6] == 255 && sat_out.data[8] == 255);
        }

        // load_jpeg_file & decode_mjpeg_frame: roundtrip valid file, benign UVC warning,
        // truncated/fatal rejection, non-regular file rejection, and preserve `out` untouched on errors
        const auto tmp_dir = std::filesystem::temp_directory_path();
        const auto valid_path = tmp_dir / ("animecam_b03_valid_" + std::to_string(::getpid()) + ".jpg");
        const auto empty_path = tmp_dir / ("animecam_b03_empty_" + std::to_string(::getpid()) + ".jpg");
        const auto bad_path = tmp_dir / ("animecam_b03_bad_" + std::to_string(::getpid()) + ".jpg");
        const auto fifo_path = tmp_dir / ("animecam_b03_fifo_" + std::to_string(::getpid()) + ".jpg");

        std::vector<uint8_t> valid_jpg;
        {
            JpegEncoder enc;
            std::vector<uint8_t> rgb(48 * 32 * 3, 210);
            CHECK(enc.encode_rgb(rgb.data(), 48, 32, 95, valid_jpg, err));
            std::ofstream ofs(valid_path, std::ios::binary);
            ofs.write(reinterpret_cast<const char*>(valid_jpg.data()), static_cast<std::streamsize>(valid_jpg.size()));
        }
        {
            std::ofstream ofs(empty_path, std::ios::binary);
        }
        {
            std::ofstream ofs(bad_path, std::ios::binary);
            const char junk[] = "not a jpeg";
            ofs.write(junk, sizeof(junk));
        }

        FrameRGB loaded;
        CHECK(load_jpeg_file(valid_path.string(), loaded, err));
        CHECK(loaded.width == 48 && loaded.height == 32);
        CHECK(loaded.data.size() == 48 * 32 * 3);
        CHECK(loaded.data[0] > 190 && loaded.data[1] > 190 && loaded.data[2] > 190);

        // decode_mjpeg_frame with null handle (creates temporary handle)
        FrameRGB mjpeg_out;
        CHECK(decode_mjpeg_frame(nullptr, valid_jpg.data(), valid_jpg.size(), 48, 32, mjpeg_out, err));
        CHECK(mjpeg_out.width == 48 && mjpeg_out.height == 32);
        CHECK(mjpeg_out.data.size() == 48 * 32 * 3);

        // Benign UVC TJERR_WARNING (extraneous bytes injected right before EOI 0xFF 0xD9) succeeds
        {
            CHECK(valid_jpg.size() > 4);
            std::vector<uint8_t> padded_jpg(valid_jpg.begin(), valid_jpg.end() - 2);
            padded_jpg.push_back(0x11);
            padded_jpg.push_back(0x22);
            padded_jpg.push_back(0x33);
            padded_jpg.push_back(0x44);
            padded_jpg.push_back(0xFF);
            padded_jpg.push_back(0xD9);
            FrameRGB warn_out;
            CHECK(decode_mjpeg_frame(nullptr, padded_jpg.data(), padded_jpg.size(), 48, 32, warn_out, err));
            CHECK(warn_out.width == 48 && warn_out.height == 32);
        }

        // Truncated JPEG ("Premature end of JPEG file" warning) and corrupt TJERR_FATAL must fail cleanly without corrupting `out`
        {
            const size_t cut_len = valid_jpg.size() * 2 / 3;
            std::vector<uint8_t> trunc_jpg(valid_jpg.begin(), valid_jpg.begin() + static_cast<std::ptrdiff_t>(cut_len));
            const FrameRGB before = mjpeg_out;
            CHECK(!decode_mjpeg_frame(nullptr, trunc_jpg.data(), trunc_jpg.size(), 48, 32, mjpeg_out, err));
            CHECK(mjpeg_out.width == before.width && mjpeg_out.height == before.height);
            CHECK(mjpeg_out.data == before.data);

            // Corrupt non-JPEG header -> TJERR_FATAL
            const std::vector<uint8_t> garbage = {0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77};
            CHECK(!decode_mjpeg_frame(nullptr, garbage.data(), garbage.size(), 48, 32, mjpeg_out, err));
            CHECK(!err.empty());
            CHECK(mjpeg_out.width == before.width && mjpeg_out.height == before.height);
            CHECK(mjpeg_out.data == before.data);

            // Valid SOI + corrupt SOF/Huffman structure -> TJERR_FATAL
            std::vector<uint8_t> corrupt_sof = {0xFF, 0xD8, 0xFF, 0xC0, 0x00, 0x04, 0x00, 0x00, 0xFF, 0xD9};
            CHECK(!decode_mjpeg_frame(nullptr, corrupt_sof.data(), corrupt_sof.size(), 48, 32, mjpeg_out, err));
            CHECK(mjpeg_out.width == before.width && mjpeg_out.height == before.height);
            CHECK(mjpeg_out.data == before.data);
        }

        // Non-allowlisted TJERR_WARNINGs (corrupt Huffman scan data & incomplete scanlines before EOI)
        // must fail closed while extraneous bytes before EOI still decode cleanly.
        {
            JpegEncoder enc;
            std::vector<uint8_t> patterned(64 * 64 * 3);
            for (size_t i = 0; i < patterned.size(); ++i) {
                patterned[i] = static_cast<uint8_t>((i * 73 + (i / 19) * 37) & 0xFF);
            }
            std::vector<uint8_t> pat_jpg;
            // 4:2:0 keeps the scan layout these byte-level corruption fixtures were tuned for.
            CHECK(enc.encode_rgb(patterned.data(), 64, 64, 90, pat_jpg, err, JpegSubsampling::S420));
            CHECK(pat_jpg.size() > 64);

            // Locate SOS (0xFF 0xDA) marker position and entropy-coded scan start right after SOS header.
            size_t sos_pos = 0;
            size_t scan_start = 0;
            for (size_t i = 2; i + 4 < pat_jpg.size(); ++i) {
                if (pat_jpg[i] == 0xFF && pat_jpg[i + 1] == 0xDA) {
                    const size_t sos_len = (static_cast<size_t>(pat_jpg[i + 2]) << 8) | pat_jpg[i + 3];
                    sos_pos = i;
                    scan_start = i + 2 + sos_len;
                    break;
                }
            }
            CHECK(sos_pos > 2 && scan_start > sos_pos && scan_start + 32 < pat_jpg.size() - 2);

            // Extraneous bytes immediately before EOI still decode cleanly (allowlisted UVC padding).
            std::vector<uint8_t> pat_padded(pat_jpg.begin(), pat_jpg.end() - 2);
            pat_padded.insert(pat_padded.end(), {0xDE, 0xAD, 0xBE, 0xEF, 0xFF, 0xD9});
            FrameRGB pat_out;
            CHECK(decode_mjpeg_frame(nullptr, pat_padded.data(), pat_padded.size(), 64, 64, pat_out, err));
            CHECK(pat_out.width == 64 && pat_out.height == 64);

            const FrameRGB pat_before = pat_out;

            // Extraneous bytes before a header marker (e.g. DQT 0xFF 0xDB) must fail fast at
            // header stage without allocating/decoding or mutating `out`.
            std::vector<uint8_t> bad_hdr = pat_jpg;
            {
                size_t dqt_pos = 0;
                for (size_t i = 2; i + 1 < sos_pos; ++i) {
                    if (pat_jpg[i] == 0xFF && pat_jpg[i + 1] == 0xDB) {
                        dqt_pos = i;
                        break;
                    }
                }
                CHECK(dqt_pos >= 2);
                const uint8_t junk_hdr[] = {0x11, 0x22, 0x33, 0x44};
                bad_hdr.insert(bad_hdr.begin() + static_cast<std::ptrdiff_t>(dqt_pos),
                               std::begin(junk_hdr), std::end(junk_hdr));
                err.clear();
                CHECK(!decode_mjpeg_frame(nullptr, bad_hdr.data(), bad_hdr.size(), 64, 64, pat_out, err));
                CHECK(err.find("JPEG header error:") != std::string::npos);
                CHECK(pat_out.width == pat_before.width && pat_out.height == pat_before.height);
                CHECK(pat_out.data == pat_before.data);
            }

            // Corrupt Huffman codeword (24+ consecutive 1-bits via stuffed 0xFF 0x00) triggers
            // TJERR_WARNING ("Corrupt JPEG data: bad Huffman code") which must fail closed.
            std::vector<uint8_t> bad_huff = pat_jpg;
            const size_t mid = scan_start + (pat_jpg.size() - 2 - scan_start) / 2;
            const uint8_t ones_run[] = {0xFF, 0x00, 0xFF, 0x00, 0xFF, 0x00, 0xFF, 0x00};
            bad_huff.insert(bad_huff.begin() + static_cast<std::ptrdiff_t>(mid),
                            std::begin(ones_run), std::end(ones_run));
            err.clear();
            CHECK(!decode_mjpeg_frame(nullptr, bad_huff.data(), bad_huff.size(), 64, 64, pat_out, err));
            CHECK(err.find("JPEG decode error:") != std::string::npos);
            CHECK(err.find("Huffman") != std::string::npos);
            CHECK(pat_out.width == pat_before.width && pat_out.height == pat_before.height);
            CHECK(pat_out.data == pat_before.data);

            // Corrupt Huffman codeword followed by trailing 0xd9 padding: pass 1 with
            // TJFLAG_STOPONWARNING must catch the earlier Huffman error so trailing 0xd9
            // padding cannot mask earlier scan corruption.
            std::vector<uint8_t> bad_huff_plus_eoi_pad(bad_huff.begin(), bad_huff.end() - 2);
            bad_huff_plus_eoi_pad.insert(bad_huff_plus_eoi_pad.end(), {0xDE, 0xAD, 0xBE, 0xEF, 0xFF, 0xD9});
            err.clear();
            CHECK(!decode_mjpeg_frame(nullptr, bad_huff_plus_eoi_pad.data(), bad_huff_plus_eoi_pad.size(),
                                      64, 64, pat_out, err));
            CHECK(err.find("JPEG decode error:") != std::string::npos);
            CHECK(err.find("Huffman") != std::string::npos);
            CHECK(pat_out.width == pat_before.width && pat_out.height == pat_before.height);
            CHECK(pat_out.data == pat_before.data);

            // DRI (Define Restart Interval, 0xFF 0xDD) + restart-marker (0xd0) corruption + truncation
            // must fail closed (both truncated right after RST0 and with trailing 0xd9 padding).
            {
                std::vector<uint8_t> dri_corrupt;
                dri_corrupt.insert(dri_corrupt.end(), pat_jpg.begin(),
                                   pat_jpg.begin() + static_cast<std::ptrdiff_t>(sos_pos));
                // Insert valid DRI segment: restart interval = 1 MCU (0xFF 0xDD 0x00 0x04 0x00 0x01)
                dri_corrupt.insert(dri_corrupt.end(), {0xFF, 0xDD, 0x00, 0x04, 0x00, 0x01});
                // Append SOS header + partial scan bytes + extraneous bytes before RST0 (0xFF 0xD0) + truncation
                dri_corrupt.insert(dri_corrupt.end(),
                                   pat_jpg.begin() + static_cast<std::ptrdiff_t>(sos_pos),
                                   pat_jpg.begin() + static_cast<std::ptrdiff_t>(scan_start + 12));
                dri_corrupt.insert(dri_corrupt.end(), {0xAA, 0xBB, 0xCC, 0xFF, 0xD0});

                err.clear();
                CHECK(!decode_mjpeg_frame(nullptr, dri_corrupt.data(), dri_corrupt.size(),
                                          64, 64, pat_out, err));
                CHECK(err.find("JPEG decode error:") != std::string::npos);
                CHECK(pat_out.width == pat_before.width && pat_out.height == pat_before.height);
                CHECK(pat_out.data == pat_before.data);

                // Even with trailing extraneous bytes + EOI (0xd9) appended after the corrupted DRI scan
                std::vector<uint8_t> dri_corrupt_eoi = dri_corrupt;
                dri_corrupt_eoi.insert(dri_corrupt_eoi.end(), {0xDE, 0xAD, 0xBE, 0xEF, 0xFF, 0xD9});
                err.clear();
                CHECK(!decode_mjpeg_frame(nullptr, dri_corrupt_eoi.data(), dri_corrupt_eoi.size(),
                                          64, 64, pat_out, err));
                CHECK(err.find("JPEG decode error:") != std::string::npos);
                CHECK(pat_out.width == pat_before.width && pat_out.height == pat_before.height);
                CHECK(pat_out.data == pat_before.data);
            }

            // Extraneous bytes before a restart marker (0xd0..0xd7) must fail closed even
            // though extraneous bytes before EOI (0xd9) are allowlisted.
            std::vector<uint8_t> corrupt_marker = pat_jpg;
            corrupt_marker[mid] = 0xFF;
            corrupt_marker[mid + 1] = 0xD0; // unexpected RST0 marker inside non-restart scan
            err.clear();
            CHECK(!decode_mjpeg_frame(nullptr, corrupt_marker.data(), corrupt_marker.size(), 64, 64, pat_out, err));
            CHECK(err.find("JPEG decode error:") != std::string::npos);
            CHECK(pat_out.width == pat_before.width && pat_out.height == pat_before.height);
            CHECK(pat_out.data == pat_before.data);

            // Same unexpected RST0 marker followed by trailing 0xd9 padding must still fail closed.
            std::vector<uint8_t> corrupt_rst_plus_eoi(corrupt_marker.begin(), corrupt_marker.end() - 2);
            corrupt_rst_plus_eoi.insert(corrupt_rst_plus_eoi.end(), {0x11, 0x22, 0x33, 0x44, 0xFF, 0xD9});
            err.clear();
            CHECK(!decode_mjpeg_frame(nullptr, corrupt_rst_plus_eoi.data(), corrupt_rst_plus_eoi.size(),
                                      64, 64, pat_out, err));
            CHECK(err.find("JPEG decode error:") != std::string::npos);
            CHECK(pat_out.width == pat_before.width && pat_out.height == pat_before.height);
            CHECK(pat_out.data == pat_before.data);

            // Incomplete scanlines (premature EOI right after a few scan bytes) must be rejected.
            std::vector<uint8_t> incomplete_scan(pat_jpg.begin(),
                                                 pat_jpg.begin() + static_cast<std::ptrdiff_t>(scan_start + 4));
            incomplete_scan.push_back(0xFF);
            incomplete_scan.push_back(0xD9);
            err.clear();
            CHECK(!decode_mjpeg_frame(nullptr, incomplete_scan.data(), incomplete_scan.size(), 64, 64, pat_out, err));
            CHECK(err.find("JPEG decode error:") != std::string::npos);
            CHECK(pat_out.width == pat_before.width && pat_out.height == pat_before.height);
            CHECK(pat_out.data == pat_before.data);

            // Persistent tjInitDecompress() handle reuse across:
            // valid -> bad-header -> bad-Huffman -> EOI-padded -> valid MJPEG frames (R01-04)
            {
                struct ScopedTjDecompress {
                    tjhandle handle = tjInitDecompress();
                    ScopedTjDecompress() = default;
                    ~ScopedTjDecompress() {
                        if (handle) {
                            tjDestroy(handle);
                        }
                    }
                    ScopedTjDecompress(const ScopedTjDecompress&) = delete;
                    ScopedTjDecompress& operator=(const ScopedTjDecompress&) = delete;
                } persistent_tj;
                CHECK(persistent_tj.handle != nullptr);

                FrameRGB reuse_out;
                // 1. Valid frame
                err.clear();
                CHECK(decode_mjpeg_frame(persistent_tj.handle, pat_jpg.data(), pat_jpg.size(),
                                         64, 64, reuse_out, err));
                CHECK(reuse_out.width == 64 && reuse_out.height == 64);
                const FrameRGB valid_ref = reuse_out;

                // 2. Bad header fails fast without mutating `reuse_out`
                err.clear();
                CHECK(!decode_mjpeg_frame(persistent_tj.handle, bad_hdr.data(), bad_hdr.size(),
                                          64, 64, reuse_out, err));
                CHECK(err.find("JPEG header error:") != std::string::npos);
                CHECK(reuse_out.width == valid_ref.width && reuse_out.height == valid_ref.height);
                CHECK(reuse_out.data == valid_ref.data);

                // 3. Bad Huffman fails closed without mutating `reuse_out`
                err.clear();
                CHECK(!decode_mjpeg_frame(persistent_tj.handle, bad_huff.data(), bad_huff.size(),
                                          64, 64, reuse_out, err));
                CHECK(err.find("JPEG decode error:") != std::string::npos);
                CHECK(err.find("Huffman") != std::string::npos);
                CHECK(reuse_out.width == valid_ref.width && reuse_out.height == valid_ref.height);
                CHECK(reuse_out.data == valid_ref.data);

                // 4. EOI-padded frame decodes cleanly on the same persistent handle
                err.clear();
                CHECK(decode_mjpeg_frame(persistent_tj.handle, pat_padded.data(), pat_padded.size(),
                                         64, 64, reuse_out, err));
                CHECK(reuse_out.width == 64 && reuse_out.height == 64);
                CHECK(reuse_out.data == valid_ref.data);

                // 5. Subsequent valid frames (different dimensions & original dimensions) decode cleanly
                err.clear();
                CHECK(decode_mjpeg_frame(persistent_tj.handle, valid_jpg.data(), valid_jpg.size(),
                                         48, 32, reuse_out, err));
                CHECK(reuse_out.width == 48 && reuse_out.height == 32);
                CHECK(reuse_out.data.size() == 48 * 32 * 3);
                CHECK(reuse_out.data[0] > 190 && reuse_out.data[1] > 190 && reuse_out.data[2] > 190);

                err.clear();
                CHECK(decode_mjpeg_frame(persistent_tj.handle, pat_jpg.data(), pat_jpg.size(),
                                         64, 64, reuse_out, err));
                CHECK(reuse_out.width == 64 && reuse_out.height == 64);
                CHECK(reuse_out.data == valid_ref.data);
            }
        }

        // Dimension mismatch & invalid expected dims must fail cleanly without corrupting `out`
        {
            const FrameRGB before = mjpeg_out;
            CHECK(!decode_mjpeg_frame(nullptr, valid_jpg.data(), valid_jpg.size(), 64, 32, mjpeg_out, err));
            CHECK(!decode_mjpeg_frame(nullptr, valid_jpg.data(), valid_jpg.size(), -1, 32, mjpeg_out, err));
            CHECK(!decode_mjpeg_frame(nullptr, valid_jpg.data(), valid_jpg.size(), 48, 0, mjpeg_out, err));
            CHECK(!decode_mjpeg_frame(nullptr, nullptr, 16, 48, 32, mjpeg_out, err));
            CHECK(!decode_mjpeg_frame(nullptr, valid_jpg.data(), 0, 48, 32, mjpeg_out, err));
            CHECK(mjpeg_out.width == before.width && mjpeg_out.height == before.height);
            CHECK(mjpeg_out.data == before.data);
        }

        // Failure paths (empty, corrupt, missing, directory, FIFO) must NOT mutate `loaded` or block
        const int orig_w = loaded.width;
        const int orig_h = loaded.height;
        const size_t orig_sz = loaded.data.size();
        CHECK(!load_jpeg_file(empty_path.string(), loaded, err));
        CHECK(loaded.width == orig_w && loaded.height == orig_h && loaded.data.size() == orig_sz);
        CHECK(!load_jpeg_file(bad_path.string(), loaded, err));
        CHECK(loaded.width == orig_w && loaded.height == orig_h && loaded.data.size() == orig_sz);
        CHECK(!load_jpeg_file((tmp_dir / "does_not_exist_b03.jpg").string(), loaded, err));
        CHECK(loaded.width == orig_w && loaded.height == orig_h && loaded.data.size() == orig_sz);
        CHECK(!load_jpeg_file(tmp_dir.string(), loaded, err));
        CHECK(loaded.width == orig_w && loaded.height == orig_h && loaded.data.size() == orig_sz);
        if (::mkfifo(fifo_path.c_str(), 0600) == 0) {
            CHECK(!load_jpeg_file(fifo_path.string(), loaded, err));
            CHECK(loaded.width == orig_w && loaded.height == orig_h && loaded.data.size() == orig_sz);
        }

        // Non-character device paths (regular file, directory) must be rejected by S_ISCHR before VIDIOC_QUERYCAP
        {
            V4L2Camera non_chr_cam;
            std::string nc_err;
            CHECK(!non_chr_cam.open(valid_path.string(), 640, 480, 30, nc_err));
            CHECK(nc_err.find("not a character device") != std::string::npos);
            CHECK(!non_chr_cam.open(tmp_dir.string(), 640, 480, 30, nc_err));
            CHECK(nc_err.find("Cannot open") != std::string::npos ||
                  nc_err.find("not a character device") != std::string::npos);
        }

        std::error_code ec;
        std::filesystem::remove(valid_path, ec);
        std::filesystem::remove(empty_path, ec);
        std::filesystem::remove(bad_path, ec);
        std::filesystem::remove(fifo_path, ec);
    }
}

void test_jpeg_encoder_edges() {
    // JpegEncoder edge cases (invalid dims, quality clamping, buffer grow & shrink reuse, reset)
    {
        JpegEncoder enc;
        std::vector<uint8_t> out;
        std::string jerr;

        CHECK(!enc.encode_rgb(nullptr, 64, 48, 85, out, jerr));
        std::vector<uint8_t> buf16(16, 0);
        CHECK(!enc.encode_rgb(buf16.data(), 0, 48, 85, out, jerr));
        CHECK(!enc.encode_rgb(buf16.data(), 64, 0, 85, out, jerr));
        CHECK(!enc.encode_rgb(buf16.data(), -8, 48, 85, out, jerr));
        CHECK(!enc.encode_rgb(buf16.data(), 100000, 100000, 85, out, jerr));

        std::vector<uint8_t> small_rgb(32 * 24 * 3, 140);
        std::vector<uint8_t> large_rgb(320 * 240 * 3, 90);
        for (size_t i = 0; i < large_rgb.size(); ++i) {
            large_rgb[i] = static_cast<uint8_t>((i * 31) & 0xFF);
        }
        CHECK(enc.encode_rgb(small_rgb.data(), 32, 24, 1, out, jerr));
        CHECK(out.size() > 64 && out[0] == 0xFF && out[1] == 0xD8 &&
              out[out.size() - 2] == 0xFF && out[out.size() - 1] == 0xD9);
        const size_t q_low_sz = out.size();

        CHECK(enc.encode_rgb(large_rgb.data(), 320, 240, 100, out, jerr));
        CHECK(out.size() > q_low_sz && out[0] == 0xFF && out[1] == 0xD8 &&
              out[out.size() - 2] == 0xFF && out[out.size() - 1] == 0xD9);

        CHECK(enc.encode_rgb(small_rgb.data(), 32, 24, 98, out, jerr));
        CHECK(out.size() > 64 && out[0] == 0xFF && out[1] == 0xD8 &&
              out[out.size() - 2] == 0xFF && out[out.size() - 1] == 0xD9);

        // reset() releases internal compressor/buffer and allows clean subsequent re-encoding
        enc.reset();
        enc.reset();
        CHECK(enc.encode_rgb(small_rgb.data(), 32, 24, 85, out, jerr));
        CHECK(out.size() > 64 && out[0] == 0xFF && out[1] == 0xD8 &&
              out[out.size() - 2] == 0xFF && out[out.size() - 1] == 0xD9);
    }
}

void test_capture_health_state_machine() {
    static_assert(CaptureHealth::kGrabStallSettleMs == 350);
    static_assert(CaptureHealth::kLogErrorThreshold == 4);

    // (a) Slow-timeout escalation: no log for errors 1..3, log at #4, 5s log rate limit, reopen at #10
    {
        CaptureHealth h;
        CHECK(!h.needs_reopen());
        for (int i = 1; i <= 3; ++i) {
            const auto d = h.classify_grab_failure(0, 50, false);
            CHECK(d.action == GrabFailureAction::Retry);
            CHECK(d.backoff_ms == 0);
            CHECK(!d.should_log);
            CHECK(!d.should_settle);
            CHECK(!h.needs_reopen());
            CHECK(h.consecutive_errors() == i);
            CHECK(h.consecutive_fast_errors() == 0);
        }
        const auto d4 = h.classify_grab_failure(0, CaptureHealth::kFastFailThresholdMs, false);
        CHECK(d4.action == GrabFailureAction::Retry && d4.backoff_ms == 0 && d4.should_log && d4.should_settle);
        CHECK(!h.classify_grab_failure(4999, 50, false).should_log);
        CHECK(h.classify_grab_failure(5000, 50, false).should_log);
        for (int i = 7; i <= 9; ++i) {
            const auto d = h.classify_grab_failure(5100 + i, 20, false);
            CHECK(d.action == GrabFailureAction::Retry && d.backoff_ms == 0 && d.should_settle && !h.needs_reopen());
        }
        const auto d10 = h.classify_grab_failure(10000, 20, false);
        CHECK(d10.action == GrabFailureAction::Reopen && d10.backoff_ms == 0 && d10.should_log && d10.should_settle);
        CHECK(h.needs_reopen());

        // Explicit GrabFailureDecision::should_settle boundaries on fresh instances:
        // elapsed_ms 349 vs 350 on error #1, consecutive_errors 3 vs 4 with short elapsed_ms, and Reopen
        CaptureHealth stall_349;
        const auto d349 = stall_349.classify_grab_failure(100, 349, false);
        CHECK(d349.action == GrabFailureAction::Retry && !d349.should_settle && stall_349.consecutive_errors() == 1);

        CaptureHealth stall_350;
        const auto d350 = stall_350.classify_grab_failure(100, 350, false);
        CHECK(d350.action == GrabFailureAction::Retry && d350.should_settle && stall_350.consecutive_errors() == 1);

        CaptureHealth err_count;
        for (int i = 1; i <= 3; ++i) {
            const auto de = err_count.classify_grab_failure(100 + i * 20, 20, false);
            CHECK(de.action == GrabFailureAction::Retry && !de.should_settle && err_count.consecutive_errors() == i);
        }
        const auto de4 = err_count.classify_grab_failure(200, 20, false);
        CHECK(de4.action == GrabFailureAction::Retry && de4.should_settle && err_count.consecutive_errors() == 4);
    }

    // (b) Fast-fail backoff (< 5ms): 25ms..225ms ramp, reset fast streak on slow error, reopen at #10
    {
        CaptureHealth fast;
        for (int i = 1; i <= 3; ++i) {
            const auto d = fast.classify_grab_failure(1000 + i, i == 1 ? -1 : 4, false);
            CHECK(d.action == GrabFailureAction::Retry);
            CHECK(d.backoff_ms == 25 * i);
            CHECK(d.should_log == (i == 1));
            CHECK(!d.should_settle);
            CHECK(fast.consecutive_fast_errors() == i);
        }
        const auto slow_break = fast.classify_grab_failure(1100, 5, false);
        CHECK(slow_break.action == GrabFailureAction::Retry && slow_break.backoff_ms == 0 && slow_break.should_settle);
        CHECK(fast.consecutive_errors() == 4 && fast.consecutive_fast_errors() == 0);
        for (int i = 5; i <= 9; ++i) {
            const auto d = fast.classify_grab_failure(1200 + i, 0, false);
            CHECK(d.action == GrabFailureAction::Retry);
            CHECK(d.backoff_ms == 25 * (i - 4));
            CHECK(d.should_settle);
            CHECK(!fast.needs_reopen());
        }
        const auto d10 = fast.classify_grab_failure(1300, 0, false);
        CHECK(d10.action == GrabFailureAction::Reopen && d10.should_settle && fast.needs_reopen());
    }

    // (c) Immediate disconnect + reopen backoff (250/500/750/1000ms) + 15-attempt budget exhaustion
    {
        CaptureHealth disc;
        const auto dd = disc.classify_grab_failure(100, 0, true);
        CHECK(dd.action == GrabFailureAction::Reopen && dd.should_log && dd.should_settle && disc.needs_reopen());

        const int64_t expected_backoffs[5] = {250, 500, 750, 1000, 1000};
        for (int attempt = 0; attempt < CaptureHealth::kMaxReopenAttempts; ++attempt) {
            const auto plan = disc.plan_reopen(100 + attempt * 100);
            CHECK(plan.action == ReopenAction::Reopen);
            CHECK(plan.backoff_ms == expected_backoffs[std::min(attempt, 4)]);
            CHECK(!disc.record_reopen_failure(150 + attempt * 100));
            CHECK(disc.needs_reopen() && disc.reopen_attempts() == attempt + 1);
        }
        const auto exhausted = disc.plan_reopen(2000);
        CHECK(exhausted.action == ReopenAction::FatalExit && exhausted.backoff_ms == 0);
    }

    // (d) 30s fatal window triggers FatalExit even with < 15 attempts (including now_ms == 0 start)
    {
        CaptureHealth windowed;
        CHECK(windowed.plan_reopen(0).action == ReopenAction::Reopen);
        CHECK(windowed.record_reopen_failure(0));
        const auto before_limit = windowed.plan_reopen(29999);
        CHECK(before_limit.action == ReopenAction::Reopen && before_limit.backoff_ms == 500);
        const auto at_limit = windowed.plan_reopen(30000);
        CHECK(at_limit.action == ReopenAction::FatalExit && at_limit.backoff_ms == 0);
    }

    // (e) Reopen-then-fail bounding keeps reopen_attempts & 30s window until record_success()
    {
        CaptureHealth flap;
        for (int attempt = 0; attempt < CaptureHealth::kMaxReopenAttempts; ++attempt) {
            CHECK(flap.classify_grab_failure(1000 + attempt * 10, 0, true).action ==
                  GrabFailureAction::Reopen);
            CHECK(flap.plan_reopen(1000 + attempt * 10).action == ReopenAction::Reopen);
            flap.record_reopen_success();
            CHECK(!flap.needs_reopen());
            CHECK(flap.consecutive_errors() == 0 && flap.consecutive_fast_errors() == 0);
            CHECK(flap.reopen_attempts() == attempt + 1);
        }
        CHECK(flap.classify_grab_failure(2000, 0, true).action == GrabFailureAction::Reopen);
        CHECK(flap.plan_reopen(2000).action == ReopenAction::FatalExit);

        flap.record_success();
        CHECK(!flap.needs_reopen() && flap.consecutive_errors() == 0 &&
              flap.consecutive_fast_errors() == 0 && flap.reopen_attempts() == 0);
        const auto fresh = flap.plan_reopen(2500);
        CHECK(fresh.action == ReopenAction::Reopen && fresh.backoff_ms == 250);
        CHECK(!flap.should_log(2500));
        CHECK(flap.should_log(6000));
    }

    // (f) Backwards / extreme int64 timestamps do not overflow or trip fatal window prematurely
    {
        CaptureHealth extreme;
        CHECK(extreme.plan_reopen(std::numeric_limits<int64_t>::max() - 10).action == ReopenAction::Reopen);
        CHECK(extreme.plan_reopen(std::numeric_limits<int64_t>::min()).action == ReopenAction::Reopen);
        CHECK(extreme.should_log(std::numeric_limits<int64_t>::max() - 10));
        CHECK(!extreme.should_log(std::numeric_limits<int64_t>::min()));
    }
}

void test_jpeg_subsampling_modes() {
    // Sharp saturated red/blue vertical stripes, 1 px wide: the worst case for chroma subsampling.
    const int w = 64, h = 48;
    std::vector<uint8_t> rgb(static_cast<size_t>(w) * h * 3);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            uint8_t* p = &rgb[(static_cast<size_t>(y) * w + x) * 3];
            const bool red = (x & 1) == 0;
            p[0] = red ? 230 : 20;
            p[1] = 20;
            p[2] = red ? 20 : 230;
        }
    }

    JpegEncoder enc;
    std::string err;
    std::vector<uint8_t> j420, j422, j444, jdef;
    // One encoder instance switching modes exercises buffer regrowth (444 needs the largest buffer).
    CHECK(enc.encode_rgb(rgb.data(), w, h, 90, j420, err, JpegSubsampling::S420));
    CHECK(enc.encode_rgb(rgb.data(), w, h, 90, j422, err, JpegSubsampling::S422));
    CHECK(enc.encode_rgb(rgb.data(), w, h, 90, j444, err, JpegSubsampling::S444));
    CHECK(enc.encode_rgb(rgb.data(), w, h, 90, jdef, err));
    CHECK(has_jpeg_markers(j420) && has_jpeg_markers(j422) && has_jpeg_markers(j444));

    int jw = 0, jh = 0;
    CHECK(jpeg_subsamp(j420, jw, jh) == TJSAMP_420 && jw == w && jh == h);
    CHECK(jpeg_subsamp(j422, jw, jh) == TJSAMP_422 && jw == w && jh == h);
    CHECK(jpeg_subsamp(j444, jw, jh) == TJSAMP_444 && jw == w && jh == h);
    // Default is 4:4:4 and deterministic.
    CHECK(jpeg_subsamp(jdef, jw, jh) == TJSAMP_444);
    CHECK(jdef == j444);

    // 4:4:4 preserves the 1 px colour stripes; horizontally subsampled modes smear them.
    auto stripe_error = [&](const std::vector<uint8_t>& jpg) {
        FrameRGB dec;
        std::string derr;
        CHECK(decode_mjpeg_frame(nullptr, jpg.data(), jpg.size(), w, h, dec, derr));
        uint64_t sum = 0;
        for (size_t i = 0; i < rgb.size(); ++i) {
            sum += static_cast<uint64_t>(std::abs(static_cast<int>(dec.data[i]) - static_cast<int>(rgb[i])));
        }
        return static_cast<double>(sum) / static_cast<double>(rgb.size());
    };
    const double e444 = stripe_error(j444);
    const double e422 = stripe_error(j422);
    const double e420 = stripe_error(j420);
    CHECK(e444 < 12.0);
    CHECK(e422 > e444 * 2.0);
    CHECK(e420 > e444 * 2.0);

    // Odd dimensions work in every mode (partial MCUs).
    std::vector<uint8_t> odd(static_cast<size_t>(33) * 17 * 3, 150);
    for (JpegSubsampling s : {JpegSubsampling::S420, JpegSubsampling::S422, JpegSubsampling::S444}) {
        std::vector<uint8_t> jo;
        CHECK(enc.encode_rgb(odd.data(), 33, 17, 85, jo, err, s));
        FrameRGB dec;
        CHECK(decode_mjpeg_frame(nullptr, jo.data(), jo.size(), 33, 17, dec, err));
        CHECK(dec.data.size() == odd.size());
        CHECK(std::abs(static_cast<int>(dec.data[0]) - 150) <= 4);
    }

    // Failure with an explicit mode preserves `out`.
    const std::vector<uint8_t> keep = j420;
    CHECK(!enc.encode_rgb(rgb.data(), 9000, h, 90, j420, err, JpegSubsampling::S420));
    CHECK(j420 == keep);
}

void test_jpeg_file_round_trip() {
    const auto path = temp_file("roundtrip.jpg");
    const int w = 80, h = 60;
    FrameRGB frame;
    frame.width = w;
    frame.height = h;
    frame.data.resize(static_cast<size_t>(w) * h * 3);
    // Four flat colour quadrants (flat regions survive JPEG nearly exactly).
    const uint8_t quad[4][3] = {{230, 30, 30}, {30, 220, 40}, {40, 40, 225}, {240, 240, 240}};
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const uint8_t* c = quad[(y >= h / 2 ? 2 : 0) + (x >= w / 2 ? 1 : 0)];
            uint8_t* p = &frame.data[(static_cast<size_t>(y) * w + x) * 3];
            p[0] = c[0];
            p[1] = c[1];
            p[2] = c[2];
        }
    }

    std::string err;
    CHECK(save_jpeg_file(path.string(), frame, 95, err));
    FrameRGB loaded;
    CHECK(load_jpeg_file(path.string(), loaded, err));
    CHECK(loaded.width == w && loaded.height == h);
    CHECK(loaded.data.size() == frame.data.size());
    const int probes[4][2] = {{10, 10}, {70, 10}, {10, 50}, {70, 50}};
    for (int q = 0; q < 4; ++q) {
        const size_t idx = (static_cast<size_t>(probes[q][1]) * w + probes[q][0]) * 3;
        for (int c = 0; c < 3; ++c) {
            CHECK(std::abs(static_cast<int>(loaded.data[idx + c]) - static_cast<int>(quad[q][c])) <= 6);
        }
    }

    // The saved file is 4:4:4 and carries exactly the dimensions of the frame.
    {
        std::ifstream ifs(path, std::ios::binary);
        std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        CHECK(has_jpeg_markers(bytes));
        int jw = 0, jh = 0;
        CHECK(jpeg_subsamp(bytes, jw, jh) == TJSAMP_444 && jw == w && jh == h);
    }

    // Overwrite with a smaller frame truncates the previous content.
    FrameRGB small;
    small.width = 16;
    small.height = 8;
    small.data.assign(16 * 8 * 3, 100);
    CHECK(save_jpeg_file(path.string(), small, 80, err));
    CHECK(load_jpeg_file(path.string(), loaded, err));
    CHECK(loaded.width == 16 && loaded.height == 8);
    // Oversized data vectors (reused buffers) are accepted; only width*height*3 bytes are read.
    small.data.resize(small.data.size() + 100, 7);
    CHECK(save_jpeg_file(path.string(), small, 80, err));

    // Invalid frames and unwritable paths fail without touching the existing file.
    const auto size_before = std::filesystem::file_size(path);
    FrameRGB bad = small;
    bad.data.resize(10);
    err.clear();
    CHECK(!save_jpeg_file(path.string(), bad, 80, err));
    CHECK(!err.empty());
    bad = small;
    bad.width = 0;
    CHECK(!save_jpeg_file(path.string(), bad, 80, err));
    bad = small;
    bad.height = -3;
    CHECK(!save_jpeg_file(path.string(), bad, 80, err));
    bad = small;
    bad.width = 9000;
    bad.data.assign(static_cast<size_t>(9000) * 8 * 3, 0);
    CHECK(!save_jpeg_file(path.string(), bad, 80, err));
    CHECK(std::filesystem::file_size(path) == size_before);

    CHECK(!save_jpeg_file("", small, 80, err));
    err.clear();
    CHECK(!save_jpeg_file((temp_file("no_such_dir") / "x.jpg").string(), small, 80, err));
    CHECK(err.find("Failed to open JPEG output file") != std::string::npos);
    CHECK(!save_jpeg_file(std::filesystem::temp_directory_path().string(), small, 80, err));

    std::error_code ec;
    std::filesystem::remove(path, ec);
}

void test_rgb24_to_yuyv() {
    // Known colours, BT.601 limited range (reference values from ITU-R BT.601 8-bit coding).
    struct Known {
        uint8_t r, g, b;
        int y, u, v;
    };
    const Known known[] = {
        {0, 0, 0, 16, 128, 128},       // black
        {255, 255, 255, 235, 128, 128}, // white
        {255, 0, 0, 81, 90, 240},      // red
        {0, 255, 0, 145, 54, 34},      // green
        {0, 0, 255, 41, 240, 110},     // blue
        {255, 255, 0, 210, 16, 146},   // yellow
        {0, 255, 255, 170, 166, 16},   // cyan
        {255, 0, 255, 107, 202, 222},  // magenta
        {128, 128, 128, 126, 128, 128}, // mid grey
    };
    for (const Known& k : known) {
        const uint8_t rgb[6] = {k.r, k.g, k.b, k.r, k.g, k.b};
        uint8_t yuyv[4] = {0, 0, 0, 0};
        rgb24_to_yuyv(rgb, 2, 1, yuyv);
        CHECK(std::abs(static_cast<int>(yuyv[0]) - k.y) <= 1);
        CHECK(std::abs(static_cast<int>(yuyv[1]) - k.u) <= 1);
        CHECK(yuyv[2] == yuyv[0]);
        CHECK(std::abs(static_cast<int>(yuyv[3]) - k.v) <= 1);
    }

    // Exhaustive-ish sweep: output always stays inside the legal limited range.
    for (int r = 0; r < 256; r += 15) {
        for (int g = 0; g < 256; g += 15) {
            for (int b = 0; b < 256; b += 15) {
                const uint8_t rgb[6] = {static_cast<uint8_t>(r), static_cast<uint8_t>(g), static_cast<uint8_t>(b),
                                        static_cast<uint8_t>(r), static_cast<uint8_t>(g), static_cast<uint8_t>(b)};
                uint8_t yuyv[4];
                rgb24_to_yuyv(rgb, 2, 1, yuyv);
                CHECK(yuyv[0] >= 16 && yuyv[0] <= 235);
                CHECK(yuyv[1] >= 16 && yuyv[1] <= 240);
                CHECK(yuyv[3] >= 16 && yuyv[3] <= 240);
            }
        }
    }

    // A pixel pair keeps per-pixel luma and shares chroma of the averaged colour.
    {
        const uint8_t rgb[6] = {255, 0, 0, 0, 0, 255}; // red | blue -> average (128, 0, 128)
        uint8_t yuyv[4];
        rgb24_to_yuyv(rgb, 2, 1, yuyv);
        CHECK(std::abs(static_cast<int>(yuyv[0]) - 81) <= 1);
        CHECK(std::abs(static_cast<int>(yuyv[2]) - 41) <= 1);
        const uint8_t avg[6] = {128, 0, 128, 128, 0, 128};
        uint8_t ref[4];
        rgb24_to_yuyv(avg, 2, 1, ref);
        CHECK(yuyv[1] == ref[1] && yuyv[3] == ref[3]);
        // black | white -> neutral chroma
        const uint8_t bw[6] = {0, 0, 0, 255, 255, 255};
        rgb24_to_yuyv(bw, 2, 1, yuyv);
        CHECK(yuyv[0] == 16 && yuyv[2] == 235 && yuyv[1] == 128 && yuyv[3] == 128);
    }

    // Even width, multiple rows: packed rows of width*2 bytes, nothing written past the end.
    {
        const int w = 4, h = 3;
        std::vector<uint8_t> rgb(static_cast<size_t>(w) * h * 3);
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const uint8_t v = static_cast<uint8_t>(y * 100 + 20); // per-row grey
                uint8_t* p = &rgb[(static_cast<size_t>(y) * w + x) * 3];
                p[0] = p[1] = p[2] = v;
            }
        }
        std::vector<uint8_t> yuyv(static_cast<size_t>(w) * 2 * h + 8, 0xEE);
        rgb24_to_yuyv(rgb.data(), w, h, yuyv.data());
        for (int y = 0; y < h; ++y) {
            const uint8_t ref_rgb[6] = {rgb[static_cast<size_t>(y) * w * 3], rgb[static_cast<size_t>(y) * w * 3],
                                        rgb[static_cast<size_t>(y) * w * 3], rgb[static_cast<size_t>(y) * w * 3],
                                        rgb[static_cast<size_t>(y) * w * 3], rgb[static_cast<size_t>(y) * w * 3]};
            uint8_t ref[4];
            rgb24_to_yuyv(ref_rgb, 2, 1, ref);
            for (int pair = 0; pair < w / 2; ++pair) {
                const uint8_t* m = &yuyv[static_cast<size_t>(y) * w * 2 + static_cast<size_t>(pair) * 4];
                CHECK(m[0] == ref[0] && m[1] == 128 && m[2] == ref[0] && m[3] == 128);
            }
        }
        for (size_t i = static_cast<size_t>(w) * 2 * h; i < yuyv.size(); ++i) {
            CHECK(yuyv[i] == 0xEE);
        }
    }

    // Odd width: rows are ((w + 1) / 2) * 4 bytes, trailing pixel replicated into the last macropixel.
    {
        const int w = 3, h = 2;
        const uint8_t rgb[w * h * 3] = {
            255, 0, 0,   255, 0, 0,   0, 0, 255,
            0, 255, 0,   0, 255, 0,   255, 255, 255,
        };
        std::vector<uint8_t> yuyv(8 * h + 4, 0xEE);
        rgb24_to_yuyv(rgb, w, h, yuyv.data());
        // Row 0: [red red] [blue blue*]
        CHECK(std::abs(static_cast<int>(yuyv[0]) - 81) <= 1 && yuyv[2] == yuyv[0]);
        CHECK(std::abs(static_cast<int>(yuyv[1]) - 90) <= 1 && std::abs(static_cast<int>(yuyv[3]) - 240) <= 1);
        CHECK(std::abs(static_cast<int>(yuyv[4]) - 41) <= 1 && yuyv[6] == yuyv[4]);
        CHECK(std::abs(static_cast<int>(yuyv[5]) - 240) <= 1 && std::abs(static_cast<int>(yuyv[7]) - 110) <= 1);
        // Row 1: [green green] [white white*]
        CHECK(std::abs(static_cast<int>(yuyv[8]) - 145) <= 1 && yuyv[10] == yuyv[8]);
        CHECK(yuyv[12] == 235 && yuyv[14] == 235 && yuyv[13] == 128 && yuyv[15] == 128);
        for (size_t i = 16; i < yuyv.size(); ++i) {
            CHECK(yuyv[i] == 0xEE);
        }
        // Width 1: a single replicated macropixel.
        const uint8_t one[3] = {0, 0, 0};
        uint8_t one_out[5] = {9, 9, 9, 9, 0xEE};
        rgb24_to_yuyv(one, 1, 1, one_out);
        CHECK(one_out[0] == 16 && one_out[1] == 128 && one_out[2] == 16 && one_out[3] == 128 && one_out[4] == 0xEE);
    }

    // Degenerate arguments are a safe no-op.
    {
        const uint8_t rgb[6] = {1, 2, 3, 4, 5, 6};
        uint8_t yuyv[4] = {0xEE, 0xEE, 0xEE, 0xEE};
        rgb24_to_yuyv(nullptr, 2, 1, yuyv);
        rgb24_to_yuyv(rgb, 0, 1, yuyv);
        rgb24_to_yuyv(rgb, 2, 0, yuyv);
        rgb24_to_yuyv(rgb, -2, 1, yuyv);
        rgb24_to_yuyv(rgb, 2, 1, nullptr);
        CHECK(yuyv[0] == 0xEE && yuyv[1] == 0xEE && yuyv[2] == 0xEE && yuyv[3] == 0xEE);
    }

    // Round trip through the camera's YUYV decoder keeps neutral greys neutral and ordered.
    {
        const int w = 8, h = 1;
        std::vector<uint8_t> rgb(w * 3);
        for (int x = 0; x < w; ++x) {
            rgb[x * 3 + 0] = rgb[x * 3 + 1] = rgb[x * 3 + 2] = static_cast<uint8_t>(x * 36);
        }
        std::vector<uint8_t> yuyv(w * 2);
        rgb24_to_yuyv(rgb.data(), w, h, yuyv.data());
        FrameRGB back;
        CHECK(decode_yuyv_frame(yuyv.data(), yuyv.size(), w, h, static_cast<size_t>(w) * 2, back));
        for (int x = 0; x < w; ++x) {
            CHECK(back.data[x * 3 + 0] == back.data[x * 3 + 1] && back.data[x * 3 + 1] == back.data[x * 3 + 2]);
            if (x > 0) {
                CHECK(back.data[x * 3] > back.data[(x - 1) * 3]);
            }
        }
    }
}

void test_v4l2_output_error_paths() {
    V4L2Output out;
    std::string err;
    CHECK(!out.is_open());
    CHECK(out.width() == 0 && out.height() == 0 && out.path().empty());

    // write/close before open are safe.
    const std::vector<uint8_t> rgb(64 * 48 * 3, 128);
    CHECK(!out.write_rgb(rgb.data(), 64, 48, err));
    CHECK(err == "Virtual camera not open");
    out.close();
    out.close();

    // Parameter validation happens before touching the filesystem.
    err.clear();
    CHECK(!out.open("/dev/null", 0, 480, 30, err));
    CHECK(err.find("Invalid virtual camera frame size") != std::string::npos);
    CHECK(!out.open("/dev/null", 640, -1, 30, err));
    CHECK(!out.open("/dev/null", 8194, 480, 30, err));
    CHECK(!out.open("/dev/null", 640, 8193, 30, err));
    err.clear();
    CHECK(!out.open("/dev/null", 641, 480, 30, err));
    CHECK(err.find("must be even") != std::string::npos);
    err.clear();
    CHECK(!out.open("", 640, 480, 30, err));
    CHECK(!err.empty());

    // Nonexistent path.
    err.clear();
    CHECK(!out.open("/dev/nonexistent_animecam_loopback", 640, 480, 30, err));
    CHECK(err.find("Cannot open /dev/nonexistent_animecam_loopback:") != std::string::npos);
    CHECK(!out.is_open() && out.path().empty());

    // Regular file and directory are rejected before any ioctl (and the file is not modified).
    const auto reg_path = temp_file("not_a_device");
    {
        std::ofstream ofs(reg_path, std::ios::binary);
        ofs << "regular file";
    }
    err.clear();
    CHECK(!out.open(reg_path.string(), 640, 480, 30, err));
    CHECK(err.find("not a character device") != std::string::npos);
    CHECK(std::filesystem::file_size(reg_path) == 12);
    CHECK(!out.is_open());
    err.clear();
    CHECK(!out.open(std::filesystem::temp_directory_path().string(), 640, 480, 30, err));
    CHECK(err.find("Cannot open") != std::string::npos ||
          err.find("not a character device") != std::string::npos);
    // FIFO without a reader must not block open().
    const auto fifo_path = temp_file("fifo");
    if (::mkfifo(fifo_path.c_str(), 0600) == 0) {
        err.clear();
        CHECK(!out.open(fifo_path.string(), 640, 480, 30, err));
        CHECK(!err.empty());
    }

    // /dev/null is a character device but not a V4L2 node.
    err.clear();
    CHECK(!out.open("/dev/null", 640, 480, 30, err));
    CHECK(err.find("VIDIOC_QUERYCAP") != std::string::npos);
    CHECK(!out.is_open());
    CHECK(out.width() == 0 && out.height() == 0 && out.path().empty());
    CHECK(!out.write_rgb(rgb.data(), 64, 48, err));
    CHECK(err == "Virtual camera not open");

    // Real capture-only webcams (if any) are not output devices and must be refused,
    // unless the node is a v4l2loopback device.
    for (const auto& dev : list_video_devices()) {
        if (dev.is_loopback) continue;
        V4L2Output probe;
        std::string perr;
        if (!probe.open(dev.path, 640, 480, 30, perr)) {
            CHECK(!perr.empty());
            CHECK(!probe.is_open());
        }
    }

    std::error_code ec;
    std::filesystem::remove(reg_path, ec);
    std::filesystem::remove(fifo_path, ec);
}

void test_loopback_flag() {
    CHECK(is_v4l2_loopback_driver("v4l2 loopback"));
    CHECK(is_v4l2_loopback_driver("V4L2 Loopback"));
    CHECK(is_v4l2_loopback_driver("v4l2loopback"));
    CHECK(!is_v4l2_loopback_driver("uvcvideo"));
    CHECK(!is_v4l2_loopback_driver(""));
    CHECK(!is_v4l2_loopback_driver("loopback"));
    CHECK(!VideoDeviceInfo{}.is_loopback);
    for (const auto& dev : list_video_devices()) {
        CHECK(dev.is_loopback == is_v4l2_loopback_driver(dev.driver));
    }
}

// Optional end-to-end check against a real v4l2loopback node:
//   ANIMECAM_TEST_LOOPBACK=/dev/videoN ./capture_test
void test_v4l2_output_real_device() {
    const char* dev = std::getenv("ANIMECAM_TEST_LOOPBACK");
    if (!dev || !*dev) {
        return;
    }
    V4L2Output out;
    std::string err;
    if (!out.open(dev, 640, 480, 30, err)) {
        std::cerr << "FAIL: cannot open loopback " << dev << ": " << err << "\n";
        std::exit(1);
    }
    CHECK(out.is_open() && out.width() == 640 && out.height() == 480 && out.path() == dev);
    std::vector<uint8_t> rgb(640 * 480 * 3);
    for (int f = 0; f < 5; ++f) {
        std::fill(rgb.begin(), rgb.end(), static_cast<uint8_t>(40 * f));
        if (!out.write_rgb(rgb.data(), 640, 480, err)) {
            std::cerr << "FAIL: loopback write: " << err << "\n";
            std::exit(1);
        }
    }
    err.clear();
    CHECK(!out.write_rgb(rgb.data(), 320, 240, err));
    CHECK(err.find("size mismatch") != std::string::npos);
    CHECK(!out.write_rgb(nullptr, 640, 480, err));
    out.close();
    CHECK(!out.is_open() && out.width() == 0 && out.path().empty());
    std::cout << "v4l2loopback write to " << dev << " OK\n";
}

} // namespace

int main() {
    test_jpeg_encoder_and_camera_decode();
    test_jpeg_encoder_edges();
    test_capture_health_state_machine();
    test_jpeg_subsampling_modes();
    test_jpeg_file_round_trip();
    test_rgb24_to_yuyv();
    test_v4l2_output_error_paths();
    test_loopback_flag();
    test_v4l2_output_real_device();

    std::cout << "All capture (V4L2 camera/output, TurboJPEG, CaptureHealth) tests passed!\n";
    return 0;
}
