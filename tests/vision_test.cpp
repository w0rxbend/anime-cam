#include "test_macros.hpp"
#include "capture/jpeg_file.hpp"
#include "vision/face_detector.hpp"
#include "vision/gpu_info.hpp"
#include "vision/ncnn_loader.hpp"
#include "vision/stylizer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {

bool read_file_bytes(const std::filesystem::path& path, std::vector<unsigned char>& out) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) return false;
    const auto sz = ifs.tellg();
    if (sz <= 0) return false;
    out.resize(static_cast<size_t>(sz));
    ifs.seekg(0, std::ios::beg);
    return static_cast<bool>(ifs.read(reinterpret_cast<char*>(out.data()), sz));
}

bool read_file_text(const std::filesystem::path& path, std::string& out) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) return false;
    out.assign((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    return !out.empty();
}

// Bilinear crop + resize of an RGB24 region (test-only helper, clamps at the frame edge).
std::vector<uint8_t> crop_resize_rgb(const std::vector<uint8_t>& src, int sw, int sh,
                                     float x0, float y0, float side, int dst) {
    std::vector<uint8_t> out(static_cast<size_t>(dst) * dst * 3);
    for (int y = 0; y < dst; ++y) {
        const float fy = std::clamp(y0 + (static_cast<float>(y) + 0.5f) * side / dst - 0.5f, 0.0f, sh - 1.0f);
        const int iy = std::min(static_cast<int>(fy), sh - 2);
        const float wy = fy - static_cast<float>(iy);
        for (int x = 0; x < dst; ++x) {
            const float fx = std::clamp(x0 + (static_cast<float>(x) + 0.5f) * side / dst - 0.5f, 0.0f, sw - 1.0f);
            const int ix = std::min(static_cast<int>(fx), sw - 2);
            const float wx = fx - static_cast<float>(ix);
            for (int c = 0; c < 3; ++c) {
                const auto px = [&](int xx, int yy) {
                    return static_cast<float>(src[(static_cast<size_t>(yy) * sw + xx) * 3 + c]);
                };
                const float v = (px(ix, iy) * (1 - wx) + px(ix + 1, iy) * wx) * (1 - wy) +
                                (px(ix, iy + 1) * (1 - wx) + px(ix + 1, iy + 1) * wx) * wy;
                out[(static_cast<size_t>(y) * dst + x) * 3 + c] = static_cast<uint8_t>(v + 0.5f);
            }
        }
    }
    return out;
}

struct ImageStats {
    double mean[3] = {0, 0, 0};
    int min = 255;
    int max = 0;
};

ImageStats image_stats(const std::vector<uint8_t>& rgb) {
    ImageStats s;
    const size_t n = rgb.size() / 3;
    for (size_t i = 0; i < n; ++i) {
        for (int c = 0; c < 3; ++c) {
            const int v = rgb[i * 3 + c];
            s.mean[c] += v;
            s.min = std::min(s.min, v);
            s.max = std::max(s.max, v);
        }
    }
    for (double& m : s.mean) m /= static_cast<double>(std::max<size_t>(n, 1));
    return s;
}

double mean_abs_diff(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    if (a.size() != b.size() || a.empty()) return 1e9;
    double sum = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        sum += std::abs(static_cast<int>(a[i]) - static_cast<int>(b[i]));
    }
    return sum / static_cast<double>(a.size());
}

int max_abs_diff(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    int m = 0;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
        m = std::max(m, std::abs(static_cast<int>(a[i]) - static_cast<int>(b[i])));
    }
    return m;
}

} // namespace

int main() {
    using namespace acam;

#if defined(__SANITIZE_ADDRESS__)
    constexpr bool kAllowVulkan = false; // Avoid third-party Vulkan ICD dlopen leak noise under LSan
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
    constexpr bool kAllowVulkan = false;
#else
    constexpr bool kAllowVulkan = true;
#endif
#else
    constexpr bool kAllowVulkan = true;
#endif

    // 1. Loader helpers: thread clamping, backend resolution, dims validation, probe/fallback
    //    plumbing, tensor helpers, padding helper and bounded embedded validation
    {
        CHECK(clamp_ncnn_threads(std::numeric_limits<int>::min()) == 1);
        CHECK(clamp_ncnn_threads(-100) == 1);
        CHECK(clamp_ncnn_threads(-1) == 1);
        CHECK(clamp_ncnn_threads(0) == 1);
        CHECK(clamp_ncnn_threads(1) == 1);
        CHECK(clamp_ncnn_threads(8) == 8);
        CHECK(clamp_ncnn_threads(64) == 64);
        CHECK(clamp_ncnn_threads(65) == 64);
        CHECK(clamp_ncnn_threads(10000) == 64);
        CHECK(clamp_ncnn_threads(std::numeric_limits<int>::max()) == 64);

        const auto cfg_lo = resolve_ncnn_backend(false, -16);
        CHECK(!cfg_lo.use_vulkan && cfg_lo.cpu_threads == 1 && cfg_lo.gpu_index == -1 && cfg_lo.use_fp16);
        const auto cfg_hi = resolve_ncnn_backend(false, 99999);
        CHECK(!cfg_hi.use_vulkan && cfg_hi.cpu_threads == 64);
        // An explicit GPU index never forces Vulkan on when it was not requested; fp16 passes through.
        const auto cfg_cpu_gpu = resolve_ncnn_backend(false, 4, 0, false);
        CHECK(!cfg_cpu_gpu.use_vulkan && cfg_cpu_gpu.gpu_index == -1 && !cfg_cpu_gpu.use_fp16);

        // apply_ncnn_options maps the per-net fp16 switch and never enables fp16 arithmetic
        {
            ncnn::Net opt_net;
            NcnnBackendConfig bc;
            bc.cpu_threads = 3;
            bc.use_fp16 = false;
            apply_ncnn_options(opt_net, bc);
            CHECK(!opt_net.opt.use_vulkan_compute);
            CHECK(!opt_net.opt.use_fp16_packed && !opt_net.opt.use_fp16_storage);
            CHECK(!opt_net.opt.use_fp16_arithmetic && opt_net.opt.num_threads == 3);
            CHECK(!ncnn_net_uses_fp16(opt_net));
            bc.use_fp16 = true;
            apply_ncnn_options(opt_net, bc);
            CHECK(opt_net.opt.use_fp16_packed && opt_net.opt.use_fp16_storage);
            CHECK(!opt_net.opt.use_fp16_arithmetic);
            CHECK(format_ncnn_backend_label("m", opt_net) == "m (ncnn CPU 3T)");
        }

        // is_valid_rgb24_dims boundary & 2D int32 multiplication overflow checks
        constexpr int kMaxRgbDim = std::numeric_limits<int>::max() / 3;
        CHECK(!is_valid_rgb24_dims(0, 64));
        CHECK(!is_valid_rgb24_dims(64, 0));
        CHECK(!is_valid_rgb24_dims(-1, 64));
        CHECK(!is_valid_rgb24_dims(64, -1));
        CHECK(!is_valid_rgb24_dims(std::numeric_limits<int>::min(), 1));
        CHECK(!is_valid_rgb24_dims(std::numeric_limits<int>::max(), 1));
        CHECK(is_valid_rgb24_dims(1, 1));
        CHECK(is_valid_rgb24_dims(kMaxRgbDim, 1));
        CHECK(!is_valid_rgb24_dims(kMaxRgbDim + 1, 1));
        CHECK(is_valid_rgb24_dims(1, kMaxRgbDim));
        CHECK(!is_valid_rgb24_dims(1, kMaxRgbDim + 1));
        // 26754^2 * 3 = 2,147,329,548 <= INT_MAX; 26755^2 * 3 = 2,147,490,075 > INT_MAX
        CHECK(is_valid_rgb24_dims(26754, 26754));
        CHECK(!is_valid_rgb24_dims(26755, 26755));
        CHECK(!is_valid_rgb24_dims(30000, 30000));

        // 1px padded ROI INT_MAX overflow rejection in ncnn_from_pixels_roi_resize_c3
        {
            const uint8_t dummy_rgb[3] = {10, 20, 30};
            CHECK(ncnn_from_pixels_roi_resize_c3(
                      dummy_rgb, ncnn::Mat::PIXEL_RGB, kMaxRgbDim, 1,
                      0, 0, kMaxRgbDim, 1, 2, 2).empty());
            CHECK(ncnn_from_pixels_roi_resize_c3(
                      dummy_rgb, ncnn::Mat::PIXEL_RGB, 1, kMaxRgbDim,
                      0, 0, 1, kMaxRgbDim, 2, 2).empty());
            const ncnn::Mat ok_1px = ncnn_from_pixels_roi_resize_c3(
                dummy_rgb, ncnn::Mat::PIXEL_RGB, 1, 1, 0, 0, 1, 1, 4, 4);
            CHECK(!ok_1px.empty() && ok_1px.w == 4 && ok_1px.h == 4 && ok_1px.c == 3);
        }

        // load_ncnn_net_with_probe helpers (single-net and multi-net overloads)
        {
            CHECK(kVulkanWarmupPasses == 3);
            ncnn::Net test_net;
            std::string perr;
            int load_calls = 0;
            int probe_calls = 0;
            CHECK(!load_ncnn_net_with_probe(
                test_net, {"Test component", "dummy_model", false, 2},
                [&](std::string&) {
                    ++load_calls;
                    return true;
                },
                [&]() {
                    ++probe_calls;
                    return false;
                },
                perr));
            CHECK(load_calls == 1 && probe_calls == 1);
            CHECK(perr == "Test component inference probe failed for dummy_model");

            perr.clear();
            CHECK(load_ncnn_net_with_probe(
                test_net, {"Test component", "dummy_model", false, 2},
                [&](std::string&) { return true; },
                [&]() { return true; },
                perr));
            CHECK(perr.empty());

            // Extended config (explicit GPU index + fp32) reaches the net options on the CPU path
            perr.clear();
            CHECK(load_ncnn_net_with_probe(
                test_net, {"Test component", "dummy_model", false, 5, 7, false},
                [&](std::string&) { return true; },
                [&]() { return true; },
                perr));
            CHECK(!test_net.opt.use_vulkan_compute && test_net.opt.num_threads == 5);
            CHECK(!test_net.opt.use_fp16_storage && !test_net.opt.use_fp16_packed);

            // Multi-net overload: empty/null rejection, success, and Vulkan parity mismatch rejection
            ncnn::Net net_a;
            ncnn::Net net_b;
            CHECK(!load_ncnn_net_with_probe(
                std::initializer_list<ncnn::Net*>{},
                {"Multi component", {}, false, 2},
                [&](std::string&) { return true; },
                [&]() { return true; },
                perr));
            CHECK(!load_ncnn_net_with_probe(
                {&net_a, nullptr},
                {"Multi component", {}, false, 2},
                [&](std::string&) { return true; },
                [&]() { return true; },
                perr));
            perr.clear();
            CHECK(!load_ncnn_net_with_probe(
                {&net_a, &net_b},
                {"Multi component", {}, false, 2},
                [&](std::string&) {
                    net_b.opt.use_vulkan_compute = !net_a.opt.use_vulkan_compute;
                    return true;
                },
                [&]() { return true; },
                perr));
            CHECK(perr.find("Vulkan backend mismatch") != std::string::npos);

            perr.clear();
            CHECK(load_ncnn_net_with_probe(
                {&net_a, &net_b},
                {"Multi component", {}, false, 2},
                [&](std::string&) { return true; },
                [&]() { return true; },
                perr));
            CHECK(perr.empty());
        }

        // Tensor validation & logical element count helper (vs alignment-padded Mat::total())
        ncnn::Mat empty_m;
        CHECK(!is_unpacked_fp32_mat(empty_m));
        CHECK(ncnn_flat_fp32_elements(empty_m) == 0);
        CHECK(!is_fp32_mat_finite(empty_m));

        ncnn::Mat vec8(8);
        CHECK(is_unpacked_fp32_mat(vec8));
        CHECK(ncnn_flat_fp32_elements(vec8) == 8);
        // Simulate alignment-padded cstep larger than w * h: helper must still report 8, not 16.
        vec8.cstep = 16;
        CHECK(vec8.total() == 16);
        CHECK(ncnn_flat_fp32_elements(vec8) == 8);

        ncnn::Mat mat2d(18, 2016);
        CHECK(ncnn_flat_fp32_elements(mat2d) == 18u * 2016u);

        ncnn::Mat mat3d(8, 8, 3);
        CHECK(is_unpacked_fp32_mat(mat3d));
        CHECK(ncnn_flat_fp32_elements(mat3d) == 0); // c != 1
        mat3d.fill(1.5f);
        CHECK(is_fp32_mat_finite(mat3d));
        mat3d.channel(2)[63] = std::numeric_limits<float>::quiet_NaN();
        CHECK(!is_fp32_mat_finite(mat3d));
        mat3d.channel(2)[63] = std::numeric_limits<float>::infinity();
        CHECK(!is_fp32_mat_finite(mat3d));

        ncnn::Mat mat4d(4, 4, 2, 1);
        CHECK(is_unpacked_fp32_mat(mat4d));
        CHECK(ncnn_flat_fp32_elements(mat4d) == 0); // d != 1

        ncnn::Mat packed(8, static_cast<size_t>(4), 4);
        CHECK(!is_unpacked_fp32_mat(packed));
        CHECK(ncnn_flat_fp32_elements(packed) == 0);

        ncnn::Mat fp16(8, static_cast<size_t>(2), 1);
        CHECK(!is_unpacked_fp32_mat(fp16));
        CHECK(ncnn_flat_fp32_elements(fp16) == 0);

        // ncnn_pad_constant skips copy_make_border when all borders are 0
        ncnn::Net dummy_net;
        dummy_net.opt.num_threads = 2;
        ncnn::Mat src_img(4, 4, 3);
        src_img.fill(1.0f);
        ncnn::Mat unpadded = ncnn_pad_constant(src_img, 0, 0, 0, 0, 0.0f, dummy_net);
        CHECK(unpadded.data == src_img.data);
        ncnn::Mat padded = ncnn_pad_constant(src_img, 1, 1, 2, 2, 7.0f, dummy_net);
        CHECK(padded.w == 8 && padded.h == 6 && padded.c == 3);
        CHECK(padded.channel(0)[0] == 7.0f);

        // Bounded EmbeddedModelData validation without NUL terminator (no strnlen)
        alignas(16) unsigned char aligned_bin[32] = {};
        const std::vector<unsigned char> non_nul_param = {'7', '7', '6', '7', '5', '1', '7', '\n', '0', ' ', '0', '\n'};
        std::string verr;
        EmbeddedModelData em{"test", non_nul_param.data(), non_nul_param.size(), aligned_bin, sizeof(aligned_bin)};
        CHECK(validate_ncnn_embedded_model(em, "test", verr));
        CHECK(!validate_ncnn_embedded_model(EmbeddedModelData{"test", nullptr, 12, aligned_bin, 32}, "test", verr));
        CHECK(!validate_ncnn_embedded_model(EmbeddedModelData{"test", non_nul_param.data(), 0, aligned_bin, 32}, "test", verr));
        CHECK(!validate_ncnn_embedded_model(EmbeddedModelData{"test", non_nul_param.data(), kMaxNcnnParamMemBytes, aligned_bin, 32}, "test", verr));
        CHECK(!validate_ncnn_embedded_model(EmbeddedModelData{"test", non_nul_param.data(), 12, nullptr, 32}, "test", verr));
        CHECK(!validate_ncnn_embedded_model(EmbeddedModelData{"test", non_nul_param.data(), 12, aligned_bin, 0}, "test", verr));
        CHECK(!validate_ncnn_embedded_model(EmbeddedModelData{"test", non_nul_param.data(), 12, aligned_bin + 1, 31}, "test", verr));
    }

    // 2. Types and GPU info helpers
    {
        FaceModelKind kind = FaceModelKind::Scrfd10gKps;
        CHECK(parse_face_model_kind("scrfd_2.5g_kps", kind) && kind == FaceModelKind::Scrfd2_5gKps);
        CHECK(parse_face_model_kind("scrfd_10g_kps", kind) && kind == FaceModelKind::Scrfd10gKps);
        CHECK(!parse_face_model_kind("retinaface", kind) && kind == FaceModelKind::Scrfd10gKps);
        CHECK(std::string(face_model_name(FaceModelKind::Scrfd2_5gKps)) == "scrfd_2.5g_kps");
        CHECK(std::string(face_model_name(FaceModelKind::Scrfd10gKps)) == "scrfd_10g_kps");

        FaceBox box;
        box.x1 = 10; box.y1 = 20; box.x2 = 30; box.y2 = 60;
        CHECK(box.width() == 20.0f && box.height() == 40.0f && box.area() == 800.0f);
        box.x2 = 5;
        CHECK(box.area() == 0.0f);

        const InferenceOptions defaults;
        CHECK(defaults.use_vulkan && defaults.gpu_index == -1 && defaults.fp16 && defaults.cpu_threads == 4);

        // Negative indices never touch the Vulkan loader
        CHECK(!vulkan_device_usable(-1));
        CHECK(vulkan_device_name(-1).empty());
        if (kAllowVulkan) {
            const int n = vulkan_device_count();
            CHECK(!vulkan_device_usable(1 << 20));
            CHECK(n >= 0);
            CHECK(vulkan_default_device() < n);
            CHECK(!vulkan_device_usable(n));
            CHECK(vulkan_device_name(n).empty());
        }

        CHECK(Stylizer::align_size(288) == 288);
        CHECK(Stylizer::align_size(289) == 288);
        CHECK(Stylizer::align_size(290) == 292);
        CHECK(Stylizer::align_size(0) == Stylizer::kMinSide);
        CHECK(Stylizer::align_size(-5) == Stylizer::kMinSide);
        CHECK(Stylizer::align_size(1 << 30) == Stylizer::kMaxSide);
        CHECK(Stylizer::align_size(100, 16) == 96);
        CHECK(Stylizer::align_size(360, 16) == 368);
        CHECK(Stylizer::align_size(33, 0) == 33); // invalid multiple treated as 1

        constexpr StylizerSpec dct = StylizerSpec::dctnet();
        CHECK(dct.color == StylizerSpec::Color::BGR && dct.range == StylizerSpec::Range::Raw255);
        CHECK(dct.size_multiple == 4);
        CHECK(std::string(dct.input_blob) == "in0" && std::string(dct.output_blob) == "out0");
        constexpr StylizerSpec paint = StylizerSpec::face_paint();
        CHECK(paint.color == StylizerSpec::Color::RGB && paint.range == StylizerSpec::Range::SignedUnit);
        CHECK(std::string(paint.input_blob) == "in0" && std::string(paint.output_blob) == "out0");
    }

    // 3. Unloaded objects and malformed in-memory buffers fail cleanly
    {
        std::vector<uint8_t> rgb(64 * 64 * 3, 128);
        std::string err;

        FaceDetector fd;
        CHECK(!fd.is_loaded() && !fd.uses_vulkan());
        CHECK(fd.detect_rgb(rgb.data(), 64, 64).empty());
        CHECK(fd.detect_rgb(nullptr, 64, 64).empty());
        CHECK(fd.detect_rgb(rgb.data(), 0, 64).empty());
        CHECK(fd.detect_rgb(rgb.data(), 64, 0).empty());
        CHECK(fd.detect_rgb(rgb.data(), -32, -32).empty());

        alignas(16) unsigned char bin_buf[64] = {};
        const char* minimal_param = "7767517\n0 0\n";
        const char* bogus_param = "not a valid ncnn param file";
        const char* truncated_param = "7767517\n1 1\nConvolution conv0 1 1 in0 out0 0=8 1=3\n";
        const FaceModelKind k = FaceModelKind::Scrfd2_5gKps;
        CHECK(!fd.load_from_memory(k, nullptr, bin_buf, sizeof(bin_buf), false, 2, err));
        CHECK(!err.empty());
        CHECK(!fd.load_from_memory(k, minimal_param, nullptr, sizeof(bin_buf), false, 2, err));
        CHECK(!fd.load_from_memory(k, minimal_param, bin_buf, 0, false, 2, err));
        CHECK(!fd.load_from_memory(k, "", bin_buf, sizeof(bin_buf), false, 2, err));
        for (size_t off : {1u, 2u, 3u}) {
            CHECK(!fd.load_from_memory(k, minimal_param, bin_buf + off, sizeof(bin_buf) - off, false, 2, err));
        }
        CHECK(!fd.load_from_memory(k, bogus_param, bin_buf, sizeof(bin_buf), false, 2, err));
        CHECK(!fd.load_from_memory(k, truncated_param, bin_buf, 8, false, 2, err));
        // Empty graph fails cleanly and clears model_name_
        CHECK(!fd.load_from_memory(k, minimal_param, bin_buf, sizeof(bin_buf), false, 2, err));
        CHECK(!fd.is_loaded() && fd.backend_label().empty() && fd.model_name().empty());
        CHECK(!fd.load(k, "/nonexistent/x.param", "/nonexistent/x.bin", InferenceOptions{false, -1, true, 2}, err));
        CHECK(err.find("/nonexistent/x.param") != std::string::npos);

        Stylizer st;
        std::vector<uint8_t> out;
        CHECK(!st.is_loaded() && !st.uses_vulkan() && !st.uses_fp16());
        CHECK(!st.stylize(rgb.data(), 64, 64, out, err));
        CHECK(err == "Stylizer is not loaded" && out.empty());
        CHECK(!st.warmup(64, 64, err));

        const InferenceOptions cpu{false, -1, true, 2};
        const std::string minimal_str = minimal_param;
        const std::string bogus_str = bogus_param;
        const auto as_model = [&](const std::string& p, const unsigned char* bin, size_t bin_size) {
            return EmbeddedModelData{"mem_model", reinterpret_cast<const unsigned char*>(p.data()), p.size(),
                                     bin, bin_size};
        };
        CHECK(!st.load_from_memory(EmbeddedModelData{}, StylizerSpec::dctnet(), cpu, err));
        CHECK(!st.load_from_memory(as_model(minimal_str, nullptr, 64), StylizerSpec::dctnet(), cpu, err));
        CHECK(!st.load_from_memory(as_model(minimal_str, bin_buf, 0), StylizerSpec::dctnet(), cpu, err));
        CHECK(!st.load_from_memory(as_model(minimal_str, bin_buf + 1, 63), StylizerSpec::dctnet(), cpu, err));
        CHECK(!st.load_from_memory(as_model(bogus_str, bin_buf, 64), StylizerSpec::dctnet(), cpu, err));
        // Empty graph is rejected (by ncnn's parser or by the probe)
        CHECK(!st.load_from_memory(as_model(minimal_str, bin_buf, 64), StylizerSpec::dctnet(), cpu, err));
        CHECK(!err.empty());
        CHECK(!st.is_loaded() && st.backend_label().empty() && st.model_name().empty());

        StylizerSpec bad = StylizerSpec::dctnet();
        bad.input_blob = nullptr;
        CHECK(!st.load_from_memory(as_model(minimal_str, bin_buf, 64), bad, cpu, err));
        bad = StylizerSpec::dctnet();
        bad.output_blob = "";
        CHECK(!st.load_from_memory(as_model(minimal_str, bin_buf, 64), bad, cpu, err));
        bad = StylizerSpec::dctnet();
        bad.size_multiple = 0;
        CHECK(!st.load_from_memory(as_model(minimal_str, bin_buf, 64), bad, cpu, err));
        CHECK(!st.load("/nonexistent/s.ncnn.param", "/nonexistent/s.ncnn.bin", StylizerSpec::dctnet(), cpu, err));
        CHECK(err.find("/nonexistent/s.ncnn.param") != std::string::npos);
        CHECK(!st.is_loaded());
    }

    const std::filesystem::path models_dir = ANIMECAM_MODELS_DIR;
    std::string err;

    // 4. FaceDetector on the bundled test photo (CPU): exactly one face with sane landmarks
    FrameRGB photo;
    bool have_photo = false;
    FaceBox photo_face;
    const auto scrfd_param = models_dir / "scrfd_2.5g_kps.ncnn.param";
    const auto scrfd_bin = models_dir / "scrfd_2.5g_kps.ncnn.bin";
    if (std::filesystem::exists(scrfd_param) && std::filesystem::exists(scrfd_bin) &&
        std::filesystem::exists(models_dir / "test.jpg")) {
        CHECK(load_jpeg_file((models_dir / "test.jpg").string(), photo, err));
        CHECK(photo.width > 64 && photo.height > 64);
        CHECK(photo.data.size() == static_cast<size_t>(photo.width) * photo.height * 3);
        have_photo = true;

        FaceDetector fd;
        CHECK(fd.load(FaceModelKind::Scrfd2_5gKps, scrfd_param.string(), scrfd_bin.string(),
                      InferenceOptions{false, -1, true, 2}, err));
        CHECK(fd.is_loaded() && !fd.uses_vulkan());
        CHECK(fd.model_name() == "scrfd_2.5g_kps" && fd.target_size() == 320);
        CHECK(fd.backend_label() == "scrfd_2.5g_kps (ncnn CPU 2T)");

        // Invalid inputs on a loaded detector
        std::vector<uint8_t> rgb64(64 * 64 * 3, 120);
        const float nan = std::numeric_limits<float>::quiet_NaN();
        CHECK(fd.detect_rgb(nullptr, 64, 64).empty());
        CHECK(fd.detect_rgb(rgb64.data(), 0, 64).empty());
        CHECK(fd.detect_rgb(rgb64.data(), 64, -1).empty());
        CHECK(fd.detect_rgb(rgb64.data(), 30000, 30000).empty());
        CHECK(fd.detect_rgb(rgb64.data(), 64, 64, nan, 0.4f).empty());
        CHECK(fd.detect_rgb(rgb64.data(), 64, 64, 0.5f, nan).empty());
        CHECK(fd.detect_rgb(rgb64.data(), 64, 64, 1.01f, 0.4f).empty());
        CHECK(fd.detect_rgb(rgb64.data(), 8, 64, 0.0f, 0.4f).empty());
        CHECK(fd.detect_rgb(rgb64.data(), 64, 8, 0.0f, 0.4f).empty());
        (void)fd.detect_rgb(rgb64.data(), 9, 9, 0.0f, 0.4f);
        CHECK(fd.detect_rgb(rgb64.data(), 64, 64).empty()); // flat grey: no face

        const auto faces = fd.detect_rgb(photo.data.data(), photo.width, photo.height);
        CHECK(faces.size() == 1);
        const FaceBox& f = faces[0];
        const float fw = static_cast<float>(photo.width);
        const float fh = static_cast<float>(photo.height);
        CHECK(f.score > 0.6f && f.score <= 1.0f);
        CHECK(f.x1 >= 0.0f && f.y1 >= 0.0f && f.x2 <= fw - 1.0f && f.y2 <= fh - 1.0f);
        CHECK(f.width() > 0.08f * fw && f.height() > 0.08f * fh);
        CHECK(f.has_landmarks);
        const float margin = 0.15f * std::max(f.width(), f.height());
        for (const auto& lm : f.landmarks) {
            CHECK(lm.x > f.x1 - margin && lm.x < f.x2 + margin);
            CHECK(lm.y > f.y1 - margin && lm.y < f.y2 + margin);
        }
        // 0=left eye, 1=right eye, 2=nose, 3=left mouth, 4=right mouth (image left/right)
        CHECK(f.landmarks[0].x < f.landmarks[1].x);
        CHECK(f.landmarks[3].x < f.landmarks[4].x);
        CHECK(f.landmarks[0].y < f.landmarks[3].y && f.landmarks[1].y < f.landmarks[4].y);
        CHECK(f.landmarks[2].y > std::min(f.landmarks[0].y, f.landmarks[1].y));
        CHECK(f.landmarks[2].y < std::max(f.landmarks[3].y, f.landmarks[4].y));
        CHECK(f.landmarks[1].x - f.landmarks[0].x > 0.2f * f.width());
        photo_face = f;

        // Low threshold returns faces sorted by area, largest first
        const auto many = fd.detect_rgb(photo.data.data(), photo.width, photo.height, 0.05f, 0.4f);
        CHECK(!many.empty());
        for (size_t i = 1; i < many.size(); ++i) {
            CHECK(many[i - 1].area() >= many[i].area());
        }

        // Bounded in-memory load (non-NUL-terminated param copy), other target size, thread clamping
        std::string param_txt;
        std::vector<unsigned char> bin_bytes;
        CHECK(read_file_text(scrfd_param, param_txt));
        CHECK(read_file_bytes(scrfd_bin, bin_bytes));
        const std::vector<unsigned char> non_nul_param(param_txt.begin(), param_txt.end());
        const EmbeddedModelData bounded{"scrfd_2.5g_kps", non_nul_param.data(), non_nul_param.size(),
                                        bin_bytes.data(), bin_bytes.size()};
        FaceDetector fd_mem;
        CHECK(fd_mem.load_from_memory(FaceModelKind::Scrfd2_5gKps, bounded,
                                      InferenceOptions{false, 5, false, 4096}, err, 650));
        CHECK(fd_mem.is_loaded() && fd_mem.target_size() == 640);
        CHECK(fd_mem.backend_label().find("ncnn CPU 64T") != std::string::npos);
        CHECK(fd_mem.load_from_memory(FaceModelKind::Scrfd2_5gKps, param_txt.c_str(),
                                      bin_bytes.data(), bin_bytes.size(), false, -8, err, 1));
        CHECK(fd_mem.target_size() == 160);
        CHECK(fd_mem.backend_label().find("ncnn CPU 1T") != std::string::npos);
        const auto faces_mem = fd_mem.detect_rgb(photo.data.data(), photo.width, photo.height);
        CHECK(faces_mem.size() == 1);
        CHECK(std::abs(faces_mem[0].x1 - f.x1) < 0.25f * f.width());
        CHECK(std::abs(faces_mem[0].landmarks[2].x - f.landmarks[2].x) < 0.15f * f.width());

        // Truncated weights are rejected and leave the detector unloaded
        alignas(16) unsigned char trunc_bin[16] = {};
        CHECK(!fd_mem.load_from_memory(FaceModelKind::Scrfd2_5gKps, param_txt.c_str(),
                                       trunc_bin, sizeof(trunc_bin), false, 2, err));
        CHECK(!fd_mem.is_loaded() && fd_mem.backend_label().empty() && fd_mem.model_name().empty());

        if (kAllowVulkan && vulkan_device_usable(vulkan_default_device())) {
            FaceDetector fd_gpu;
            CHECK(fd_gpu.load(FaceModelKind::Scrfd2_5gKps, scrfd_param.string(), scrfd_bin.string(),
                              InferenceOptions{}, err));
            if (fd_gpu.uses_vulkan()) {
                const auto gpu_faces = fd_gpu.detect_rgb(photo.data.data(), photo.width, photo.height);
                CHECK(gpu_faces.size() == 1);
                CHECK(std::abs(gpu_faces[0].x1 - f.x1) < 3.0f && std::abs(gpu_faces[0].y2 - f.y2) < 3.0f);
                for (int i = 0; i < 5; ++i) {
                    CHECK(std::abs(gpu_faces[0].landmarks[i].x - f.landmarks[i].x) < 3.0f);
                    CHECK(std::abs(gpu_faces[0].landmarks[i].y - f.landmarks[i].y) < 3.0f);
                }
            }
        }
        std::cout << "face detector: 1 face, score " << f.score << ", box " << f.width() << "x" << f.height()
                  << " in " << photo.width << "x" << photo.height << "\n";
    } else {
        std::cout << "SKIP face detector sections: scrfd_2.5g_kps model or test.jpg not found in "
                  << models_dir.string() << "\n";
    }

    // 5. Stylizer on the DCT-Net anime head model with a 288x288 face crop
    const auto dct_param = models_dir / "dctnet_anime_h.ncnn.param";
    const auto dct_bin = models_dir / "dctnet_anime_h.ncnn.bin";
    if (!std::filesystem::exists(dct_param) || !std::filesystem::exists(dct_bin)) {
        std::cout << "SKIP stylizer sections: dctnet_anime_h.ncnn.{param,bin} not found in "
                  << models_dir.string() << "\n";
        std::cout << "vision_test OK\n";
        return 0;
    }

    constexpr int kCrop = 288;
    std::vector<uint8_t> crop;
    if (have_photo) {
        // Square region around the detected face, roughly what the aligned head crop covers.
        const float side = 1.6f * std::max(photo_face.width(), photo_face.height());
        const float cx = 0.5f * (photo_face.x1 + photo_face.x2);
        const float cy = 0.5f * (photo_face.y1 + photo_face.y2);
        crop = crop_resize_rgb(photo.data, photo.width, photo.height, cx - side / 2, cy - side / 2, side, kCrop);
    } else {
        // Synthetic fallback: smooth colour gradient with a darker disc.
        crop.resize(static_cast<size_t>(kCrop) * kCrop * 3);
        for (int y = 0; y < kCrop; ++y) {
            for (int x = 0; x < kCrop; ++x) {
                const bool disc = (x - 144) * (x - 144) + (y - 144) * (y - 144) < 80 * 80;
                uint8_t* p = &crop[(static_cast<size_t>(y) * kCrop + x) * 3];
                p[0] = static_cast<uint8_t>(disc ? 200 : 40 + x / 2);
                p[1] = static_cast<uint8_t>(disc ? 150 : 60 + y / 2);
                p[2] = static_cast<uint8_t>(disc ? 120 : 220 - x / 2);
            }
        }
    }

    const InferenceOptions cpu_opts{false, -1, true, 4};
    Stylizer cpu_st;
    CHECK(cpu_st.load(dct_param.string(), dct_bin.string(), StylizerSpec::dctnet(), cpu_opts, err));
    CHECK(cpu_st.is_loaded() && !cpu_st.uses_vulkan() && !cpu_st.uses_fp16());
    CHECK(cpu_st.model_name() == "dctnet_anime_h" && cpu_st.size_multiple() == 4);
    CHECK(cpu_st.backend_label() == "dctnet_anime_h (ncnn CPU 4T)");

    // Size / argument validation on a loaded stylizer leaves the output untouched
    {
        std::vector<uint8_t> sentinel(5, 7);
        CHECK(!cpu_st.stylize(nullptr, kCrop, kCrop, sentinel, err) && !err.empty());
        CHECK(!cpu_st.stylize(crop.data(), 0, kCrop, sentinel, err));
        CHECK(!cpu_st.stylize(crop.data(), kCrop, -4, sentinel, err));
        CHECK(!cpu_st.stylize(crop.data(), 286, kCrop, sentinel, err)); // not a multiple of 4
        CHECK(err.find("multiple of 4") != std::string::npos);
        CHECK(!cpu_st.stylize(crop.data(), kCrop, 287, sentinel, err));
        CHECK(!cpu_st.stylize(crop.data(), 28, 28, sentinel, err)); // below kMinSide
        CHECK(!cpu_st.stylize(crop.data(), Stylizer::kMaxSide + 4, kCrop, sentinel, err));
        CHECK(!cpu_st.stylize(crop.data(), std::numeric_limits<int>::max(), 4, sentinel, err));
        CHECK(!cpu_st.warmup(286, kCrop, err));
        CHECK(sentinel.size() == 5 && sentinel[0] == 7);
    }

    std::vector<uint8_t> cpu_out;
    CHECK(cpu_st.warmup(kCrop, kCrop, err));
    CHECK(cpu_st.stylize(crop.data(), kCrop, kCrop, cpu_out, err));
    CHECK(err.empty());
    CHECK(cpu_out.size() == crop.size());

    // Structural properties: a real image came back, it is not the input, and the colour shift
    // is that of a stylization (not a channel swap, an inverted range or a black/white frame).
    const ImageStats in_stats = image_stats(crop);
    const ImageStats out_stats = image_stats(cpu_out);
    const double restyle = mean_abs_diff(cpu_out, crop);
    std::cout << "stylizer CPU 288x288: input mean RGB " << in_stats.mean[0] << "/" << in_stats.mean[1] << "/"
              << in_stats.mean[2] << ", output mean RGB " << out_stats.mean[0] << "/" << out_stats.mean[1]
              << "/" << out_stats.mean[2] << ", range " << out_stats.min << ".." << out_stats.max
              << ", mean abs change " << restyle << "\n";
    CHECK(out_stats.max - out_stats.min > 100);
    for (int c = 0; c < 3; ++c) {
        CHECK(out_stats.mean[c] > 20.0 && out_stats.mean[c] < 245.0);
        CHECK(std::abs(out_stats.mean[c] - in_stats.mean[c]) < 100.0);
    }
    CHECK(restyle > 2.0 && restyle < 100.0);
    if (have_photo) {
        // A channel-order bug would swap red and blue: the output must be closer to the input
        // than to the input with R and B exchanged (skin makes R and B clearly different).
        std::vector<uint8_t> swapped = crop;
        for (size_t i = 0; i + 2 < swapped.size(); i += 3) std::swap(swapped[i], swapped[i + 2]);
        CHECK(std::abs(in_stats.mean[0] - in_stats.mean[2]) > 8.0);
        CHECK(restyle < mean_abs_diff(cpu_out, swapped));
    }

    // Deterministic on CPU, and safe to run in place (input buffer == output buffer)
    {
        std::vector<uint8_t> again;
        CHECK(cpu_st.stylize(crop.data(), kCrop, kCrop, again, err));
        CHECK(again == cpu_out);
        std::vector<uint8_t> inplace = crop;
        CHECK(cpu_st.stylize(inplace.data(), kCrop, kCrop, inplace, err));
        CHECK(inplace == cpu_out);
    }

    // Dynamic size: a non-square frame-shaped input on the same instance, then back to 288
    {
        constexpr int kW = 160;
        constexpr int kH = 96;
        const std::vector<uint8_t> small = crop_resize_rgb(crop, kCrop, kCrop, 0.0f, 58.0f, 288.0f, kW);
        std::vector<uint8_t> frame(small.begin(), small.begin() + static_cast<size_t>(kW) * kH * 3);
        std::vector<uint8_t> frame_out;
        CHECK(cpu_st.stylize(frame.data(), kW, kH, frame_out, err));
        CHECK(frame_out.size() == frame.size());
        const ImageStats fs = image_stats(frame_out);
        CHECK(fs.max - fs.min > 60);
        std::vector<uint8_t> again;
        CHECK(cpu_st.stylize(crop.data(), kCrop, kCrop, again, err));
        CHECK(again == cpu_out);
    }

    // In-memory load gives the same pixels as the file load
    {
        std::string param_txt;
        std::vector<unsigned char> bin_bytes;
        CHECK(read_file_text(dct_param, param_txt));
        CHECK(read_file_bytes(dct_bin, bin_bytes));
        const EmbeddedModelData model{"dctnet_anime_h",
                                      reinterpret_cast<const unsigned char*>(param_txt.data()), param_txt.size(),
                                      bin_bytes.data(), bin_bytes.size()};
        Stylizer mem_st;
        CHECK(mem_st.load_from_memory(model, StylizerSpec::dctnet(), cpu_opts, err));
        CHECK(mem_st.model_name() == "dctnet_anime_h");
        std::vector<uint8_t> mem_out;
        CHECK(mem_st.stylize(crop.data(), kCrop, kCrop, mem_out, err));
        CHECK(mem_out == cpu_out);

        // Wrong blob names are caught by the load-time probe
        StylizerSpec wrong = StylizerSpec::dctnet();
        wrong.output_blob = "no_such_blob";
        CHECK(!mem_st.load_from_memory(model, wrong, cpu_opts, err));
        CHECK(!mem_st.is_loaded() && err.find("inference probe failed") != std::string::npos);

        // Truncated weights are rejected
        const EmbeddedModelData truncated{"dctnet_anime_h",
                                          reinterpret_cast<const unsigned char*>(param_txt.data()),
                                          param_txt.size(), bin_bytes.data(), 64};
        CHECK(!mem_st.load_from_memory(truncated, StylizerSpec::dctnet(), cpu_opts, err));
        CHECK(!mem_st.is_loaded() && mem_st.backend_label().empty());
    }

    // The colour-order / range conversions of the spec are really applied: the same graph
    // loaded with an RGB spec sees R and B exchanged, i.e. it equals the BGR result of the
    // channel-swapped image with its channels swapped back.
    {
        StylizerSpec rgb_spec = StylizerSpec::dctnet();
        rgb_spec.color = StylizerSpec::Color::RGB;
        Stylizer rgb_st;
        CHECK(rgb_st.load(dct_param.string(), dct_bin.string(), rgb_spec, cpu_opts, err));
        std::vector<uint8_t> swapped = crop;
        for (size_t i = 0; i + 2 < swapped.size(); i += 3) std::swap(swapped[i], swapped[i + 2]);
        std::vector<uint8_t> rgb_out;
        CHECK(rgb_st.stylize(swapped.data(), kCrop, kCrop, rgb_out, err));
        for (size_t i = 0; i + 2 < rgb_out.size(); i += 3) std::swap(rgb_out[i], rgb_out[i + 2]);
        CHECK(rgb_out == cpu_out);
    }

    // CPU vs Vulkan (fp16 and fp32) when a real GPU is present
    if (!kAllowVulkan) {
        std::cout << "SKIP stylizer Vulkan comparison: disabled under AddressSanitizer\n";
    } else if (!vulkan_device_usable(vulkan_default_device())) {
        std::cout << "SKIP stylizer Vulkan comparison: no usable Vulkan device\n";
    } else {
        for (const bool fp16 : {true, false}) {
            InferenceOptions gpu_opts;
            gpu_opts.fp16 = fp16;
            gpu_opts.gpu_index = vulkan_default_device();
            Stylizer gpu_st;
            CHECK(gpu_st.load(dct_param.string(), dct_bin.string(), StylizerSpec::dctnet(), gpu_opts, err));
            CHECK(gpu_st.is_loaded());
            if (!gpu_st.uses_vulkan()) {
                std::cout << "SKIP stylizer Vulkan comparison: load fell back to "
                          << gpu_st.backend_label() << "\n";
                break;
            }
            CHECK(gpu_st.uses_fp16() == fp16);
            CHECK(gpu_st.backend_label().find("Vulkan GPU") != std::string::npos);
            CHECK(gpu_st.backend_label().find(fp16 ? " fp16" : " fp32") != std::string::npos);
            CHECK(gpu_st.warmup(kCrop, kCrop, err));
            std::vector<uint8_t> gpu_out;
            CHECK(gpu_st.stylize(crop.data(), kCrop, kCrop, gpu_out, err));
            CHECK(gpu_out.size() == cpu_out.size());
            const double mad = mean_abs_diff(gpu_out, cpu_out);
            const int mx = max_abs_diff(gpu_out, cpu_out);
            std::cout << "stylizer " << gpu_st.backend_label() << " vs CPU at 288x288: mean abs diff " << mad
                      << ", max " << mx << "\n";
            CHECK(mad < 2.0);

            const auto t0 = std::chrono::steady_clock::now();
            constexpr int kRuns = 5;
            for (int i = 0; i < kRuns; ++i) {
                CHECK(gpu_st.stylize(crop.data(), kCrop, kCrop, gpu_out, err));
            }
            const double ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - t0).count() / kRuns;
            std::cout << "stylizer " << gpu_st.backend_label() << " 288x288: " << ms << " ms/frame\n";
        }
    }

    std::cout << "vision_test OK\n";
    return 0;
}
