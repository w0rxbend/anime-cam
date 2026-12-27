#include "test_helpers.hpp"
#include "test_macros.hpp"
#include "capture/jpeg_file.hpp"
#include "vision/gpu_info.hpp"
#include "vision/person_segmenter.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

namespace {

using acam::PersonMask;

using test_helpers::read_file_bytes;

// Mask value at a position given as a fraction of the frame.
int at(const PersonMask& m, double fx, double fy) {
    const int x = std::clamp(static_cast<int>(fx * m.width), 0, m.width - 1);
    const int y = std::clamp(static_cast<int>(fy * m.height), 0, m.height - 1);
    return m.data[static_cast<size_t>(y) * static_cast<size_t>(m.width) + static_cast<size_t>(x)];
}

double person_share(const PersonMask& m) {
    double sum = 0.0;
    const size_t n = static_cast<size_t>(m.width) * static_cast<size_t>(m.height);
    for (size_t i = 0; i < n; ++i) sum += m.data[i];
    return sum / (255.0 * static_cast<double>(n));
}

double mean_abs_diff(const PersonMask& a, const PersonMask& b) {
    CHECK(a.width == b.width && a.height == b.height);
    const size_t n = static_cast<size_t>(a.width) * static_cast<size_t>(a.height);
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) sum += std::abs(static_cast<int>(a.data[i]) - static_cast<int>(b.data[i]));
    return sum / static_cast<double>(n);
}

// models/test.jpg: one person right of the centre, in front of a dark hedge. The face is
// around (0.63, 0.5) of the frame, the right shoulder reaches the bottom right corner, and
// the other three corners are background.
void check_test_image_mask(const PersonMask& m, int width, int height) {
    CHECK(m.valid());
    CHECK(m.width == width && m.height == height);
    CHECK(m.data.size() == static_cast<size_t>(width) * static_cast<size_t>(height));
    CHECK(at(m, 0.63, 0.50) >= 240); // face
    CHECK(at(m, 0.60, 0.30) >= 240); // forehead / hair
    CHECK(at(m, 0.62, 0.85) >= 240); // neck
    CHECK(at(m, 0.40, 0.92) >= 240); // shoulder
    CHECK(at(m, 0.02, 0.03) <= 10);  // top left
    CHECK(at(m, 0.98, 0.03) <= 10);  // top right
    CHECK(at(m, 0.02, 0.97) <= 10);  // bottom left
    CHECK(at(m, 0.15, 0.50) <= 10);  // far left of the person
    const double share = person_share(m);
    CHECK(share > 0.30 && share < 0.65);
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

    const std::filesystem::path models_dir = ANIMECAM_MODELS_DIR;
    const std::string param = (models_dir / "pphumanseg.ncnn.param").string();
    const std::string bin = (models_dir / "pphumanseg.ncnn.bin").string();
    const InferenceOptions cpu_opts{false, -1, true, 2};
    std::string err;

    // --- Not loaded, bad loads ---
    {
        PersonSegmenter seg;
        CHECK(!seg.is_loaded() && !seg.uses_vulkan() && !seg.uses_fp16() && !seg.moved_to_cpu());
        CHECK(seg.temporal_smoothing());
        const std::vector<uint8_t> px(16 * 16 * 3, 100);
        PersonMask mask;
        CHECK(!seg.segment(px.data(), 16, 16, mask, err));
        CHECK(err == "Person segmenter is not loaded");

        CHECK(!seg.load((models_dir / "no_such_model.ncnn.param").string(), bin, cpu_opts, err));
        CHECK(!err.empty() && !seg.is_loaded());
        CHECK(!seg.load(param, (models_dir / "no_such_model.ncnn.bin").string(), cpu_opts, err));
        CHECK(!err.empty() && !seg.is_loaded());

        CHECK(!seg.load_from_memory(EmbeddedModelData{}, cpu_opts, err));
        CHECK(!err.empty() && !seg.is_loaded());
        // A graph that is not PP-HumanSeg (no in0 -> out0 with two 192x192 channels) fails the probe.
        static const char bogus_param[] = "7767517\n2 2\nInput in0 0 1 in0\nReLU relu 1 1 in0 out0\n";
        alignas(16) static const unsigned char bogus_bin[16] = {};
        const EmbeddedModelData bogus{"bogus", reinterpret_cast<const unsigned char*>(bogus_param),
                                      sizeof(bogus_param) - 1, bogus_bin, sizeof(bogus_bin)};
        CHECK(!seg.load_from_memory(bogus, cpu_opts, err));
        CHECK(!err.empty() && !seg.is_loaded());
        CHECK(!seg.segment(px.data(), 16, 16, mask, err));
    }

    // --- Refiner without any network ---
    {
        PersonMaskRefiner refiner;
        PersonMask small, full;
        constexpr int kMw = PersonSegmenter::kModelSize, kMh = PersonSegmenter::kModelSize;
        small.width = kMw;
        small.height = kMh;
        small.data.assign(static_cast<size_t>(kMw) * kMh, 0);
        for (int y = 0; y < kMh; ++y) {
            for (int x = kMw / 2; x < kMw; ++x) small.data[static_cast<size_t>(y) * kMw + static_cast<size_t>(x)] = 255;
        }
        // The mask says "right half": upsampled, its outline is a ramp over x = 637..643.
        // The picture is bright from x = 644, and the guided upsample must put the outline there.
        constexpr int kW = 1280, kH = 720, kEdge = 644;
        std::vector<uint8_t> frame(static_cast<size_t>(kW) * kH * 3, 30);
        for (int y = 0; y < kH; ++y) {
            for (int x = kEdge; x < kW; ++x) {
                for (int c = 0; c < 3; ++c) frame[(static_cast<size_t>(y) * kW + static_cast<size_t>(x)) * 3 + static_cast<size_t>(c)] = 220;
            }
        }
        const double left_of_edge = (kEdge - 1.5) / kW, right_of_edge = (kEdge + 0.5) / kW;
        MaskRefineOptions opts;
        for (const int threads : {1, 4}) {
            opts.threads = threads;
            opts.mode = MaskUpsample::Bilinear;
            CHECK(refiner.refine(small, frame.data(), kW, kH, opts, full, err));
            CHECK(full.valid() && full.width == kW && full.height == kH);
            CHECK(at(full, 0.05, 0.5) == 0 && at(full, 0.95, 0.5) == 255);
            CHECK(at(full, left_of_edge, 0.5) > 192); // blind to the picture

            opts.mode = MaskUpsample::Guided;
            CHECK(refiner.refine(small, frame.data(), kW, kH, opts, full, err));
            CHECK(full.valid() && full.width == kW && full.height == kH);
            CHECK(at(full, 0.05, 0.5) <= 2 && at(full, 0.95, 0.5) >= 253);
            CHECK(at(full, left_of_edge, 0.5) < 128 && at(full, right_of_edge, 0.5) > 240);
        }
        // A flat mask stays flat whatever the picture shows.
        PersonMask ones = small;
        std::fill(ones.data.begin(), ones.data.end(), static_cast<uint8_t>(255));
        CHECK(refiner.refine(ones, frame.data(), kW, kH, opts, full, err));
        CHECK(*std::min_element(full.data.begin(), full.data.end()) >= 254);
        // Same size in and out, tiny frames.
        CHECK(refiner.refine(small, frame.data(), kMw, kMh, opts, full, err));
        CHECK(full.width == kMw && full.height == kMh);
        CHECK(refiner.refine(small, frame.data(), 1, 1, opts, full, err));
        CHECK(full.width == 1 && full.height == 1 && full.data.size() == 1);
        opts.mode = MaskUpsample::Bilinear;
        CHECK(refiner.refine(small, frame.data(), kMw, kMh, opts, full, err));
        CHECK(full.data == small.data);

        // Bad arguments leave the output alone.
        const PersonMask before = full;
        for (const MaskUpsample mode : {MaskUpsample::Bilinear, MaskUpsample::Guided}) {
            opts.mode = mode;
            CHECK(!refiner.refine(small, nullptr, kW, kH, opts, full, err) && !err.empty());
            CHECK(!refiner.refine(small, frame.data(), 0, kH, opts, full, err));
            CHECK(!refiner.refine(small, frame.data(), kW, -1, opts, full, err));
            CHECK(!refiner.refine(PersonMask{}, frame.data(), kW, kH, opts, full, err));
            PersonMask short_mask = small;
            short_mask.data.resize(10);
            CHECK(!refiner.refine(short_mask, frame.data(), kW, kH, opts, full, err));
            PersonMask self = small;
            CHECK(!refiner.refine(self, frame.data(), kW, kH, opts, self, err));
            CHECK(full.width == before.width && full.height == before.height && full.data == before.data);
        }
        // Out-of-range tuning is clamped, not an error.
        opts.mode = MaskUpsample::Guided;
        opts.radius = 1000;
        opts.eps = -1.0f;
        opts.threads = -3;
        CHECK(refiner.refine(small, frame.data(), kW, kH, opts, full, err));
    }

    FrameRGB frame;
    if (!std::filesystem::exists(param) || !std::filesystem::exists(bin) ||
        !load_jpeg_file((models_dir / "test.jpg").string(), frame, err)) {
        std::cout << "SKIP person segmenter sections: pphumanseg model or test.jpg not found in "
                  << models_dir.string() << "\n";
        std::cout << "person_segmenter_test OK\n";
        return 0;
    }
    const int fw = frame.width, fh = frame.height;

    // --- CPU ---
    PersonSegmenter cpu_seg;
    CHECK(cpu_seg.load(param, bin, cpu_opts, err));
    CHECK(cpu_seg.is_loaded() && !cpu_seg.uses_vulkan() && !cpu_seg.uses_fp16());
    CHECK(cpu_seg.model_name() == "pphumanseg");
    CHECK(cpu_seg.backend_label().find("pphumanseg") != std::string::npos);
    CHECK(cpu_seg.backend_label().find("CPU") != std::string::npos);
    PersonMask cpu_mask;
    CHECK(cpu_seg.segment(frame.data.data(), fw, fh, cpu_mask, err));
    CHECK(err.empty());
    check_test_image_mask(cpu_mask, PersonSegmenter::kModelSize, PersonSegmenter::kModelSize);
    std::cout << "person segmenter " << cpu_seg.backend_label() << ": person covers "
              << person_share(cpu_mask) * 100.0 << "% of test.jpg\n";

    // Bad frames fail and say why; the next good frame works again.
    {
        PersonMask mask;
        CHECK(!cpu_seg.segment(nullptr, fw, fh, mask, err) && !err.empty());
        CHECK(!cpu_seg.segment(frame.data.data(), 0, fh, mask, err) && !err.empty());
        CHECK(!cpu_seg.segment(frame.data.data(), fw, -5, mask, err) && !err.empty());
        CHECK(!cpu_seg.segment(frame.data.data(), 1 << 30, 1 << 30, mask, err) && !err.empty());
        CHECK(cpu_seg.segment(frame.data.data(), fw, fh, mask, err));
        CHECK(mean_abs_diff(mask, cpu_mask) < 0.01); // the same frame again: nothing to smooth
    }

    // Frames smaller than the network input, and odd shapes.
    {
        PersonMask mask;
        const std::vector<uint8_t> grey(static_cast<size_t>(700) * 200 * 3, 128);
        for (const auto& [w, h] : {std::pair{1, 1}, {64, 36}, {192, 192}, {193, 191}, {200, 700}, {700, 200}}) {
            CHECK(cpu_seg.segment(grey.data(), w, h, mask, err));
            CHECK(mask.valid() && mask.width == PersonSegmenter::kModelSize && mask.height == PersonSegmenter::kModelSize);
            CHECK(person_share(mask) < 0.05); // nobody in a grey frame
        }
    }

    // From memory: the same result as from files.
    {
        std::vector<unsigned char> param_bytes, bin_bytes;
        CHECK(read_file_bytes(param, param_bytes) && read_file_bytes(bin, bin_bytes));
        CHECK(reinterpret_cast<uintptr_t>(bin_bytes.data()) % 4 == 0);
        const EmbeddedModelData model{"pphumanseg", param_bytes.data(), param_bytes.size(),
                                      bin_bytes.data(), bin_bytes.size()};
        PersonSegmenter mem_seg;
        CHECK(mem_seg.load_from_memory(model, cpu_opts, err));
        CHECK(mem_seg.is_loaded() && !mem_seg.uses_vulkan());
        PersonMask mask;
        CHECK(mem_seg.segment(frame.data.data(), fw, fh, mask, err));
        CHECK(mask.data == cpu_mask.data);

        const EmbeddedModelData truncated{"pphumanseg", param_bytes.data(), param_bytes.size(),
                                          bin_bytes.data(), bin_bytes.size() / 2};
        CHECK(!mem_seg.load_from_memory(truncated, cpu_opts, err));
        CHECK(!err.empty() && !mem_seg.is_loaded());
    }

    // --- Temporal smoothing ---
    {
        // Mirrored, the person is on the other side: a large change is followed at once.
        std::vector<uint8_t> mirrored(frame.data.size());
        for (int y = 0; y < fh; ++y) {
            for (int x = 0; x < fw; ++x) {
                std::copy_n(&frame.data[(static_cast<size_t>(y) * fw + static_cast<size_t>(fw - 1 - x)) * 3], 3,
                            &mirrored[(static_cast<size_t>(y) * fw + static_cast<size_t>(x)) * 3]);
            }
        }
        PersonMask mask;
        CHECK(cpu_seg.segment(frame.data.data(), fw, fh, mask, err));
        CHECK(cpu_seg.segment(mirrored.data(), fw, fh, mask, err));
        CHECK(at(mask, 1.0 - 0.63, 0.50) >= 230);
        CHECK(at(mask, 0.98, 0.50) <= 25);

        // Sensor noise on a still scene: the smoothed mask moves less from frame to frame.
        constexpr int kFrames = 8;
        std::vector<std::vector<uint8_t>> noisy(kFrames, frame.data);
        uint32_t rng = 12345u;
        for (auto& f : noisy) {
            for (uint8_t& v : f) {
                rng = rng * 1664525u + 1013904223u;
                v = static_cast<uint8_t>(std::clamp(static_cast<int>(v) + static_cast<int>(rng >> 27) - 16, 0, 255));
            }
        }
        const auto flicker = [&](bool temporal) {
            cpu_seg.set_temporal_smoothing(temporal);
            CHECK(cpu_seg.temporal_smoothing() == temporal);
            cpu_seg.reset_history();
            PersonMask prev, cur;
            double sum = 0.0;
            for (int i = 0; i < kFrames; ++i) {
                CHECK(cpu_seg.segment(noisy[static_cast<size_t>(i)].data(), fw, fh, cur, err));
                check_test_image_mask(cur, PersonSegmenter::kModelSize, PersonSegmenter::kModelSize);
                if (i > 0) sum += mean_abs_diff(cur, prev);
                prev = cur;
            }
            return sum / (kFrames - 1);
        };
        const double raw = flicker(false);
        const double smoothed = flicker(true);
        std::cout << "person segmenter flicker on a noisy still scene (mean abs change per frame, 0..255): "
                  << raw << " raw, " << smoothed << " smoothed\n";
        CHECK(raw > 0.0);
        CHECK(smoothed < raw * 0.8);

        // reset_history() makes the next frame independent of what came before.
        cpu_seg.reset_history();
        CHECK(cpu_seg.segment(frame.data.data(), fw, fh, mask, err));
        CHECK(mask.data == cpu_mask.data);
    }

    // --- Refined to frame size ---
    {
        PersonMaskRefiner refiner;
        PersonMask full;
        MaskRefineOptions opts;
        opts.threads = 4;
        for (const MaskUpsample mode : {MaskUpsample::Bilinear, MaskUpsample::Guided}) {
            opts.mode = mode;
            CHECK(refiner.refine(cpu_mask, frame.data.data(), fw, fh, opts, full, err));
            check_test_image_mask(full, fw, fh);
        }
        // Row splitting does not change the result.
        PersonMask single;
        opts.threads = 1;
        CHECK(refiner.refine(cpu_mask, frame.data.data(), fw, fh, opts, single, err));
        CHECK(single.data == full.data);
    }

    // --- Repeated failures: stays on the CPU, recovers when inference works again ---
    {
        PersonMask mask;
        cpu_seg.fail_next_runs(PersonSegmenter::kMaxFailures + 3);
        for (int i = 0; i < PersonSegmenter::kMaxFailures + 3; ++i) {
            CHECK(!cpu_seg.segment(frame.data.data(), fw, fh, mask, err));
            CHECK(!err.empty());
        }
        CHECK(cpu_seg.is_loaded() && !cpu_seg.moved_to_cpu());
        CHECK(cpu_seg.segment(frame.data.data(), fw, fh, mask, err));
        CHECK(mask.data == cpu_mask.data); // a failure drops the history
    }

    // --- Vulkan (fp16 and fp32) when a real GPU is present ---
    if (!kAllowVulkan) {
        std::cout << "SKIP person segmenter Vulkan sections: disabled under AddressSanitizer\n";
    } else if (!vulkan_device_usable(vulkan_default_device())) {
        std::cout << "SKIP person segmenter Vulkan sections: no usable Vulkan device\n";
    } else {
        for (const bool fp16 : {true, false}) {
            PersonSegmenter gpu_seg;
            CHECK(gpu_seg.load(param, bin, InferenceOptions{true, -1, fp16, 2}, err));
            if (!gpu_seg.uses_vulkan()) {
                std::cout << "SKIP person segmenter Vulkan sections: load fell back to "
                          << gpu_seg.backend_label() << "\n";
                break;
            }
            CHECK(gpu_seg.uses_fp16() == fp16);
            CHECK(gpu_seg.backend_label().find("Vulkan GPU") != std::string::npos);
            CHECK(gpu_seg.backend_label().find(fp16 ? " fp16" : " fp32") != std::string::npos);
            PersonMask gpu_mask;
            CHECK(gpu_seg.segment(frame.data.data(), fw, fh, gpu_mask, err));
            check_test_image_mask(gpu_mask, PersonSegmenter::kModelSize, PersonSegmenter::kModelSize);
            const double mad = mean_abs_diff(gpu_mask, cpu_mask);
            std::cout << "person segmenter " << gpu_seg.backend_label() << " vs CPU: mean abs diff " << mad << "\n";
            CHECK(mad < 1.0);

            const auto t0 = std::chrono::steady_clock::now();
            constexpr int kRuns = 10;
            for (int i = 0; i < kRuns; ++i) {
                CHECK(gpu_seg.segment(frame.data.data(), fw, fh, gpu_mask, err));
            }
            const double ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - t0).count() / kRuns;
            std::cout << "person segmenter " << gpu_seg.backend_label() << " " << fw << "x" << fh << ": "
                      << ms << " ms/frame\n";

            // A GPU that keeps failing: the network moves to the CPU on the kMaxFailures-th
            // failed frame, and that frame is already answered from there.
            gpu_seg.fail_next_runs(PersonSegmenter::kMaxFailures);
            for (int i = 0; i < PersonSegmenter::kMaxFailures - 1; ++i) {
                CHECK(!gpu_seg.segment(frame.data.data(), fw, fh, gpu_mask, err));
                CHECK(gpu_seg.uses_vulkan() && !gpu_seg.moved_to_cpu());
            }
            CHECK(gpu_seg.segment(frame.data.data(), fw, fh, gpu_mask, err));
            CHECK(err.empty());
            CHECK(gpu_seg.is_loaded() && !gpu_seg.uses_vulkan() && gpu_seg.moved_to_cpu());
            CHECK(gpu_seg.backend_label().find("CPU") != std::string::npos);
            CHECK(gpu_mask.data == cpu_mask.data);
            // An explicit load puts it back on the GPU.
            CHECK(gpu_seg.load(param, bin, InferenceOptions{true, -1, fp16, 2}, err));
            CHECK(gpu_seg.uses_vulkan() && !gpu_seg.moved_to_cpu());
        }
    }

    // --- The matting network (PersonSegKind::Matting): 640x400 soft matte ---
    {
        const std::string mat_param = (models_dir / "matting_large.ncnn.param").string();
        const std::string mat_bin = (models_dir / "matting_large.ncnn.bin").string();
        PersonSegKind kind = PersonSegKind::PPHumanSeg;
        CHECK(parse_person_seg_kind("matting_large", kind) && kind == PersonSegKind::Matting);
        CHECK(parse_person_seg_kind("pphumanseg", kind) && kind == PersonSegKind::PPHumanSeg);
        CHECK(!parse_person_seg_kind("auto", kind) && !parse_person_seg_kind("", kind));
        CHECK(std::string(person_seg_model_name(PersonSegKind::Matting)) == "matting_large");

        FrameRGB photo;
        CHECK(load_jpeg_file((models_dir / "test.jpg").string(), photo, err));
        PersonSegmenter seg;
        // The wrong graph for the kind fails the probe either way round.
        CHECK(!seg.load(param, bin, cpu_opts, err, PersonSegKind::Matting));
        CHECK(!err.empty() && !seg.is_loaded());
        CHECK(!seg.load(mat_param, mat_bin, cpu_opts, err, PersonSegKind::PPHumanSeg));
        CHECK(!err.empty() && !seg.is_loaded());

        CHECK(seg.load(mat_param, mat_bin, cpu_opts, err, PersonSegKind::Matting));
        CHECK(err.empty() && seg.is_loaded() && seg.kind() == PersonSegKind::Matting);
        CHECK(seg.model_name() == "matting_large");
        CHECK(seg.mask_width() == PersonSegmenter::kMattingWidth &&
              seg.mask_height() == PersonSegmenter::kMattingHeight);
        PersonMask cpu_mask;
        CHECK(seg.segment(photo.data.data(), photo.width, photo.height, cpu_mask, err));
        CHECK(cpu_mask.valid() && cpu_mask.width == 640 && cpu_mask.height == 400);
        check_test_image_mask(cpu_mask, cpu_mask.width, cpu_mask.height);
        // A soft matte: some of it is neither background nor person.
        size_t soft = 0;
        for (const uint8_t v : cpu_mask.data) {
            soft += (v > 16 && v < 240) ? 1 : 0;
        }
        CHECK(soft > 200 && soft < cpu_mask.data.size() / 10);
        // Any frame size is stretched to the network's input.
        for (const auto& [w, h] : {std::pair{1, 1}, std::pair{64, 36}, std::pair{640, 400}, std::pair{641, 399},
                                   std::pair{1280, 720}, std::pair{200, 900}}) {
            const std::vector<uint8_t> grey(static_cast<size_t>(w) * h * 3, 90);
            PersonMask m;
            CHECK(seg.segment(grey.data(), w, h, m, err));
            CHECK(m.width == 640 && m.height == 400 && m.valid());
        }
        // Forced failures do not move a CPU network anywhere, and it recovers.
        seg.fail_next_runs(2);
        PersonMask scratch;
        CHECK(!seg.segment(photo.data.data(), photo.width, photo.height, scratch, err));
        CHECK(!seg.segment(photo.data.data(), photo.width, photo.height, scratch, err));
        CHECK(seg.segment(photo.data.data(), photo.width, photo.height, scratch, err));
        CHECK(scratch.data == cpu_mask.data && !seg.moved_to_cpu());

        if (kAllowVulkan) {
            PersonSegmenter gpu;
            CHECK(gpu.load(mat_param, mat_bin, InferenceOptions{true, -1, true, 2}, err, PersonSegKind::Matting));
            if (gpu.uses_vulkan()) {
                PersonMask gpu_mask;
                CHECK(gpu.segment(photo.data.data(), photo.width, photo.height, gpu_mask, err));
                check_test_image_mask(gpu_mask, gpu_mask.width, gpu_mask.height);
                CHECK(mean_abs_diff(gpu_mask, cpu_mask) < 0.5); // 0..255 scale; fp16 storage on the GPU
                std::cout << "matting " << gpu.backend_label() << ": mean |gpu - cpu| = "
                          << mean_abs_diff(gpu_mask, cpu_mask) << "\n";
            }
        }
    }

    std::cout << "person_segmenter_test OK\n";
    return 0;
}
