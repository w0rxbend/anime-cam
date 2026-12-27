// FrameProcessor / LivePipeline behaviour on the CPU backend, with the models
// loaded from ANIMECAM_MODELS_DIR (nothing is embedded in this test binary).
#include "capture/jpeg_file.hpp"
#include "features/style_registry.hpp"
#include "pipeline/frame_processor.hpp"
#include "pipeline/live_pipeline.hpp"
#include "pipeline/model_store.hpp"
#include "test_macros.hpp"
#include "vision/embedded_models.hpp"

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <iostream>
#include <limits>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

// The pipeline library expects the final binary to provide the embedded-model
// lookups; this one embeds nothing.
namespace acam {
const EmbeddedModelData* find_embedded_model(std::string_view) { return nullptr; }
size_t embedded_model_count() { return 0; }
const EmbeddedAsset* find_embedded_asset(std::string_view) { return nullptr; }
} // namespace acam

namespace {

namespace fs = std::filesystem;
using namespace acam;
using Clock = std::chrono::steady_clock;

int64_t now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now().time_since_epoch()).count();
}

void sleep_ms(int ms) {
    std::this_thread::sleep_for(std::chrono::milliseconds(ms));
}

double mean_abs_diff(const FrameRGB& a, const FrameRGB& b) {
    CHECK(a.width == b.width && a.height == b.height);
    CHECK(a.data.size() == b.data.size() && !a.data.empty());
    uint64_t sum = 0;
    for (size_t i = 0; i < a.data.size(); ++i) {
        sum += static_cast<uint64_t>(std::abs(static_cast<int>(a.data[i]) - static_cast<int>(b.data[i])));
    }
    return static_cast<double>(sum) / static_cast<double>(a.data.size());
}

// models/test.jpg (640x427, one face near the middle) on the left of a wider
// gray canvas, so the face is well off the centre line of the frame.
FrameRGB make_face_frame() {
    FrameRGB img;
    std::string err;
    CHECK(load_jpeg_file(std::string(ANIMECAM_MODELS_DIR) + "/test.jpg", img, err));
    FrameRGB frame;
    frame.width = 896;
    frame.height = img.height;
    frame.data.assign(static_cast<size_t>(frame.width) * frame.height * 3, 128);
    CHECK(img.width <= frame.width);
    for (int y = 0; y < img.height; ++y) {
        std::memcpy(frame.data.data() + static_cast<size_t>(y) * frame.width * 3,
                    img.data.data() + static_cast<size_t>(y) * img.width * 3, static_cast<size_t>(img.width) * 3);
    }
    return frame;
}

// Two different pictures without a face.
FrameRGB make_flat_frame(const FrameRGB& like, bool gradient) {
    FrameRGB frame;
    frame.width = like.width;
    frame.height = like.height;
    frame.data.assign(like.data.size(), 128);
    if (gradient) {
        for (int y = 0; y < frame.height; ++y) {
            for (int x = 0; x < frame.width; ++x) {
                uint8_t* px = frame.data.data() + (static_cast<size_t>(y) * frame.width + x) * 3;
                px[0] = static_cast<uint8_t>(x * 255 / frame.width);
                px[1] = static_cast<uint8_t>(y * 255 / frame.height);
                px[2] = 40;
            }
        }
    }
    return frame;
}

ProcessorOptions cpu_options() {
    ProcessorOptions opt;
    opt.stylizer = InferenceOptions{false, -1, true, 2};
    opt.detector = InferenceOptions{false, -1, true, 2};
    opt.bg_width = 256;
    opt.threads = 2;
    return opt;
}

struct Result {
    FrameRGB out;
    FrameStats stats;
};

// process() consumes its input, so every call gets a copy.
Result run(FrameProcessor& p, const FrameRGB& frame, int64_t t_ms, const RenderSettings& settings) {
    FrameRGB in = frame;
    Result r;
    p.process(in, t_ms, settings, r.out, r.stats);
    return r;
}

void load(FrameProcessor& p, const FrameRGB& frame, const char* style = "handdrawn") {
    std::string err;
    const StyleInfo* info = find_style(style);
    CHECK(info != nullptr);
    if (!p.load(*info, true, frame.width, frame.height, err)) {
        std::cerr << "load failed: " << err << "\n";
    }
    CHECK(err.empty());
    CHECK(p.active_style() == info);
}

// --- LivePipeline: idle means "no consumer", not "no frame for half a second".
void test_live_idle_flag(const ModelStore& store) {
    PipelineFrame frame;
    frame.rgb.width = 32;
    frame.rgb.height = 24;
    frame.rgb.data.assign(32 * 24 * 3, 90);
    const auto submit = [&](LivePipeline& live) {
        PipelineFrame f = frame;
        f.t_ms = now_ms();
        live.submit(f);
    };
    {
        // Watched (always_process stands in for a viewer), frames 1.2 s apart.
        FrameProcessor processor(store, cpu_options()); // nothing loaded: passthrough
        LiveOptions lopt;
        lopt.always_process = true;
        LivePipeline live(processor, nullptr, nullptr, lopt, RenderSettings{});
        live.start();
        submit(live);
        for (int i = 0; i < 12; ++i) {
            sleep_ms(100);
            if (live.status().frames == 1) {
                CHECK(!live.status().idle);
            }
        }
        CHECK(live.status().frames == 1);
        CHECK(!live.status().idle); // 1.2 s after the only frame
        submit(live);
        sleep_ms(150);
        const LiveStatus st = live.status();
        CHECK(st.frames == 2);
        CHECK(!st.idle);
        CHECK(st.fps > 0.5); // two frames in one window, not "0 FPS" in between
        live.stop();
    }
    {
        // Nobody consumes: frames are dropped and the pipeline says idle.
        FrameProcessor processor(store, cpu_options());
        LivePipeline live(processor, nullptr, nullptr, LiveOptions{}, RenderSettings{});
        live.start();
        submit(live);
        sleep_ms(300);
        const LiveStatus st = live.status();
        CHECK(st.idle);
        CHECK(st.frames == 0);
        live.stop();
    }
}

// A models directory that only holds the detector and the handdrawn style.
void link_partial_models(const fs::path& dir) {
    fs::create_directories(dir);
    for (const char* name : {"scrfd_2.5g_kps.ncnn.param", "scrfd_2.5g_kps.ncnn.bin",
                             "dctnet_handdrawn_h.ncnn.param", "dctnet_handdrawn_h.ncnn.bin",
                             "dctnet_handdrawn_bg.ncnn.param", "dctnet_handdrawn_bg.ncnn.bin",
                             "dctnet_alpha_288.gray"}) {
        fs::create_symlink(fs::path(ANIMECAM_MODELS_DIR) / name, dir / name);
    }
}

// --- A style whose model is missing is loaded (and reported) once, not again
// on every frame that still asks for it.
void test_failed_style_load_is_not_retried(const fs::path& tmp, const FrameRGB& frame) {
    const fs::path dir = tmp / "partial-models";
    link_partial_models(dir);
    const ModelStore store(dir.string(), nullptr);
    FrameProcessor p(store, cpu_options());
    load(p, frame);
    const StyleInfo* handdrawn = find_style("handdrawn");
    const StyleInfo* missing = find_style("3d");
    CHECK(missing != nullptr && !store.available(missing->head_model));

    RenderSettings settings;
    settings.style = missing;
    int errors = 0;
    int64_t t = 0;
    const auto deadline = Clock::now() + std::chrono::seconds(60);
    // The caller keeps asking for the failed style (LivePipeline does so for the
    // rest of the frame in which the failure shows up).
    for (int frames_after_error = 0; frames_after_error < 4 && Clock::now() < deadline;) {
        const Result r = run(p, frame, t += 33, settings);
        CHECK(r.stats.stylized);
        CHECK(p.active_style() == handdrawn);
        std::string name;
        std::string err;
        if (p.take_style_error(name, err)) {
            ++errors;
            CHECK(name == "3d");
            CHECK(err.find("dctnet_3d_h") != std::string::npos);
        }
        if (errors > 0) {
            ++frames_after_error;
            sleep_ms(30); // room for a (wrong) second load to finish and report
        }
    }
    CHECK(errors == 1);
    CHECK(!p.style_loading());

    // Asking for something else and then for the style again is a new request.
    settings.style = handdrawn;
    run(p, frame, t += 33, settings);
    CHECK(!p.style_loading());
    settings.style = missing;
    run(p, frame, t += 33, settings);
    CHECK(p.style_loading());
    while (p.style_loading() && Clock::now() < deadline) {
        sleep_ms(10);
        run(p, frame, t += 33, settings);
    }
    std::string name;
    std::string err;
    CHECK(p.take_style_error(name, err) && name == "3d");
}

// --- handdrawn -> 3d -> handdrawn before 3d finished loading: 3d is never shown.
void test_superseded_style_load_is_dropped(const ModelStore& store, const FrameRGB& frame) {
    FrameProcessor p(store, cpu_options());
    load(p, frame);
    const StyleInfo* handdrawn = find_style("handdrawn");
    const StyleInfo* other = find_style("3d");
    CHECK(other != nullptr);

    RenderSettings settings;
    settings.style = other;
    int64_t t = 0;
    run(p, frame, t += 33, settings);
    CHECK(p.style_loading());
    CHECK(p.active_style() == handdrawn);

    settings.style = handdrawn; // changed my mind
    const auto deadline = Clock::now() + std::chrono::seconds(60);
    while (p.style_loading() && Clock::now() < deadline) {
        sleep_ms(10);
        run(p, frame, t += 33, settings);
        CHECK(p.active_style() == handdrawn);
    }
    CHECK(!p.style_loading()); // and no reload of handdrawn was started either
    std::string name;
    std::string err;
    CHECK(!p.take_style_error(name, err));

    // A -> B -> C: B is skipped, C arrives.
    const StyleInfo* third = find_style("sketch");
    CHECK(third != nullptr);
    settings.style = other;
    run(p, frame, t += 33, settings);
    CHECK(p.style_loading());
    settings.style = third;
    while (p.active_style() != third && Clock::now() < deadline) {
        sleep_ms(10);
        run(p, frame, t += 33, settings);
        CHECK(p.active_style() == handdrawn || p.active_style() == third);
    }
    CHECK(p.active_style() == third);
    CHECK(!p.style_loading());
}

// --- Flipping the mirror restarts tracking: the frame right after the flip is
// the one a freshly started processor would produce.
void test_mirror_flip_resets_tracking(const ModelStore& store, const FrameRGB& frame) {
    RenderSettings mirrored;
    mirrored.mirror = true;

    FrameProcessor fresh(store, cpu_options());
    load(fresh, frame);
    const Result want = run(fresh, frame, 1000, mirrored);
    CHECK(want.stats.stylized && want.stats.faces == 1);

    FrameProcessor p(store, cpu_options());
    load(p, frame);
    const Result plain = run(p, frame, 1000, RenderSettings{});
    CHECK(plain.stats.faces == 1);
    const Result got = run(p, frame, 1033, mirrored);
    CHECK(got.stats.stylized && got.stats.faces == 1);
    CHECK(got.stats.detect_ms > 0.0);
    CHECK(mean_abs_diff(got.out, plain.out) > 2.0); // the picture really flipped
    const double d = mean_abs_diff(got.out, want.out);
    if (d >= 0.05) {
        std::cerr << "mirror flip: differs from a fresh start by " << d << "\n";
    }
    CHECK(d < 0.05);
}

// --- --bg-every N: a background cached before the background was switched off
// must not come back when it is switched on again.
void test_background_cache_dropped_when_switched_off(const ModelStore& store, const FrameRGB& frame) {
    const FrameRGB before = make_flat_frame(frame, true);
    const FrameRGB gray = make_flat_frame(frame, false);
    ProcessorOptions opt = cpu_options();
    opt.bg_every = 10;

    FrameProcessor fresh(store, opt);
    load(fresh, frame);
    const Result want = run(fresh, gray, 1000, RenderSettings{});
    CHECK(want.stats.background_stylized);

    FrameProcessor p(store, opt);
    load(p, frame);
    RenderSettings settings;
    const Result first = run(p, before, 1000, settings); // frame 0: background inferred and cached
    CHECK(first.stats.background_stylized && first.stats.faces == 0);
    const Result cached = run(p, before, 1033, settings); // frame 1: cache reused
    CHECK(cached.stats.background_stylized);
    CHECK(cached.stats.bg_ms < first.stats.bg_ms);
    settings.background_stylized = false;
    const Result off = run(p, before, 1066, settings);
    CHECK(!off.stats.background_stylized);
    settings.background_stylized = true;
    const Result back = run(p, gray, 1100, settings); // frame 3: the scene changed meanwhile
    CHECK(back.stats.background_stylized);
    CHECK(mean_abs_diff(first.out, want.out) > 2.0); // the two scenes do look different
    const double d = mean_abs_diff(back.out, want.out);
    if (d >= 0.05) {
        std::cerr << "background cache: stale by " << d << "\n";
    }
    CHECK(d < 0.05);
}

// --- A backend that needs longer than the resume gap per frame is not treated
// as "paused" on every frame: --detect-every / --bg-every keep working.
void test_slow_frames_are_not_a_resume(const ModelStore& store, const FrameRGB& frame) {
    ProcessorOptions opt = cpu_options();
    opt.detect_every = 4;
    opt.bg_every = 4;
    std::atomic<int> net_runs{0};
    opt.inference_fault = [&] {
        net_runs.fetch_add(1);
        sleep_ms(650); // a slow network, not a failing one
        return false;
    };
    FrameProcessor p(store, opt);
    load(p, frame);

    const Result r0 = run(p, frame, now_ms(), RenderSettings{});
    CHECK(r0.stats.stylized && r0.stats.faces == 1);
    CHECK(r0.stats.total_ms > 600.0);
    CHECK(r0.stats.detect_ms > 0.0);
    CHECK(net_runs.load() == 2); // background + head

    // The next frame was captured while the previous one was being processed.
    const Result r1 = run(p, frame, now_ms() - 20, RenderSettings{});
    CHECK(r1.stats.stylized && r1.stats.faces == 1); // tracking continued, face still shown
    CHECK(r1.stats.detect_ms == 0.0);                // no detection pass
    CHECK(net_runs.load() == 3);                     // head only: the background came from the cache
    CHECK(r1.stats.background_stylized);

    // A real pause still restarts everything.
    sleep_ms(600);
    const Result r2 = run(p, frame, now_ms(), RenderSettings{});
    CHECK(r2.stats.faces == 1);
    CHECK(r2.stats.detect_ms > 0.0);
    CHECK(net_runs.load() == 5);
}

// --- Networks that keep failing at run time: the frame is reported as not
// stylized, the backend label says so, the style is reloaded, and everything
// is back to normal once inference works again.
void test_inference_failure_recovery(const ModelStore& store, const FrameRGB& frame) {
    ProcessorOptions opt = cpu_options();
    std::atomic<bool> failing{false};
    opt.inference_fault = [&] { return failing.load(); };
    FrameProcessor p(store, opt);
    load(p, frame);
    const std::string clean_label = p.backend_label();
    CHECK(clean_label.find("failing") == std::string::npos);
    const uint64_t epoch0 = p.backend_epoch();

    int64_t t = 0;
    const Result ok = run(p, frame, t += 33, RenderSettings{});
    CHECK(ok.stats.stylized && ok.stats.faces == 1);
    CHECK(p.take_runtime_warning().empty());

    failing.store(true);
    for (int i = 0; i < 3; ++i) {
        CHECK(!p.style_loading());
        CHECK(p.backend_label() == clean_label); // not yet: one bad frame is not an outage
        const Result bad = run(p, frame, t += 33, RenderSettings{});
        CHECK(!bad.stats.stylized);
        CHECK(bad.stats.faces == 0 && !bad.stats.background_stylized);
        CHECK(mean_abs_diff(bad.out, frame) == 0.0); // the original picture
        CHECK(!p.take_runtime_warning().empty());
    }
    CHECK(p.backend_label().find("inference failing") != std::string::npos);
    CHECK(p.backend_epoch() != epoch0);
    CHECK(p.take_recovery_notice().find("reloading style 'handdrawn'") != std::string::npos);
    CHECK(p.style_loading());

    // Still failing after the reload: on the CPU there is nothing else to try,
    // and it must not reload over and over.
    const auto deadline = Clock::now() + std::chrono::seconds(60);
    while (p.style_loading() && Clock::now() < deadline) {
        sleep_ms(10);
        run(p, frame, t += 33, RenderSettings{});
    }
    CHECK(!p.style_loading());
    for (int i = 0; i < 8; ++i) {
        const Result bad = run(p, frame, t += 33, RenderSettings{});
        CHECK(!bad.stats.stylized);
        CHECK(!p.style_loading());
    }
    CHECK(p.backend_label().find("inference failing") != std::string::npos);
    CHECK(p.take_recovery_notice().empty());
    std::string name;
    std::string err;
    CHECK(!p.take_style_error(name, err)); // a recovery is not a failed style switch

    failing.store(false);
    const uint64_t epoch1 = p.backend_epoch();
    const Result good = run(p, frame, t += 33, RenderSettings{});
    CHECK(good.stats.stylized && good.stats.faces == 1 && good.stats.background_stylized);
    CHECK(p.backend_label() == clean_label);
    CHECK(p.backend_epoch() != epoch1);
    CHECK(p.active_style() == find_style("handdrawn"));
}

} // namespace

// Mean absolute difference inside / outside a rectangle.
struct RegionDiff {
    double inside = 0.0;
    double outside = 0.0;
    double outside_max = 0.0;
};

RegionDiff region_diff(const FrameRGB& a, const FrameRGB& b, int x0, int y0, int x1, int y1) {
    CHECK(a.width == b.width && a.height == b.height && a.data.size() == b.data.size());
    RegionDiff d;
    uint64_t in_sum = 0, out_sum = 0, in_n = 0, out_n = 0;
    for (int y = 0; y < a.height; ++y) {
        for (int x = 0; x < a.width; ++x) {
            const size_t i = (static_cast<size_t>(y) * a.width + x) * 3;
            for (size_t c = 0; c < 3; ++c) {
                const int diff = std::abs(static_cast<int>(a.data[i + c]) - static_cast<int>(b.data[i + c]));
                if (x >= x0 && x < x1 && y >= y0 && y < y1) {
                    in_sum += static_cast<uint64_t>(diff);
                    ++in_n;
                } else {
                    out_sum += static_cast<uint64_t>(diff);
                    ++out_n;
                    d.outside_max = std::max(d.outside_max, static_cast<double>(diff));
                }
            }
        }
    }
    d.inside = in_n > 0 ? static_cast<double>(in_sum) / static_cast<double>(in_n) : 0.0;
    d.outside = out_n > 0 ? static_cast<double>(out_sum) / static_cast<double>(out_n) : 0.0;
    return d;
}

// Bounding box of the pixels that differ between two frames.
struct Box {
    int x0 = 1 << 30, y0 = 1 << 30, x1 = -1, y1 = -1;
    size_t pixels = 0;
};

Box changed_box(const FrameRGB& a, const FrameRGB& b, int threshold) {
    Box box;
    for (int y = 0; y < a.height; ++y) {
        for (int x = 0; x < a.width; ++x) {
            const size_t i = (static_cast<size_t>(y) * a.width + x) * 3;
            int diff = 0;
            for (size_t c = 0; c < 3; ++c) {
                diff = std::max(diff, std::abs(static_cast<int>(a.data[i + c]) - static_cast<int>(b.data[i + c])));
            }
            if (diff > threshold) {
                box.x0 = std::min(box.x0, x);
                box.y0 = std::min(box.y0, y);
                box.x1 = std::max(box.x1, x + 1);
                box.y1 = std::max(box.y1, y + 1);
                ++box.pixels;
            }
        }
    }
    return box;
}

// --- Region "eyes": the head model runs, but only two small patches around the
// eyes are pasted into the otherwise untouched camera frame, and the background
// model does not run. For the DCT-Net crop and for the FFHQ ("paint") crop.
void test_eyes_only_region(const ModelStore& store, const FrameRGB& frame) {
    RenderSettings eyes;
    eyes.eyes_only = true;
    for (const char* style : {"handdrawn", "paint"}) {
        FrameProcessor p(store, cpu_options());
        load(p, frame, style);
        const Result face = run(p, frame, 1000, RenderSettings{});
        CHECK(face.stats.stylized && face.stats.faces == 1 && !face.stats.eyes_only);
        const Box face_box = changed_box(face.out, frame, 24);

        const Result got = run(p, frame, 1033, eyes);
        CHECK(got.stats.stylized && got.stats.faces == 1);
        CHECK(got.stats.eyes_only);
        CHECK(!got.stats.background_stylized);
        CHECK(got.stats.bg_ms == 0.0);
        CHECK(got.stats.head_ms > 0.0);

        // Only a small area changed, it lies inside the face, and it is two
        // patches side by side (much wider than high).
        const Box box = changed_box(got.out, frame, 12);
        CHECK(box.pixels > 200);
        const size_t frame_pixels = static_cast<size_t>(frame.width) * frame.height;
        if (box.pixels >= frame_pixels / 40) {
            std::cerr << style << ": eyes region changed " << box.pixels << " of " << frame_pixels << " pixels\n";
        }
        CHECK(box.pixels < frame_pixels / 40);
        const int bw = box.x1 - box.x0;
        const int bh = box.y1 - box.y0;
        CHECK(bw > bh * 3 / 2);
        // The face lives in the left 640 columns (make_face_frame).
        CHECK(box.x0 > 150 && box.x1 < 520 && box.y0 > 60 && box.y1 < 330);
        if (std::string(style) == "handdrawn") {
            CHECK(box.x0 >= face_box.x0 && box.x1 <= face_box.x1 && box.y0 >= face_box.y0 && box.y1 <= face_box.y1);
        }
        const RegionDiff d = region_diff(got.out, frame, box.x0, box.y0, box.x1, box.y1);
        CHECK(d.inside > 2.0);
        CHECK(d.outside_max <= 12.0);
        CHECK(d.outside < 0.05);
        // No hard step where the patch meets the camera picture: the pixels just
        // inside the changed box differ only a little from the original.
        double edge = 0.0;
        size_t edge_n = 0;
        for (int x = box.x0; x < box.x1; ++x) {
            for (const int y : {box.y0, box.y1 - 1}) {
                const size_t i = (static_cast<size_t>(y) * frame.width + x) * 3;
                for (size_t c = 0; c < 3; ++c) {
                    edge += std::abs(static_cast<int>(got.out.data[i + c]) - static_cast<int>(frame.data[i + c]));
                    ++edge_n;
                }
            }
        }
        CHECK(edge / static_cast<double>(edge_n) < 12.0);

        // Strength 0.5 is half way back to the camera picture.
        RenderSettings half = eyes;
        half.strength = 0.5f;
        const Result weak = run(p, frame, 1066, half);
        CHECK(weak.stats.eyes_only && weak.stats.faces == 1);
        const double full_d = region_diff(got.out, frame, box.x0, box.y0, box.x1, box.y1).inside;
        const double weak_d = region_diff(weak.out, frame, box.x0, box.y0, box.x1, box.y1).inside;
        CHECK(weak_d > full_d * 0.3 && weak_d < full_d * 0.7);

        // A still head gives the same picture again (masks and colour match are stable).
        const Result again = run(p, frame, 1100, eyes);
        CHECK(mean_abs_diff(again.out, got.out) < 0.02);

        // Mirror toggle while in eyes mode: same as a fresh start with mirror on.
        RenderSettings mirrored = eyes;
        mirrored.mirror = true;
        const Result flipped = run(p, frame, 1133, mirrored);
        CHECK(flipped.stats.eyes_only && flipped.stats.faces == 1);
        FrameProcessor fresh(store, cpu_options());
        load(fresh, frame, style);
        const Result want = run(fresh, frame, 1000, mirrored);
        CHECK(mean_abs_diff(flipped.out, want.out) < 0.02);

        // Back to the whole face: exactly what it was before the detour.
        const Result back = run(p, frame, 1166, RenderSettings{});
        CHECK(!back.stats.eyes_only && back.stats.faces == 1);
        CHECK(mean_abs_diff(back.out, face.out) < 0.05);
    }

    // No face: the camera frame comes out as it went in.
    {
        FrameProcessor p(store, cpu_options());
        load(p, frame);
        const FrameRGB flat = make_flat_frame(frame, true);
        const Result r = run(p, flat, 1000, eyes);
        CHECK(r.stats.faces == 0 && r.stats.eyes_only && !r.stats.background_stylized);
        CHECK(r.out.data == flat.data);
    }

    // One-shot (--image --region eyes): the background network is not even loaded.
    {
        ProcessorOptions opt = cpu_options();
        opt.one_shot = true;
        FrameProcessor p(store, opt);
        std::string err;
        CHECK(p.load(*find_style("handdrawn"), false, frame.width, frame.height, err));
        const Result r = run(p, frame, 0, eyes);
        CHECK(r.stats.faces == 1 && r.stats.eyes_only && !r.stats.background_stylized);
        CHECK(p.stylizer_label().find(" + ") == std::string::npos);
    }
}

// --- A style that cannot be switched to: its model files are missing from
// --models-dir, or it is not a style at all.
void test_unavailable_style_requests(const fs::path& tmp, const FrameRGB& frame) {
    const fs::path dir = tmp / "models-no-3d";
    link_partial_models(dir);
    const ModelStore store(dir.string(), nullptr);
    const StyleInfo* missing = find_style("3d");
    CHECK(missing != nullptr);
    CHECK(!store.style_available(*missing));
    CHECK(store.style_available(*find_style("handdrawn")));
    const std::string why = store.style_missing_error(*missing);
    CHECK(why.find("style '3d': model 'dctnet_3d_h' not found: expected " + dir.string() + "/dctnet_3d_h") == 0);

    {
        FrameProcessor p(store, cpu_options());
        std::string err;
        CHECK(!p.load(*missing, true, frame.width, frame.height, err));
        CHECK(err == why);
        CHECK(p.active_style() == nullptr);
    }
    // Live: the control request is ignored with a message; nothing is loaded.
    {
        FrameProcessor p(store, cpu_options());
        load(p, frame);
        RenderSettings initial;
        initial.style = find_style("handdrawn");
        LivePipeline live(p, nullptr, nullptr, LiveOptions{}, initial);
        ControlRequest request;
        request.style = "3d";
        request.region = "eyes";
        live.apply_control(request);
        LiveStatus st = live.status();
        CHECK(st.style == "handdrawn" && !st.loading);
        CHECK(st.eyes_only); // the rest of the request still applies
        CHECK(live.telemetry_json(0.0).find("\"region\":\"eyes\"") != std::string::npos);
        std::vector<std::string> messages = live.take_messages();
        CHECK(messages.size() == 1);
        CHECK(messages[0] == "ignored style request: " + why);
        // Telemetry counts it and says why, without the local path of the model files.
        CHECK(st.rejected == 1);
        CHECK(st.rejected_note == "ignored style '3d': its model files are not installed");
        CHECK(live.telemetry_json(0.0).find(",\"rejected\":1,\"rejected_note\":\"ignored style '3d': its model "
                                            "files are not installed\"}") != std::string::npos);

        request = ControlRequest{};
        request.style = "no-such-style";
        live.apply_control(request);
        st = live.status();
        CHECK(st.style == "handdrawn" && !st.loading);
        messages = live.take_messages();
        CHECK(messages.size() == 1);
        CHECK(messages[0] == "ignored unknown style 'no-such-style' (available: " + style_names_csv() + ")");

        request = ControlRequest{};
        request.region = "nose";
        live.apply_control(request);
        CHECK(live.status().eyes_only); // unchanged
        messages = live.take_messages();
        CHECK(messages.size() == 1 && messages[0].find("ignored unknown region 'nose'") == 0);
        CHECK(live.status().rejected == 3);
        CHECK(live.status().rejected_note == "ignored unknown region 'nose' (face or eyes)");
        request.region = "face";
        live.apply_control(request);
        CHECK(!live.status().eyes_only);
        CHECK(live.telemetry_json(0.0).find("\"region\":\"face\"") != std::string::npos);
        CHECK(live.take_messages().empty());
        // An accepted request leaves the record alone: it is a counter, not a state.
        CHECK(live.status().rejected == 3);

        // Several bad values in one request (a browser-source URL with two typos): each is
        // reported, the good ones still apply.
        request = ControlRequest{};
        request.style = "typo";
        request.background = "blurry";
        request.region = "eyes";
        request.strength = 0.25f;
        live.apply_control(request);
        st = live.status();
        CHECK(st.style == "handdrawn" && st.eyes_only && st.strength == 0.25f);
        CHECK(st.rejected == 5);
        CHECK(st.rejected_note == "ignored unknown background 'blurry' (stylized or original)");
        messages = live.take_messages();
        CHECK(messages.size() == 2);
        CHECK(messages[0].find("ignored unknown style 'typo'") == 0);
        CHECK(messages[1] == st.rejected_note);
    }
}

// --- Pre-style stage: virtual background and face smoothing.

const uint8_t* pixel(const FrameRGB& f, int x, int y) {
    return f.data.data() + (static_cast<size_t>(y) * f.width + x) * 3;
}

bool is_rgb(const FrameRGB& f, int x, int y, int r, int g, int b, int tol = 0) {
    const uint8_t* p = pixel(f, x, y);
    return std::abs(p[0] - r) <= tol && std::abs(p[1] - g) <= tol && std::abs(p[2] - b) <= tol;
}

// Mean absolute difference inside one rectangle.
double block_diff(const FrameRGB& a, const FrameRGB& b, int x0, int y0, int w, int h) {
    uint64_t sum = 0;
    for (int y = y0; y < y0 + h; ++y) {
        for (int x = x0; x < x0 + w; ++x) {
            for (int c = 0; c < 3; ++c) {
                sum += static_cast<uint64_t>(std::abs(pixel(a, x, y)[c] - pixel(b, x, y)[c]));
            }
        }
    }
    return static_cast<double>(sum) / (static_cast<double>(w) * h * 3);
}

RenderSettings backdrop_settings(const char* what, bool stylize) {
    RenderSettings settings;
    settings.stylize = stylize;
    std::string err;
    CHECK(parse_backdrop(what, settings.backdrop, err));
    return settings;
}

void test_backdrop_and_beauty(const ModelStore& store, const FrameRGB& frame) {
    // The face of models/test.jpg is around (330, 200); the right part of the
    // canvas (x >= 640) is flat gray, far from the person.
    constexpr int kFaceX = 300, kFaceY = 170, kFaceW = 60, kFaceH = 60;
    constexpr int kFarX = 860, kFarY = 30;

    FrameProcessor p(store, cpu_options());
    load(p, frame);
    CHECK(p.backdrop_available());
    // "auto" takes the cheap network on the CPU.
    CHECK(p.segmenter_label().find("pphumanseg") != std::string::npos);

    // Nothing asked for: the frame passes through untouched, as before.
    {
        RenderSettings off;
        off.stylize = false;
        const Result r = run(p, frame, 1000, off);
        CHECK(r.out.data == frame.data);
        CHECK(!r.stats.pre_applied && !r.stats.backdrop && !r.stats.stylized && r.stats.smoothed == 0);
    }

    // Plain virtual background (stylize off): the room is replaced, the person kept.
    Result plain;
    {
        plain = run(p, frame, 2000, backdrop_settings("#00ff00", false));
        CHECK(plain.stats.backdrop && plain.stats.pre_applied && !plain.stats.backdrop_only);
        CHECK(!plain.stats.stylized && plain.stats.seg_ms > 0.0 && plain.stats.pre_ms > 0.0);
        CHECK(is_rgb(plain.out, kFarX, kFarY, 0, 255, 0));
        CHECK(is_rgb(plain.out, 5, 5, 0, 255, 0, 40)); // the photo's own background
        CHECK(block_diff(plain.out, frame, kFaceX, kFaceY, kFaceW, kFaceH) < 1.0);
        CHECK(p.take_runtime_warning().empty());
    }

    // An animated backdrop moves with the capture time; the person stays put.
    {
        const RenderSettings aurora = backdrop_settings("aurora", false);
        const Result a = run(p, frame, 10'000, aurora);
        const Result b = run(p, frame, 10'040, aurora);
        const Result c = run(p, frame, 16'000, aurora);
        CHECK(a.stats.backdrop && c.stats.backdrop);
        CHECK(block_diff(a.out, c.out, 660, 20, 200, 200) > 1.0);
        CHECK(block_diff(a.out, b.out, 660, 20, 200, 200) < block_diff(a.out, c.out, 660, 20, 200, 200));
        CHECK(block_diff(a.out, c.out, kFaceX, kFaceY, kFaceW, kFaceH) < 1.0);
    }

    // Face smoothing alone: only the face changes.
    {
        RenderSettings beauty;
        beauty.stylize = false;
        beauty.beauty = 1.0f;
        beauty.beauty_detail = 0.0f;
        const Result r = run(p, frame, 20'000, beauty);
        CHECK(r.stats.smoothed == 1 && r.stats.pre_applied && !r.stats.backdrop && !r.stats.stylized);
        CHECK(r.stats.detect_ms > 0.0);
        CHECK(block_diff(r.out, frame, kFaceX, kFaceY, kFaceW, kFaceH) > 0.3);
        CHECK(block_diff(r.out, frame, 660, 0, 200, 400) == 0.0);
        CHECK(block_diff(r.out, frame, 0, 0, 120, 100) == 0.0);
        // Out-of-range and non-finite strengths are harmless.
        beauty.beauty = std::numeric_limits<float>::quiet_NaN();
        const Result nan = run(p, frame, 20'040, beauty);
        CHECK(nan.out.data == frame.data && nan.stats.smoothed == 0);
    }

    // A face style on top: the head is drawn from the pre-processed frame and
    // with --background original the backdrop shows as it is.
    {
        RenderSettings settings = backdrop_settings("#00ff00", true);
        settings.background_stylized = false;
        settings.beauty = 0.6f;
        const Result r = run(p, frame, 30'000, settings);
        CHECK(r.stats.stylized && r.stats.faces == 1 && r.stats.backdrop && r.stats.smoothed == 1);
        CHECK(is_rgb(r.out, kFarX, kFarY, 0, 255, 0));
        CHECK(block_diff(r.out, plain.out, kFaceX, kFaceY, kFaceW, kFaceH) > 3.0);
        // The strength blend is with the pre-processed frame, never the room.
        settings.strength = 0.5f;
        settings.background_stylized = true;
        const Result half = run(p, frame, 30'040, settings);
        CHECK(half.stats.stylized && half.stats.background_stylized);
        const uint8_t* px = pixel(half.out, kFarX, kFarY);
        CHECK(px[1] > px[0] + 60 && px[1] > px[2] + 60); // still clearly the green backdrop
        // Eyes only: everything but the eyes is the pre-processed frame.
        settings.strength = 1.0f;
        settings.eyes_only = true;
        settings.beauty = 0.0f;
        const Result eyes = run(p, frame, 30'080, settings);
        CHECK(eyes.stats.stylized && eyes.stats.eyes_only && eyes.stats.faces == 1 && eyes.stats.backdrop);
        CHECK(is_rgb(eyes.out, kFarX, kFarY, 0, 255, 0));
        CHECK(block_diff(eyes.out, plain.out, 300, 330, 60, 60) < 1.5); // shoulder / hair: untouched
    }

    // No mask, no room: a failing segmenter leaves the backdrop alone on screen,
    // and neither a face style nor the smoothing draws a face onto it.
    {
        std::atomic<bool> fail{true};
        ProcessorOptions opt = cpu_options();
        opt.segmenter_fault = [&fail] { return fail.load(); };
        FrameProcessor q(store, opt);
        load(q, frame);
        RenderSettings settings = backdrop_settings("#00ff00", true);
        settings.background_stylized = false;
        settings.beauty = 1.0f;
        const Result r = run(q, frame, 1000, settings);
        CHECK(r.stats.backdrop && r.stats.backdrop_only && r.stats.faces == 0 && r.stats.smoothed == 0);
        for (const uint8_t* px = r.out.data.data(); px < r.out.data.data() + r.out.data.size(); px += 3) {
            if (px[0] != 0 || px[1] != 255 || px[2] != 0) {
                CHECK(false && "a pixel of the real frame got through");
                break;
            }
        }
        CHECK(q.take_runtime_warning().find("backdrop only") != std::string::npos);
        // Blur has nothing but the camera picture: without a mask all of it is blurred.
        const Result blur = run(q, frame, 1040, backdrop_settings("blur", false));
        CHECK(blur.stats.backdrop_only);
        CHECK(block_diff(blur.out, frame, kFaceX, kFaceY, kFaceW, kFaceH) > 2.0);
        // The mask comes back with the segmenter.
        fail.store(false);
        const Result ok = run(q, frame, 1080, backdrop_settings("#00ff00", false));
        CHECK(!ok.stats.backdrop_only);
        CHECK(block_diff(ok.out, frame, kFaceX, kFaceY, kFaceW, kFaceH) < 1.0);
    }

    // The matting network, asked for by name, on the CPU.
    {
        ProcessorOptions opt = cpu_options();
        opt.matting_model = "matting_large";
        opt.backdrop_required = true;
        FrameProcessor q(store, opt);
        std::string err;
        CHECK(q.load_base(err));
        CHECK(err.empty());
        CHECK(q.segmenter_label().find("matting_large") != std::string::npos);
        CHECK(q.active_style() == nullptr);
        // Without a style loaded "stylize" has nothing to do: plain virtual background.
        const Result r = run(q, frame, 1000, backdrop_settings("#00ff00", true));
        CHECK(r.stats.backdrop && !r.stats.backdrop_only && !r.stats.stylized);
        CHECK(is_rgb(r.out, kFarX, kFarY, 0, 255, 0));
        CHECK(is_rgb(r.out, 5, 5, 0, 255, 0, 40));
        CHECK(block_diff(r.out, frame, kFaceX, kFaceY, kFaceW, kFaceH) < 1.0);
    }
    {
        ProcessorOptions opt = cpu_options();
        opt.matting_model = "no_such_model";
        opt.backdrop_required = true;
        FrameProcessor q(store, opt);
        std::string err;
        CHECK(!q.load_base(err));
        CHECK(err.find("unknown matting model 'no_such_model'") != std::string::npos);
        // Not required: the processor loads, and says why there is no backdrop.
        opt.backdrop_required = false;
        FrameProcessor soft(store, opt);
        err.clear();
        CHECK(soft.load_base(err));
        CHECK(!soft.backdrop_available());
        CHECK(soft.backdrop_unavailable_reason().find("no_such_model") != std::string::npos);
        // A backdrop that is requested anyway still hides the room.
        const Result r = run(soft, frame, 1000, backdrop_settings("#00ff00", false));
        CHECK(r.stats.backdrop_only && is_rgb(r.out, kFaceX, kFaceY, 0, 255, 0));
    }

    // An image backdrop is cover-fitted; without pixels the fallback colour shows.
    {
        ProcessorOptions opt = cpu_options();
        FrameProcessor q(store, opt);
        std::string err;
        CHECK(q.load_base(err));
        CHECK(!q.has_backdrop_image());
        FrameRGB red;
        red.width = 8;
        red.height = 8;
        red.data.assign(8 * 8 * 3, 0);
        for (size_t i = 0; i < red.data.size(); i += 3) {
            red.data[i] = 200;
        }
        FrameRGB broken = red;
        broken.data.pop_back();
        CHECK(!q.set_backdrop_image(broken));
        CHECK(q.set_backdrop_image(red));
        CHECK(q.has_backdrop_image());
        const Result r = run(q, frame, 1000, backdrop_settings("./room.jpg", false));
        CHECK(r.stats.backdrop && is_rgb(r.out, kFarX, kFarY, 200, 0, 0, 2));
    }
}

// --- With --bg-every > 1 the stylized background of an earlier frame is reused.
// A cached picture of the room must not be shown once a backdrop is requested
// (and the backdrop must not linger after it is switched off).
void test_backdrop_drops_background_cache(const ModelStore& store, const FrameRGB& frame) {
    constexpr int kFarX = 860, kFarY = 30;
    ProcessorOptions opt = cpu_options();
    opt.bg_every = 8;
    FrameProcessor p(store, opt);
    load(p, frame);
    RenderSettings room;
    RenderSettings green = backdrop_settings("#00ff00", true);
    const auto is_green = [&](const Result& r) {
        const uint8_t* px = pixel(r.out, kFarX, kFarY);
        return px[1] > px[0] + 60; // the style shifts the hue, the room is gray there
    };
    int64_t t = 1000;
    for (int i = 0; i < 2; ++i, t += 40) {
        const Result r = run(p, frame, t, room);
        CHECK(r.stats.stylized && r.stats.background_stylized && !is_green(r));
    }
    // Frame 2 of 8: the cache from frame 0 still shows the room.
    for (int i = 0; i < 2; ++i, t += 40) {
        const Result r = run(p, frame, t, green);
        CHECK(r.stats.stylized && r.stats.background_stylized && r.stats.backdrop);
        CHECK(is_green(r));
    }
    // Another backdrop, and none at all, show at once as well.
    {
        const Result r = run(p, frame, t, backdrop_settings("#ff0000", true));
        const uint8_t* px = pixel(r.out, kFarX, kFarY);
        CHECK(px[0] > px[1] + 60);
        t += 40;
    }
    {
        const Result r = run(p, frame, t, room);
        const uint8_t* px = pixel(r.out, kFarX, kFarY);
        CHECK(!r.stats.backdrop && std::abs(px[0] - px[1]) < 40 && std::abs(px[0] - px[2]) < 40);
    }
}

// --- Live control of the pre-style stage.
void test_live_backdrop_control(const ModelStore& store, const FrameRGB& frame) {
    const auto request = [](const char* backdrop) {
        ControlRequest r;
        r.backdrop = std::string(backdrop);
        return r;
    };
    {
        FrameProcessor processor(store, cpu_options());
        std::string err;
        CHECK(processor.load_base(err));
        const std::vector<std::string> choices = backdrop_choices(processor);
        CHECK(choices.size() == backdrop_registry().size());
        CHECK(choices.front() == "none" && choices[1] == "blur");

        LiveOptions lopt;
        lopt.always_process = true;
        RenderSettings initial;
        initial.stylize = false;
        LivePipeline live(processor, nullptr, nullptr, lopt, initial);
        CHECK(live.status().backdrop == "none" && live.status().beauty == 0.0f);

        live.apply_control(request("sakura"));
        CHECK(live.status().backdrop == "sakura");
        CHECK(live.telemetry_json(30.0).find("\"backdrop\":\"sakura\"") != std::string::npos);
        live.apply_control(request("#0a0B0c"));
        CHECK(live.status().backdrop == "#0a0b0c");
        live.apply_control(request("blur:2.5"));
        CHECK(live.status().backdrop == "blur:2.5");
        CHECK(live.take_messages().empty());

        // Never a file, whatever got past the HTTP layer; "image" needs --backdrop <file>.
        for (const char* bad : {"room.jpg", "/etc/passwd", "../x", "image", "nonsense", "blur:99"}) {
            live.apply_control(request(bad));
            CHECK(live.status().backdrop == "blur:2.5");
            const std::vector<std::string> notes = live.take_messages();
            CHECK(notes.size() == 1 && notes[0].rfind("ignored backdrop request: ", 0) == 0);
        }
        live.apply_control(request("off"));
        CHECK(live.status().backdrop == "none");

        ControlRequest beauty;
        beauty.beauty = 0.7f;
        beauty.beauty_detail = 0.1f;
        live.apply_control(beauty);
        CHECK(live.status().beauty == 0.7f && live.status().beauty_detail == 0.1f);
        const std::string json = live.telemetry_json(30.0);
        for (const char* key : {"\"beauty\":0.7", "\"beauty_detail\":0.1", "\"seg_ms\":", "\"pre_ms\":",
                                "\"backdrop_only\":false"}) {
            CHECK(json.find(key) != std::string::npos);
        }

        // Frames flow with the stage on and stylization off, and report their cost.
        live.apply_control(request("green"));
        live.start();
        for (int i = 0; i < 100 && live.status().frames < 3; ++i) {
            PipelineFrame f;
            f.rgb = frame;
            f.t_ms = now_ms();
            live.submit(f);
            sleep_ms(50);
        }
        const LiveStatus st = live.status();
        CHECK(st.frames >= 3 && st.stylized_frames >= 3);
        CHECK(st.seg_ms > 0.0 && st.avg_seg_ms > 0.0 && st.avg_pre_ms > 0.0 && st.stylize_ms > 0.0);
        CHECK(st.faces == 1 && !st.backdrop_only);
        live.stop();
    }
    {
        // The picture given on the command line can be switched back to by name.
        FrameProcessor processor(store, cpu_options());
        std::string err;
        CHECK(processor.load_base(err));
        FrameRGB image;
        image.width = 4;
        image.height = 4;
        image.data.assign(4 * 4 * 3, 77);
        CHECK(processor.set_backdrop_image(image));
        CHECK(backdrop_choices(processor).back() == "image");
        RenderSettings initial;
        initial.backdrop.kind = BackdropKind::Image;
        initial.backdrop.path = "/somewhere/private/room.jpg";
        LivePipeline live(processor, nullptr, nullptr, LiveOptions{}, initial);
        CHECK(live.status().backdrop == "image"); // the path is never published
        CHECK(live.telemetry_json(0.0).find("private") == std::string::npos);
        live.apply_control(request("blur"));
        CHECK(live.status().backdrop == "blur");
        live.apply_control(request("image"));
        CHECK(live.status().backdrop == "image");
        CHECK(live.take_messages().empty());
    }
    {
        // No segmenter: every backdrop but "off" is refused, with the reason.
        ProcessorOptions opt = cpu_options();
        opt.load_segmenter = false;
        FrameProcessor processor(store, opt);
        std::string err;
        CHECK(processor.load_base(err));
        CHECK(backdrop_choices(processor).empty());
        LivePipeline live(processor, nullptr, nullptr, LiveOptions{}, RenderSettings{});
        live.apply_control(request("sakura"));
        CHECK(live.status().backdrop == "none");
        const std::vector<std::string> notes = live.take_messages();
        CHECK(notes.size() == 1 && notes[0].find("no virtual background in this run") != std::string::npos);
        live.apply_control(request("off"));
        CHECK(live.take_messages().empty());
    }
}

int main() {
    const fs::path tmp = fs::temp_directory_path() / ("anime-cam-pipeline-test-" + std::to_string(::getpid()));
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp);

    const ModelStore store(ANIMECAM_MODELS_DIR, nullptr);
    const FrameRGB frame = make_face_frame();

    test_live_idle_flag(store);
    test_failed_style_load_is_not_retried(tmp, frame);
    test_superseded_style_load_is_dropped(store, frame);
    test_mirror_flip_resets_tracking(store, frame);
    test_background_cache_dropped_when_switched_off(store, frame);
    test_slow_frames_are_not_a_resume(store, frame);
    test_inference_failure_recovery(store, frame);
    test_eyes_only_region(store, frame);
    test_unavailable_style_requests(tmp, frame);
    test_backdrop_and_beauty(store, frame);
    test_backdrop_drops_background_cache(store, frame);
    test_live_backdrop_control(store, frame);

    fs::remove_all(tmp, ec);
    std::cout << "pipeline_test: OK\n";
    return 0;
}
