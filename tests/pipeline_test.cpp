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

void load(FrameProcessor& p, const FrameRGB& frame, const char* style = "anime") {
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

// --- A style whose model is missing is loaded (and reported) once, not again
// on every frame that still asks for it.
void test_failed_style_load_is_not_retried(const fs::path& tmp, const FrameRGB& frame) {
    const fs::path dir = tmp / "partial-models";
    fs::create_directories(dir);
    for (const char* name : {"scrfd_2.5g_kps.ncnn.param", "scrfd_2.5g_kps.ncnn.bin", "dctnet_anime_h.ncnn.param",
                             "dctnet_anime_h.ncnn.bin", "dctnet_anime_bg.ncnn.param", "dctnet_anime_bg.ncnn.bin",
                             "dctnet_alpha_288.gray"}) {
        fs::create_symlink(fs::path(ANIMECAM_MODELS_DIR) / name, dir / name);
    }
    const ModelStore store(dir.string(), nullptr);
    FrameProcessor p(store, cpu_options());
    load(p, frame);
    const StyleInfo* anime = find_style("anime");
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
        CHECK(p.active_style() == anime);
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
    settings.style = anime;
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

// --- anime -> 3d -> anime before 3d finished loading: 3d is never shown.
void test_superseded_style_load_is_dropped(const ModelStore& store, const FrameRGB& frame) {
    FrameProcessor p(store, cpu_options());
    load(p, frame);
    const StyleInfo* anime = find_style("anime");
    const StyleInfo* other = find_style("3d");
    CHECK(other != nullptr);

    RenderSettings settings;
    settings.style = other;
    int64_t t = 0;
    run(p, frame, t += 33, settings);
    CHECK(p.style_loading());
    CHECK(p.active_style() == anime);

    settings.style = anime; // changed my mind
    const auto deadline = Clock::now() + std::chrono::seconds(60);
    while (p.style_loading() && Clock::now() < deadline) {
        sleep_ms(10);
        run(p, frame, t += 33, settings);
        CHECK(p.active_style() == anime);
    }
    CHECK(!p.style_loading()); // and no reload of anime was started either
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
        CHECK(p.active_style() == anime || p.active_style() == third);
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
    CHECK(p.take_recovery_notice().find("reloading style 'anime'") != std::string::npos);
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
    CHECK(p.active_style() == find_style("anime"));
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
    for (const char* style : {"anime", "paint"}) {
        FrameProcessor p(store, cpu_options());
        load(p, frame, style);
        const Result face = run(p, frame, 1000, RenderSettings{});
        CHECK(face.stats.stylized && face.stats.faces == 1 && !face.stats.eyes_only);
        const Box face_box = changed_box(face.out, frame, 24);

        const Result got = run(p, frame, 1033, eyes);
        CHECK(got.stats.stylized && got.stats.faces == 1);
        CHECK(got.stats.eyes_only && !got.stats.full_frame);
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
        if (std::string(style) == "anime") {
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
        CHECK(p.load(*find_style("anime"), false, frame.width, frame.height, err));
        const Result r = run(p, frame, 0, eyes);
        CHECK(r.stats.faces == 1 && r.stats.eyes_only && !r.stats.background_stylized);
        CHECK(p.stylizer_label().find(" + ") == std::string::npos);
    }
}

// --- The optional external full-frame style on a machine that does not have it.
void test_external_style_missing(const FrameRGB& frame) {
    const ModelStore store(ANIMECAM_MODELS_DIR, std::vector<std::string>{});
    const StyleInfo* ghibli = find_style("ghibli");
    CHECK(ghibli != nullptr);
    CHECK(!store.style_available(*ghibli));
    CHECK(store.style_available(*find_style("anime")));
    CHECK(store.style_available(*find_style("paint")));
    const std::string why = store.style_missing_error(*ghibli);
    CHECK(why.find("style 'ghibli' needs an external model that is not installed") == 0);
    CHECK(why.find("run tools/convert/fetch_ghibli.sh") != std::string::npos);
    CHECK(why.find("agv3_ghibli_c1.ncnn.param/.bin") != std::string::npos);

    {
        FrameProcessor p(store, cpu_options());
        std::string err;
        CHECK(!p.load(*ghibli, true, frame.width, frame.height, err));
        CHECK(err == why);
        CHECK(p.active_style() == nullptr);
    }
    // Live: the control request is ignored with a message; nothing is loaded.
    {
        FrameProcessor p(store, cpu_options());
        load(p, frame);
        RenderSettings initial;
        initial.style = find_style("anime");
        LivePipeline live(p, nullptr, nullptr, LiveOptions{}, initial);
        ControlRequest request;
        request.style = "ghibli";
        request.region = "eyes";
        live.apply_control(request);
        LiveStatus st = live.status();
        CHECK(st.style == "anime" && !st.loading);
        CHECK(st.eyes_only); // the rest of the request still applies
        CHECK(live.telemetry_json(0.0).find("\"region\":\"eyes\"") != std::string::npos);
        std::vector<std::string> messages = live.take_messages();
        CHECK(messages.size() == 1);
        CHECK(messages[0].find("ignored style request: style 'ghibli' needs an external model") == 0);
        CHECK(messages[0].find("fetch_ghibli.sh") != std::string::npos);

        request = ControlRequest{};
        request.region = "nose";
        live.apply_control(request);
        CHECK(live.status().eyes_only); // unchanged
        messages = live.take_messages();
        CHECK(messages.size() == 1 && messages[0].find("ignored unknown region 'nose'") == 0);
        request.region = "face";
        live.apply_control(request);
        CHECK(!live.status().eyes_only);
        CHECK(live.telemetry_json(0.0).find("\"region\":\"face\"") != std::string::npos);
        CHECK(live.take_messages().empty());
    }
}

// --- ... and with the model, when it is installed (the process environment is
// searched like the application does; skipped cleanly otherwise).
void test_full_frame_style(const ModelStore& store, const FrameRGB& frame) {
    const StyleInfo* ghibli = find_style("ghibli");
    if (!store.style_available(*ghibli)) {
        std::cout << "pipeline_test: ghibli model not installed, skipping the full-frame style test\n";
        return;
    }
    // 896x427 at the style's default width 512 is 512x244 -> 512x248 (multiple of 8).
    ProcessorOptions opt = cpu_options();
    opt.bg_width = 256;            // the global default does not apply ...
    opt.bg_width_explicit = false; // ... unless the user gave it
    FrameProcessor p(store, opt);
    load(p, frame, "ghibli");
    CHECK(p.stylizer_label().find(" + ") == std::string::npos); // one network
    CHECK(p.backend_label().find("CPU") == 0);

    RenderSettings settings;
    settings.eyes_only = true;            // ignored by a full-frame style
    settings.background_stylized = false; // ditto
    const Result a = run(p, frame, 1000, settings);
    CHECK(a.stats.stylized && a.stats.full_frame);
    CHECK(a.stats.background_stylized && !a.stats.eyes_only);
    CHECK(a.stats.faces == 0);
    CHECK(a.stats.detect_ms == 0.0 && a.stats.head_ms == 0.0); // no detector, no head model
    CHECK(a.stats.bg_ms > 0.0);
    CHECK(a.out.width == frame.width && a.out.height == frame.height);
    CHECK(mean_abs_diff(a.out, frame) > 3.0);
    // The whole picture is redrawn, also far away from the face (the gray canvas
    // on the right stays flat, so look at the photo's own corner).
    CHECK(region_diff(a.out, frame, 0, 0, 120, 120).inside > 1.0);

    // Deterministic, and strength blends the whole frame.
    const Result b = run(p, frame, 1033, settings);
    CHECK(mean_abs_diff(a.out, b.out) < 0.01);
    RenderSettings half = settings;
    half.strength = 0.5f;
    const Result weak = run(p, frame, 1066, half);
    const double full_d = mean_abs_diff(a.out, frame);
    const double weak_d = mean_abs_diff(weak.out, frame);
    CHECK(weak_d > full_d * 0.4 && weak_d < full_d * 0.6);

    // An explicit --bg-width wins over the style's default: a different input
    // size gives a (slightly) different picture.
    ProcessorOptions narrow = cpu_options();
    narrow.bg_width = 256;
    narrow.bg_width_explicit = true;
    FrameProcessor q(store, narrow);
    load(q, frame, "ghibli");
    const Result c = run(q, frame, 1000, settings);
    CHECK(c.stats.full_frame && c.stats.stylized);
    CHECK(mean_abs_diff(c.out, a.out) > 0.5);

    // Live switch to a face style and back: tracking restarts at once (no
    // stale placement, no fade-in), like after a pause.
    RenderSettings anime;
    anime.style = find_style("anime");
    int64_t t = 2000;
    Result r = run(p, frame, t, anime);
    for (int i = 0; i < 600 && p.active_style() != anime.style; ++i) {
        sleep_ms(20);
        t += 20;
        r = run(p, frame, t, anime);
        CHECK(r.stats.stylized);
    }
    CHECK(p.active_style() == anime.style);
    r = run(p, frame, t + 20, anime);
    CHECK(!r.stats.full_frame && r.stats.faces == 1 && r.stats.detect_ms > 0.0);
    FrameProcessor fresh(store, cpu_options());
    load(fresh, frame);
    // (p's --bg-width is 256 like the fresh one's, and it is not "explicit":
    // anime has no default of its own.)
    const Result want = run(fresh, frame, 1000, RenderSettings{});
    CHECK(mean_abs_diff(r.out, want.out) < 0.05);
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
    test_external_style_missing(frame);
    test_full_frame_style(store, frame);

    fs::remove_all(tmp, ec);
    std::cout << "pipeline_test: OK\n";
    return 0;
}
