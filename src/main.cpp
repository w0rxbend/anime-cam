// anime-cam: webcam -> face detection -> anime / cartoon stylization (ncnn Vulkan)
// -> MJPEG server for OBS and an optional v4l2loopback virtual camera.
//
// Thread topology (live modes):
//   MAIN   capture (V4L2 or --test-source), HTTP control, telemetry, status line
//   VISION FrameProcessor: detect, track, stylize background + faces, composite
//   SINK   JPEG encode -> StreamServer, write to the loopback device
// plus the FrameProcessor's background-model helper and style-loader threads.
#include "app_config.hpp"
#include "capture/capture_health.hpp"
#include "capture/jpeg_file.hpp"
#include "capture/v4l2_camera.hpp"
#include "capture/v4l2_output.hpp"
#include "cli_runtime.hpp"
#include "core/format_utils.hpp"
#include "features/backdrop.hpp"
#include "features/image_ops.hpp"
#include "features/style_registry.hpp"
#include "pipeline/frame_processor.hpp"
#include "pipeline/live_pipeline.hpp"
#include "pipeline/model_store.hpp"
#include "pipeline/signal_mask.hpp"
#include "server/stream_server.hpp"
#include "vision/embedded_models.hpp"
#include "vision/gpu_info.hpp"
#include "vision/types.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cinttypes>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <iostream>
#include <memory>
#include <poll.h>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

static_assert(std::atomic<bool>::is_always_lock_free,
              "std::atomic<bool> must be always lock-free for async-signal-safe signal handling");
std::atomic<bool> g_stop{false};

void signal_handler(int) {
    g_stop.store(true, std::memory_order_relaxed);
}

bool stop_requested() {
    return g_stop.load(std::memory_order_relaxed);
}

void install_signal_handlers() {
    struct sigaction sa {};
    sa.sa_handler = signal_handler;
    sigemptyset(&sa.sa_mask);
    // No SA_RESTART: blocking stdin / V4L2 poll calls return promptly on SIGINT/SIGTERM.
    sa.sa_flags = 0;
    ::sigaction(SIGINT, &sa, nullptr);
    ::sigaction(SIGTERM, &sa, nullptr);

    struct sigaction ign {};
    ign.sa_handler = SIG_IGN;
    sigemptyset(&ign.sa_mask);
    ::sigaction(SIGPIPE, &ign, nullptr);
}

// Every fatal diagnostic goes to stderr in this one shape.
void report_error(std::string_view message) {
    std::cerr << "Error: " << message << "\n";
}

using Clock = std::chrono::steady_clock;

int64_t steady_now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now().time_since_epoch()).count();
}

void print_version() {
    const size_t embedded = acam::embedded_model_count();
    std::cout << acam::kAppName << " " << acam::app_version();
    if (embedded > 0) {
        std::cout << " (self-contained, " << embedded << " embedded models)\n";
    } else {
        std::cout << " (external models)\n";
    }
}

void print_styles(const acam::ModelStore& store) {
    std::cout << "Styles (--style <name>, or POST /api/control?style=<name>):\n";
    for (const acam::StyleInfo& s : acam::all_styles()) {
        const bool embedded = store.is_embedded(s.head_model) &&
                              (!s.has_background_model() || store.is_embedded(s.bg_model));
        std::string where;
        if (embedded) {
            where = "embedded: yes";
        } else if (store.style_available(s)) {
            where = "embedded: no (" + store.source_of(s.head_model) + ")";
        } else {
            where = "embedded: no (MISSING from " + store.models_dir() + ")";
        }
        std::printf("  %-13s %s%s\n", std::string(s.name).c_str(), std::string(s.description).c_str(),
                    s.name == acam::default_style().name ? " (default)" : "");
        const char* background = s.has_background_model() ? "yes" : "no (camera image is kept)";
        std::printf("  %-13s background model: %s | %s | licence: %s\n", "", background, where.c_str(),
                    std::string(s.licence).c_str());
    }
    std::cout << "Background modes (--background): stylized (default), original\n"
              << "Regions (--region): face (default), eyes (only the eyes are replaced; no background model)\n"
              << "Virtual backgrounds and face smoothing run before any style: see --list-backdrops\n"
              << std::flush;
}

void print_backdrops() {
    std::cout << "Virtual backgrounds (--backdrop <what>, or POST /api/control?backdrop=<what>):\n";
    for (const acam::BackdropInfo& b : acam::backdrop_registry()) {
        const std::string name = b.kind == acam::BackdropKind::None ? "off" : std::string(b.name);
        const char* tag = b.interactive ? " (animated, interactive)" : (b.animated ? " (animated)" : "");
        std::printf("  %-13s %s%s%s\n", name.c_str(), std::string(b.description).c_str(), tag,
                    b.kind == acam::BackdropKind::None ? " (default)" : "");
    }
    std::cout << "  blur:<n>      Blur with a strength of 0.1 (light) .. 4 (very strong); blur = blur:1\n"
              << "  #rrggbb       One solid colour; also green, blue, black, white, gray\n"
              << "                (over HTTP the '#' is written %23)\n"
              << "  <file.jpg>    A JPEG picture, scaled to cover the frame (command line only)\n"
              << "The backdrop is put behind you before the style runs, so the style redraws it too.\n"
              << "Person-mask networks (--matting-model): ";
    bool first = true;
    for (const char* stem : {acam::kMattingModelName, acam::kPersonSegModelName}) {
        std::cout << (first ? "" : ", ") << stem
                  << (acam::find_embedded_model(stem) != nullptr ? " (embedded: yes)" : " (embedded: no)");
        first = false;
    }
    std::cout << "\n"
              << "Animated backdrops loop every " << static_cast<int>(acam::kBackdropLoopSeconds) << " s.\n"
              << std::flush;
}

acam::InputWaitStatus wait_for_stdin_ready() {
    // Short slices so a stop request is noticed even if the signal arrived
    // just before poll() was entered.
    constexpr int kPollSliceMs = 100;
    while (!stop_requested()) {
        pollfd pfd{};
        pfd.fd = STDIN_FILENO;
        pfd.events = POLLIN;
        const int pr = ::poll(&pfd, 1, kPollSliceMs);
        if (pr > 0) {
            if ((pfd.revents & POLLNVAL) != 0 ||
                ((pfd.revents & POLLERR) != 0 && (pfd.revents & POLLIN) == 0)) {
                return acam::InputWaitStatus::Error;
            }
            return acam::InputWaitStatus::Ready;
        }
        if (pr < 0) {
            if (errno == EINTR) {
                continue;
            }
            return acam::InputWaitStatus::Error;
        }
    }
    return acam::InputWaitStatus::Interrupted;
}

bool select_live_device(const acam::AppConfig& cfg, std::string& chosen_path, std::string& err) {
    acam::DeviceSelectIO io{
        []() { return acam::list_video_devices(); },
        []() { return ::isatty(STDIN_FILENO) != 0; },
        []() { return wait_for_stdin_ready(); },
        []() { return stop_requested(); },
        &std::cin,
        &std::cout,
        cfg.loopback,
    };
    return acam::select_device(cfg.device, io, chosen_path, err);
}

// What --backdrop asked for: the parsed spec and, for a file, its pixels.
struct BackdropChoice {
    acam::BackdropSpec spec{};
    acam::FrameRGB image;
};

acam::ProcessorOptions make_processor_options(const acam::AppConfig& cfg, bool one_shot,
                                              const BackdropChoice& backdrop) {
    acam::ProcessorOptions opt;
    const bool backdrop_on = backdrop.spec.kind != acam::BackdropKind::None;
    opt.matting_model = cfg.matting_model;
    opt.load_segmenter = !one_shot || backdrop_on; // live: any backdrop may be switched on later
    opt.backdrop_required = backdrop_on;
    opt.backdrop_time = static_cast<double>(cfg.backdrop_time);
    opt.stylizer = acam::InferenceOptions{!cfg.use_cpu, cfg.gpu, !cfg.fp32, cfg.threads};
    if (cfg.detect_gpu && !cfg.use_cpu) {
        opt.detector = opt.stylizer;
    } else {
        // SCRFD at 320 px takes a few ms on two cores; keeping it off the GPU
        // leaves the Vulkan queue to the stylizers.
        opt.detector = acam::InferenceOptions{false, -1, true, std::min(2, cfg.threads)};
    }
    // validate_app_config() already reduced the name to a known one; anything
    // else would keep the default.
    acam::FaceModelKind kind = acam::FaceModelKind::Scrfd2_5gKps;
    (void)acam::parse_face_model_kind(cfg.face_model, kind);
    opt.face_model = kind;
    opt.face_size = cfg.face_size;
    opt.face_conf = cfg.face_conf;
    opt.detect_every = cfg.detect_every;
    opt.smoothing = cfg.smoothing;
    opt.max_faces = cfg.max_faces;
    opt.style_size = cfg.style_size;
    opt.bg_width = cfg.bg_width;
    opt.bg_every = cfg.bg_every;
    opt.threads = cfg.threads;
    opt.one_shot = one_shot;
    return opt;
}

// Rejects an unusable --gpu up front and tells the user when the GPU path is
// not available at all. Returns false (err set) only for a bad --gpu.
bool check_gpu_request(const acam::AppConfig& cfg, std::string& err) {
    if (cfg.use_cpu) {
        return true;
    }
    const int count = acam::vulkan_device_count();
    if (cfg.gpu >= 0 && !acam::vulkan_device_usable(cfg.gpu)) {
        err = "--gpu " + std::to_string(cfg.gpu) + " is not a usable Vulkan device (";
        if (count <= 0) {
            err += "no Vulkan devices found";
        } else {
            for (int i = 0; i < count; ++i) {
                err += (i > 0 ? ", " : "") + std::to_string(i) + ": " + acam::vulkan_device_name(i);
            }
        }
        err += ")";
        return false;
    }
    if (count <= 0) {
        std::cerr << "Warning: no Vulkan GPU found; running on the CPU, which is far from real time\n";
    }
    return true;
}

// The render settings the command line asks for: the only settings of --image
// mode, the initial ones of a live run.
acam::RenderSettings make_render_settings(const acam::AppConfig& cfg, const acam::StyleInfo& style,
                                          const BackdropChoice& backdrop) {
    acam::RenderSettings settings;
    settings.style = &style;
    settings.stylize = cfg.stylize;
    settings.strength = cfg.strength;
    settings.mirror = cfg.mirror;
    settings.background_stylized = (cfg.background == acam::kBackgroundStylized);
    settings.eyes_only = (cfg.region == acam::kRegionEyes);
    settings.backdrop = backdrop.spec;
    settings.beauty = cfg.beauty;
    settings.beauty_detail = cfg.beauty_detail;
    return settings;
}

// Hands a --backdrop picture to the processor; a no-op for every other kind.
// Prints the error itself.
bool install_backdrop_image(acam::FrameProcessor& processor, const BackdropChoice& backdrop) {
    if (backdrop.spec.kind != acam::BackdropKind::Image || processor.set_backdrop_image(backdrop.image)) {
        return true;
    }
    std::cerr << "Error: could not use " << backdrop.spec.path << " as a backdrop\n";
    return false;
}

// "sakura", "#00b140", "blur:2" ... and the file name for a picture.
std::string backdrop_text(const acam::BackdropSpec& spec) {
    return spec.kind == acam::BackdropKind::None ? std::string("off") : acam::backdrop_to_string(spec);
}

// ---------------------------------------------------------------------------
// One-shot --image mode
// ---------------------------------------------------------------------------

// Loads what the one-shot run needs: the whole style pipeline, or with
// --no-stylize only the detector and segmenter of the pre-style stage.
// Prints the error itself.
bool load_image_models(acam::FrameProcessor& processor, const acam::AppConfig& cfg,
                       const acam::StyleInfo& style, const acam::RenderSettings& settings, int width,
                       int height) {
    std::string err;
    const bool loaded =
        cfg.stylize ? processor.load(style, settings.background_stylized && !settings.eyes_only, width, height, err)
                    : processor.load_base(err);
    if (!loaded) {
        report_error(err);
    }
    return loaded;
}

void warn_if_no_face(const acam::AppConfig& cfg, const acam::FrameStats& stats) {
    if (cfg.stylize && stats.faces == 0) {
        std::cerr << "Warning: no face found in " << cfg.image_path
                  << (stats.background_stylized ? "; only the background model was applied\n"
                      : stats.backdrop          ? "; only the backdrop was applied\n"
                                                : "; the image is unchanged\n");
    } else if (cfg.beauty > 0.0f && stats.smoothed == 0) {
        std::cerr << "Warning: no face found in " << cfg.image_path << "; nothing was smoothed\n";
    }
}

void print_image_summary(const acam::AppConfig& cfg, const acam::StyleInfo& style, const BackdropChoice& backdrop,
                         const acam::FrameProcessor& processor, const acam::FrameRGB& out,
                         const acam::FrameStats& stats) {
    std::cout << "Wrote " << cfg.out_path << " (" << out.width << "x" << out.height << ", style "
              << (cfg.stylize ? style.name : std::string_view("off"));
    if (cfg.stylize) {
        std::cout << ", faces " << stats.faces << ", region " << (stats.eyes_only ? "eyes" : "face")
                  << ", background " << (stats.background_stylized ? "stylized" : "original");
    }
    if (backdrop.spec.kind != acam::BackdropKind::None) {
        std::cout << ", backdrop " << backdrop_text(backdrop.spec);
    }
    if (cfg.beauty > 0.0f) {
        std::cout << ", smoothed faces " << stats.smoothed;
    }
    if (cfg.stylize) {
        std::cout << ", " << processor.backend_label();
    }
    std::cout << ")\n";
    if (cfg.verbose) {
        std::printf("Timings  : detect %.1f ms, mask %.1f ms, backdrop+smoothing %.1f ms, background %.1f ms, "
                    "head %.1f ms, composite %.1f ms, total %.1f ms\n",
                    stats.detect_ms, stats.seg_ms, stats.pre_ms, stats.bg_ms, stats.head_ms,
                    stats.composite_ms, stats.total_ms);
    }
    std::cout << std::flush;
}

int run_image_mode(const acam::AppConfig& cfg, const acam::ModelStore& store, const acam::StyleInfo& style,
                   const BackdropChoice& backdrop) {
    std::string err;
    acam::FrameRGB frame;
    if (!acam::load_jpeg_file(cfg.image_path, frame, err)) {
        report_error(err);
        return 1;
    }

    acam::FrameProcessor processor(store, make_processor_options(cfg, true, backdrop));
    const bool backdrop_on = backdrop.spec.kind != acam::BackdropKind::None;
    const bool pre_stage = backdrop_on || cfg.beauty > 0.0f;
    if (!install_backdrop_image(processor, backdrop)) {
        return 1;
    }
    const acam::RenderSettings settings = make_render_settings(cfg, style, backdrop);

    // A plain --no-stylize copy needs no model at all.
    if (cfg.stylize || pre_stage) {
        if (!load_image_models(processor, cfg, style, settings, frame.width, frame.height)) {
            return 1;
        }
        if (stop_requested()) {
            return 0;
        }
    }
    if (cfg.stylize) {
        if (!cfg.use_cpu && !processor.uses_vulkan()) {
            std::cerr << "Warning: Vulkan is not usable here; stylizing on the CPU\n";
        }
        if (cfg.verbose) {
            std::cout << "Detector : " << processor.detector_label() << "\n"
                      << "Stylizer : " << processor.stylizer_label() << "\n";
        }
    }
    if (cfg.verbose && backdrop_on) {
        std::cout << "Matting  : " << processor.segmenter_label() << "\n";
    }

    acam::FrameRGB out;
    acam::FrameStats stats;
    processor.process(frame, 0, settings, out, stats);
    const std::string warning = processor.take_runtime_warning();
    if (!warning.empty()) {
        report_error(warning);
        return 1;
    }
    warn_if_no_face(cfg, stats);
    if (!acam::save_jpeg_file(cfg.out_path, out, cfg.jpeg_quality, err)) {
        report_error(err);
        return 1;
    }
    if (!cfg.quiet) {
        print_image_summary(cfg, style, backdrop, processor, out, stats);
    }
    return 0;
}

// ---------------------------------------------------------------------------
// Live mode
// ---------------------------------------------------------------------------

// Scales `src` to exactly out_w x out_h, cropping the centre to keep the aspect.
bool fit_cover(const acam::FrameRGB& src, int out_w, int out_h, int threads, acam::FrameRGB& dst) {
    if (src.width <= 0 || src.height <= 0 || out_w <= 0 || out_h <= 0) {
        return false;
    }
    int crop_w = src.width;
    int crop_h = src.height;
    if (static_cast<int64_t>(src.width) * out_h > static_cast<int64_t>(src.height) * out_w) {
        crop_w = std::max(1, static_cast<int>(static_cast<int64_t>(src.height) * out_w / out_h));
    } else {
        crop_h = std::max(1, static_cast<int>(static_cast<int64_t>(src.width) * out_h / out_w));
    }
    const int x0 = (src.width - crop_w) / 2;
    const int y0 = (src.height - crop_h) / 2;
    dst.width = out_w;
    dst.height = out_h;
    dst.data.resize(static_cast<size_t>(out_w) * out_h * 3);
    const uint8_t* origin = src.data.data() + (static_cast<size_t>(y0) * src.width + x0) * 3;
    if (crop_w == out_w && crop_h == out_h) {
        for (int y = 0; y < out_h; ++y) {
            std::memcpy(dst.data.data() + static_cast<size_t>(y) * out_w * 3,
                        origin + static_cast<size_t>(y) * src.width * 3, static_cast<size_t>(out_w) * 3);
        }
        return true;
    }
    return acam::resize_bilinear_rgb(origin, crop_w, crop_h, src.width * 3, dst.data.data(), out_w, out_h,
                                     out_w * 3, threads);
}

// Writes `items` (anything convertible to std::string_view) as a JSON array of strings.
template <class Range>
void write_json_string_array(std::ostringstream& os, const Range& items) {
    os << "[";
    bool first = true;
    for (const auto& item : items) {
        if (!first) {
            os << ",";
        }
        first = false;
        acam::write_json_string(os, item);
    }
    os << "]";
}

// Random per-process token for the "instance" field of /api/status.
std::string make_instance_id() {
    std::random_device rd;
    const uint64_t value = (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd());
    char buf[17];
    std::snprintf(buf, sizeof(buf), "%016" PRIx64, value);
    return buf;
}

std::string build_info_json(const acam::AppConfig& cfg, const acam::ModelStore& store,
                            const acam::FrameProcessor& processor, const std::string& source,
                            const std::string& instance, int width, int height, int fps) {
    auto os = acam::make_json_stream(2);
    os << "{\"ok\":true,\"name\":\"" << acam::kAppName << "\",\"version\":";
    acam::write_json_string(os, acam::app_version());
    // Different in every run: a camera page that sees it change knows the server was
    // restarted and sends the settings of its URL again.
    os << ",\"instance\":";
    acam::write_json_string(os, instance);
    os << ",\"backend\":";
    acam::write_json_string(os, processor.backend_label());
    os << ",\"detector\":";
    acam::write_json_string(os, processor.detector_label());
    os << ",\"source\":";
    acam::write_json_string(os, source);
    os << ",\"width\":" << width << ",\"height\":" << height << ",\"fps\":" << fps << ",\"loopback\":";
    acam::write_json_string(os, cfg.loopback);
    // Only styles that can actually be switched to: the /camera page cycles
    // through this list, and a switch to a missing model is reverted.
    std::vector<std::string_view> available_styles;
    for (const acam::StyleInfo& s : acam::all_styles()) {
        if (store.style_available(s)) {
            available_styles.push_back(s.name);
        }
    }
    os << ",\"embedded_models\":" << acam::embedded_model_count() << ",\"styles\":";
    write_json_string_array(os, available_styles);
    // The browser-source page of each of them; the URL parameters are listed at /help.
    os << ",\"camera_urls\":{";
    for (size_t i = 0; i < available_styles.size(); ++i) {
        os << (i == 0 ? "" : ",");
        acam::write_json_string(os, available_styles[i]);
        os << ":";
        acam::write_json_string(os, "/camera/" + std::string(available_styles[i]));
    }
    os << "}";
    // "backdrops": what POST /api/control?backdrop= takes besides colours;
    // empty when the person segmenter could not be loaded.
    os << ",\"backgrounds\":";
    write_json_string_array(os, std::array{acam::kBackgroundStylized, acam::kBackgroundOriginal});
    os << ",\"regions\":";
    write_json_string_array(os, std::array{acam::kRegionFace, acam::kRegionEyes});
    os << ",\"backdrops\":";
    write_json_string_array(os, acam::backdrop_choices(processor));
    os << ",\"matting\":";
    acam::write_json_string(os, processor.segmenter_label());
    os << ",\"style_info\":" << acam::styles_json_array() << "}";
    return os.str();
}

class LiveApp {
public:
    LiveApp(const acam::AppConfig& cfg, const acam::ModelStore& store, const acam::StyleInfo& style,
            const BackdropChoice& backdrop)
        : cfg_(cfg), store_(store), style_(style), backdrop_(backdrop) {}

    int run() {
        if (!open_source()) {
            return stop_requested() ? 0 : 1;
        }
        if (!load_processor()) {
            return 1;
        }
        if (stop_requested()) {
            return 0;
        }
        if (!cfg_.use_cpu && !processor_->uses_vulkan()) {
            std::cerr << "Warning: Vulkan is not usable here; stylizing on the CPU (far from real time)\n";
        }
        if (!processor_->backdrop_available()) {
            std::cerr << "Warning: no virtual background in this run: "
                      << processor_->backdrop_unavailable_reason() << "\n";
        }
        if (!start_server() || !open_loopback()) {
            return 1;
        }

        acam::LiveOptions lopt;
        lopt.jpeg_quality = cfg_.jpeg_quality;
        lopt.max_frames = static_cast<uint64_t>(std::max(0, cfg_.max_frames));
        lopt.always_process = cfg_.max_frames > 0;
        pipeline_ = std::make_unique<acam::LivePipeline>(
            *processor_, cfg_.serve ? &server_ : nullptr, cfg_.loopback.empty() ? nullptr : &loopback_, lopt,
            make_render_settings(cfg_, style_, backdrop_));

        print_banner();
        pipeline_->start();
        const auto t_start = Clock::now();
        capture_loop();
        const double elapsed = std::chrono::duration<double>(Clock::now() - t_start).count();
        const acam::LiveStatus final_status = pipeline_->status();
        pipeline_->stop();
        if (cfg_.serve) {
            server_.stop();
        }
        loopback_.close();
        camera_.close();
        print_messages();
        print_summary(final_status, elapsed);
        return 0;
    }

private:
    bool open_source() {
        std::string err;
        if (!cfg_.test_source.empty()) {
            acam::FrameRGB image;
            if (!acam::load_jpeg_file(cfg_.test_source, image, err)) {
                report_error(err);
                return false;
            }
            if (!fit_cover(image, cfg_.width, cfg_.height, cfg_.threads, test_frame_)) {
                std::cerr << "Error: could not scale " << cfg_.test_source << " to " << cfg_.width << "x"
                          << cfg_.height << "\n";
                return false;
            }
            width_ = cfg_.width;
            height_ = cfg_.height;
            fps_ = cfg_.fps;
            source_label_ = "test-source:" + cfg_.test_source;
            return true;
        }
        if (!select_live_device(cfg_, device_path_, err)) {
            if (!stop_requested()) {
                report_error(err);
            }
            return false;
        }
        if (!camera_.open(device_path_, cfg_.width, cfg_.height, cfg_.fps, err)) {
            report_error(err);
            return false;
        }
        width_ = camera_.width();
        height_ = camera_.height();
        fps_ = camera_.fps();
        source_label_ = device_path_;
        return true;
    }

    // The three setup steps below print their own error and return false.

    bool load_processor() {
        processor_ = std::make_unique<acam::FrameProcessor>(store_, make_processor_options(cfg_, false, backdrop_));
        if (!install_backdrop_image(*processor_, backdrop_)) {
            return false;
        }
        if (!cfg_.quiet) {
            std::cout << "Loading models ...\n" << std::flush;
        }
        std::string err;
        if (!processor_->load(style_, true, width_, height_, err)) {
            report_error(err);
            return false;
        }
        return true;
    }

    // No-op with --no-server.
    bool start_server() {
        if (!cfg_.serve) {
            return true;
        }
        acam::ServerConfig scfg;
        scfg.host = cfg_.host;
        scfg.port = cfg_.port;
        scfg.snapshot_wait_ms = kSnapshotWaitMs;
        // Every registered style has its page; one whose models are missing reports that
        // in the page's debug HUD instead of answering 404.
        for (const acam::StyleInfo& s : acam::all_styles()) {
            scfg.camera_styles.emplace_back(s.name);
        }
        std::string err;
        bool started = false;
        {
            // The server's threads must not receive SIGINT/SIGTERM.
            acam::ScopedStopSignalMask sig_mask;
            started = server_.start(scfg, err);
        }
        if (!started) {
            report_error(err);
            return false;
        }
        server_.set_info_json(build_info_json(cfg_, store_, *processor_, source_label_, make_instance_id(),
                                              width_, height_, fps_));
        return true;
    }

    // No-op without --loopback.
    bool open_loopback() {
        if (cfg_.loopback.empty()) {
            return true;
        }
        if ((width_ % 2) != 0) {
            std::cerr << "Error: --loopback needs an even frame width (got " << width_ << ")\n";
            return false;
        }
        std::string err;
        if (!loopback_.open(cfg_.loopback, width_, height_, fps_, err)) {
            report_error(err);
            return false;
        }
        return true;
    }

    void print_banner() const {
        if (cfg_.quiet) {
            return;
        }
        if (cfg_.test_source.empty()) {
            std::cout << "Camera   : " << device_path_ << " (" << width_ << "x" << height_ << " @ " << fps_
                      << " FPS, " << camera_.pixel_format() << ")\n";
        } else {
            std::cout << "Source   : " << cfg_.test_source << " as a " << width_ << "x" << height_ << " @ "
                      << fps_ << " FPS test camera\n";
        }
        std::cout << "Backend  : " << processor_->backend_label() << "\n"
                  << "Style    : " << style_.name << " (region " << cfg_.region << ", background "
                  << (cfg_.region == acam::kRegionEyes ? "original" : cfg_.background.c_str())
                  << ", strength " << cfg_.strength << (cfg_.stylize ? "" : ", stylize OFF") << ")\n";
        if (backdrop_.spec.kind != acam::BackdropKind::None || cfg_.beauty > 0.0f) {
            std::cout << "Pre-style: backdrop " << backdrop_text(backdrop_.spec) << ", face smoothing ";
            if (cfg_.beauty > 0.0f) {
                std::cout << cfg_.beauty;
            } else {
                std::cout << "off";
            }
            std::cout << "\n";
        }
        if (cfg_.verbose) {
            std::cout << "Detector : " << processor_->detector_label() << "\n"
                      << "Matting  : " << processor_->segmenter_label() << "\n"
                      << "Stylizer : " << processor_->stylizer_label() << "\n"
                      << "Models   : " << store_.source_of(style_.head_model) << "\n";
        }
        if (!cfg_.loopback.empty()) {
            std::cout << "Loopback : " << loopback_.path() << " (" << loopback_.width() << "x"
                      << loopback_.height() << " YUYV)\n";
        }
        if (cfg_.serve) {
            if (!cfg_.host.starts_with("127.")) {
                std::cout << std::flush;
                std::cerr << "Warning: --host " << cfg_.host
                          << " lets anyone who can reach this port watch your camera and use the "
                             "controls; there is no login\n";
            }
            const std::string base = server_.base_url(); // ends with '/'
            std::cout << "OBS Browser Source : " << base << "camera/<style>   e.g. " << base << "camera/"
                      << style_.name << "?backdrop=sakura&beauty=0.5\n"
                      << "                     styles: " << acam::style_names_csv() << "; " << base
                      << "camera keeps the current one\n"
                      << "                     every setting is a URL parameter, listed at " << base << "help\n"
                      << "MJPEG stream       : " << base << "video    (snapshot: " << base << "snapshot.jpg)\n"
                      << "Control            : curl -X POST '" << base << "api/control?style=3d'   (status: "
                      << base << "api/state)\n";
        }
        std::cout << "Press Ctrl+C to stop.\n" << std::flush;
    }

    void print_messages() {
        if (!pipeline_) {
            return;
        }
        for (const std::string& m : pipeline_->take_messages()) {
            end_status_line();
            std::cerr << "Warning: " << m << "\n";
        }
    }

    void end_status_line() {
        if (status_line_open_) {
            std::cout << "\n" << std::flush;
            status_line_open_ = false;
        }
    }

    void print_status_line(const acam::LiveStatus& st) {
        if (cfg_.quiet) {
            return;
        }
        const bool tty = ::isatty(STDOUT_FILENO) != 0;
        const int64_t now = steady_now_ms();
        if (!tty) {
            if (!cfg_.verbose || now - last_status_ms_ < kLogStatusIntervalMs) {
                return;
            }
        } else if (now - last_status_ms_ < kTtyStatusIntervalMs) {
            return;
        }
        last_status_ms_ = now;
        char line[400];
        if (st.idle) {
            std::snprintf(line, sizeof(line), "[frame %6" PRIu64 "] idle - no viewer (capture %.0f FPS)",
                          st.frames, capture_fps_);
        } else {
            std::snprintf(line, sizeof(line),
                          "[frame %6" PRIu64 "] %4.1f FPS | detect %.1f mask %.1f pre %.1f bg %.1f head %.1f"
                          " mix %.1f = %.1f ms | %s%s%s%s%s | faces %d | viewers %d",
                          st.frames, st.fps, st.detect_ms, st.seg_ms, st.pre_ms, st.bg_ms, st.head_ms,
                          st.composite_ms, st.stylize_ms, st.stylize ? st.active_style.c_str() : "off",
                          (st.stylize && st.eyes_only) ? " eyes" : "", st.loading ? " (loading)" : "",
                          st.backdrop == "none" ? "" : (" + " + st.backdrop).c_str(),
                          st.beauty > 0.0f ? " + smoothing" : "", st.faces,
                          cfg_.serve ? server_.video_client_count() : 0);
        }
        if (tty) {
            std::printf("\r%s\033[K", line);
            status_line_open_ = true;
        } else {
            std::printf("%s\n", line);
        }
        std::fflush(stdout);
    }

    void print_summary(const acam::LiveStatus& st, double elapsed_sec) {
        end_status_line();
        if (cfg_.quiet) {
            return;
        }
        std::printf("Processed %" PRIu64 " frames in %.1f s", st.frames, elapsed_sec);
        if (st.frames > 0 && elapsed_sec > 0.0) {
            std::printf(" (%.1f FPS overall)", static_cast<double>(st.frames) / elapsed_sec);
        }
        std::printf("\n");
        if (st.stylized_frames > 0) {
            std::printf("Average per processed frame: detect %.1f ms, mask %.1f ms, backdrop+smoothing %.1f ms, "
                        "background %.1f ms, head %.1f ms, composite %.1f ms, total %.1f ms\n",
                        st.avg_detect_ms, st.avg_seg_ms, st.avg_pre_ms, st.avg_bg_ms, st.avg_head_ms,
                        st.avg_composite_ms, st.avg_total_ms);
        }
        std::fflush(stdout);
    }

    // Control, telemetry, messages and the status line; cheap enough to call
    // once per captured frame.
    void service() {
        if (cfg_.serve) {
            acam::ControlRequest request;
            if (server_.take_control(request)) {
                pipeline_->apply_control(request);
            }
        }
        const int64_t now = steady_now_ms();
        if (now - fps_window_start_ms_ >= kFpsWindowMs) {
            capture_fps_ = static_cast<double>(fps_window_frames_) * 1000.0 /
                           static_cast<double>(now - fps_window_start_ms_);
            fps_window_frames_ = 0;
            fps_window_start_ms_ = now;
        }
        if (now - last_telemetry_ms_ >= kTelemetryIntervalMs) {
            last_telemetry_ms_ = now;
            if (cfg_.serve) {
                server_.publish_state(pipeline_->telemetry_json(capture_fps_));
            }
            print_messages();
            print_status_line(pipeline_->status());
        }
    }

    void submit_frame() {
        frame_.t_ms = steady_now_ms();
        ++fps_window_frames_;
        pipeline_->submit(frame_);
    }

    // Sleeps while keeping the HTTP side alive; while the camera is gone the
    // last good frame is re-published twice a second so new viewers and
    // /snapshot.jpg still get a picture.
    bool wait_while_camera_lost(int64_t duration_ms) {
        const int64_t deadline = steady_now_ms() + std::max<int64_t>(0, duration_ms);
        for (;;) {
            if (stop_requested() || pipeline_->finished()) {
                return false;
            }
            service();
            const int64_t now = steady_now_ms();
            if (!last_good_.data.empty() && now - last_keepalive_ms_ >= kKeepaliveIntervalMs) {
                last_keepalive_ms_ = now;
                frame_.rgb = last_good_; // copy; reuses its capacity
                frame_.t_ms = now;
                pipeline_->submit(frame_);
            }
            const int64_t remaining = deadline - now;
            if (remaining <= 0) {
                return true;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(std::min(remaining, kSleepSliceMs)));
        }
    }

    // Never gives up: a camera that vanished (unplugged, suspended, grabbed by
    // another program) is retried forever with a capped backoff.
    void reopen_camera() {
        const int64_t now_ms = steady_now_ms();
        const acam::ReopenDecision plan = health_.plan_reopen(now_ms);
        const int64_t backoff_ms =
            plan.action == acam::ReopenAction::FatalExit ? kLostCameraRetryMs : plan.backoff_ms;
        camera_.close();
        if (!wait_while_camera_lost(backoff_ms)) {
            return;
        }
        std::string err;
        const bool opened = camera_.open(device_path_, cfg_.width, cfg_.height, cfg_.fps, err);
        if (stop_requested()) {
            return;
        }
        if (opened) {
            health_.record_reopen_success();
            end_status_line();
            std::cerr << "Info: reconnected camera " << device_path_ << " (" << camera_.width() << "x"
                      << camera_.height() << " @ " << camera_.fps() << " FPS, " << camera_.pixel_format()
                      << ")\n";
            return;
        }
        if (health_.record_reopen_failure(steady_now_ms())) {
            end_status_line();
            std::cerr << "Warning: camera " << device_path_ << " is unavailable (" << err
                      << "); still retrying\n";
        }
    }

    void capture_camera_frame() {
        if (health_.needs_reopen()) {
            reopen_camera();
            return;
        }
        std::string err;
        const int64_t t0 = steady_now_ms();
        if (camera_.grab_rgb(frame_.rgb, kGrabTimeoutMs, err)) {
            health_.record_success();
            last_good_ = frame_.rgb; // copy; reuses its capacity
            submit_frame();
            return;
        }
        if (stop_requested()) {
            return;
        }
        const int64_t now_ms = steady_now_ms();
        const acam::GrabFailureDecision decision =
            health_.classify_grab_failure(now_ms, now_ms - t0, camera_.disconnected());
        if (decision.should_log) {
            end_status_line();
            std::cerr << "Warning: V4L2 capture error (" << err << ")\n";
        }
        if (decision.action == acam::GrabFailureAction::Reopen) {
            reopen_camera();
            return;
        }
        if (decision.backoff_ms > 0) {
            wait_while_camera_lost(decision.backoff_ms);
        }
    }

    void capture_test_frame(Clock::time_point& next_tick) {
        const auto period = std::chrono::duration_cast<Clock::duration>(
            std::chrono::duration<double>(1.0 / std::max(1, fps_)));
        auto now = Clock::now();
        if (next_tick + std::chrono::seconds(1) < now) {
            next_tick = now; // fell far behind (suspend, debugger): do not burst
        }
        while (now < next_tick && !stop_requested()) {
            const auto remaining = next_tick - now;
            std::this_thread::sleep_for(
                std::min<Clock::duration>(remaining, std::chrono::milliseconds(kSleepSliceMs)));
            now = Clock::now();
        }
        next_tick += period;
        frame_.rgb = test_frame_; // copy; reuses its capacity
        submit_frame();
    }

    void capture_loop() {
        fps_window_start_ms_ = steady_now_ms();
        auto next_tick = Clock::now();
        const bool test_source = !cfg_.test_source.empty();
        while (!stop_requested() && !pipeline_->finished()) {
            service();
            if (test_source) {
                capture_test_frame(next_tick);
            } else {
                capture_camera_frame();
            }
        }
        if (cfg_.serve) {
            server_.publish_state(pipeline_->telemetry_json(capture_fps_));
        }
    }

    static constexpr int64_t kLostCameraRetryMs = 2000;
    static constexpr int kGrabTimeoutMs = 250;
    // Longest single sleep, so a stop request is acted on quickly.
    static constexpr int64_t kSleepSliceMs = 50;
    // While the camera is gone the last good frame is re-published this often.
    static constexpr int64_t kKeepaliveIntervalMs = 500;
    static constexpr int64_t kFpsWindowMs = 500; // capture FPS averaging window
    static constexpr int64_t kTelemetryIntervalMs = 250;
    static constexpr int64_t kTtyStatusIntervalMs = 250; // status line rewritten in place
    static constexpr int64_t kLogStatusIntervalMs = 2000; // one line each when stdout is not a terminal
    // Without a viewer a snapshot request starts its own frame; on the CPU
    // backend that frame takes seconds.
    static constexpr int kSnapshotWaitMs = 5000;

    const acam::AppConfig& cfg_;
    const acam::ModelStore& store_;
    const acam::StyleInfo& style_;
    const BackdropChoice& backdrop_;

    acam::V4L2Camera camera_;
    acam::CaptureHealth health_;
    std::string device_path_;
    std::string source_label_;
    acam::FrameRGB test_frame_;
    int width_ = 0;
    int height_ = 0;
    int fps_ = 30;

    acam::StreamServer server_;
    acam::V4L2Output loopback_;
    std::unique_ptr<acam::FrameProcessor> processor_;
    std::unique_ptr<acam::LivePipeline> pipeline_;

    acam::PipelineFrame frame_;
    acam::FrameRGB last_good_;
    int64_t last_keepalive_ms_ = 0;
    int64_t last_telemetry_ms_ = 0;
    int64_t last_status_ms_ = 0;
    int64_t fps_window_start_ms_ = 0;
    uint64_t fps_window_frames_ = 0;
    double capture_fps_ = 0.0;
    bool status_line_open_ = false;
};

int run(int argc, char** argv) {
    acam::AppConfig cfg;
    std::string err;
    if (!acam::parse_cli_args(argc, argv, cfg, err)) {
        report_error(err);
        return 2;
    }
    if (cfg.show_help) {
        acam::print_cli_help(argc > 0 ? argv[0] : nullptr);
        return 0;
    }
    if (cfg.show_version) {
        print_version();
        return 0;
    }
    const acam::ModelStore store(cfg.models_dir, argc > 0 ? argv[0] : nullptr);
    if (cfg.list_styles) {
        print_styles(store);
    }
    if (cfg.list_backdrops) {
        print_backdrops();
    }
    if ((cfg.list_styles || cfg.list_backdrops) && !cfg.list_devices) {
        return 0;
    }
    if (cfg.list_devices) {
        acam::print_devices(acam::list_video_devices());
        return 0;
    }

    const acam::StyleInfo* style = cfg.style.empty() ? &acam::default_style() : acam::find_style(cfg.style);
    if (style == nullptr) {
        std::cerr << "Error: unknown --style '" << cfg.style << "' (available: " << acam::style_names_csv()
                  << ")\n";
        return 2;
    }

    BackdropChoice backdrop;
    if (!acam::parse_backdrop(cfg.backdrop, backdrop.spec, err)) {
        std::cerr << "Error: --backdrop: " << err << "\n";
        return 2;
    }
    if (backdrop.spec.kind == acam::BackdropKind::Image &&
        !acam::load_jpeg_file(backdrop.spec.path, backdrop.image, err)) {
        std::cerr << "Error: --backdrop: " << err << " (a backdrop picture must be a JPEG file)\n";
        return 1;
    }

    install_signal_handlers();
    {
        // ncnn creates its Vulkan instance (and driver threads) on first use.
        acam::ScopedStopSignalMask sig_mask;
        if (!check_gpu_request(cfg, err)) {
            report_error(err);
            return 1;
        }
    }

    if (!cfg.image_path.empty()) {
        return run_image_mode(cfg, store, *style, backdrop);
    }
    LiveApp app(cfg, store, *style, backdrop);
    return app.run();
}

} // namespace

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& e) {
        report_error(e.what());
        return 1;
    } catch (...) {
        report_error("unexpected failure");
        return 1;
    }
}
