#include "app_config.hpp"

#include "core/format_utils.hpp"
#include "features/style_registry.hpp" // names of the --background / --region choices (header-only use)

#include <algorithm>
#include <arpa/inet.h>
#include <cstddef>
#include <iostream>
#include <netinet/in.h>
#include <string>
#include <string_view>
#include <thread>
#include <utility>

namespace acam {

namespace {

bool check_int_range(int value, int lo, int hi, const char* err_msg, std::string& err) {
    if (value < lo || value > hi) {
        err = err_msg;
        return false;
    }
    return true;
}

// Negated comparison so NaN can never pass.
bool check_float_range(float value, float lo, float hi, const char* err_msg, std::string& err) {
    if (!(value >= lo && value <= hi)) {
        err = err_msg;
        return false;
    }
    return true;
}

bool has_nul(std::string_view s) {
    return s.find('\0') != std::string_view::npos;
}

// Name token that additionally may not start with '-', so a forgotten value
// ("--style --mirror") is reported instead of silently eating the next flag.
bool is_cli_name(std::string_view s) {
    return is_name_token(s) && s.front() != '-';
}

bool validate_server_and_runtime(const AppConfig& cfg, std::string& err) {
    in_addr host_addr{};
    if (has_nul(cfg.host) || ::inet_pton(AF_INET, cfg.host.c_str(), &host_addr) != 1) {
        err = "Invalid --host (expected IPv4 address, e.g. 127.0.0.1): '" + cfg.host + "'";
        return false;
    }
    if (!check_int_range(cfg.port, 1, 65535, "Invalid --port (expected 1..65535)", err)) {
        return false;
    }
    if (!check_int_range(cfg.threads, 1, 64, "Invalid --threads (expected 1..64)", err)) {
        return false;
    }
    if (!check_int_range(cfg.gpu, -1, 63, "Invalid --gpu (expected device index 0..63, or -1 for default)", err)) {
        return false;
    }
    if (cfg.use_cpu && cfg.gpu != -1) {
        err = "Conflicting options: --cpu and --gpu cannot be combined";
        return false;
    }
    if (cfg.max_frames < 0) {
        err = "Invalid --max-frames (must be >= 0)";
        return false;
    }
    if (cfg.quiet && cfg.verbose) {
        err = "Conflicting options: --quiet and --verbose cannot be combined";
        return false;
    }
    return true;
}

bool validate_capture_config(const AppConfig& cfg, std::string& err) {
    if (cfg.width < 64 || cfg.width > 8192 || cfg.height < 64 || cfg.height > 8192) {
        err = "Invalid capture dimensions (--width and --height must be in 64..8192)";
        return false;
    }
    if (!check_int_range(cfg.fps, 1, 1000, "Invalid --fps (expected 1..1000)", err)) {
        return false;
    }
    return true;
}

bool validate_and_normalize_face_config(AppConfig& cfg, std::string& err) {
    if (cfg.face_model == "scrfd_2.5g_kps" || cfg.face_model == "scrfd_2.5g") {
        cfg.face_model = "scrfd_2.5g_kps";
    } else if (cfg.face_model == "scrfd_10g_kps" || cfg.face_model == "scrfd_10g") {
        cfg.face_model = "scrfd_10g_kps";
    } else {
        err = "Unsupported --face-model '" + cfg.face_model +
              "' (choose scrfd_2.5g_kps or scrfd_10g_kps)";
        return false;
    }
    if (!check_int_range(cfg.face_size, 160, 960, "Invalid --face-size (expected 160..960)", err)) {
        return false;
    }
    if (!check_float_range(cfg.face_conf, 0.05f, 0.99f, "Invalid --face-conf (expected 0.05..0.99)", err)) {
        return false;
    }
    if (!check_int_range(cfg.detect_every, 1, 10, "Invalid --detect-every (expected 1..10)", err)) {
        return false;
    }
    if (!check_float_range(cfg.smoothing, 0.0f, 4.0f, "Invalid --smoothing (expected 0..4)", err)) {
        return false;
    }
    if (!check_int_range(cfg.max_faces, 1, 4, "Invalid --max-faces (expected 1..4)", err)) {
        return false;
    }
    return true;
}

bool validate_style_config(const AppConfig& cfg, std::string& err) {
    // Names are only checked for syntax here; main validates them against the
    // style registry once the models are known.
    if (!cfg.style.empty() && !is_cli_name(cfg.style)) {
        err = "Invalid --style name (expected 1..64 characters from A-Z a-z 0-9 _ . -, not starting with '-')";
        return false;
    }
    if (cfg.background != kBackgroundStylized && cfg.background != kBackgroundOriginal) {
        err = "Invalid --background (choose stylized or original)";
        return false;
    }
    if (cfg.region != kRegionFace && cfg.region != kRegionEyes) {
        err = "Invalid --region (choose face or eyes)";
        return false;
    }
    if (!check_int_range(cfg.bg_width, 256, 1280, "Invalid --bg-width (expected 256..1280)", err)) {
        return false;
    }
    if (!check_int_range(cfg.bg_every, 1, 10, "Invalid --bg-every (expected 1..10)", err)) {
        return false;
    }
    if (cfg.style_size != 0 && (cfg.style_size < 128 || cfg.style_size > 1024)) {
        err = "Invalid --style-size (expected 0 for the model default, or 128..1024)";
        return false;
    }
    if (!check_float_range(cfg.strength, 0.0f, 1.0f, "Invalid --strength (expected 0..1)", err)) {
        return false;
    }
    return true;
}

// Longest --backdrop text accepted (it may be a file path).
constexpr size_t kMaxBackdropTextLength = 4096;

bool validate_prestage_config(const AppConfig& cfg, std::string& err) {
    // The backdrop text itself (preset, colour, file) is parsed by main, which
    // knows the backdrop registry.
    if (trim(cfg.backdrop).empty() || has_nul(cfg.backdrop) || cfg.backdrop.size() > kMaxBackdropTextLength) {
        err = "Invalid --backdrop (expected off, blur, #rrggbb, a preset name or a JPEG file)";
        return false;
    }
    if (!check_float_range(cfg.backdrop_time, 0.0f, 86400.0f, "Invalid --backdrop-time (expected 0..86400 seconds)",
                           err)) {
        return false;
    }
    if (!check_float_range(cfg.beauty, 0.0f, 1.0f, "Invalid --beauty (expected 0..1)", err)) {
        return false;
    }
    if (!check_float_range(cfg.beauty_detail, 0.0f, 1.0f, "Invalid --beauty-detail (expected 0..1)", err)) {
        return false;
    }
    if (cfg.matting_model != "auto" && cfg.matting_model != "matting_large" && cfg.matting_model != "pphumanseg") {
        err = "Unsupported --matting-model '" + cfg.matting_model + "' (choose auto, matting_large or pphumanseg)";
        return false;
    }
    return true;
}

// Accepts /dev/<something> or, as shorthand, a bare device number
// (--loopback 10 == /dev/video10), which is rewritten to the full path.
bool normalize_loopback_path(std::string& loopback) {
    constexpr std::string_view kDevPrefix = "/dev/";
    int idx = -1;
    if (parse_strict_int(loopback, idx)) {
        if (idx < 0) {
            return false;
        }
        loopback = "/dev/video" + std::to_string(idx);
        return true;
    }
    return !has_nul(loopback) && loopback.starts_with(kDevPrefix) && loopback.size() > kDevPrefix.size();
}

bool validate_and_normalize_output_config(AppConfig& cfg, std::string& err) {
    if (!check_int_range(cfg.jpeg_quality, 1, 100, "Invalid --jpeg-quality (expected 1..100)", err)) {
        return false;
    }
    if (cfg.out_path.empty() || has_nul(cfg.out_path)) {
        err = "Invalid --out path";
        return false;
    }
    if (has_nul(cfg.image_path) || has_nul(cfg.device) || has_nul(cfg.models_dir) ||
        has_nul(cfg.test_source)) {
        err = "Invalid path argument (embedded NUL byte)";
        return false;
    }
    if (!cfg.image_path.empty() && !cfg.test_source.empty()) {
        err = "Conflicting options: --image and --test-source cannot be combined";
        return false;
    }
    if (!cfg.test_source.empty() && !cfg.device.empty()) {
        err = "Conflicting options: --test-source replaces the camera, do not combine it with --device";
        return false;
    }
    if (!cfg.loopback.empty()) {
        if (!normalize_loopback_path(cfg.loopback)) {
            err = "Invalid --loopback (expected /dev/videoN or a device number): '" + cfg.loopback + "'";
            return false;
        }
        if (cfg.loopback == cfg.device) {
            err = "--device and --loopback must not be the same device (" + cfg.loopback + ")";
            return false;
        }
    }
    // One-shot --image mode never serves, so --no-server is harmless there.
    if (!cfg.serve && cfg.loopback.empty() && cfg.image_path.empty()) {
        err = "--no-server requires --loopback <device> (otherwise there is no output at all)";
        return false;
    }
    return true;
}

enum class FlagParseStatus {
    NotMatched,
    Matched,
    Error,
};

constexpr FlagParseStatus from_parse_ok(bool ok) noexcept {
    return ok ? FlagParseStatus::Matched : FlagParseStatus::Error;
}

// Options whose meaning depends on other flags; resolved after the whole
// command line has been read so flag order never matters.
struct DeferredCliOptions {
    bool has_out = false;
};

class CliArgCursor {
public:
    CliArgCursor(int argc, const char* const* argv, std::string& err)
        : argc_(argc), argv_(argv), err_(err) {}

    [[nodiscard]] bool has_next() const noexcept { return index_ < argc_; }

    // Precondition: has_next().
    [[nodiscard]] bool next_flag(std::string& flag) {
        if (argv_[index_] == nullptr) {
            err_ = "Invalid CLI argument (null entry)";
            return false;
        }
        flag = argv_[index_++];
        return true;
    }

    [[nodiscard]] bool need_val(const std::string& flag, std::string& out) {
        if (index_ >= argc_ || argv_[index_] == nullptr) {
            err_ = "Missing value for " + flag;
            return false;
        }
        out = argv_[index_++];
        return true;
    }

    [[nodiscard]] bool need_non_empty_val(const std::string& flag, std::string& out) {
        return need_val_unless(flag, out, [](const std::string& val) { return val.empty(); });
    }

    // Like need_non_empty_val, but whitespace alone counts as empty too.
    [[nodiscard]] bool need_non_blank_val(const std::string& flag, std::string& out) {
        return need_val_unless(flag, out, [](const std::string& val) { return trim(val).empty(); });
    }

    [[nodiscard]] bool parse_int(const std::string& flag, int& target) {
        std::string val;
        if (!need_val(flag, val)) return false;
        if (!parse_strict_int(val, target)) {
            err_ = "Invalid integer value for " + flag + ": '" + val + "'";
            return false;
        }
        return true;
    }

    [[nodiscard]] bool parse_float(const std::string& flag, float& target) {
        std::string val;
        if (!need_val(flag, val)) return false;
        if (!parse_strict_float(val, target)) {
            err_ = "Invalid numeric value for " + flag + ": '" + val + "'";
            return false;
        }
        return true;
    }

private:
    // `out` is only written when a value is present and not rejected.
    template <class IsRejected>
    bool need_val_unless(const std::string& flag, std::string& out, IsRejected is_rejected) {
        std::string val;
        if (!need_val(flag, val)) return false;
        if (is_rejected(val)) {
            err_ = "Empty value for " + flag;
            return false;
        }
        out = std::move(val);
        return true;
    }

    int argc_ = 0;
    const char* const* argv_ = nullptr;
    int index_ = 1;
    std::string& err_;
};

bool parse_switch_flag(const std::string& flag, AppConfig& cfg) {
    if (flag == "-l" || flag == "--list-devices") {
        cfg.list_devices = true;
    } else if (flag == "--list-styles") {
        cfg.list_styles = true;
    } else if (flag == "--list-backdrops") {
        cfg.list_backdrops = true;
    } else if (flag == "--stylize") {
        cfg.stylize = true;
    } else if (flag == "--no-stylize") {
        cfg.stylize = false;
    } else if (flag == "--mirror") {
        cfg.mirror = true;
    } else if (flag == "--no-mirror") {
        cfg.mirror = false;
    } else if (flag == "--no-server") {
        cfg.serve = false;
    } else if (flag == "--detect-gpu") {
        cfg.detect_gpu = true;
    } else if (flag == "--cpu") {
        cfg.use_cpu = true;
    } else if (flag == "--fp32") {
        cfg.fp32 = true;
    } else if (flag == "-q" || flag == "--quiet") {
        cfg.quiet = true;
    } else if (flag == "-v" || flag == "--verbose") {
        cfg.verbose = true;
    } else {
        return false;
    }
    return true;
}

FlagParseStatus parse_capture_flag(const std::string& flag, CliArgCursor& cursor,
                                   AppConfig& cfg, DeferredCliOptions& deferred) {
    if (flag == "-d" || flag == "--device") {
        return from_parse_ok(cursor.need_non_blank_val(flag, cfg.device));
    }
    if (flag == "--width") {
        return from_parse_ok(cursor.parse_int(flag, cfg.width));
    }
    if (flag == "--height") {
        return from_parse_ok(cursor.parse_int(flag, cfg.height));
    }
    if (flag == "--fps") {
        return from_parse_ok(cursor.parse_int(flag, cfg.fps));
    }
    if (flag == "--image") {
        return from_parse_ok(cursor.need_non_empty_val(flag, cfg.image_path));
    }
    if (flag == "--test-source") {
        return from_parse_ok(cursor.need_non_empty_val(flag, cfg.test_source));
    }
    if (flag == "--out") {
        if (!cursor.need_non_empty_val(flag, cfg.out_path)) return FlagParseStatus::Error;
        deferred.has_out = true;
        return FlagParseStatus::Matched;
    }
    return FlagParseStatus::NotMatched;
}

FlagParseStatus parse_style_flag(const std::string& flag, CliArgCursor& cursor, AppConfig& cfg) {
    if (flag == "--style") {
        return from_parse_ok(cursor.need_non_empty_val(flag, cfg.style));
    }
    if (flag == "--style-size") {
        return from_parse_ok(cursor.parse_int(flag, cfg.style_size));
    }
    if (flag == "--strength") {
        return from_parse_ok(cursor.parse_float(flag, cfg.strength));
    }
    if (flag == "--background") {
        return from_parse_ok(cursor.need_non_empty_val(flag, cfg.background));
    }
    if (flag == "--region") {
        return from_parse_ok(cursor.need_non_empty_val(flag, cfg.region));
    }
    if (flag == "--bg-width") {
        return from_parse_ok(cursor.parse_int(flag, cfg.bg_width));
    }
    if (flag == "--bg-every") {
        return from_parse_ok(cursor.parse_int(flag, cfg.bg_every));
    }
    if (flag == "--backdrop") {
        return from_parse_ok(cursor.need_non_blank_val(flag, cfg.backdrop));
    }
    if (flag == "--backdrop-time") {
        return from_parse_ok(cursor.parse_float(flag, cfg.backdrop_time));
    }
    if (flag == "--beauty") {
        return from_parse_ok(cursor.parse_float(flag, cfg.beauty));
    }
    if (flag == "--beauty-detail") {
        return from_parse_ok(cursor.parse_float(flag, cfg.beauty_detail));
    }
    if (flag == "--matting-model") {
        return from_parse_ok(cursor.need_val(flag, cfg.matting_model));
    }
    return FlagParseStatus::NotMatched;
}

FlagParseStatus parse_face_flag(const std::string& flag, CliArgCursor& cursor, AppConfig& cfg) {
    if (flag == "--face-model") {
        return from_parse_ok(cursor.need_val(flag, cfg.face_model));
    }
    if (flag == "--face-size") {
        return from_parse_ok(cursor.parse_int(flag, cfg.face_size));
    }
    if (flag == "--face-conf") {
        return from_parse_ok(cursor.parse_float(flag, cfg.face_conf));
    }
    if (flag == "--detect-every") {
        return from_parse_ok(cursor.parse_int(flag, cfg.detect_every));
    }
    if (flag == "--smoothing") {
        return from_parse_ok(cursor.parse_float(flag, cfg.smoothing));
    }
    if (flag == "--max-faces") {
        return from_parse_ok(cursor.parse_int(flag, cfg.max_faces));
    }
    return FlagParseStatus::NotMatched;
}

FlagParseStatus parse_output_and_runtime_flag(const std::string& flag, CliArgCursor& cursor, AppConfig& cfg) {
    if (flag == "--jpeg-quality") {
        return from_parse_ok(cursor.parse_int(flag, cfg.jpeg_quality));
    }
    if (flag == "--host") {
        return from_parse_ok(cursor.need_val(flag, cfg.host));
    }
    if (flag == "-p" || flag == "--port") {
        return from_parse_ok(cursor.parse_int(flag, cfg.port));
    }
    if (flag == "--loopback") {
        return from_parse_ok(cursor.need_non_empty_val(flag, cfg.loopback));
    }
    if (flag == "--models-dir") {
        return from_parse_ok(cursor.need_non_empty_val(flag, cfg.models_dir));
    }
    if (flag == "--gpu") {
        return from_parse_ok(cursor.parse_int(flag, cfg.gpu));
    }
    if (flag == "--threads") {
        return from_parse_ok(cursor.parse_int(flag, cfg.threads));
    }
    if (flag == "--max-frames") {
        return from_parse_ok(cursor.parse_int(flag, cfg.max_frames));
    }
    return FlagParseStatus::NotMatched;
}

FlagParseStatus dispatch_cli_flag(const std::string& flag, CliArgCursor& cursor,
                                  AppConfig& cfg, DeferredCliOptions& deferred) {
    if (parse_switch_flag(flag, cfg)) return FlagParseStatus::Matched;
    if (const auto st = parse_capture_flag(flag, cursor, cfg, deferred); st != FlagParseStatus::NotMatched) return st;
    if (const auto st = parse_style_flag(flag, cursor, cfg); st != FlagParseStatus::NotMatched) return st;
    if (const auto st = parse_face_flag(flag, cursor, cfg); st != FlagParseStatus::NotMatched) return st;
    return parse_output_and_runtime_flag(flag, cursor, cfg);
}

} // namespace

const char* app_version() {
#ifdef ANIMECAM_VERSION
    return ANIMECAM_VERSION;
#else
    return "unknown";
#endif
}

void print_cli_help(const char* argv0) {
    const char* prog = (argv0 != nullptr && argv0[0] != '\0') ? argv0 : kAppName;
    std::cout
        << "anime-cam " << app_version() << " - real-time anime face stylization camera for OBS (C++ / ncnn Vulkan)\n"
        << "\n"
        << "Captures a V4L2 webcam, finds your face, redraws it (and the rest of the picture)\n"
        << "as anime / cartoon art on the GPU and serves the result to OBS.\n"
        << "\n"
        << "Usage:\n"
        << "  " << prog << " [options]\n"
        << "  " << prog << " --image <in.jpg> [--out <out.jpg>] [options]\n"
        << "  " << prog << " --test-source <in.jpg> [options]\n"
        << "\n"
        << "Quick start (OBS):\n"
        << "  1. Run:  " << prog << "\n"
        << "  2. OBS -> Sources -> + -> Browser, URL  http://127.0.0.1:8788/camera/artstyle\n"
        << "     (one URL per style, every setting as a URL parameter: see /camera/<style> below)\n"
        << "     (set Width/Height to your capture size, e.g. 1280x720)\n"
        << "  or use a Media Source with input  http://127.0.0.1:8788/video  (raw MJPEG)\n"
        << "  or a real camera device for any app:\n"
        << "     sudo modprobe v4l2loopback video_nr=10 card_label=anime-cam exclusive_caps=1\n"
        << "     " << prog << " --loopback /dev/video10\n"
        << "\n"
        << "Camera:\n"
        << "  -l, --list-devices            List V4L2 video capture devices and exit\n"
        << "  -d, --device <sel>            Camera by index (0, 1, ...), path (/dev/video2) or part of\n"
        << "                                its name (\"brio\"). If omitted: prompts in a terminal,\n"
        << "                                otherwise picks the first real (non-loopback) camera\n"
        << "      --width <px>              Capture width, 64..8192 (default: 1280)\n"
        << "      --height <px>             Capture height, 64..8192 (default: 720)\n"
        << "      --fps <n>                 Capture frame rate, 1..1000 (default: 30)\n"
        << "      --mirror                  Flip the output horizontally (selfie view)\n"
        << "      --test-source <file.jpg>  Run the live pipeline on a still JPEG instead of a camera\n"
        << "                                (scaled to --width x --height, fed at --fps); for demos\n"
        << "                                and benchmarks without a webcam\n"
        << "\n"
        << "Anime style:\n"
        << "      --list-styles             List available styles and exit\n"
        << "      --style <name>            artstyle (default), 3d, handdrawn, sketch, illustration\n"
        << "                                or paint\n"
        << "      --region <face|eyes>      What the style replaces: face = the whole head (default),\n"
        << "                                eyes = only the eyes, colour-matched and pasted into the\n"
        << "                                untouched camera picture (no background model runs, so\n"
        << "                                --background is ignored and it is faster)\n"
        << "      --style-size <px>         Face crop size fed to the stylizer, 128..1024; 0 = model\n"
        << "                                default (288, paint: 384). The models are tuned for their\n"
        << "                                default; other sizes usually look worse (default: 0)\n"
        << "      --strength <0..1>         Blend of stylized vs. original pixels (default: 1.0)\n"
        << "      --background <mode>       Everything outside the face: stylized (redrawn by the\n"
        << "                                style's background model; styles without one keep the\n"
        << "                                camera image) or original (default: stylized)\n"
        << "      --bg-width <px>           Width the frame is scaled to for the background model,\n"
        << "                                256..1280; smaller is faster and softer (default: 640)\n"
        << "      --bg-every <n>            Re-stylize the background every n-th frame, 1..10; higher\n"
        << "                                is faster but the background lags on motion (default: 1)\n"
        << "      --no-stylize              Start in passthrough (toggle live with 'o' or /api/control)\n"
        << "\n"
        << "Virtual background and face smoothing (applied to the camera picture BEFORE the\n"
        << "style, so the style redraws the new background too; both also work with --no-stylize):\n"
        << "      --list-backdrops          List the virtual backgrounds and exit\n"
        << "      --backdrop <what>         What is put behind you instead of your room:\n"
        << "                                  off          keep the real background (default)\n"
        << "                                  blur[:n]     the real room, blurred (n = 0.1..4, default 1)\n"
        << "                                  #rrggbb      one colour (also green, blue, black, white, gray)\n"
        << "                                  <preset>     animated: aurora, sunset, sakura, starfield,\n"
        << "                                               speedlines, bokeh, sky, neon, rain\n"
        << "                                               interactive (react to movement): trails, echo,\n"
        << "                                               ripples, ink, fireflies, aura\n"
        << "                                  <file.jpg>   a picture (command line only, never over HTTP)\n"
        << "                                Not the same as --background: --backdrop replaces what is\n"
        << "                                behind you, --background says whether the style also redraws\n"
        << "                                whatever is behind you (your room or the backdrop)\n"
        << "      --backdrop-time <s>       --image only: the moment of an animated backdrop that is\n"
        << "                                drawn, 0..86400 s (default: 0; presets loop every 120 s)\n"
        << "      --beauty <0..1>           Face smoothing: evens out skin while eyes, brows, lips, hair\n"
        << "                                and beard stay sharp; 0 = off (default: 0). Clearest with\n"
        << "                                --region eyes or --no-stylize\n"
        << "      --beauty-detail <0..1>    Share of the finest skin texture that is kept; lower is\n"
        << "                                smoother, 0 looks like porcelain (default: 0.35)\n"
        << "      --matting-model <name>    Network that finds you in the picture: matting_large (soft\n"
        << "                                hair and edges), pphumanseg (coarser, 3x cheaper on a CPU),\n"
        << "                                or auto = matting_large on the GPU, pphumanseg with --cpu\n"
        << "                                (default: auto)\n"
        << "\n"
        << "Face tracking:\n"
        << "      --face-model <name>       scrfd_2.5g_kps (default, fast) or scrfd_10g_kps (most accurate)\n"
        << "      --face-size <px>          Detector input long edge, 160..960 (default: 320)\n"
        << "                                Raise to 480/640 if you sit far from the camera\n"
        << "      --face-conf <f>           Detection confidence threshold, 0.05..0.99 (default: 0.5)\n"
        << "      --detect-every <n>        Run the detector every n-th frame, 1..10 (default: 1)\n"
        << "      --smoothing <f>           Landmark smoothing strength, 0..4 (default: 1.0)\n"
        << "                                0 = raw landmarks, higher = steadier but laggier\n"
        << "      --max-faces <n>           Stylize up to n faces, 1..4 (default: 1 = the main face)\n"
        << "      --detect-gpu              Run the face detector on the GPU instead of the CPU\n"
        << "                                (default: CPU, which keeps the GPU free for the stylizer)\n"
        << "\n"
        << "Output:\n"
        << "      --host <ip>               HTTP bind IPv4 address (default: 127.0.0.1)\n"
        << "  -p, --port <port>             HTTP port, 1..65535 (default: 8788)\n"
        << "      --jpeg-quality <n>        MJPEG / snapshot / --out quality, 1..100 (default: 88)\n"
        << "      --loopback <dev>          Also write frames to a v4l2loopback device\n"
        << "                                (/dev/videoN, or just N)\n"
        << "      --no-server               Do not start the HTTP server (requires --loopback)\n"
        << "\n"
        << "One-shot image mode:\n"
        << "      --image <file.jpg>        Stylize one JPEG instead of a camera, then exit\n"
        << "      --out <file.jpg>          Where to write the result (default: " << kDefaultOutPath << ")\n"
        << "\n"
        << "Inference & runtime:\n"
        << "      --models-dir <dir>        Load .ncnn.param/.bin files from <dir> instead of the\n"
        << "                                models built into the binary (the DCT-Net blend mask\n"
        << "                                dctnet_alpha_288.gray is optional there)\n"
        << "      --cpu                     Force CPU inference (no Vulkan; much slower)\n"
        << "      --gpu <index>             Vulkan device index, 0..63 (default: -1 = ncnn default)\n"
        << "      --fp32                    Disable fp16 storage on the GPU (about 2x slower)\n"
        << "                                (try this if the picture has artifacts or is black)\n"
        << "      --threads <n>             CPU threads, 1..64 (default: min(4, cores))\n"
        << "      --max-frames <n>          Stop after n processed frames (processes even when nobody\n"
        << "                                is watching); 0 = run until Ctrl+C (default: 0)\n"
        << "  -q, --quiet                   No live status line\n"
        << "  -v, --verbose                 Extra diagnostics (timings, device and model details)\n"
        << "  -V, --version                 Show version and exit\n"
        << "  -h, --help                    Show this help and exit\n"
        << "\n"
        << "HTTP endpoints (http://<host>:<port>):\n"
        << "  /camera/<style>               Browser-source page (transparent background) that switches\n"
        << "                                to that style, e.g. /camera/artstyle. /camera keeps the\n"
        << "                                current style. Every setting can be given in the URL:\n"
        << "                                  /camera/3d?backdrop=sakura&beauty=0.5&strength=0.8\n"
        << "                                  the POST /api/control parameters below, same names and\n"
        << "                                  values (shared pipeline: the source loaded last wins)\n"
        << "                                  ?fit=contain  letterbox instead of fill/crop\n"
        << "                                  ?flip=1       flip horizontally in this page only\n"
        << "                                  ?debug=1      HUD: fps, stylize ms, face, style, region,\n"
        << "                                                backdrop, smoothing, backend and any URL\n"
        << "                                                value that was ignored\n"
        << "                                Nothing is stylized while no viewer and no --loopback is\n"
        << "                                attached, so an idle anime-cam costs almost nothing\n"
        << "  /help                         Ready-to-copy URL of every style and the parameter table\n"
        << "  /video                        MJPEG stream (aliases: /stream, /camera.mjpg)\n"
        << "  /snapshot.jpg                 Latest frame as a single JPEG (waits up to 5 s for one)\n"
        << "  /api/status, /health          Static info: version, styles, regions, backdrops, backend\n"
        << "  /api/state                    Latest telemetry as JSON\n"
        << "  /api/events                   Telemetry as Server-Sent Events\n"
        << "  POST /api/control             Live control, e.g.\n"
        << "                                  ?style=<name>&stylize=0|1&strength=<0..1>\n"
        << "                                  &mirror=0|1&background=<mode>&region=face|eyes\n"
        << "                                  &backdrop=<off|blur|blur:n|preset|colour name|rrggbb>\n"
        << "                                  &beauty=<0..1>&beauty_detail=<0..1>\n"
        << "\n"
        << "Keys on the /camera page (OBS: right-click the source -> Interact):\n"
        << "  s  next style      e  region face/eyes      o  stylize on/off      m  mirror\n"
        << "  [ ]  strength -/+ 0.1     b  next backdrop      g  face smoothing off/0.3/0.6/1.0\n"
        << "\n"
        << "Examples:\n"
        << "  " << prog << " -d 0 --style handdrawn --strength 0.85\n"
        << "  " << prog << " -d brio --width 1920 --height 1080 --face-size 480\n"
        << "  " << prog << " --loopback 10 --no-server -q\n"
        << "  " << prog << " --image me.jpg --out me-anime.jpg --style 3d\n"
        << "  " << prog << " -d 0 --style artstyle --region eyes\n"
        << "  " << prog << " --style 3d --backdrop sakura --beauty 0.5\n"
        << "  " << prog << " --no-stylize --backdrop blur --beauty 0.6\n"
        << "  " << prog << " --test-source me.jpg --max-frames 300 -v\n"
        << "\n"
        << "Exit status:\n"
        << "  0  success (including --help, --version, --list-*, and a clean Ctrl+C)\n"
        << "  1  runtime failure (camera, models, GPU, server or loopback could not be used)\n"
        << "  2  invalid command line\n";
}

bool parse_cli_args(int argc, const char* const* argv, AppConfig& cfg, std::string& err) {
    if (argc > 1 && argv == nullptr) {
        err = "Invalid CLI arguments (null argv)";
        return false;
    }

    // hardware_concurrency() may report 0 when it cannot tell.
    constexpr int kDefaultMaxThreads = 4;
    cfg.threads = std::min(kDefaultMaxThreads, static_cast<int>(std::max(1u, std::thread::hardware_concurrency())));

    CliArgCursor cursor(argc, argv, err);
    DeferredCliOptions deferred;
    while (cursor.has_next()) {
        std::string flag;
        if (!cursor.next_flag(flag)) {
            return false;
        }
        if (flag == "-h" || flag == "--help") {
            cfg.show_help = true;
            return true;
        }
        if (flag == "-V" || flag == "--version") {
            cfg.show_version = true;
            return true;
        }
        const FlagParseStatus st = dispatch_cli_flag(flag, cursor, cfg, deferred);
        if (st == FlagParseStatus::Error) {
            return false;
        }
        if (st == FlagParseStatus::NotMatched) {
            err = "Unknown option: " + flag + " (use --help)";
            return false;
        }
    }

    if (cfg.list_devices || cfg.list_styles || cfg.list_backdrops) {
        return true;
    }

    if (deferred.has_out && cfg.image_path.empty()) {
        err = "--out is only valid together with --image";
        return false;
    }

    return validate_app_config(cfg, err);
}

bool validate_app_config(AppConfig& cfg, std::string& err) {
    if (!validate_server_and_runtime(cfg, err)) {
        return false;
    }
    if (!validate_capture_config(cfg, err)) {
        return false;
    }
    if (!validate_style_config(cfg, err)) {
        return false;
    }
    if (!validate_prestage_config(cfg, err)) {
        return false;
    }
    if (!validate_and_normalize_face_config(cfg, err)) {
        return false;
    }
    return validate_and_normalize_output_config(cfg, err);
}

} // namespace acam
