#include "app_config.hpp"
#include "core/format_utils.hpp"
#include "test_helpers.hpp"
#include "test_macros.hpp"

#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace {

bool parse_args(std::initializer_list<const char*> args, acam::AppConfig& out, std::string& err) {
    std::vector<std::string> storage;
    storage.reserve(args.size() + 1);
    storage.emplace_back("anime-cam");
    for (const char* a : args) {
        storage.emplace_back(a);
    }
    std::vector<const char*> argv;
    argv.reserve(storage.size());
    for (const auto& s : storage) {
        argv.push_back(s.c_str());
    }
    err.clear();
    return acam::parse_cli_args(static_cast<int>(argv.size()), argv.data(), out, err);
}

// Parses into a fresh config and expects success.
acam::AppConfig parse_ok(std::initializer_list<const char*> args) {
    acam::AppConfig cfg;
    std::string err;
    if (!parse_args(args, cfg, err)) {
        std::cerr << "unexpected parse failure: " << err << "\n";
        CHECK(false);
    }
    CHECK(err.empty());
    return cfg;
}

// Parses into a fresh config, expects failure and returns the error text.
std::string parse_err(std::initializer_list<const char*> args) {
    acam::AppConfig cfg;
    std::string err;
    CHECK(!parse_args(args, cfg, err));
    CHECK(!err.empty());
    return err;
}

using test_helpers::contains;

std::string capture_help(const char* argv0) {
    std::ostringstream sink;
    auto* old_buf = std::cout.rdbuf(sink.rdbuf());
    acam::print_cli_help(argv0);
    std::cout.rdbuf(old_buf);
    return sink.str();
}

void test_defaults() {
    const acam::AppConfig cfg = parse_ok({});
    CHECK(!cfg.show_help && !cfg.show_version && !cfg.list_devices && !cfg.list_styles);
    CHECK(cfg.device.empty());
    CHECK(cfg.width == 1280 && cfg.height == 720 && cfg.fps == 30);
    CHECK(cfg.image_path.empty());
    CHECK(cfg.out_path == "anime-cam-out.jpg");
    CHECK(cfg.style.empty());
    CHECK(cfg.style_size == 0);
    CHECK(cfg.strength == 1.0f);
    CHECK(cfg.background == "stylized");
    CHECK(cfg.bg_width == 640 && cfg.bg_every == 1 && cfg.max_faces == 1);
    CHECK(cfg.region == "face");
    CHECK(cfg.backdrop == "off" && cfg.backdrop_time == 0.0f && !cfg.list_backdrops);
    CHECK(cfg.beauty == 0.0f && cfg.beauty_detail == 0.35f && cfg.matting_model == "auto");
    CHECK(cfg.test_source.empty() && !cfg.detect_gpu);
    CHECK(cfg.stylize && !cfg.mirror);
    CHECK(cfg.face_model == "scrfd_2.5g_kps");
    CHECK(cfg.face_size == 320);
    CHECK(cfg.face_conf == 0.5f);
    CHECK(cfg.detect_every == 1);
    CHECK(cfg.smoothing == 1.0f);
    CHECK(cfg.jpeg_quality == 88);
    CHECK(cfg.host == "127.0.0.1" && cfg.port == 8788);
    CHECK(cfg.serve);
    CHECK(cfg.loopback.empty());
    CHECK(cfg.models_dir.empty());
    CHECK(!cfg.use_cpu && cfg.gpu == -1 && !cfg.fp32);
    CHECK(cfg.threads >= 1 && cfg.threads <= 4);
    CHECK(cfg.max_frames == 0);
    CHECK(!cfg.quiet && !cfg.verbose);

    // A default-constructed config is valid as-is.
    acam::AppConfig plain;
    std::string err;
    CHECK(acam::validate_app_config(plain, err));
    CHECK(plain.threads == 4);

    // argc == 0 / null argv with no arguments are tolerated.
    acam::AppConfig c0;
    CHECK(acam::parse_cli_args(0, nullptr, c0, err));
    acam::AppConfig c1;
    CHECK(!acam::parse_cli_args(3, nullptr, c1, err));
    CHECK(contains(err, "null argv"));
    const char* const with_null[] = {"anime-cam", nullptr};
    acam::AppConfig c2;
    CHECK(!acam::parse_cli_args(2, with_null, c2, err));
    CHECK(contains(err, "null entry"));
    const char* const val_null[] = {"anime-cam", "--style", nullptr};
    acam::AppConfig c3;
    CHECK(!acam::parse_cli_args(3, val_null, c3, err));
    CHECK(contains(err, "Missing value for --style"));
}

void test_immediate_flags_and_help() {
    CHECK(parse_ok({"-h"}).show_help);
    CHECK(parse_ok({"--help"}).show_help);
    CHECK(parse_ok({"-V"}).show_version);
    CHECK(parse_ok({"--version"}).show_version);
    CHECK(parse_ok({"-l"}).list_devices);
    CHECK(parse_ok({"--list-devices"}).list_devices);
    CHECK(parse_ok({"--list-styles"}).list_styles);
    CHECK(parse_ok({"--list-backdrops"}).list_backdrops);
    // Like the other listings it skips value validation.
    CHECK(parse_ok({"--list-backdrops", "--beauty", "9"}).list_backdrops);

    // -v is verbose here (not version as in obs-smartcam).
    {
        const acam::AppConfig cfg = parse_ok({"-v"});
        CHECK(cfg.verbose && !cfg.show_version);
    }

    // Help/version win immediately: invalid flags *after* them are never looked at,
    // and invalid values before them are not validated.
    CHECK(parse_ok({"--help", "--bogus"}).show_help);
    CHECK(parse_ok({"--version", "--port"}).show_version);
    CHECK(parse_ok({"--port", "0", "--help"}).show_help);
    CHECK(parse_ok({"--width", "1", "-V"}).show_version);
    // First immediate flag wins.
    {
        const acam::AppConfig cfg = parse_ok({"-h", "-V"});
        CHECK(cfg.show_help && !cfg.show_version);
    }
    // ...but syntax errors before them still fail.
    CHECK(contains(parse_err({"--bogus", "--help"}), "Unknown option: --bogus"));
    CHECK(contains(parse_err({"--port", "abc", "--help"}), "Invalid integer value for --port"));

    // List actions skip range/combination validation but not syntax.
    {
        const acam::AppConfig cfg = parse_ok({"--port", "0", "--no-server", "-l"});
        CHECK(cfg.list_devices && cfg.port == 0);
        const acam::AppConfig cfg2 = parse_ok({"--list-styles", "--strength", "9", "--models-dir", "m"});
        CHECK(cfg2.list_styles && cfg2.models_dir == "m");
    }
    CHECK(contains(parse_err({"-l", "--bogus"}), "Unknown option"));
    CHECK(contains(parse_err({"--list-styles", "--fps"}), "Missing value for --fps"));
    CHECK(contains(parse_err({"-l", "--fps", "x"}), "Invalid integer value for --fps: 'x'"));

    // Help text: every flag is documented, port 8788 URLs and exit codes are present.
    const std::string help = capture_help("anime-cam");
    for (const char* needle : {
             "Usage:", "--list-devices", "--device", "--width", "--height", "--fps", "--mirror",
             "--list-styles", "--style ", "--style-size", "--strength", "--background",
             "--region <face|eyes>", "artstyle (default)", "illustration", "region=face|eyes",
             "e  region face/eyes",
             "--bg-width", "--bg-every", "--max-faces", "--detect-gpu", "--test-source",
             "--no-stylize", "--face-model", "--face-size", "--face-conf", "--detect-every",
             "--smoothing", "--jpeg-quality", "--host", "--port", "--loopback", "--no-server",
             "--image", "--out", "--models-dir", "--cpu", "--gpu", "--fp32", "--threads",
             "--max-frames", "--quiet", "--verbose", "--version", "--help",
             "http://127.0.0.1:8788/camera", "http://127.0.0.1:8788/video",
             "/snapshot.jpg", "/api/control", "Exit status:", "anime-cam-out.jpg", acam::app_version()}) {
        if (!contains(help, needle)) {
            std::cerr << "help text is missing: " << needle << "\n";
            CHECK(false);
        }
    }
    CHECK(!contains(help, "8787"));
    // No line wider than a classic 100-column terminal.
    {
        std::istringstream lines(help);
        std::string line;
        while (std::getline(lines, line)) {
            if (line.size() > 100) {
                std::cerr << "help line too long: " << line << "\n";
                CHECK(false);
            }
        }
    }
    CHECK(contains(capture_help("/opt/x/ac"), "  /opt/x/ac [options]"));
    CHECK(contains(capture_help(nullptr), "  anime-cam [options]"));
    CHECK(contains(capture_help(""), "  anime-cam [options]"));
}

void test_all_flags() {
    const acam::AppConfig cfg = parse_ok({
        "-d", "/dev/video2",
        "--width", "1920",
        "--height", "1080",
        "--fps", "60",
        "--image", "in.jpg",
        "--out", "result.jpg",
        "--style", "Shinkai_v2.1-fast",
        "--style-size", "512",
        "--strength", "0.75",
        "--background", "original",
        "--bg-width", "480",
        "--bg-every", "2",
        "--max-faces", "3",
        "--detect-gpu",
        "--no-stylize",
        "--mirror",
        "--face-model", "scrfd_10g_kps",
        "--face-size", "640",
        "--face-conf", "0.35",
        "--detect-every", "3",
        "--smoothing", "2.5",
        "--jpeg-quality", "95",
        "--host", "0.0.0.0",
        "-p", "9000",
        "--loopback", "/dev/video10",
        "--models-dir", "/opt/models",
        "--gpu", "1",
        "--threads", "6",
        "--fp32",
        "--max-frames", "120",
        "-q",
    });
    CHECK(cfg.device == "/dev/video2");
    CHECK(cfg.width == 1920 && cfg.height == 1080 && cfg.fps == 60);
    CHECK(cfg.image_path == "in.jpg" && cfg.out_path == "result.jpg");
    CHECK(cfg.style == "Shinkai_v2.1-fast");
    CHECK(cfg.style_size == 512);
    CHECK(cfg.strength == 0.75f);
    CHECK(cfg.background == "original");
    CHECK(cfg.bg_width == 480 && cfg.bg_every == 2 && cfg.max_faces == 3 && cfg.detect_gpu);
    CHECK(!cfg.stylize && cfg.mirror);
    CHECK(cfg.face_model == "scrfd_10g_kps");
    CHECK(cfg.face_size == 640);
    CHECK(std::fabs(cfg.face_conf - 0.35f) < 1e-6f);
    CHECK(cfg.detect_every == 3);
    CHECK(cfg.smoothing == 2.5f);
    CHECK(cfg.jpeg_quality == 95);
    CHECK(cfg.host == "0.0.0.0" && cfg.port == 9000);
    CHECK(cfg.loopback == "/dev/video10");
    CHECK(cfg.models_dir == "/opt/models");
    CHECK(cfg.gpu == 1 && !cfg.use_cpu);
    CHECK(cfg.threads == 6);
    CHECK(cfg.fp32);
    CHECK(cfg.max_frames == 120);
    CHECK(cfg.quiet && !cfg.verbose);
    CHECK(cfg.serve);

    // Long aliases and remaining switches.
    const acam::AppConfig c2 = parse_ok({"--device", "brio", "--port", "1", "--cpu", "--verbose"});
    CHECK(c2.device == "brio" && c2.port == 1 && c2.use_cpu && c2.verbose && !c2.quiet);
    CHECK(parse_ok({"--quiet"}).quiet);
    CHECK(parse_ok({"-d", "0"}).device == "0");

    // Last occurrence wins; positive/negative switch pairs can re-enable.
    const acam::AppConfig c3 = parse_ok({"--port", "9000", "--port", "9001", "--style", "a", "--style", "b",
                                         "--no-stylize", "--stylize", "--mirror", "--no-mirror"});
    CHECK(c3.port == 9001 && c3.style == "b" && c3.stylize && !c3.mirror);

    // Face model aliases are normalized.
    CHECK(parse_ok({"--face-model", "scrfd_2.5g"}).face_model == "scrfd_2.5g_kps");
    CHECK(parse_ok({"--face-model", "scrfd_10g"}).face_model == "scrfd_10g_kps");
    CHECK(parse_ok({"--face-model", "scrfd_2.5g_kps"}).face_model == "scrfd_2.5g_kps");
}

void test_syntax_errors() {
    CHECK(contains(parse_err({"--nope"}), "Unknown option: --nope (use --help)"));
    CHECK(contains(parse_err({"stray"}), "Unknown option: stray"));
    CHECK(contains(parse_err({""}), "Unknown option"));
    // obs-smartcam-only flags are gone.
    for (const char* gone : {"--emotion", "--no-camera", "--reactions", "--auto-frame",
                             "--frame-size", "--out-svg", "--calibrate", "--hand-conf", "-m", "-t"}) {
        CHECK(contains(parse_err({gone}), "Unknown option"));
    }

    // Every value-taking flag reports a missing value.
    for (const char* flag : {"-d", "--device", "--width", "--height", "--fps", "--image", "--out",
                             "--style", "--style-size", "--strength", "--background", "--face-model",
                             "--face-size", "--face-conf", "--detect-every", "--smoothing",
                             "--jpeg-quality", "--host", "-p", "--port", "--loopback",
                             "--models-dir", "--gpu", "--threads", "--max-frames"}) {
        const std::string err = parse_err({flag});
        if (err != std::string("Missing value for ") + flag) {
            std::cerr << "unexpected error for " << flag << ": " << err << "\n";
            CHECK(false);
        }
    }

    // Empty values.
    for (const char* flag : {"--device", "--image", "--out", "--style", "--background",
                             "--loopback", "--models-dir"}) {
        CHECK(parse_err({flag, ""}) == std::string("Empty value for ") + flag);
    }
    CHECK(parse_err({"--device", "   "}) == "Empty value for --device");

    // Strict integers: no trailing junk, whitespace, plus sign, floats, hex or overflow.
    for (const char* flag : {"--width", "--height", "--fps", "--style-size", "--face-size",
                             "--detect-every", "--jpeg-quality", "--port", "--gpu", "--threads",
                             "--max-frames"}) {
        for (const char* bad : {"", "abc", "12x", " 12", "12 ", "+12", "1.5", "0x10", "99999999999", "--"}) {
            const std::string err = parse_err({flag, bad});
            if (!contains(err, "Invalid integer value for ") || !contains(err, flag)) {
                std::cerr << "unexpected error for " << flag << " '" << bad << "': " << err << "\n";
                CHECK(false);
            }
        }
    }
    CHECK(parse_err({"--port", "80x"}) == "Invalid integer value for --port: '80x'");

    // Strict floats: no junk, no NaN/Inf, no hex, no overflow.
    for (const char* flag : {"--strength", "--face-conf", "--smoothing"}) {
        for (const char* bad : {"", "abc", "0.5x", " 0.5", "0.5 ", "+0.5", "nan", "inf", "-inf",
                                "0x1p-1", "1e999", "0,5"}) {
            const std::string err = parse_err({flag, bad});
            if (!contains(err, "Invalid numeric value for ") || !contains(err, flag)) {
                std::cerr << "unexpected error for " << flag << " '" << bad << "': " << err << "\n";
                CHECK(false);
            }
        }
    }
    CHECK(parse_err({"--strength", "half"}) == "Invalid numeric value for --strength: 'half'");

    // A flag consumes the next token as its value even when it looks like a flag.
    CHECK(contains(parse_err({"--port", "--mirror"}), "Invalid integer value for --port: '--mirror'"));
    CHECK(contains(parse_err({"--style", "--mirror"}), "Invalid --style"));
}

void test_ranges() {
    // Capture
    CHECK(parse_ok({"--width", "64", "--height", "64"}).width == 64);
    CHECK(parse_ok({"--width", "8192", "--height", "8192"}).height == 8192);
    CHECK(contains(parse_err({"--width", "63"}), "Invalid capture dimensions"));
    CHECK(contains(parse_err({"--width", "8193"}), "Invalid capture dimensions"));
    CHECK(contains(parse_err({"--height", "0"}), "Invalid capture dimensions"));
    CHECK(contains(parse_err({"--height", "-720"}), "Invalid capture dimensions"));
    CHECK(parse_ok({"--fps", "1"}).fps == 1);
    CHECK(parse_ok({"--fps", "1000"}).fps == 1000);
    CHECK(contains(parse_err({"--fps", "0"}), "Invalid --fps (expected 1..1000)"));
    CHECK(contains(parse_err({"--fps", "1001"}), "Invalid --fps"));

    // Style
    CHECK(parse_ok({"--style-size", "0"}).style_size == 0);
    CHECK(parse_ok({"--style-size", "128"}).style_size == 128);
    CHECK(parse_ok({"--style-size", "1024"}).style_size == 1024);
    CHECK(contains(parse_err({"--style-size", "127"}), "Invalid --style-size"));
    CHECK(contains(parse_err({"--style-size", "1"}), "Invalid --style-size"));
    CHECK(contains(parse_err({"--style-size", "1025"}), "Invalid --style-size"));
    CHECK(contains(parse_err({"--style-size", "-1"}), "Invalid --style-size"));
    CHECK(parse_ok({"--strength", "0"}).strength == 0.0f);
    CHECK(parse_ok({"--strength", "1"}).strength == 1.0f);
    CHECK(parse_ok({"--strength", "5e-1"}).strength == 0.5f);
    CHECK(contains(parse_err({"--strength", "-0.01"}), "Invalid --strength (expected 0..1)"));
    CHECK(contains(parse_err({"--strength", "1.01"}), "Invalid --strength"));

    // Style / background names: charset + length only, no registry.
    const std::string name64(64, 'a');
    const std::string name65(65, 'a');
    CHECK(parse_ok({"--style", name64.c_str()}).style == name64);
    CHECK(parse_ok({"--style", "not-a-registered_style.v9"}).style == "not-a-registered_style.v9");
    CHECK(parse_ok({"--background", "original"}).background == "original");
    CHECK(parse_ok({"--background", "stylized"}).background == "stylized");
    for (const char* bad : {"soft", "whatever", "Stylized", "blur"}) {
        CHECK(contains(parse_err({"--background", bad}), "Invalid --background (choose stylized or original)"));
    }
    CHECK(parse_ok({"--region", "eyes"}).region == "eyes");
    CHECK(parse_ok({"--region", "face"}).region == "face");
    CHECK(parse_ok({"--region", "face", "--region", "eyes"}).region == "eyes");
    for (const char* bad : {"Eyes", "eye", "mouth", "full", "--mirror"}) {
        CHECK(contains(parse_err({"--region", bad}), "Invalid --region (choose face or eyes)"));
    }
    CHECK(contains(parse_err({"--region"}), "Missing value for --region"));
    CHECK(contains(parse_err({"--region", ""}), "Empty value for --region"));
    CHECK(parse_ok({"--bg-width", "256"}).bg_width == 256);
    CHECK(parse_ok({"--bg-width", "1280"}).bg_width == 1280);
    CHECK(contains(parse_err({"--bg-width", "255"}), "Invalid --bg-width"));
    CHECK(contains(parse_err({"--bg-width", "1281"}), "Invalid --bg-width"));
    CHECK(parse_ok({"--bg-every", "10"}).bg_every == 10);
    CHECK(contains(parse_err({"--bg-every", "0"}), "Invalid --bg-every"));
    CHECK(contains(parse_err({"--bg-every", "11"}), "Invalid --bg-every"));
    CHECK(parse_ok({"--max-faces", "4"}).max_faces == 4);
    CHECK(contains(parse_err({"--max-faces", "0"}), "Invalid --max-faces"));
    CHECK(contains(parse_err({"--max-faces", "5"}), "Invalid --max-faces"));
    CHECK(parse_ok({"--test-source", "a.jpg"}).test_source == "a.jpg");
    CHECK(contains(parse_err({"--test-source"}), "Missing value for --test-source"));
    CHECK(contains(parse_err({"--test-source", "a.jpg", "--image", "b.jpg"}), "--image and --test-source"));
    CHECK(contains(parse_err({"--test-source", "a.jpg", "-d", "0"}), "--test-source replaces the camera"));
    CHECK(contains(parse_err({"--style", name65.c_str()}), "Invalid --style name"));
    CHECK(contains(parse_err({"--background", name65.c_str()}), "Invalid --background"));
    for (const char* bad : {"a b", "a/b", "../x", "a\"b", "a\nb", "sty<le", "é", "a,b", "a?b", "a&b", " a"}) {
        CHECK(contains(parse_err({"--style", bad}), "Invalid --style name"));
        CHECK(contains(parse_err({"--background", bad}), "Invalid --background"));
    }

    // Face
    CHECK(contains(parse_err({"--face-model", "retinaface_320"}), "Unsupported --face-model 'retinaface_320'"));
    CHECK(contains(parse_err({"--face-model", ""}), "Unsupported --face-model ''"));
    CHECK(contains(parse_err({"--face-model", "SCRFD_10G_KPS"}), "Unsupported --face-model"));
    CHECK(parse_ok({"--face-size", "160"}).face_size == 160);
    CHECK(parse_ok({"--face-size", "960"}).face_size == 960);
    CHECK(contains(parse_err({"--face-size", "159"}), "Invalid --face-size (expected 160..960)"));
    CHECK(contains(parse_err({"--face-size", "961"}), "Invalid --face-size"));
    CHECK(parse_ok({"--face-conf", "0.05"}).face_conf == 0.05f);
    CHECK(parse_ok({"--face-conf", "0.99"}).face_conf == 0.99f);
    CHECK(contains(parse_err({"--face-conf", "0.04"}), "Invalid --face-conf (expected 0.05..0.99)"));
    CHECK(contains(parse_err({"--face-conf", "1"}), "Invalid --face-conf"));
    CHECK(contains(parse_err({"--face-conf", "-0.5"}), "Invalid --face-conf"));
    CHECK(parse_ok({"--detect-every", "10"}).detect_every == 10);
    CHECK(contains(parse_err({"--detect-every", "0"}), "Invalid --detect-every (expected 1..10)"));
    CHECK(contains(parse_err({"--detect-every", "11"}), "Invalid --detect-every"));
    CHECK(parse_ok({"--smoothing", "0"}).smoothing == 0.0f);
    CHECK(parse_ok({"--smoothing", "4"}).smoothing == 4.0f);
    CHECK(contains(parse_err({"--smoothing", "-0.1"}), "Invalid --smoothing (expected 0..4)"));
    CHECK(contains(parse_err({"--smoothing", "4.1"}), "Invalid --smoothing"));

    // Output
    CHECK(parse_ok({"--jpeg-quality", "1"}).jpeg_quality == 1);
    CHECK(parse_ok({"--jpeg-quality", "100"}).jpeg_quality == 100);
    CHECK(contains(parse_err({"--jpeg-quality", "0"}), "Invalid --jpeg-quality (expected 1..100)"));
    CHECK(contains(parse_err({"--jpeg-quality", "101"}), "Invalid --jpeg-quality"));
    CHECK(parse_ok({"--port", "65535"}).port == 65535);
    CHECK(contains(parse_err({"--port", "0"}), "Invalid --port (expected 1..65535)"));
    CHECK(contains(parse_err({"--port", "65536"}), "Invalid --port"));
    CHECK(contains(parse_err({"--port", "-1"}), "Invalid --port"));
    CHECK(parse_ok({"--host", "192.168.1.20"}).host == "192.168.1.20");
    for (const char* bad : {"", "localhost", "256.0.0.1", "1.2.3", "::1", "127.0.0.1 ", "127.0.0.1:80", "0x7f.0.0.1"}) {
        CHECK(contains(parse_err({"--host", bad}), "Invalid --host (expected IPv4 address"));
    }

    // Runtime
    CHECK(parse_ok({"--threads", "1"}).threads == 1);
    CHECK(parse_ok({"--threads", "64"}).threads == 64);
    CHECK(contains(parse_err({"--threads", "0"}), "Invalid --threads (expected 1..64)"));
    CHECK(contains(parse_err({"--threads", "65"}), "Invalid --threads"));
    CHECK(parse_ok({"--gpu", "0"}).gpu == 0);
    CHECK(parse_ok({"--gpu", "-1"}).gpu == -1);
    CHECK(contains(parse_err({"--gpu", "-2"}), "Invalid --gpu"));
    CHECK(contains(parse_err({"--gpu", "64"}), "Invalid --gpu"));
    CHECK(parse_ok({"--max-frames", "0"}).max_frames == 0);
    CHECK(parse_ok({"--max-frames", "2147483647"}).max_frames == std::numeric_limits<int>::max());
    CHECK(contains(parse_err({"--max-frames", "-1"}), "Invalid --max-frames (must be >= 0)"));
}

// Virtual background and face smoothing flags. The backdrop text itself is
// parsed by main (it knows the backdrop registry); here only its syntax counts.
void test_prestage_flags() {
    {
        const acam::AppConfig cfg = parse_ok({"--backdrop", "sakura", "--beauty", "0.5", "--beauty-detail", "0",
                                              "--backdrop-time", "41.5", "--matting-model", "pphumanseg"});
        CHECK(cfg.backdrop == "sakura" && cfg.beauty == 0.5f && cfg.beauty_detail == 0.0f);
        CHECK(cfg.backdrop_time == 41.5f && cfg.matting_model == "pphumanseg");
        // --background is a different setting and keeps its value.
        CHECK(cfg.background == "stylized");
    }
    for (const char* text : {"off", "none", "blur", "blur:2.5", "#00ff00", "#0f0", "green", "./room.jpg",
                             "/home/u/My Pictures/room.jpeg", "Sunset"}) {
        CHECK(parse_ok({"--backdrop", text}).backdrop == text);
    }
    CHECK(parse_ok({"--matting-model", "matting_large"}).matting_model == "matting_large");
    CHECK(parse_ok({"--beauty", "1", "--no-stylize"}).beauty == 1.0f);
    CHECK(contains(parse_err({"--backdrop"}), "Missing value for --backdrop"));
    CHECK(contains(parse_err({"--backdrop", ""}), "Empty value for --backdrop"));
    CHECK(contains(parse_err({"--backdrop", "   "}), "Empty value for --backdrop"));
    for (const char* bad : {"-0.1", "1.01", "nan", "inf"}) {
        CHECK(contains(parse_err({"--beauty", bad}), "--beauty"));
        CHECK(contains(parse_err({"--beauty-detail", bad}), "--beauty-detail"));
    }
    CHECK(contains(parse_err({"--beauty", "strong"}), "Invalid numeric value for --beauty"));
    CHECK(contains(parse_err({"--backdrop-time", "-1"}), "Invalid --backdrop-time"));
    CHECK(contains(parse_err({"--backdrop-time", "1e9"}), "Invalid --backdrop-time"));
    CHECK(contains(parse_err({"--matting-model", "rvm"}), "Unsupported --matting-model 'rvm'"));
    CHECK(contains(parse_err({"--matting-model", ""}), "Unsupported --matting-model"));
    {
        acam::AppConfig cfg;
        std::string err;
        cfg.backdrop = std::string("a\0b", 3);
        CHECK(!acam::validate_app_config(cfg, err));
        CHECK(contains(err, "--backdrop"));
    }
    const std::string help = capture_help("anime-cam");
    for (const char* needle : {"--backdrop <what>", "--beauty <0..1>", "--beauty-detail", "--matting-model",
                               "--backdrop-time", "--list-backdrops", "Not the same as --background",
                               "b  next backdrop", "&backdrop=", "command line only, never over HTTP"}) {
        CHECK(contains(help, needle));
    }
}

void test_combinations() {
    // --no-server needs another live output.
    CHECK(contains(parse_err({"--no-server"}), "--no-server requires --loopback"));
    CHECK(contains(parse_err({"--no-server", "-d", "0", "--port", "9000"}), "--no-server requires --loopback"));
    {
        const acam::AppConfig cfg = parse_ok({"--no-server", "--loopback", "/dev/video10"});
        CHECK(!cfg.serve && cfg.loopback == "/dev/video10");
        // Order does not matter.
        const acam::AppConfig cfg2 = parse_ok({"--loopback", "/dev/video10", "--no-server"});
        CHECK(!cfg2.serve);
        // One-shot image mode never serves, so --no-server is harmless there.
        const acam::AppConfig cfg3 = parse_ok({"--image", "a.jpg", "--no-server"});
        CHECK(!cfg3.serve && cfg3.image_path == "a.jpg");
    }

    // --loopback: /dev path or bare device number (normalized).
    CHECK(parse_ok({"--loopback", "10"}).loopback == "/dev/video10");
    CHECK(parse_ok({"--loopback", "0"}).loopback == "/dev/video0");
    CHECK(parse_ok({"--loopback", "/dev/v4l/by-id/anime"}).loopback == "/dev/v4l/by-id/anime");
    for (const char* bad : {"-1", "video10", "/tmp/video10", "dev/video10", "/dev/", "10x", " 10"}) {
        CHECK(contains(parse_err({"--loopback", bad}), "Invalid --loopback"));
    }
    CHECK(contains(parse_err({"-d", "/dev/video10", "--loopback", "/dev/video10"}), "must not be the same device"));
    CHECK(contains(parse_err({"--loopback", "10", "-d", "/dev/video10"}), "must not be the same device"));
    CHECK(parse_ok({"-d", "/dev/video0", "--loopback", "/dev/video10"}).loopback == "/dev/video10");

    // --out only makes sense with --image (in any order).
    CHECK(contains(parse_err({"--out", "x.jpg"}), "--out is only valid together with --image"));
    CHECK(parse_ok({"--out", "x.jpg", "--image", "in.jpg"}).out_path == "x.jpg");
    CHECK(parse_ok({"--image", "in.jpg"}).out_path == "anime-cam-out.jpg");

    // Contradictory runtime switches.
    CHECK(contains(parse_err({"-q", "-v"}), "--quiet and --verbose cannot be combined"));
    CHECK(contains(parse_err({"--verbose", "--quiet"}), "--quiet and --verbose"));
    CHECK(contains(parse_err({"--cpu", "--gpu", "0"}), "--cpu and --gpu cannot be combined"));
    CHECK(contains(parse_err({"--gpu", "1", "--cpu"}), "--cpu and --gpu"));
    CHECK(parse_ok({"--cpu", "--gpu", "-1"}).use_cpu);
    CHECK(parse_ok({"--cpu", "--fp32"}).fp32);
}

void test_validate_app_config_direct() {
    std::string err;
    {
        acam::AppConfig cfg;
        cfg.strength = std::numeric_limits<float>::quiet_NaN();
        CHECK(!acam::validate_app_config(cfg, err));
        CHECK(contains(err, "--strength"));
    }
    {
        acam::AppConfig cfg;
        cfg.face_conf = std::numeric_limits<float>::infinity();
        CHECK(!acam::validate_app_config(cfg, err));
        CHECK(contains(err, "--face-conf"));
    }
    {
        acam::AppConfig cfg;
        cfg.smoothing = std::numeric_limits<float>::quiet_NaN();
        CHECK(!acam::validate_app_config(cfg, err));
        CHECK(contains(err, "--smoothing"));
    }
    {
        acam::AppConfig cfg;
        cfg.host = std::string("127.0.0.1\0x", 11);
        CHECK(!acam::validate_app_config(cfg, err));
        CHECK(contains(err, "--host"));
    }
    {
        acam::AppConfig cfg;
        cfg.background.clear();
        CHECK(!acam::validate_app_config(cfg, err));
        CHECK(contains(err, "--background"));
    }
    {
        acam::AppConfig cfg;
        cfg.out_path.clear();
        CHECK(!acam::validate_app_config(cfg, err));
        CHECK(contains(err, "--out"));
    }
    {
        acam::AppConfig cfg;
        cfg.loopback = std::string("/dev/video1\0", 12);
        CHECK(!acam::validate_app_config(cfg, err));
        CHECK(contains(err, "--loopback"));
    }
    {
        acam::AppConfig cfg;
        cfg.serve = false;
        CHECK(!acam::validate_app_config(cfg, err));
        cfg.loopback = "3";
        CHECK(acam::validate_app_config(cfg, err));
        CHECK(cfg.loopback == "/dev/video3");
        // Idempotent on already-normalized configs.
        CHECK(acam::validate_app_config(cfg, err));
        CHECK(cfg.loopback == "/dev/video3");
    }
}

void test_format_utils() {
    using namespace acam;
    int i = 7;
    CHECK(parse_strict_int("42", i) && i == 42);
    CHECK(parse_strict_int("-42", i) && i == -42);
    CHECK(parse_strict_int("007", i) && i == 7);
    i = 7;
    for (const char* bad : {"", " 1", "1 ", "+1", "1.0", "1e3", "0x1", "2147483648", "-2147483649", "-", "١"}) {
        CHECK(!parse_strict_int(bad, i));
        CHECK(i == 7);
    }
    CHECK(!parse_strict_int(std::string_view("1\0", 2), i));

    int64_t i64 = 0;
    CHECK(parse_strict_int64("9223372036854775807", i64) && i64 == std::numeric_limits<int64_t>::max());
    CHECK(parse_strict_int64("-9223372036854775808", i64) && i64 == std::numeric_limits<int64_t>::min());
    CHECK(!parse_strict_int64("9223372036854775808", i64));
    CHECK(!parse_strict_int64("", i64) && !parse_strict_int64("1L", i64));

    float f = 3.0f;
    CHECK(parse_strict_float("0.25", f) && f == 0.25f);
    CHECK(parse_strict_float("-1e2", f) && f == -100.0f);
    CHECK(parse_strict_float(".5", f) && f == 0.5f);
    f = 3.0f;
    for (const char* bad : {"", "nan", "NaN", "inf", "-inf", "infinity", "1e999", "+1", " 1", "1 ", "1f", "0x1p3", "1,5"}) {
        CHECK(!parse_strict_float(bad, f));
        CHECK(f == 3.0f);
    }

    bool b = false;
    CHECK(parse_strict_bool01("1", b) && b);
    CHECK(parse_strict_bool01("0", b) && !b);
    for (const char* bad : {"", "true", "false", "01", "2", " 1", "yes"}) {
        CHECK(!parse_strict_bool01(bad, b));
    }

    CHECK(is_name_token("Shinkai_v2.1-fast"));
    CHECK(is_name_token("a") && is_name_token(std::string(64, 'z')));
    CHECK(!is_name_token("") && !is_name_token(std::string(65, 'z')));
    CHECK(!is_name_token("a b") && !is_name_token("a/b") && !is_name_token("a%20b"));
    CHECK(!is_name_token(std::string_view("a\0b", 3)));

    CHECK(trim("  a b \t\n") == "a b" && trim("").empty() && trim(" \t ").empty());
    CHECK(to_lower("V4L2 Loopback") == "v4l2 loopback");

    CHECK(sanitize_finite(std::numeric_limits<float>::quiet_NaN(), 2.0f) == 2.0f);
    CHECK(sanitize_finite(std::numeric_limits<float>::infinity()) == 0.0f);
    CHECK(!std::signbit(sanitize_finite(-0.0f)));
    CHECK(sanitize_finite(1.5f) == 1.5f);
    CHECK(clamp_finite(5.0f, 0.0f, 1.0f, 0.5f) == 1.0f);
    CHECK(clamp_finite(std::numeric_limits<float>::quiet_NaN(), 0.0f, 1.0f, 0.5f) == 0.5f);
    CHECK(clamp_finite(std::numeric_limits<float>::quiet_NaN(), 0.0f, 1.0f, 9.0f) == 1.0f);

    const int64_t kMax = std::numeric_limits<int64_t>::max();
    const int64_t kMin = std::numeric_limits<int64_t>::min();
    CHECK(saturating_add_i64(kMax, 1) == kMax && saturating_add_i64(kMin, -1) == kMin);
    CHECK(saturating_add_i64(2, 3) == 5);
    CHECK(saturating_sub_i64(kMin, 1) == kMin && saturating_sub_i64(kMax, -1) == kMax);
    CHECK(saturating_sub_i64(2, 3) == -1);

    std::ostringstream os = make_json_stream(2);
    os << 0.5f << ' ';
    write_json_string(os, "a\"b\\c\n\r\t\x01z");
    CHECK(os.str() == "0.50 \"a\\\"b\\\\c\\n\\r\\t\\u0001z\"");

    // Always valid UTF-8: well-formed sequences pass through, anything else
    // (Latin-1 file names, truncated / overlong / surrogate forms) is U+FFFD.
    const auto json = [](std::string_view in) {
        std::ostringstream s = make_json_stream();
        write_json_string(s, in);
        return s.str();
    };
    CHECK(json("caf\xc3\xa9 \xe2\x82\xac \xf0\x9f\x98\x80\x7f") == "\"caf\xc3\xa9 \xe2\x82\xac \xf0\x9f\x98\x80\x7f\"");
    CHECK(json("caf\xe9 \"q\".jpg") == "\"caf\\ufffd \\\"q\\\".jpg\"");
    CHECK(json("\x80") == "\"\\ufffd\"");                     // stray continuation byte
    CHECK(json("a\xc3") == "\"a\\ufffd\"");                    // truncated at the end
    CHECK(json("\xe2\x82z") == "\"\\ufffd\\ufffdz\"");        // truncated in the middle
    CHECK(json("\xc0\xaf") == "\"\\ufffd\\ufffd\"");         // overlong '/'
    CHECK(json("\xe0\x80\x80") == "\"\\ufffd\\ufffd\\ufffd\""); // overlong NUL
    CHECK(json("\xed\xa0\x80") == "\"\\ufffd\\ufffd\\ufffd\""); // UTF-16 surrogate
    CHECK(json("\xf4\x90\x80\x80") == "\"\\ufffd\\ufffd\\ufffd\\ufffd\""); // above U+10FFFF
    CHECK(json("\xff\xfe") == "\"\\ufffd\\ufffd\"");
}

} // namespace

int main() {
    test_defaults();
    test_immediate_flags_and_help();
    test_all_flags();
    test_syntax_errors();
    test_ranges();
    test_prestage_flags();
    test_combinations();
    test_validate_app_config_direct();
    test_format_utils();
    std::cout << "app_config_test: all checks passed\n";
    return 0;
}
