#pragma once

#include <string>

namespace acam {

inline constexpr const char* kAppName = "anime-cam";
// Version of this build: ANIMECAM_VERSION from the build system (the CMake
// project version unless a release overrides it). Used by --version, --help
// and /api/status alike.
[[nodiscard]] const char* app_version();
inline constexpr const char* kDefaultOutPath = "anime-cam-out.jpg";

struct AppConfig {
    // Immediate actions
    bool show_help = false;
    bool show_version = false;
    bool list_devices = false;
    bool list_styles = false;
    bool list_backdrops = false;

    // Capture / input
    std::string device;            // -d/--device: index, /dev/videoN or name substring; empty = interactive/auto
    int width = 1280;
    int height = 720;
    int fps = 30;
    std::string image_path;        // --image <jpg>: one-shot mode
    std::string out_path = kDefaultOutPath; // --out <jpg>: output for --image mode
    std::string test_source;       // --test-source <jpg>: live pipeline fed with a still image

    // Anime stylization
    std::string style;             // --style <name>; empty = default style from the registry
    int style_size = 0;            // --style-size <px>; 0 = model default, else 128..1024
    float strength = 1.0f;         // --strength 0..1 blend of stylized vs original
    std::string background = "stylized"; // --background stylized|original
    std::string region = "face";   // --region face|eyes
    int bg_width = 640;            // --bg-width 256..1280: background stylizer input width
    int bg_every = 1;              // --bg-every 1..10: re-stylize the background every n-th frame
    bool stylize = true;           // --no-stylize => passthrough
    bool mirror = false;           // --mirror

    // Pre-style stage: virtual background and face smoothing
    std::string backdrop = "off";  // --backdrop off|blur[:n]|#rrggbb|<preset>|<file.jpg>; main parses it
    float backdrop_time = 0.0f;    // --backdrop-time <s>: animation time used by --image
    float beauty = 0.0f;           // --beauty 0..1 skin smoothing strength (0 = off)
    float beauty_detail = 0.35f;   // --beauty-detail 0..1 share of fine skin texture kept
    std::string matting_model = "auto"; // --matting-model auto|matting_large|pphumanseg

    // Face detection & tracking
    std::string face_model = "scrfd_2.5g_kps"; // --face-model scrfd_2.5g_kps|scrfd_10g_kps
    int face_size = 320;           // --face-size 160..960
    float face_conf = 0.5f;        // --face-conf 0.05..0.99
    int detect_every = 1;          // --detect-every 1..10
    float smoothing = 1.0f;        // --smoothing 0..4 (landmark filter strength multiplier)
    int max_faces = 1;             // --max-faces 1..4
    bool detect_gpu = false;       // --detect-gpu: run the face detector on Vulkan instead of the CPU

    // Output
    int jpeg_quality = 88;         // --jpeg-quality 1..100
    std::string host = "127.0.0.1"; // --host
    int port = 8788;               // -p/--port
    bool serve = true;             // --no-server disables HTTP (requires --loopback)
    std::string loopback;          // --loopback /dev/videoN (a bare N is normalized to /dev/videoN)

    // Runtime
    std::string models_dir;        // --models-dir
    bool use_cpu = false;          // --cpu
    int gpu = -1;                  // --gpu <index> (-1 = default device)
    int threads = 4;               // --threads 1..64
    bool fp32 = false;             // --fp32: disable fp16 storage for the stylizer
    int max_frames = 0;            // --max-frames (0 = unlimited)
    bool quiet = false;            // -q/--quiet
    bool verbose = false;          // -v/--verbose
};

// Validate and normalize a populated AppConfig (ranges, IPv4 host, model and
// style name syntax, flag combinations). Style names are only checked for
// charset/length here; main validates them against the style registry.
[[nodiscard]] bool validate_app_config(AppConfig& cfg, std::string& err);

// Parse CLI arguments into AppConfig. Returns false and populates err on
// invalid flags. -h/--help and -V/--version win immediately at the position
// they appear; -l/--list-devices, --list-styles and --list-backdrops skip value
// validation.
[[nodiscard]] bool parse_cli_args(int argc, const char* const* argv, AppConfig& cfg, std::string& err);

// Print formatted CLI usage/help text to stdout.
void print_cli_help(const char* argv0);

} // namespace acam
