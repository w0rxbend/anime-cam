// End-to-end checks that drive the built anime-cam binary (argv[1]) plus unit
// checks of the injectable CLI runtime helpers (device selection, models dir).
#include "capture/jpeg_file.hpp"
#include "cli_runtime.hpp"
#include "test_http_helpers.hpp"
#include "test_macros.hpp"

#include <arpa/inet.h>
#include <cerrno>
#include <csignal>
#include <fcntl.h>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <netinet/in.h>
#include <poll.h>
#include <sstream>
#include <string>
#include <sys/socket.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

namespace fs = std::filesystem;

struct CmdResult {
    int exit_code = -1;
    bool signaled = false;
    int term_sig = 0;
    std::string out;
    std::string err;
};

struct RunOptions {
    int signal_on_trigger = 0;
    std::string trigger_substring{};
};

CmdResult run_binary(const std::string& bin_path, const std::vector<std::string>& args,
                     const RunOptions& opts = {}) {
    int out_pipe[2] = {-1, -1};
    int err_pipe[2] = {-1, -1};
    CHECK(::pipe(out_pipe) == 0);
    CHECK(::pipe(err_pipe) == 0);

    const pid_t pid = ::fork();
    CHECK(pid >= 0);
    if (pid == 0) {
        ::dup2(out_pipe[1], STDOUT_FILENO);
        ::dup2(err_pipe[1], STDERR_FILENO);
        ::close(out_pipe[0]);
        ::close(out_pipe[1]);
        ::close(err_pipe[0]);
        ::close(err_pipe[1]);
        const int devnull = ::open("/dev/null", O_RDONLY);
        if (devnull >= 0) {
            ::dup2(devnull, STDIN_FILENO);
            ::close(devnull);
        }
        std::vector<char*> argv;
        argv.reserve(args.size() + 2);
        argv.push_back(const_cast<char*>(bin_path.c_str()));
        for (const auto& a : args) {
            argv.push_back(const_cast<char*>(a.c_str()));
        }
        argv.push_back(nullptr);
        ::execv(bin_path.c_str(), argv.data());
        _exit(127);
    }

    ::close(out_pipe[1]);
    ::close(err_pipe[1]);

    CmdResult res;
    bool signal_sent = false;
    pollfd pfds[2] = {
        {out_pipe[0], POLLIN, 0},
        {err_pipe[0], POLLIN, 0},
    };
    int open_fds = 2;
    char buf[4096];
    while (open_fds > 0) {
        const int pr = ::poll(pfds, 2, 150000);
        if (pr < 0 && errno == EINTR) continue;
        if (pr <= 0) {
            ::kill(pid, SIGKILL);
            std::cerr << "child timed out; stdout so far:\n" << res.out << "\nstderr so far:\n" << res.err << "\n";
        }
        CHECK(pr > 0);
        for (int i = 0; i < 2; ++i) {
            if (pfds[i].fd < 0) continue;
            if ((pfds[i].revents & (POLLIN | POLLHUP | POLLERR)) != 0) {
                const ssize_t n = ::read(pfds[i].fd, buf, sizeof(buf));
                if (n > 0) {
                    (i == 0 ? res.out : res.err).append(buf, static_cast<size_t>(n));
                    if (i == 0 && opts.signal_on_trigger != 0 && !signal_sent &&
                        res.out.find(opts.trigger_substring) != std::string::npos) {
                        CHECK(::kill(pid, opts.signal_on_trigger) == 0);
                        signal_sent = true;
                    }
                } else if (n == 0 || (n < 0 && errno != EINTR)) {
                    ::close(pfds[i].fd);
                    pfds[i].fd = -1;
                    --open_fds;
                }
            }
        }
    }

    int status = 0;
    while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
    if (WIFEXITED(status)) {
        res.exit_code = WEXITSTATUS(status);
    } else if (WIFSIGNALED(status)) {
        res.signaled = true;
        res.term_sig = WTERMSIG(status);
    }
    if (opts.signal_on_trigger != 0) {
        CHECK(signal_sent);
    }
    return res;
}

bool contains(const std::string& haystack, const std::string& needle) {
    return haystack.find(needle) != std::string::npos;
}

// A live anime-cam child that is talked to over HTTP while it runs. stdout is
// read until the banner is complete; stderr goes to a file.
struct LiveChild {
    pid_t pid = -1;
    int out_fd = -1;
    std::string out;

    LiveChild(const std::string& bin_path, const std::vector<std::string>& args, const fs::path& err_file) {
        int out_pipe[2] = {-1, -1};
        CHECK(::pipe(out_pipe) == 0);
        pid = ::fork();
        CHECK(pid >= 0);
        if (pid == 0) {
            ::dup2(out_pipe[1], STDOUT_FILENO);
            ::close(out_pipe[0]);
            ::close(out_pipe[1]);
            const int err_fd = ::open(err_file.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
            if (err_fd >= 0) {
                ::dup2(err_fd, STDERR_FILENO);
                ::close(err_fd);
            }
            const int devnull = ::open("/dev/null", O_RDONLY);
            if (devnull >= 0) {
                ::dup2(devnull, STDIN_FILENO);
                ::close(devnull);
            }
            std::vector<char*> argv;
            argv.push_back(const_cast<char*>(bin_path.c_str()));
            for (const auto& a : args) {
                argv.push_back(const_cast<char*>(a.c_str()));
            }
            argv.push_back(nullptr);
            ::execv(bin_path.c_str(), argv.data());
            _exit(127);
        }
        ::close(out_pipe[1]);
        out_fd = out_pipe[0];
        char buf[4096];
        while (out.find("Press Ctrl+C to stop.") == std::string::npos) {
            pollfd pfd{out_fd, POLLIN, 0};
            const int pr = ::poll(&pfd, 1, 150000);
            if (pr < 0 && errno == EINTR) continue;
            const ssize_t n = pr > 0 ? ::read(out_fd, buf, sizeof(buf)) : 0;
            if (n <= 0) {
                ::kill(pid, SIGKILL);
                std::cerr << "live child did not start; stdout so far:\n" << out << "\n";
            }
            CHECK(n > 0);
            out.append(buf, static_cast<size_t>(n));
        }
    }

    // SIGINT, drain stdout, expect a clean exit.
    void stop() {
        CHECK(::kill(pid, SIGINT) == 0);
        char buf[4096];
        for (;;) {
            const ssize_t n = ::read(out_fd, buf, sizeof(buf));
            if (n > 0) {
                out.append(buf, static_cast<size_t>(n));
            } else if (n == 0 || errno != EINTR) {
                break;
            }
        }
        ::close(out_fd);
        int status = 0;
        while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
        CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);
    }
};

// GET with a receive timeout long enough for a /snapshot.jpg that waits.
std::string http_get(int port, const std::string& path) {
    const int fd = test_http::connect_local(port, 20);
    CHECK(fd >= 0);
    const std::string req = "GET " + path + " HTTP/1.1\r\nHost: 127.0.0.1:" + std::to_string(port) +
                            "\r\nConnection: close\r\n\r\n";
    CHECK(::send(fd, req.data(), req.size(), MSG_NOSIGNAL) == static_cast<ssize_t>(req.size()));
    std::string resp;
    char buf[4096];
    for (;;) {
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n > 0) {
            resp.append(buf, static_cast<size_t>(n));
        } else if (n == 0 || errno != EINTR) {
            break;
        }
    }
    ::close(fd);
    return resp;
}

// True when the optional ghibli model is installed where even the cleaned
// environment of this test finds it (a system data directory).
bool g_external_model_visible = false;

// A models directory that only holds the detector, the default style and anime.
void link_models(const fs::path& dir, bool with_alpha_mask) {
    fs::create_directories(dir);
    std::vector<std::string> names = {"scrfd_2.5g_kps.ncnn.param", "scrfd_2.5g_kps.ncnn.bin",
                                      "dctnet_anime_h.ncnn.param", "dctnet_anime_h.ncnn.bin",
                                      "dctnet_anime_bg.ncnn.param", "dctnet_anime_bg.ncnn.bin",
                                      "dctnet_artstyle_h.ncnn.param", "dctnet_artstyle_h.ncnn.bin"};
    if (with_alpha_mask) {
        names.push_back("dctnet_alpha_288.gray");
    }
    for (const std::string& name : names) {
        fs::create_symlink(fs::path(ANIMECAM_MODELS_DIR) / name, dir / name);
    }
}

void expect_exit(const CmdResult& r, int code) {
    if (r.exit_code != code || r.signaled) {
        std::cerr << "unexpected exit " << r.exit_code << " (signal " << r.term_sig << "), wanted " << code
                  << "\nstdout:\n" << r.out << "\nstderr:\n" << r.err << "\n";
    }
    CHECK(!r.signaled);
    CHECK(r.exit_code == code);
}

// A free TCP port on 127.0.0.1 (bind to port 0, read it back, release it).
int ephemeral_port() {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    CHECK(fd >= 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    CHECK(::bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);
    socklen_t len = sizeof(addr);
    CHECK(::getsockname(fd, reinterpret_cast<sockaddr*>(&addr), &len) == 0);
    ::close(fd);
    return ntohs(addr.sin_port);
}

double mean_abs_diff(const acam::FrameRGB& a, const acam::FrameRGB& b) {
    CHECK(a.data.size() == b.data.size() && !a.data.empty());
    uint64_t sum = 0;
    for (size_t i = 0; i < a.data.size(); ++i) {
        sum += static_cast<uint64_t>(std::abs(static_cast<int>(a.data[i]) - static_cast<int>(b.data[i])));
    }
    return static_cast<double>(sum) / static_cast<double>(a.data.size());
}

acam::VideoDeviceInfo dev(int index, const char* path, const char* name, const char* driver, bool loopback) {
    acam::VideoDeviceInfo d;
    d.index = index;
    d.path = path;
    d.name = name;
    d.driver = driver;
    d.bus_info = "usb";
    d.formats = {"MJPG"};
    d.is_loopback = loopback;
    return d;
}

struct DriverOnly {
    std::string driver;
};

void test_device_selection_seam() {
    using namespace acam;
    CHECK(device_is_loopback(DriverOnly{"v4l2 loopback"}) && !device_is_loopback(DriverOnly{"uvcvideo"}));
    const std::vector<VideoDeviceInfo> devs = {
        dev(0, "/dev/video10", "anime-cam", "v4l2 loopback", true),
        dev(1, "/dev/video0", "Logitech BRIO", "uvcvideo", false),
        dev(2, "/dev/video2", "USB Cam", "uvcvideo", false),
        dev(3, "/dev/video11", "OBS Cam", "v4l2 loopback", false), // driver-only detection
    };
    std::ostringstream out;
    std::istringstream in;
    bool interactive = false;
    bool listed = false;
    DeviceSelectIO io{[&] { listed = true; return devs; }, [&] { return interactive; },
                      [] { return InputWaitStatus::Ready; }, [] { return false; }, &in, &out, {}};
    std::string chosen;
    std::string err;
    CHECK(select_device("/dev/video9", io, chosen, err) && chosen == "/dev/video9" && !listed);
    CHECK(select_device("", io, chosen, err) && chosen == "/dev/video0");
    CHECK(contains(out.str(), "auto-selected [1] /dev/video0"));
    CHECK(contains(out.str(), "never auto-selected"));
    io.exclude_path = "/dev/video0";
    CHECK(select_device("", io, chosen, err) && chosen == "/dev/video2");
    io.exclude_path.clear();
    CHECK(select_device("0", io, chosen, err) && chosen == "/dev/video10"); // explicit loopback is fine
    CHECK(select_device(" 2 ", io, chosen, err) && chosen == "/dev/video2");
    CHECK(!select_device("9", io, chosen, err) && contains(err, "out of range"));
    CHECK(!select_device("-1", io, chosen, err) && contains(err, "Invalid --device"));
    CHECK(!select_device("  ", io, chosen, err) && contains(err, "Invalid --device"));
    CHECK(select_device("brio", io, chosen, err) && chosen == "/dev/video0");
    CHECK(select_device("cam", io, chosen, err) && chosen == "/dev/video2"); // real camera beats loopbacks
    CHECK(select_device("obs", io, chosen, err) && chosen == "/dev/video11");
    CHECK(!select_device("nope", io, chosen, err) && contains(err, "No video capture device matches"));

    interactive = true;
    in.str("\n");
    in.clear();
    out.str("");
    CHECK(select_device("", io, chosen, err) && chosen == "/dev/video0");
    CHECK(contains(out.str(), "Select device index [1]: "));
    in.str("3\n");
    in.clear();
    CHECK(select_device("", io, chosen, err) && chosen == "/dev/video11");
    in.str("x\n");
    in.clear();
    CHECK(!select_device("", io, chosen, err) && contains(err, "Invalid numeric selection"));
    in.str("");
    in.clear();
    CHECK(!select_device("", io, chosen, err) && contains(err, "EOF"));
    io.stop_requested = [] { return true; };
    CHECK(!select_device("", io, chosen, err) && contains(err, "Interrupted"));
    io.stop_requested = [] { return false; };

    const std::vector<VideoDeviceInfo> only_loopback = {devs[0], devs[3]};
    io.list_devices = [&] { return only_loopback; };
    CHECK(!select_device("", io, chosen, err) && contains(err, "No camera to auto-select"));
    io.list_devices = [] { return std::vector<VideoDeviceInfo>{}; };
    CHECK(!select_device("", io, chosen, err) && contains(err, "No V4L2"));
}

void test_find_models_dir(const fs::path& tmp) {
    using namespace acam;
    const fs::path root = tmp / "models-lookup";
    fs::create_directories(root / "bin");
    fs::create_directories(root / "models");
    CHECK(find_models_dir(nullptr, "/x", root / "bin" / "anime-cam") == "/x");
    CHECK(find_models_dir(nullptr, "", root / "bin" / "anime-cam") == "models");
    std::ofstream(root / "models" / "scrfd_2.5g_kps.ncnn.param") << "x";
    CHECK(find_models_dir(nullptr, "", root / "bin" / "anime-cam") == "models"); // half a pair is not enough
    std::ofstream(root / "models" / "scrfd_2.5g_kps.ncnn.bin") << "x";
    CHECK(find_models_dir(nullptr, "", root / "bin" / "anime-cam") == (root / "models").string());
    CHECK(model_pair_exists(root / "models", "scrfd_2.5g_kps"));
    CHECK(!model_pair_exists(root / "models", "dctnet_anime_h"));
}

// Where models that are not built in are looked for, in order.
void test_model_search_dirs() {
    using namespace acam;
    using Dirs = std::vector<std::string>;
    const fs::path exe = "/opt/acam/bin/anime-cam";
    {
        // Nothing set: the XDG defaults.
        ModelSearchEnv env;
        env.home = "/home/u";
        CHECK(model_search_dirs("models", env, exe) ==
              (Dirs{"models", "/home/u/.local/share/anime-cam/models", "/usr/local/share/anime-cam/models",
                    "/usr/share/anime-cam/models", "/opt/acam/share/anime-cam/models"}));
    }
    {
        // Everything set: --models-dir, $ANIME_CAM_MODELS, $XDG_DATA_HOME, each $XDG_DATA_DIRS, <exe>/../share.
        ModelSearchEnv env;
        env.anime_cam_models = "/env/models/";
        env.xdg_data_home = "/xdg/home";
        env.home = "/home/u";
        env.xdg_data_dirs = "/a/share:/b/share/";
        CHECK(model_search_dirs("/cli", env, exe) ==
              (Dirs{"/cli", "/env/models", "/xdg/home/anime-cam/models", "/a/share/anime-cam/models",
                    "/b/share/anime-cam/models", "/opt/acam/share/anime-cam/models"}));
    }
    {
        // Relative XDG entries are ignored, empty ones skipped, duplicates dropped,
        // and an unknown executable path adds nothing.
        ModelSearchEnv env;
        env.xdg_data_home = "relative/data";
        env.home = "/home/u";
        env.xdg_data_dirs = ":rel:/usr/share::/usr/share:/home/u/.local/share";
        CHECK(model_search_dirs("/usr/share/anime-cam/models", env, fs::path()) ==
              (Dirs{"/usr/share/anime-cam/models", "/home/u/.local/share/anime-cam/models"}));
    }
    {
        // No HOME at all (a service): only the system directories.
        const ModelSearchEnv env;
        CHECK(model_search_dirs("", env, fs::path()) ==
              (Dirs{"/usr/local/share/anime-cam/models", "/usr/share/anime-cam/models"}));
    }
}

void test_immediate_actions(const std::string& bin) {
    {
        const CmdResult r = run_binary(bin, {"--version"});
        expect_exit(r, 0);
        CHECK(r.out.rfind("anime-cam ", 0) == 0);
        CHECK(contains(r.out, "embedded models)") || contains(r.out, "(external models)"));
        CHECK(r.err.empty());
    }
    {
        // --help names the same version as --version.
        const CmdResult v = run_binary(bin, {"--version"});
        const size_t end = v.out.find(" (");
        CHECK(end != std::string::npos && end > std::string("anime-cam ").size());
        const std::string name_and_version = v.out.substr(0, end);
        const CmdResult r = run_binary(bin, {"--help"});
        expect_exit(r, 0);
        CHECK(r.out.rfind(name_and_version + " - ", 0) == 0);
        for (const char* needle : {"Usage:", "--style", "--background", "--bg-width", "--bg-every",
                                   "--max-faces", "--test-source", "--detect-gpu", "--loopback",
                                   "/api/control", "Exit status:"}) {
            CHECK(contains(r.out, needle));
        }
        CHECK(!contains(r.out, "or soft")); // the retired "soft" background mode
        CHECK(r.err.empty());
    }
    {
        const CmdResult r = run_binary(bin, {"--list-styles", "--models-dir", ANIMECAM_MODELS_DIR});
        expect_exit(r, 0);
        for (const char* name : {"anime", "3d", "handdrawn", "sketch", "artstyle", "design", "illustration",
                                 "paint", "ghibli"}) {
            CHECK(contains(r.out, std::string("  ") + name + " "));
        }
        CHECK(contains(r.out, "(default)"));
        CHECK(contains(r.out, "Bold painted art-poster look (default)")); // artstyle
        CHECK(contains(r.out, "Regions (--region): face (default), eyes"));
        // The environment of this test has no external models (see main()).
        CHECK(g_external_model_visible ||
              contains(r.out, "external: not installed \xE2\x80\x94 run tools/convert/fetch_ghibli.sh"));
        CHECK(contains(r.out, "non-commercial"));
        CHECK(contains(r.out, "Apache-2.0"));
        CHECK(contains(r.out, "MIT"));
        CHECK(contains(r.out, "embedded: no"));
        CHECK(!contains(r.out, "MISSING"));
    }
    {
        const CmdResult r = run_binary(bin, {"--list-styles"});
        expect_exit(r, 0);
        CHECK(contains(r.out, "embedded: "));
    }
    {
        const CmdResult r = run_binary(bin, {"--list-devices"});
        expect_exit(r, 0);
        CHECK(contains(r.out, "video capture devices"));
    }
}

void test_bad_command_lines(const std::string& bin) {
    const std::vector<std::vector<std::string>> bad = {
        {"--bogus"},
        {"--port", "0"},
        {"--style"},
        {"--style", "no-such-style"},
        {"--background", "soft"},
        {"--region", "mouth"},
        {"--region"},
        {"--bg-width", "100"},
        {"--max-faces", "9"},
        {"--out", "x.jpg"},
        {"--no-server"},
        {"--image", "a.jpg", "--test-source", "b.jpg"},
        {"--cpu", "--gpu", "0"},
    };
    for (const auto& args : bad) {
        const CmdResult r = run_binary(bin, args);
        expect_exit(r, 2);
        CHECK(contains(r.err, "Error: "));
        CHECK(r.out.empty());
    }
    {
        const CmdResult r = run_binary(bin, {"--style", "no-such-style"});
        CHECK(contains(r.err, "anime, 3d"));
    }
    // Runtime failures are exit 1.
    {
        const CmdResult r = run_binary(bin, {"--cpu", "--image", "/nonexistent/in.jpg", "--out", "/tmp/x.jpg"});
        expect_exit(r, 1);
        CHECK(contains(r.err, "Error: "));
    }
    {
        const CmdResult r = run_binary(bin, {"--cpu", "--test-source", "/nonexistent/in.jpg", "--no-server",
                                             "--loopback", "/dev/video250"});
        expect_exit(r, 1);
    }
    {
        const CmdResult r = run_binary(bin, {"--cpu", "--image", std::string(ANIMECAM_MODELS_DIR) + "/test.jpg",
                                             "--out", "/tmp/x.jpg", "--models-dir", "/nonexistent-models"});
        expect_exit(r, 1);
        CHECK(contains(r.err, "not found"));
    }
}

void test_image_mode(const std::string& bin, const fs::path& tmp) {
    const std::string input = std::string(ANIMECAM_MODELS_DIR) + "/test.jpg";
    acam::FrameRGB src;
    std::string err;
    CHECK(acam::load_jpeg_file(input, src, err));

    acam::FrameRGB anime;
    for (const char* style : {"anime", "sketch"}) {
        const fs::path out = tmp / (std::string("out-") + style + ".jpg");
        const CmdResult r = run_binary(bin, {"--cpu", "--image", input, "--out", out.string(), "--style", style});
        expect_exit(r, 0);
        CHECK(contains(r.out, "Wrote " + out.string()));
        CHECK(contains(r.out, "faces 1"));
        CHECK(contains(r.out, "region face"));
        CHECK(contains(r.out, "background stylized"));
        acam::FrameRGB got;
        CHECK(acam::load_jpeg_file(out.string(), got, err));
        CHECK(got.width == src.width && got.height == src.height);
        CHECK(mean_abs_diff(got, src) > 3.0);
        if (std::string(style) == "anime") {
            anime = got;
        } else {
            CHECK(mean_abs_diff(got, anime) > 3.0); // different styles really differ
        }
    }

    // Face only, half strength, mirrored, external models: still a valid image,
    // closer to the (mirrored) input than the full-strength result.
    {
        const fs::path out = tmp / "out-face-only.jpg";
        const CmdResult r = run_binary(bin, {"--cpu", "--image", input, "--out", out.string(), "--background",
                                             "original", "--strength", "0.5", "--models-dir",
                                             ANIMECAM_MODELS_DIR, "-q"});
        expect_exit(r, 0);
        CHECK(r.out.empty());
        acam::FrameRGB got;
        CHECK(acam::load_jpeg_file(out.string(), got, err));
        CHECK(got.width == src.width && got.height == src.height);
        const double d = mean_abs_diff(got, src);
        CHECK(d > 0.2);
        CHECK(d < mean_abs_diff(anime, src));
    }
    // The default style is artstyle.
    {
        const fs::path out = tmp / "out-default.jpg";
        const CmdResult r = run_binary(bin, {"--cpu", "--image", input, "--out", out.string()});
        expect_exit(r, 0);
        CHECK(contains(r.out, "style artstyle, faces 1"));
    }
    // Eyes only: the head model runs, but only the eyes change; no background model.
    {
        const fs::path out = tmp / "out-eyes.jpg";
        const CmdResult r = run_binary(bin, {"--cpu", "--image", input, "--out", out.string(), "--style", "anime",
                                             "--region", "eyes", "--jpeg-quality", "97"});
        expect_exit(r, 0);
        CHECK(contains(r.out, "faces 1, region eyes, background original"));
        acam::FrameRGB got;
        CHECK(acam::load_jpeg_file(out.string(), got, err));
        CHECK(got.width == src.width && got.height == src.height);
        const double d = mean_abs_diff(got, src);
        CHECK(d > 0.02);                              // something changed ...
        CHECK(d < 2.0);                               // ... but only a small part of the picture
        CHECK(d < mean_abs_diff(anime, src) * 0.25);
    }
    // Passthrough.
    {
        const fs::path out = tmp / "out-passthrough.jpg";
        const CmdResult r = run_binary(bin, {"--cpu", "--image", input, "--out", out.string(), "--no-stylize",
                                             "--jpeg-quality", "97"});
        expect_exit(r, 0);
        acam::FrameRGB got;
        CHECK(acam::load_jpeg_file(out.string(), got, err));
        CHECK(got.width == src.width && got.height == src.height);
        CHECK(mean_abs_diff(got, src) < 2.0);
    }
}

// --models-dir with only some of the models.
void test_partial_models_dir(const std::string& bin, const fs::path& tmp) {
    const std::string input = std::string(ANIMECAM_MODELS_DIR) + "/test.jpg";
    const bool embedded = contains(run_binary(bin, {"--version"}).out, "embedded models)");

    // (The default style, artstyle, is in the directory too.)
    // The DCT-Net blend mask is not a model file: when the directory has none,
    // the built-in one serves (a build without embedded models says what to do).
    {
        const fs::path dir = tmp / "models-no-mask";
        link_models(dir, false);
        const fs::path out = tmp / "out-no-mask.jpg";
        const CmdResult r = run_binary(bin, {"--cpu", "--image", input, "--out", out.string(), "--models-dir",
                                             dir.string()});
        if (embedded) {
            expect_exit(r, 0);
            CHECK(contains(r.out, "faces 1"));
        } else {
            expect_exit(r, 1);
            CHECK(contains(r.err, "dctnet_alpha_288.gray"));
            CHECK(contains(r.err, "copy it from"));
            CHECK(!contains(r.err, "pass --models-dir"));
        }
    }

    // Live: /api/status only offers the styles that can be loaded, and a
    // snapshot works without any viewer attached.
    {
        const fs::path dir = tmp / "models-anime-only";
        link_models(dir, true);
        const int port = ephemeral_port();
        LiveChild child(bin, {"--cpu", "--test-source", input, "--port", std::to_string(port), "--width", "320",
                              "--height", "240", "--bg-width", "256", "--fps", "15", "--models-dir",
                              dir.string()},
                        tmp / "live-stderr.txt");
        const std::string status = http_get(port, "/api/status");
        CHECK(contains(status, "200 OK"));
        CHECK(contains(status, "\"styles\":[\"anime\",\"artstyle\"],"));
        CHECK(contains(status, "\"regions\":[\"face\",\"eyes\"],"));
        CHECK(contains(status, "\"style_info\":[")); // the full registry is still described

        const std::string snap = http_get(port, "/snapshot.jpg");
        CHECK(contains(snap, "200 OK"));
        CHECK(contains(snap, "Content-Type: image/jpeg"));
        // A second one right away is served as well (fresh frame or the cached one).
        CHECK(contains(http_get(port, "/snapshot.jpg"), "200 OK"));
        child.stop();
        CHECK(contains(child.out, "Processed "));
    }
}

std::string http_post(int port, const std::string& path) {
    const int fd = test_http::connect_local(port, 20);
    CHECK(fd >= 0);
    const std::string req = "POST " + path + " HTTP/1.1\r\nHost: 127.0.0.1:" + std::to_string(port) +
                            "\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
    CHECK(::send(fd, req.data(), req.size(), MSG_NOSIGNAL) == static_cast<ssize_t>(req.size()));
    std::string resp;
    char buf[4096];
    for (;;) {
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n > 0) {
            resp.append(buf, static_cast<size_t>(n));
        } else if (n == 0 || errno != EINTR) {
            break;
        }
    }
    ::close(fd);
    return resp;
}

std::string read_file(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

// Polls /api/state until it contains `needle` (or ~20 s passed).
bool wait_for_state(int port, const std::string& needle) {
    for (int i = 0; i < 200; ++i) {
        if (contains(http_get(port, "/api/state"), needle)) {
            return true;
        }
        ::usleep(100 * 1000);
    }
    return false;
}

// The region control: CLI start value, live toggle, telemetry.
void test_live_region(const std::string& bin, const fs::path& tmp) {
    const std::string input = std::string(ANIMECAM_MODELS_DIR) + "/test.jpg";
    const int port = ephemeral_port();
    const fs::path err_file = tmp / "live-region-stderr.txt";
    LiveChild child(bin, {"--cpu", "--test-source", input, "--port", std::to_string(port), "--width", "320",
                          "--height", "240", "--bg-width", "256", "--fps", "15", "--style", "anime", "--region",
                          "eyes"},
                    err_file);
    CHECK(contains(child.out, "Style    : anime (region eyes, background original"));
    CHECK(contains(http_get(port, "/api/status"), "\"regions\":[\"face\",\"eyes\"]"));
    CHECK(contains(http_get(port, "/snapshot.jpg"), "200 OK"));
    CHECK(wait_for_state(port, "\"region\":\"eyes\""));
    CHECK(contains(http_post(port, "/api/control?region=face"), "204 No Content"));
    CHECK(wait_for_state(port, "\"region\":\"face\""));
    CHECK(contains(http_get(port, "/snapshot.jpg"), "200 OK"));
    // An unknown region is accepted by the HTTP layer and ignored with a warning.
    CHECK(contains(http_post(port, "/api/control?region=mouth"), "204 No Content"));
    ::usleep(500 * 1000); // let the main loop take it before the next request replaces it
    CHECK(contains(http_get(port, "/api/state"), "\"region\":\"face\""));
    CHECK(contains(http_post(port, "/api/control?region=eyes&mirror=1"), "204 No Content"));
    CHECK(wait_for_state(port, "\"region\":\"eyes\""));
    CHECK(contains(http_get(port, "/snapshot.jpg"), "200 OK"));
    child.stop();
    CHECK(contains(read_file(err_file), "ignored unknown region 'mouth' (face or eyes)"));
}

// The optional external style on a machine that does not have it.
void test_external_style_missing(const std::string& bin, const fs::path& tmp) {
    if (g_external_model_visible) {
        std::cout << "main_cli_test: ghibli model installed system-wide, skipping the not-installed tests\n";
        return;
    }
    const std::string input = std::string(ANIMECAM_MODELS_DIR) + "/test.jpg";
    for (const bool image : {true, false}) {
        const CmdResult r =
            image ? run_binary(bin, {"--cpu", "--image", input, "--out", (tmp / "never.jpg").string(), "--style",
                                     "ghibli"})
                  : run_binary(bin, {"--cpu", "--test-source", input, "--style", "ghibli", "--port",
                                     std::to_string(ephemeral_port())});
        expect_exit(r, 1);
        CHECK(contains(r.err, "Error: style 'ghibli' needs an external model that is not installed"));
        CHECK(contains(r.err, "run tools/convert/fetch_ghibli.sh"));
        CHECK(contains(r.err, "agv3_ghibli_c1.ncnn.param/.bin"));
        CHECK(r.out.empty());
        CHECK(!fs::exists(tmp / "never.jpg"));
    }
    // Live: not offered by /api/status; a request for it is ignored with a warning.
    const int port = ephemeral_port();
    const fs::path err_file = tmp / "live-ghibli-missing-stderr.txt";
    LiveChild child(bin, {"--cpu", "--test-source", input, "--port", std::to_string(port), "--width", "320",
                          "--height", "240", "--bg-width", "256", "--fps", "15", "--style", "anime"},
                    err_file);
    const std::string status = http_get(port, "/api/status");
    const size_t styles_at = status.find("\"styles\":[");
    CHECK(styles_at != std::string::npos);
    const std::string offered = status.substr(styles_at, status.find(']', styles_at) - styles_at);
    CHECK(contains(offered, "\"artstyle\"") && !contains(offered, "ghibli"));
    CHECK(contains(status, "\"name\":\"ghibli\"")); // still described in style_info
    CHECK(contains(http_post(port, "/api/control?style=ghibli"), "204 No Content"));
    CHECK(contains(http_get(port, "/snapshot.jpg"), "200 OK"));
    CHECK(wait_for_state(port, "\"style\":\"anime\",\"active_style\":\"anime\""));
    child.stop();
    const std::string log = read_file(err_file);
    CHECK(contains(log, "ignored style request: style 'ghibli' needs an external model"));
    CHECK(contains(log, "fetch_ghibli.sh"));
}

// ... and on a machine that has it (skipped when it is not installed).
void test_external_style_installed(const std::string& bin, const fs::path& tmp, const std::string& ghibli_dir) {
    if (ghibli_dir.empty()) {
        std::cout << "main_cli_test: ghibli model not installed, skipping its tests\n";
        return;
    }
    const std::string input = std::string(ANIMECAM_MODELS_DIR) + "/test.jpg";
    CHECK(::setenv("ANIME_CAM_MODELS", ghibli_dir.c_str(), 1) == 0);
    {
        const CmdResult r = run_binary(bin, {"--list-styles"});
        expect_exit(r, 0);
        CHECK(contains(r.out, "external: installed (" + ghibli_dir + ")"));
        CHECK(!contains(r.out, "not installed"));
    }
    acam::FrameRGB src;
    std::string err;
    CHECK(acam::load_jpeg_file(input, src, err));
    {
        // --region and --background do not apply to a full-frame style.
        const fs::path out = tmp / "out-ghibli.jpg";
        const CmdResult r = run_binary(bin, {"--cpu", "--image", input, "--out", out.string(), "--style", "ghibli",
                                             "--region", "eyes", "--background", "original", "--bg-width", "256"});
        expect_exit(r, 0);
        CHECK(contains(r.out, "style ghibli, whole frame"));
        CHECK(r.err.empty()); // in particular no "no face found"
        acam::FrameRGB got;
        CHECK(acam::load_jpeg_file(out.string(), got, err));
        CHECK(got.width == src.width && got.height == src.height);
        CHECK(mean_abs_diff(got, src) > 3.0);
    }
    {
        // Live: offered, and reachable from a face style and back.
        const int port = ephemeral_port();
        LiveChild child(bin, {"--cpu", "--test-source", input, "--port", std::to_string(port), "--width", "320",
                              "--height", "240", "--bg-width", "256", "--fps", "15", "--style", "anime"},
                        tmp / "live-ghibli-stderr.txt");
        CHECK(contains(http_get(port, "/api/status"), "\"ghibli\"],"));
        CHECK(contains(http_get(port, "/snapshot.jpg"), "200 OK"));
        CHECK(contains(http_post(port, "/api/control?style=ghibli"), "204 No Content"));
        bool switched = false;
        for (int i = 0; i < 60 && !switched; ++i) {
            CHECK(contains(http_get(port, "/snapshot.jpg"), "200 OK")); // frames drive the style loader
            switched = contains(http_get(port, "/api/state"), "\"active_style\":\"ghibli\"");
        }
        CHECK(switched);
        CHECK(contains(http_post(port, "/api/control?style=anime&region=eyes"), "204 No Content"));
        switched = false;
        for (int i = 0; i < 60 && !switched; ++i) {
            CHECK(contains(http_get(port, "/snapshot.jpg"), "200 OK"));
            switched = contains(http_get(port, "/api/state"), "\"active_style\":\"anime\"");
        }
        CHECK(switched);
        child.stop();
    }
    CHECK(::unsetenv("ANIME_CAM_MODELS") == 0);
}

void test_live_test_source(const std::string& bin) {
    const std::string input = std::string(ANIMECAM_MODELS_DIR) + "/test.jpg";
    {
        const CmdResult r = run_binary(bin, {"--cpu", "--test-source", input, "--max-frames", "5", "--port",
                                             std::to_string(ephemeral_port()), "--width", "320", "--height",
                                             "240", "--bg-width", "256", "--fps", "15"});
        expect_exit(r, 0);
        CHECK(contains(r.out, "camera"));
        CHECK(!contains(r.out, "//camera"));
        CHECK(contains(r.out, "Processed 5 frames"));
        CHECK(contains(r.out, "Average per stylized frame"));
    }
    // Clean, quick stop on SIGINT / SIGTERM once the banner is out.
    for (const int sig : {SIGINT, SIGTERM}) {
        RunOptions opts;
        opts.signal_on_trigger = sig;
        opts.trigger_substring = "Press Ctrl+C to stop.";
        const CmdResult r = run_binary(bin, {"--cpu", "--test-source", input, "--port",
                                             std::to_string(ephemeral_port()), "--width", "320", "--height",
                                             "240", "--bg-width", "256", "--fps", "15"}, opts);
        expect_exit(r, 0);
        CHECK(contains(r.out, "Processed "));
    }
}

} // namespace

int main(int argc, char** argv) {
    CHECK(argc >= 2);
    const std::string bin = argv[1];

    const fs::path tmp = fs::temp_directory_path() / ("anime-cam-cli-test-" + std::to_string(::getpid()));
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp);

    // Where the optional external model really is (if anywhere), before the
    // environment is pointed at empty directories so that every other test
    // behaves like on a machine without it.
    std::string ghibli_dir;
    for (const std::string& dir :
         acam::model_search_dirs("", acam::model_search_env_from_process(), fs::path())) {
        if (ghibli_dir.empty() && acam::model_pair_exists(dir, "agv3_ghibli_c1")) {
            ghibli_dir = fs::absolute(dir).string();
        }
    }
    const fs::path empty_home = tmp / "empty-home";
    fs::create_directories(empty_home / "data");
    CHECK(::setenv("HOME", empty_home.c_str(), 1) == 0);
    CHECK(::setenv("XDG_DATA_HOME", (empty_home / "data").c_str(), 1) == 0);
    CHECK(::unsetenv("ANIME_CAM_MODELS") == 0);
    // $XDG_DATA_DIRS is left alone (the Vulkan loader finds its drivers through
    // it), so a system-wide install is still visible: nothing can be said about
    // a machine without the model then.
    for (const std::string& dir :
         acam::model_search_dirs("", acam::model_search_env_from_process(), fs::path(bin))) {
        if (acam::model_pair_exists(dir, "agv3_ghibli_c1")) {
            g_external_model_visible = true;
        }
    }

    test_device_selection_seam();
    test_find_models_dir(tmp);
    test_model_search_dirs();
    test_immediate_actions(bin);
    test_bad_command_lines(bin);
    test_image_mode(bin, tmp);
    test_partial_models_dir(bin, tmp);
    test_live_region(bin, tmp);
    test_external_style_missing(bin, tmp);
    test_external_style_installed(bin, tmp, ghibli_dir);
    test_live_test_source(bin);

    fs::remove_all(tmp, ec);
    std::cout << "main_cli_test: OK\n";
    return 0;
}
