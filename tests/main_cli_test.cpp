// End-to-end checks that drive the built anime-cam binary (argv[1]) plus unit
// checks of the injectable CLI runtime helpers (device selection, models dir).
#include "capture/jpeg_file.hpp"
#include "cli_runtime.hpp"
#include "test_http_helpers.hpp"
#include "test_helpers.hpp"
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

using test_helpers::contains;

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

// Sends one "Connection: close" request and reads the whole response, with a
// receive timeout long enough for a /snapshot.jpg that waits.
std::string http_exchange(int port, const std::string& method, const std::string& path,
                          const std::string& extra_headers = "") {
    const int fd = test_http::connect_local(port, 20);
    CHECK(fd >= 0);
    const std::string req = method + " " + path + " HTTP/1.1\r\nHost: 127.0.0.1:" + std::to_string(port) +
                            "\r\n" + extra_headers + "Connection: close\r\n\r\n";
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

std::string http_get(int port, const std::string& path) {
    return http_exchange(port, "GET", path);
}

std::string http_post(int port, const std::string& path) {
    return http_exchange(port, "POST", path, "Content-Length: 0\r\n");
}

// A models directory that only holds the detector, the default style and handdrawn.
void link_models(const fs::path& dir, bool with_alpha_mask) {
    fs::create_directories(dir);
    std::vector<std::string> names = {"scrfd_2.5g_kps.ncnn.param", "scrfd_2.5g_kps.ncnn.bin",
                                      "dctnet_handdrawn_h.ncnn.param", "dctnet_handdrawn_h.ncnn.bin",
                                      "dctnet_handdrawn_bg.ncnn.param", "dctnet_handdrawn_bg.ncnn.bin",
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
    CHECK(!model_pair_exists(root / "models", "dctnet_handdrawn_h"));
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
        for (const char* name : {"3d", "handdrawn", "sketch", "artstyle", "illustration", "paint"}) {
            CHECK(contains(r.out, std::string("  ") + name + " "));
        }
        // ... and nothing else: a style is one line indented by two spaces.
        size_t listed = 0;
        for (size_t at = r.out.find("\n  "); at != std::string::npos; at = r.out.find("\n  ", at + 1)) {
            listed += r.out[at + 3] != ' ' ? 1 : 0;
        }
        CHECK(listed == 6);
        CHECK(contains(r.out, "(default)"));
        CHECK(contains(r.out, "Bold painted art-poster look (default)")); // artstyle
        CHECK(contains(r.out, "Regions (--region): face (default), eyes"));
        CHECK(!contains(r.out, "external"));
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
        const CmdResult r = run_binary(bin, {"--list-backdrops"});
        expect_exit(r, 0);
        for (const char* name : {"off", "blur", "aurora", "sunset", "sakura", "starfield", "speedlines", "bokeh",
                                 "sky", "neon", "rain", "trails", "echo", "ripples", "ink", "fireflies", "aura",
                                 "#rrggbb", "<file.jpg>"}) {
            CHECK(contains(r.out, std::string("  ") + name + " "));
        }
        CHECK(contains(r.out, "(animated)"));
        CHECK(contains(r.out, "(animated, interactive)"));
        CHECK(contains(r.out, "command line only"));
        // Says whether the two person-mask networks are part of the binary (the
        // packaging audit reads this line).
        CHECK(contains(r.out, "Person-mask networks (--matting-model): matting_large (embedded: "));
        CHECK(contains(r.out, ", pphumanseg (embedded: "));
        CHECK(r.err.empty());
        // Both listings in one go.
        const CmdResult both = run_binary(bin, {"--list-styles", "--list-backdrops"});
        expect_exit(both, 0);
        CHECK(contains(both.out, "Styles (--style") && contains(both.out, "Virtual backgrounds (--backdrop"));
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
        {"--backdrop"},
        {"--backdrop", "no-such-backdrop"},
        {"--backdrop", "#12345"},
        {"--backdrop", "blur:9"},
        {"--beauty", "2"},
        {"--beauty-detail", "-1"},
        {"--matting-model", "rvm"},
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
        expect_exit(r, 2);
        CHECK(contains(r.err, "Error: unknown --style 'no-such-style' (available: 3d, handdrawn, "));
    }
    {
        const CmdResult r = run_binary(bin, {"--backdrop", "no-such-backdrop"});
        CHECK(contains(r.err, "--backdrop: unknown backdrop 'no-such-backdrop'"));
        CHECK(contains(r.err, "sakura"));
    }
    // Runtime failures are exit 1.
    {
        // A backdrop picture that is not there (or not a JPEG).
        const CmdResult r = run_binary(bin, {"--cpu", "--image", std::string(ANIMECAM_MODELS_DIR) + "/test.jpg",
                                             "--out", "/tmp/x.jpg", "--backdrop", "/nonexistent/room.jpg"});
        expect_exit(r, 1);
        CHECK(contains(r.err, "Error: --backdrop: "));
        CHECK(contains(r.err, "JPEG"));
    }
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

    acam::FrameRGB handdrawn;
    for (const char* style : {"handdrawn", "sketch"}) {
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
        if (std::string(style) == "handdrawn") {
            handdrawn = got;
        } else {
            CHECK(mean_abs_diff(got, handdrawn) > 3.0); // different styles really differ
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
        CHECK(d < mean_abs_diff(handdrawn, src));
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
        const CmdResult r = run_binary(bin, {"--cpu", "--image", input, "--out", out.string(), "--style", "handdrawn",
                                             "--region", "eyes", "--jpeg-quality", "97"});
        expect_exit(r, 0);
        CHECK(contains(r.out, "faces 1, region eyes, background original"));
        acam::FrameRGB got;
        CHECK(acam::load_jpeg_file(out.string(), got, err));
        CHECK(got.width == src.width && got.height == src.height);
        const double d = mean_abs_diff(got, src);
        CHECK(d > 0.02);                              // something changed ...
        CHECK(d < 2.0);                               // ... but only a small part of the picture
        CHECK(d < mean_abs_diff(handdrawn, src) * 0.25);
    }
    // Virtual background without a style: the corner of the photo becomes the
    // backdrop colour, the face stays as it was.
    {
        const fs::path out = tmp / "out-backdrop.jpg";
        const CmdResult r = run_binary(bin, {"--cpu", "--image", input, "--out", out.string(), "--no-stylize",
                                             "--backdrop", "#00ff00", "--beauty", "0.6", "--jpeg-quality", "97"});
        expect_exit(r, 0);
        CHECK(contains(r.out, "style off, backdrop #00ff00, smoothed faces 1)"));
        CHECK(!contains(r.out, "region face"));
        acam::FrameRGB got;
        CHECK(acam::load_jpeg_file(out.string(), got, err));
        CHECK(got.width == src.width && got.height == src.height);
        const uint8_t* corner = got.data.data() + (static_cast<size_t>(8) * got.width + 8) * 3;
        CHECK(corner[1] > 200 && corner[0] < 60 && corner[2] < 60);
        const size_t face = (static_cast<size_t>(200) * got.width + 330) * 3;
        CHECK(std::abs(got.data[face] - src.data[face]) < 30);
    }
    // ... and under a style, with an animated backdrop at a chosen moment and
    // both matting models. The image-file backdrop is the passthrough output.
    {
        const fs::path first = tmp / "out-backdrop-t0.jpg";
        const fs::path later = tmp / "out-backdrop-t30.jpg";
        const CmdResult a = run_binary(bin, {"--cpu", "--image", input, "--out", first.string(), "--style", "handdrawn",
                                             "--backdrop", "aurora", "--bg-width", "256", "-v"});
        expect_exit(a, 0);
        CHECK(contains(a.out, "faces 1, region face, background stylized, backdrop aurora"));
        CHECK(contains(a.out, "Matting  : pphumanseg")); // auto on the CPU
        const CmdResult b = run_binary(bin, {"--cpu", "--image", input, "--out", later.string(), "--style", "handdrawn",
                                             "--backdrop", "aurora", "--bg-width", "256", "--backdrop-time", "30",
                                             "--matting-model", "matting_large", "-v"});
        expect_exit(b, 0);
        CHECK(contains(b.out, "Matting  : matting_large"));
        acam::FrameRGB got_a;
        acam::FrameRGB got_b;
        CHECK(acam::load_jpeg_file(first.string(), got_a, err));
        CHECK(acam::load_jpeg_file(later.string(), got_b, err));
        CHECK(mean_abs_diff(got_a, got_b) > 0.5);
        CHECK(mean_abs_diff(got_a, src) > 10.0);

        const fs::path room = tmp / "out-passthrough-room.jpg";
        expect_exit(run_binary(bin, {"--cpu", "--image", input, "--out", room.string(), "--no-stylize"}), 0);
        const fs::path out = tmp / "out-backdrop-image.jpg";
        const CmdResult r = run_binary(bin, {"--cpu", "--image", input, "--out", out.string(), "--no-stylize",
                                             "--backdrop", room.string()});
        expect_exit(r, 0);
        CHECK(contains(r.out, "backdrop " + room.string()));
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
        const fs::path dir = tmp / "models-handdrawn-only";
        link_models(dir, true);
        const int port = ephemeral_port();
        LiveChild child(bin, {"--cpu", "--test-source", input, "--port", std::to_string(port), "--width", "320",
                              "--height", "240", "--bg-width", "256", "--fps", "15", "--models-dir",
                              dir.string()},
                        tmp / "live-stderr.txt");
        const std::string status = http_get(port, "/api/status");
        CHECK(contains(status, "200 OK"));
        CHECK(contains(status, "\"styles\":[\"handdrawn\",\"artstyle\"],"));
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
                          "--height", "240", "--bg-width", "256", "--fps", "15", "--style", "handdrawn", "--region",
                          "eyes"},
                    err_file);
    CHECK(contains(child.out, "Style    : handdrawn (region eyes, background original"));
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
    CHECK(contains(read_file_all(err_file), "ignored unknown region 'mouth' (face or eyes)"));
}

// Virtual background and face smoothing: CLI start values, live control, telemetry.
void test_live_backdrop(const std::string& bin, const fs::path& tmp) {
    const std::string input = std::string(ANIMECAM_MODELS_DIR) + "/test.jpg";
    const int port = ephemeral_port();
    const fs::path err_file = tmp / "live-backdrop-stderr.txt";
    LiveChild child(bin, {"--cpu", "--test-source", input, "--port", std::to_string(port), "--width", "320",
                          "--height", "240", "--bg-width", "256", "--fps", "15", "--no-stylize", "--backdrop",
                          "sakura", "--beauty", "0.5"},
                    err_file);
    CHECK(contains(child.out, "Pre-style: backdrop sakura, face smoothing 0.5"));
    const std::string status = http_get(port, "/api/status");
    CHECK(contains(status, "\"backdrops\":[\"none\",\"blur\",\"aurora\",\"sunset\",\"sakura\",\"starfield\","
                           "\"speedlines\",\"bokeh\",\"sky\",\"neon\",\"rain\",\"trails\",\"echo\",\"ripples\","
                           "\"ink\",\"fireflies\",\"aura\"],"));
    CHECK(contains(status, "\"matting\":\"pphumanseg"));
    CHECK(contains(http_get(port, "/snapshot.jpg"), "200 OK"));
    CHECK(wait_for_state(port, "\"backdrop\":\"sakura\""));
    CHECK(wait_for_state(port, "\"beauty\":0.5"));
    CHECK(contains(http_get(port, "/api/state"), "\"stylize\":false"));
    CHECK(contains(http_get(port, "/api/state"), "\"backdrop_only\":false"));

    CHECK(contains(http_post(port, "/api/control?backdrop=%23102030&beauty=0"), "204 No Content"));
    CHECK(wait_for_state(port, "\"backdrop\":\"#102030\""));
    // The form for hand-written URLs: hex digits without the '#'.
    CHECK(contains(http_post(port, "/api/control?backdrop=ff8800"), "204 No Content"));
    CHECK(wait_for_state(port, "\"backdrop\":\"#ff8800\""));
    CHECK(contains(http_get(port, "/api/state"), "\"rejected\":0,\"rejected_note\":\"\""));
    CHECK(wait_for_state(port, "\"beauty\":0.00"));
    CHECK(contains(http_post(port, "/api/control?backdrop=blur:2&stylize=1"), "204 No Content"));
    CHECK(wait_for_state(port, "\"backdrop\":\"blur:2\""));
    CHECK(wait_for_state(port, "\"stylize\":true"));
    CHECK(contains(http_get(port, "/snapshot.jpg"), "200 OK"));
    // A file is refused by the HTTP layer; an unknown name and "image" (no
    // picture was given) by the pipeline, with a warning.
    CHECK(contains(http_post(port, "/api/control?backdrop=/etc/passwd"), "400 Bad Request"));
    CHECK(contains(http_post(port, "/api/control?backdrop=room.jpg"), "400 Bad Request"));
    CHECK(contains(http_post(port, "/api/control?backdrop=nonsense"), "204 No Content"));
    ::usleep(500 * 1000);
    CHECK(contains(http_post(port, "/api/control?backdrop=image"), "204 No Content"));
    ::usleep(500 * 1000);
    CHECK(contains(http_get(port, "/api/state"), "\"backdrop\":\"blur:2\""));
    // What the pipeline ignored is in the telemetry, for the debug HUD of the camera page.
    CHECK(wait_for_state(port, "\"rejected\":2,\"rejected_note\":\"ignored backdrop request: no image "
                               "backdrop was given on the command line (--backdrop <file.jpg>)\""));
    CHECK(contains(http_post(port, "/api/control?backdrop=off"), "204 No Content"));
    CHECK(wait_for_state(port, "\"backdrop\":\"none\""));
    CHECK(contains(http_get(port, "/snapshot.jpg"), "200 OK"));
    child.stop();
    const std::string errors = read_file_all(err_file);
    CHECK(contains(errors, "ignored backdrop request: unknown backdrop 'nonsense'"));
    CHECK(contains(errors, "ignored backdrop request: no image backdrop was given"));
    CHECK(contains(child.out, "Average per processed frame: detect "));
}

// A name that is not in the registry is rejected the same way in every mode:
// on the command line with exit status 2, over HTTP with a warning.
void test_unknown_style(const std::string& bin, const fs::path& tmp) {
    const std::string input = std::string(ANIMECAM_MODELS_DIR) + "/test.jpg";
    const std::string all = "3d, handdrawn, sketch, artstyle, illustration, paint";
    for (const bool image : {true, false}) {
        const CmdResult r =
            image ? run_binary(bin, {"--cpu", "--image", input, "--out", (tmp / "never.jpg").string(), "--style",
                                     "no-such-style"})
                  : run_binary(bin, {"--cpu", "--test-source", input, "--style", "no-such-style", "--port",
                                     std::to_string(ephemeral_port())});
        expect_exit(r, 2);
        CHECK(r.err == "Error: unknown --style 'no-such-style' (available: " + all + ")\n");
        CHECK(r.out.empty());
        CHECK(!fs::exists(tmp / "never.jpg"));
    }
    // Live: /api/status offers exactly the registry; a request for anything else
    // is ignored with a warning.
    const int port = ephemeral_port();
    const fs::path err_file = tmp / "live-unknown-style-stderr.txt";
    LiveChild child(bin, {"--cpu", "--test-source", input, "--port", std::to_string(port), "--width", "320",
                          "--height", "240", "--bg-width", "256", "--fps", "15", "--style", "handdrawn"},
                    err_file);
    const std::string status = http_get(port, "/api/status");
    CHECK(contains(status, "\"styles\":[\"3d\",\"handdrawn\",\"sketch\",\"artstyle\",\"illustration\",\"paint\"],"));
    CHECK(contains(status, "\"embedded_models\":"));
    // One browser-source address per style: listed in /api/status and in the banner, served
    // for the registry names only.
    CHECK(contains(status, "\"camera_urls\":{\"3d\":\"/camera/3d\",\"handdrawn\":\"/camera/handdrawn\","
                           "\"sketch\":\"/camera/sketch\",\"artstyle\":\"/camera/artstyle\","
                           "\"illustration\":\"/camera/illustration\",\"paint\":\"/camera/paint\"},"));
    CHECK(contains(status, "\"instance\":\""));
    const std::string base = "http://127.0.0.1:" + std::to_string(port) + "/";
    CHECK(contains(child.out, "OBS Browser Source : " + base + "camera/<style>   e.g. " + base +
                                  "camera/handdrawn?backdrop=sakura&beauty=0.5\n"));
    CHECK(contains(child.out, "styles: " + all + "; " + base + "camera keeps the current one\n"));
    CHECK(contains(child.out, "listed at " + base + "help\n"));
    for (const char* name : {"3d", "handdrawn", "sketch", "artstyle", "illustration", "paint"}) {
        const std::string page = http_get(port, "/camera/" + std::string(name) + "?backdrop=sakura&debug=1");
        CHECK(contains(page, "200 OK") && contains(page, "const CONTROL_KEYS = ["));
    }
    for (const char* removed : {"anime", "design", "ghibli", "no-such-style", "Artstyle", "3d/", ""}) {
        CHECK(contains(http_get(port, "/camera/" + std::string(removed)), "404 Not Found"));
    }
    CHECK(contains(http_get(port, "/help"), "One address per style"));
    // Opening a page changes nothing by itself: the style is still the one of the command line.
    CHECK(wait_for_state(port, "\"style\":\"handdrawn\""));
    CHECK(contains(http_get(port, "/api/state"), "\"rejected\":0,"));
    CHECK(contains(http_post(port, "/api/control?style=no-such-style"), "204 No Content"));
    CHECK(contains(http_get(port, "/snapshot.jpg"), "200 OK"));
    CHECK(wait_for_state(port, "\"style\":\"handdrawn\",\"active_style\":\"handdrawn\""));
    CHECK(wait_for_state(port, "\"rejected\":1,\"rejected_note\":\"ignored unknown style 'no-such-style' "
                               "(available: " + all + ")\""));
    // Two instances never share the "instance" token (a page re-sends its URL settings when
    // it changes); within one run it is stable.
    CHECK(http_get(port, "/api/status") == status);
    child.stop();
    CHECK(contains(read_file_all(err_file), "ignored unknown style 'no-such-style' (available: " + all + ")"));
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
        CHECK(contains(r.out, "Average per processed frame"));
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

    test_device_selection_seam();
    test_find_models_dir(tmp);
    test_immediate_actions(bin);
    test_bad_command_lines(bin);
    test_image_mode(bin, tmp);
    test_partial_models_dir(bin, tmp);
    test_live_region(bin, tmp);
    test_live_backdrop(bin, tmp);
    test_unknown_style(bin, tmp);
    test_live_test_source(bin);

    fs::remove_all(tmp, ec);
    std::cout << "main_cli_test: OK\n";
    return 0;
}
