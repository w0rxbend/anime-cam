#pragma once

// Generic CLI runtime helpers used by main: model directory discovery, device
// listing and (interactive) camera selection. Everything that touches the
// outside world goes through an injectable seam (DeviceSelectIO, the
// exe_path_override argument) so tests can drive it with fakes.

#include "capture/v4l2_camera.hpp"
#include "core/format_utils.hpp"

#include <cstdlib>
#include <filesystem>
#include <functional>
#include <iostream>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace acam {

inline bool regular_file_exists(const std::filesystem::path& p) {
    std::error_code ec;
    return std::filesystem::is_regular_file(p, ec) && !ec;
}

inline bool model_pair_exists(const std::filesystem::path& dir, std::string_view stem) {
    const std::string base(stem);
    return regular_file_exists(dir / (base + ".ncnn.param")) &&
           regular_file_exists(dir / (base + ".ncnn.bin"));
}

// A directory counts as a models directory when it holds at least one of the
// face detectors every pipeline needs.
inline bool has_any_model_pair(const std::filesystem::path& dir) {
    return model_pair_exists(dir, "scrfd_2.5g_kps") ||
           model_pair_exists(dir, "scrfd_10g_kps");
}

// Environment that decides where models outside the binary are looked up
// (a struct so tests can drive model_search_dirs() without touching the process).
// An unset and an empty variable mean the same.
struct ModelSearchEnv {
    std::string anime_cam_models; // $ANIME_CAM_MODELS
    std::string xdg_data_home;    // $XDG_DATA_HOME
    std::string home;             // $HOME
    std::string xdg_data_dirs;    // $XDG_DATA_DIRS (colon-separated)
};

inline ModelSearchEnv model_search_env_from_process() {
    const auto get = [](const char* name) {
        const char* value = std::getenv(name);
        return std::string(value != nullptr ? value : "");
    };
    return ModelSearchEnv{get("ANIME_CAM_MODELS"), get("XDG_DATA_HOME"), get("HOME"), get("XDG_DATA_DIRS")};
}

// The executable's real path, or empty when it cannot be determined.
inline std::filesystem::path current_exe_path() {
    std::error_code ec;
    std::filesystem::path exe = std::filesystem::canonical("/proc/self/exe", ec);
    return ec ? std::filesystem::path() : exe;
}

// Directories searched, in order, for a model that is not built into the binary
// (optional external styles, or everything with --models-dir / without embedded
// models). The first directory holding both <stem>.ncnn.param and .bin wins:
//   1. `primary`: --models-dir, or the models directory found by find_models_dir()
//   2. $ANIME_CAM_MODELS
//   3. ${XDG_DATA_HOME:-$HOME/.local/share}/anime-cam/models
//   4. <dir>/anime-cam/models for each <dir> of ${XDG_DATA_DIRS:-/usr/local/share:/usr/share}
//   5. <exe dir>/../share/anime-cam/models
// Relative XDG entries are ignored (as the XDG base directory specification
// demands); duplicates are dropped.
inline std::vector<std::string> model_search_dirs(const std::string& primary, const ModelSearchEnv& env,
                                                  const std::filesystem::path& exe_path) {
    namespace fs = std::filesystem;
    std::vector<std::string> dirs;
    const auto add = [&dirs](const fs::path& dir) {
        if (dir.empty()) {
            return;
        }
        std::string text = dir.lexically_normal().string();
        while (text.size() > 1 && text.back() == '/') {
            text.pop_back();
        }
        for (const std::string& have : dirs) {
            if (have == text) {
                return;
            }
        }
        dirs.push_back(std::move(text));
    };
    const fs::path sub = fs::path("anime-cam") / "models";
    add(primary);
    add(env.anime_cam_models);
    if (!env.xdg_data_home.empty() && fs::path(env.xdg_data_home).is_absolute()) {
        add(fs::path(env.xdg_data_home) / sub);
    } else if (!env.home.empty() && fs::path(env.home).is_absolute()) {
        add(fs::path(env.home) / ".local" / "share" / sub);
    }
    const std::string data_dirs = env.xdg_data_dirs.empty() ? "/usr/local/share:/usr/share" : env.xdg_data_dirs;
    size_t pos = 0;
    while (pos <= data_dirs.size()) {
        const size_t colon = data_dirs.find(':', pos);
        const size_t end = colon == std::string::npos ? data_dirs.size() : colon;
        const fs::path entry(data_dirs.substr(pos, end - pos));
        if (entry.is_absolute()) {
            add(entry / sub);
        }
        pos = end + 1;
    }
    if (!exe_path.empty()) {
        add(exe_path.parent_path().parent_path() / "share" / sub);
    }
    return dirs;
}

// Resolution order: --models-dir, <exe dir>/models, <exe dir>/../models,
// ./models. Falls back to "models" so later error messages name a real path.
inline std::string find_models_dir(
    const char* argv0,
    const std::string& cli_dir,
    const std::optional<std::filesystem::path>& exe_path_override = std::nullopt) {
    namespace fs = std::filesystem;
    if (!cli_dir.empty()) {
        return cli_dir;
    }

    std::vector<fs::path> candidates;
    bool have_exe = false;
    fs::path exe;
    if (exe_path_override.has_value()) {
        if (!exe_path_override->empty()) {
            exe = *exe_path_override;
            have_exe = true;
        }
    } else {
        std::error_code ec;
        exe = fs::canonical("/proc/self/exe", ec);
        have_exe = !ec && !exe.empty();
    }

    if (have_exe) {
        candidates.push_back(exe.parent_path() / "models");
        candidates.push_back(exe.parent_path().parent_path() / "models");
    } else if (argv0 != nullptr && argv0[0] != '\0') {
        candidates.push_back(fs::path(argv0).parent_path() / "models");
    }
    candidates.emplace_back("models");

    for (const auto& candidate : candidates) {
        if (has_any_model_pair(candidate)) {
            return candidate.string();
        }
    }
    return "models";
}

// True for v4l2loopback nodes (our own virtual camera output, or any other
// app's). Templated so it keeps working whether the capture module reports
// the flag (`is_loopback`), only the driver name, or both.
template <class DeviceT>
inline bool device_is_loopback(const DeviceT& d) {
    if constexpr (requires { static_cast<bool>(d.is_loopback); }) {
        if (static_cast<bool>(d.is_loopback)) {
            return true;
        }
    }
    return to_lower(d.driver) == "v4l2 loopback";
}

inline void print_devices(const std::vector<VideoDeviceInfo>& devs, std::ostream& out = std::cout) {
    if (devs.empty()) {
        out << "No V4L2 video capture devices found.\n";
        return;
    }
    out << "Available video capture devices:\n";
    for (const auto& d : devs) {
        out << "  [" << d.index << "] " << d.path << " — " << d.name << " (";
        for (size_t i = 0; i < d.formats.size(); ++i) {
            if (i > 0) out << ", ";
            out << d.formats[i];
        }
        out << ") [" << d.bus_info << "]";
        if (device_is_loopback(d)) {
            out << " (v4l2loopback virtual camera, never auto-selected)";
        }
        out << "\n";
    }
}

inline bool resolve_device_by_index(const std::vector<VideoDeviceInfo>& devs,
                                    int idx,
                                    std::string& chosen_path) {
    for (const auto& d : devs) {
        if (d.index == idx) {
            chosen_path = d.path;
            return true;
        }
    }
    return false;
}

// Case-insensitive substring match on the device name. Real cameras win over
// loopback nodes; among equals the first listed device wins.
inline bool resolve_device_by_name(const std::vector<VideoDeviceInfo>& devs,
                                   std::string_view needle,
                                   std::string& chosen_path) {
    const std::string want = to_lower(trim(needle));
    if (want.empty()) {
        return false;
    }
    const VideoDeviceInfo* loopback_match = nullptr;
    for (const auto& d : devs) {
        if (to_lower(d.name).find(want) == std::string::npos) {
            continue;
        }
        if (!device_is_loopback(d)) {
            chosen_path = d.path;
            return true;
        }
        if (loopback_match == nullptr) {
            loopback_match = &d;
        }
    }
    if (loopback_match != nullptr) {
        chosen_path = loopback_match->path;
        return true;
    }
    return false;
}

enum class InputWaitStatus {
    Ready,
    Interrupted,
    Error,
};

struct DeviceSelectIO {
    std::function<std::vector<VideoDeviceInfo>()> list_devices;
    std::function<bool()> is_interactive;
    std::function<InputWaitStatus()> wait_for_input;
    std::function<bool()> stop_requested;
    std::istream* in = &std::cin;
    std::ostream* out = &std::cout;
    // Device path that must never be auto-selected or offered as the default
    // (the --loopback output we are about to write to), in addition to every
    // device flagged as v4l2loopback. An explicit --device can still name it.
    std::string exclude_path;
};

namespace detail {

inline bool is_auto_selectable(const VideoDeviceInfo& d, const DeviceSelectIO& io) {
    if (device_is_loopback(d)) {
        return false;
    }
    return io.exclude_path.empty() || d.path != io.exclude_path;
}

inline const VideoDeviceInfo* first_auto_selectable(const std::vector<VideoDeviceInfo>& devs,
                                                    const DeviceSelectIO& io) {
    for (const auto& d : devs) {
        if (is_auto_selectable(d, io)) {
            return &d;
        }
    }
    return nullptr;
}

inline bool select_device_interactive(const std::vector<VideoDeviceInfo>& devs,
                                      const VideoDeviceInfo& default_dev,
                                      const DeviceSelectIO& io,
                                      std::string& chosen_path,
                                      std::string& err) {
    std::ostream& out = io.out ? *io.out : std::cout;
    auto is_stopped = [&]() -> bool {
        return io.stop_requested && io.stop_requested();
    };

    out << "Select device index [" << default_dev.index << "]: " << std::flush;
    if (is_stopped()) {
        out << "\n" << std::flush;
        err = "Interrupted";
        return false;
    }

    if (io.wait_for_input) {
        const InputWaitStatus wait_status = io.wait_for_input();
        if (wait_status == InputWaitStatus::Interrupted || is_stopped()) {
            out << "\n" << std::flush;
            err = "Interrupted";
            return false;
        }
        if (wait_status == InputWaitStatus::Error) {
            err = "Device selection aborted (poll error on stdin)";
            return false;
        }
    }

    std::string line;
    if (!io.in || !std::getline(*io.in, line)) {
        if (is_stopped()) {
            out << "\n" << std::flush;
            err = "Interrupted";
        } else {
            err = "Device selection aborted (EOF or read error on stdin)";
        }
        return false;
    }
    if (is_stopped()) {
        out << "\n" << std::flush;
        err = "Interrupted";
        return false;
    }

    const std::string trimmed = trim(line);
    if (trimmed.empty()) {
        chosen_path = default_dev.path;
        return true;
    }

    int idx = -1;
    if (!parse_strict_int(trimmed, idx) || idx < 0) {
        err = "Invalid numeric selection: " + trimmed;
        return false;
    }
    if (!resolve_device_by_index(devs, idx, chosen_path)) {
        err = "Invalid selection: " + trimmed;
        return false;
    }
    return true;
}

} // namespace detail

// Resolve the --device argument to a device path.
//   "/dev/..."      used verbatim, devices are not even listed
//   "<N>"           index from --list-devices
//   "<text>"        case-insensitive substring of the device name
//   ""              interactive prompt on a terminal, otherwise the first real
//                   camera; v4l2loopback nodes are never picked implicitly
inline bool select_device(std::string_view device_arg,
                          const DeviceSelectIO& io,
                          std::string& chosen_path,
                          std::string& err) {
    if (device_arg.rfind("/dev/", 0) == 0) {
        chosen_path = std::string(device_arg);
        return true;
    }

    const std::string arg = trim(device_arg);
    if (!device_arg.empty() && arg.empty()) {
        err = "Invalid --device argument: " + std::string(device_arg);
        return false;
    }
    int requested_idx = -1;
    const bool by_index = !arg.empty() && parse_strict_int(arg, requested_idx);
    if (by_index && requested_idx < 0) {
        err = "Invalid --device argument: " + std::string(device_arg);
        return false;
    }

    const auto devs = io.list_devices ? io.list_devices() : std::vector<VideoDeviceInfo>{};
    if (io.stop_requested && io.stop_requested()) {
        err = "Interrupted";
        return false;
    }
    if (devs.empty()) {
        err = "No V4L2 video capture devices found under /dev/video*";
        return false;
    }

    if (by_index) {
        if (!resolve_device_by_index(devs, requested_idx, chosen_path)) {
            err = "Device index out of range: " + arg;
            return false;
        }
        return true;
    }
    if (!arg.empty()) {
        if (!resolve_device_by_name(devs, arg, chosen_path)) {
            err = "No video capture device matches --device '" + arg + "' (see --list-devices)";
            return false;
        }
        return true;
    }

    std::ostream& out = io.out ? *io.out : std::cout;
    print_devices(devs, out);
    const VideoDeviceInfo* default_dev = detail::first_auto_selectable(devs, io);
    if (default_dev == nullptr) {
        err = "No camera to auto-select: only v4l2loopback / output devices were found "
              "(pass --device explicitly to capture from one)";
        return false;
    }
    if (!(io.is_interactive && io.is_interactive())) {
        chosen_path = default_dev->path;
        out << "Non-interactive stdin: auto-selected [" << default_dev->index << "] "
            << chosen_path << "\n";
        return true;
    }
    return detail::select_device_interactive(devs, *default_dev, io, chosen_path, err);
}

} // namespace acam
