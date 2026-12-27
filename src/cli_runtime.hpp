#pragma once

// Generic CLI runtime helpers used by main: model directory discovery, device
// listing and (interactive) camera selection. Everything that touches the
// outside world goes through an injectable seam (DeviceSelectIO, the
// exe_path_override argument) so tests can drive it with fakes.

#include "capture/v4l2_camera.hpp"
#include "core/format_utils.hpp"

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

// The executable's real path, or empty when it cannot be determined.
inline std::filesystem::path current_exe_path() {
    std::error_code ec;
    std::filesystem::path exe = std::filesystem::canonical("/proc/self/exe", ec);
    return ec ? std::filesystem::path() : exe;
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

    // An empty path (given or detected) means "executable location unknown".
    const fs::path exe = exe_path_override.has_value() ? *exe_path_override : current_exe_path();

    std::vector<fs::path> candidates;
    if (!exe.empty()) {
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

[[nodiscard]] inline bool resolve_device_by_index(const std::vector<VideoDeviceInfo>& devs,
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
[[nodiscard]] inline bool resolve_device_by_name(const std::vector<VideoDeviceInfo>& devs,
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

[[nodiscard]] inline bool select_device_interactive(const std::vector<VideoDeviceInfo>& devs,
                                                    const VideoDeviceInfo& default_dev,
                                                    const DeviceSelectIO& io,
                                                    std::string& chosen_path,
                                                    std::string& err) {
    std::ostream& out = io.out ? *io.out : std::cout;
    const auto is_stopped = [&]() -> bool {
        return io.stop_requested && io.stop_requested();
    };
    // Ends the prompt line so whatever is printed next starts on a fresh one.
    const auto fail_interrupted = [&]() -> bool {
        out << "\n" << std::flush;
        err = "Interrupted";
        return false;
    };

    out << "Select device index [" << default_dev.index << "]: " << std::flush;
    if (is_stopped()) {
        return fail_interrupted();
    }

    if (io.wait_for_input) {
        const InputWaitStatus wait_status = io.wait_for_input();
        if (wait_status == InputWaitStatus::Interrupted || is_stopped()) {
            return fail_interrupted();
        }
        if (wait_status == InputWaitStatus::Error) {
            err = "Device selection aborted (poll error on stdin)";
            return false;
        }
    }

    std::string line;
    if (!io.in || !std::getline(*io.in, line)) {
        if (is_stopped()) {
            return fail_interrupted();
        }
        err = "Device selection aborted (EOF or read error on stdin)";
        return false;
    }
    if (is_stopped()) {
        return fail_interrupted();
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
[[nodiscard]] inline bool select_device(std::string_view device_arg,
                                        const DeviceSelectIO& io,
                                        std::string& chosen_path,
                                        std::string& err) {
    if (device_arg.starts_with("/dev/")) {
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
