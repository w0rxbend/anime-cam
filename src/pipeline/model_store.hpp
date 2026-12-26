#pragma once

// Where model files come from: the copies embedded in the binary, or a models
// directory on disk. One place decides, so every loader and --list-styles agree.
//
// Resolution: with an empty --models-dir an embedded model wins; anything not
// embedded (or everything, when --models-dir is given) is read from
// <dir>/<stem>.ncnn.{param,bin}, where <dir> is the first directory of
// model_search_dirs() that holds both files: --models-dir (or the directory
// found by find_models_dir()), $ANIME_CAM_MODELS, the XDG data directories and
// <exe dir>/../share. That is also where optional external styles (never
// embedded, e.g. "ghibli") are installed.

#include "features/style_registry.hpp"
#include "vision/face_detector.hpp"
#include "vision/stylizer.hpp"
#include "vision/types.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace acam {

class ModelStore {
public:
    // `cli_models_dir` is --models-dir (may be empty); `argv0` helps to locate a
    // models directory next to the executable.
    ModelStore(std::string cli_models_dir, const char* argv0);
    // Test seam: explicit search directories instead of the process environment.
    ModelStore(std::string cli_models_dir, std::vector<std::string> search_dirs);

    // True when the model would be loaded from the binary itself.
    bool is_embedded(std::string_view stem) const;
    // True when the model can be loaded at all (embedded or present on disk).
    bool available(std::string_view stem) const;
    // "embedded" or the directory the stem would be read from.
    std::string source_of(std::string_view stem) const;
    const std::string& models_dir() const { return dir_; }
    const std::vector<std::string>& search_dirs() const { return search_dirs_; }

    // Every network the style needs can be loaded.
    bool style_available(const StyleInfo& style) const;
    // Why not (one line for the user); for an external style this names the
    // script that installs it.
    std::string style_missing_error(const StyleInfo& style) const;

    bool load_stylizer(std::string_view stem, const StylizerSpec& spec, const InferenceOptions& options,
                       Stylizer& out, std::string& err) const;
    bool load_detector(FaceModelKind kind, const InferenceOptions& options, int target_size,
                       FaceDetector& out, std::string& err) const;
    // Raw asset (e.g. "dctnet_alpha_288.gray") of exactly `expected_size` bytes.
    bool load_asset(std::string_view name, size_t expected_size, std::vector<uint8_t>& out,
                    std::string& err) const;

private:
    // Directory holding <stem>.ncnn.{param,bin}, or empty.
    std::string locate(std::string_view stem) const;

    std::string cli_dir_;
    std::string dir_;
    std::vector<std::string> search_dirs_; // dir_ first
};

} // namespace acam
