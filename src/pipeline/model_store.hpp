#pragma once

// Where model files come from: the copies embedded in the binary, or a models
// directory on disk. One place decides, so every loader and --list-styles agree.
//
// Resolution: with an empty --models-dir an embedded model wins; anything not
// embedded (or everything, when --models-dir is given) is read from
// <dir>/<stem>.ncnn.{param,bin}, where <dir> is --models-dir or the directory
// found by find_models_dir().

#include "features/style_registry.hpp"
#include "vision/face_detector.hpp"
#include "vision/person_segmenter.hpp"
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

    // True when the model would be loaded from the binary itself.
    [[nodiscard]] bool is_embedded(std::string_view stem) const;
    // True when the model can be loaded at all (embedded or present on disk).
    [[nodiscard]] bool available(std::string_view stem) const;
    // "embedded" or the directory the stem would be read from.
    [[nodiscard]] std::string source_of(std::string_view stem) const;
    const std::string& models_dir() const { return dir_; }

    // Every network the style needs can be loaded.
    [[nodiscard]] bool style_available(const StyleInfo& style) const;
    // Why not (one line for the user).
    [[nodiscard]] std::string style_missing_error(const StyleInfo& style) const;

    [[nodiscard]] bool load_stylizer(std::string_view stem, const StylizerSpec& spec,
                                     const InferenceOptions& options, Stylizer& out, std::string& err) const;
    [[nodiscard]] bool load_detector(FaceModelKind kind, const InferenceOptions& options, int target_size,
                                     FaceDetector& out, std::string& err) const;
    // Person-mask networks (virtual background). Unlike the style models they do
    // not depend on which style set a --models-dir holds: a copy in that
    // directory wins, and the built-in one serves when there is none.
    [[nodiscard]] bool segmenter_available(PersonSegKind kind) const;
    [[nodiscard]] bool load_segmenter(PersonSegKind kind, const InferenceOptions& options,
                                      PersonSegmenter& out, std::string& err) const;
    // Raw asset (e.g. "dctnet_alpha_288.gray") of exactly `expected_size` bytes.
    [[nodiscard]] bool load_asset(std::string_view name, size_t expected_size, std::vector<uint8_t>& out,
                                  std::string& err) const;

private:
    // True when the models directory holds <stem>.ncnn.{param,bin}.
    bool on_disk(std::string_view stem) const;
    // One line for the user: where the files of `stem` were expected.
    std::string missing_model_error(std::string_view stem) const;

    std::string cli_dir_;
    std::string dir_;
};

} // namespace acam
