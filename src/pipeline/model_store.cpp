#include "pipeline/model_store.hpp"

#include "cli_runtime.hpp"
#include "vision/embedded_models.hpp"

#include <filesystem>
#include <fstream>
#include <ios>
#include <utility>

namespace acam {

namespace {

// The two files of an ncnn model on disk.
struct ModelFiles {
    std::string param;
    std::string bin;
};

ModelFiles model_files(const std::string& dir, std::string_view stem) {
    const std::string base = (std::filesystem::path(dir) / std::string(stem)).string();
    return {base + ".ncnn.param", base + ".ncnn.bin"};
}

} // namespace

ModelStore::ModelStore(std::string cli_models_dir, const char* argv0)
    : cli_dir_(std::move(cli_models_dir)), dir_(find_models_dir(argv0, cli_dir_)) {}

bool ModelStore::on_disk(std::string_view stem) const {
    return !stem.empty() && model_pair_exists(dir_, stem);
}

std::string ModelStore::missing_model_error(std::string_view stem) const {
    return "model '" + std::string(stem) + "' not found: expected " + dir_ + "/" + std::string(stem) +
           ".ncnn.param and .ncnn.bin" + (cli_dir_.empty() ? " (pass --models-dir <dir>)" : "");
}

bool ModelStore::is_embedded(std::string_view stem) const {
    return cli_dir_.empty() && find_embedded_model(stem) != nullptr;
}

bool ModelStore::available(std::string_view stem) const {
    return is_embedded(stem) || on_disk(stem);
}

std::string ModelStore::source_of(std::string_view stem) const {
    return is_embedded(stem) ? "embedded" : dir_;
}

bool ModelStore::style_available(const StyleInfo& style) const {
    return available(style.head_model) && (!style.has_background_model() || available(style.bg_model));
}

std::string ModelStore::style_missing_error(const StyleInfo& style) const {
    const std::string_view stem = !available(style.head_model) ? style.head_model : style.bg_model;
    return "style '" + std::string(style.name) + "': " + missing_model_error(stem);
}

bool ModelStore::load_stylizer(std::string_view stem, const StylizerSpec& spec,
                               const InferenceOptions& options, Stylizer& out, std::string& err) const {
    if (is_embedded(stem)) {
        return out.load_from_memory(*find_embedded_model(stem), spec, options, err);
    }
    if (!on_disk(stem)) {
        err = missing_model_error(stem);
        return false;
    }
    const ModelFiles files = model_files(dir_, stem);
    return out.load(files.param, files.bin, spec, options, err);
}

bool ModelStore::load_detector(FaceModelKind kind, const InferenceOptions& options, int target_size,
                               FaceDetector& out, std::string& err) const {
    const std::string_view stem = face_model_name(kind);
    if (is_embedded(stem)) {
        return out.load_from_memory(kind, *find_embedded_model(stem), options, err, target_size);
    }
    if (!on_disk(stem)) {
        err = missing_model_error(stem);
        return false;
    }
    const ModelFiles files = model_files(dir_, stem);
    return out.load(kind, files.param, files.bin, options, err, target_size);
}

bool ModelStore::segmenter_available(PersonSegKind kind) const {
    const std::string_view stem = person_seg_model_name(kind);
    return find_embedded_model(stem) != nullptr || on_disk(stem);
}

bool ModelStore::load_segmenter(PersonSegKind kind, const InferenceOptions& options, PersonSegmenter& out,
                                std::string& err) const {
    const std::string_view stem = person_seg_model_name(kind);
    const EmbeddedModelData* embedded = find_embedded_model(stem);
    if ((embedded == nullptr || !cli_dir_.empty()) && on_disk(stem)) {
        const ModelFiles files = model_files(dir_, stem);
        return out.load(files.param, files.bin, options, err, kind);
    }
    if (embedded != nullptr) {
        return out.load_from_memory(*embedded, options, err, kind);
    }
    err = missing_model_error(stem);
    return false;
}

bool ModelStore::load_asset(std::string_view name, size_t expected_size, std::vector<uint8_t>& out,
                            std::string& err) const {
    // Assets do not depend on the model files, so with --models-dir a copy in
    // that directory wins but the built-in one still serves when there is none.
    const std::filesystem::path path = std::filesystem::path(dir_) / std::string(name);
    std::ifstream in;
    if (!cli_dir_.empty()) {
        in.open(path, std::ios::binary);
    }
    if (!in.is_open()) {
        if (const EmbeddedAsset* asset = find_embedded_asset(name)) {
            if (asset->size != expected_size) {
                err = "embedded asset '" + std::string(name) + "' has an unexpected size";
                return false;
            }
            out.assign(asset->data, asset->data + asset->size);
            return true;
        }
        in.clear();
        in.open(path, std::ios::binary);
    }
    if (!in) {
        err = "asset '" + path.string() + "' not found (" +
              (cli_dir_.empty() ? "pass --models-dir <dir>" : "copy it from the models/ directory of the sources") +
              ")";
        return false;
    }
    std::vector<uint8_t> data(expected_size + 1);
    in.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(data.size()));
    if (static_cast<size_t>(in.gcount()) != expected_size) {
        err = "asset '" + path.string() + "' must be exactly " + std::to_string(expected_size) + " bytes";
        return false;
    }
    data.resize(expected_size);
    out = std::move(data);
    return true;
}

} // namespace acam
