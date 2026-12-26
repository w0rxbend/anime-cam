#include "pipeline/model_store.hpp"

#include "cli_runtime.hpp"
#include "vision/embedded_models.hpp"

#include <filesystem>
#include <fstream>
#include <utility>

namespace acam {

namespace {

std::string missing_model_error(std::string_view stem, const std::string& dir, bool dir_from_cli) {
    return "model '" + std::string(stem) + "' not found: expected " + dir + "/" + std::string(stem) +
           ".ncnn.param and .ncnn.bin" + (dir_from_cli ? "" : " (pass --models-dir <dir>)");
}

} // namespace

ModelStore::ModelStore(std::string cli_models_dir, const char* argv0)
    : cli_dir_(std::move(cli_models_dir)), dir_(find_models_dir(argv0, cli_dir_)),
      search_dirs_(model_search_dirs(dir_, model_search_env_from_process(), current_exe_path())) {}

ModelStore::ModelStore(std::string cli_models_dir, std::vector<std::string> search_dirs)
    : cli_dir_(std::move(cli_models_dir)), dir_(find_models_dir(nullptr, cli_dir_)),
      search_dirs_(std::move(search_dirs)) {
    search_dirs_.insert(search_dirs_.begin(), dir_);
}

std::string ModelStore::locate(std::string_view stem) const {
    if (stem.empty()) {
        return {};
    }
    for (const std::string& dir : search_dirs_) {
        if (model_pair_exists(dir, stem)) {
            return dir;
        }
    }
    return {};
}

bool ModelStore::is_embedded(std::string_view stem) const {
    return cli_dir_.empty() && find_embedded_model(stem) != nullptr;
}

bool ModelStore::available(std::string_view stem) const {
    return is_embedded(stem) || !locate(stem).empty();
}

std::string ModelStore::source_of(std::string_view stem) const {
    if (is_embedded(stem)) {
        return "embedded";
    }
    const std::string found = locate(stem);
    return found.empty() ? dir_ : found;
}

bool ModelStore::style_available(const StyleInfo& style) const {
    if (!style.full_frame() && !available(style.head_model)) {
        return false;
    }
    if (style.full_frame() && !style.has_background_model()) {
        return false;
    }
    return !style.has_background_model() || available(style.bg_model);
}

std::string ModelStore::style_missing_error(const StyleInfo& style) const {
    const std::string name(style.name);
    if (style.external) {
        std::string searched;
        for (const std::string& dir : search_dirs_) {
            searched += (searched.empty() ? "" : ", ") + dir;
        }
        return "style '" + name + "' needs an external model that is not installed: run " +
               std::string(style.install_script) + " (non-commercial licence; looked for " +
               std::string(style.bg_model) + ".ncnn.param/.bin in " + searched + ")";
    }
    const std::string_view stem =
        (!style.full_frame() && !available(style.head_model)) ? style.head_model : style.bg_model;
    return "style '" + name + "': " + missing_model_error(stem, dir_, !cli_dir_.empty());
}

bool ModelStore::load_stylizer(std::string_view stem, const StylizerSpec& spec,
                               const InferenceOptions& options, Stylizer& out, std::string& err) const {
    if (is_embedded(stem)) {
        return out.load_from_memory(*find_embedded_model(stem), spec, options, err);
    }
    const std::string found = locate(stem);
    if (found.empty()) {
        err = missing_model_error(stem, dir_, !cli_dir_.empty());
        return false;
    }
    const std::filesystem::path base = std::filesystem::path(found) / std::string(stem);
    return out.load(base.string() + ".ncnn.param", base.string() + ".ncnn.bin", spec, options, err);
}

bool ModelStore::load_detector(FaceModelKind kind, const InferenceOptions& options, int target_size,
                               FaceDetector& out, std::string& err) const {
    const std::string_view stem = face_model_name(kind);
    if (is_embedded(stem)) {
        return out.load_from_memory(kind, *find_embedded_model(stem), options, err, target_size);
    }
    const std::string found = locate(stem);
    if (found.empty()) {
        err = missing_model_error(stem, dir_, !cli_dir_.empty());
        return false;
    }
    const std::filesystem::path base = std::filesystem::path(found) / std::string(stem);
    return out.load(kind, base.string() + ".ncnn.param", base.string() + ".ncnn.bin", options, err,
                    target_size);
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
