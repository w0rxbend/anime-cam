#pragma once

#include <cstddef>
#include <string_view>

namespace acam {

struct EmbeddedModelData {
    const char* name = nullptr;
    // Plain-text ncnn .param data in .rodata: static lifetime, guaranteed NUL-terminated.
    const unsigned char* param_data = nullptr;
    size_t param_size = 0; // byte size excluding trailing NUL
    // Binary ncnn .bin weights in .rodata: static lifetime (referenced zero-copy by ncnn)
    // and 16-byte aligned (.balign 16), satisfying ncnn's >= 4-byte alignment precondition.
    const unsigned char* bin_data = nullptr;
    size_t bin_size = 0;
};

// Look up an embedded ncnn model by stem name (e.g., "scrfd_2.5g_kps", "dctnet_artstyle_h").
// Returns nullptr when built without ANIMECAM_EMBED_MODELS or if not embedded.
const EmbeddedModelData* find_embedded_model(std::string_view name);

// Total number of models embedded inside the binary.
size_t embedded_model_count();

// A raw binary blob embedded next to the models (e.g. "dctnet_alpha_288.gray").
struct EmbeddedAsset {
    const char* name = nullptr;
    const unsigned char* data = nullptr; // .rodata, static lifetime, 16-byte aligned
    size_t size = 0;
};

// Look up an embedded asset by file name. Returns nullptr when built without
// ANIMECAM_EMBED_MODELS or if no such asset is embedded.
const EmbeddedAsset* find_embedded_asset(std::string_view name);

} // namespace acam
