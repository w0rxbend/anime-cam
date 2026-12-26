#include "vision/stylizer.hpp"
#include "vision/ncnn_loader.hpp"

#include <algorithm>
#include <cmath>
#include <string_view>

#include "net.h"

namespace acam {

namespace {

constexpr int kProbeSide = 64;
constexpr int kMaxSizeMultiple = 64;

std::string stem_from_param_path(const std::string& param_path) {
    std::string_view name(param_path);
    const size_t slash = name.find_last_of('/');
    if (slash != std::string_view::npos) {
        name.remove_prefix(slash + 1);
    }
    for (std::string_view suffix : {std::string_view(".ncnn.param"), std::string_view(".param")}) {
        if (name.size() > suffix.size() && name.substr(name.size() - suffix.size()) == suffix) {
            name.remove_suffix(suffix.size());
            break;
        }
    }
    return name.empty() ? std::string("stylizer") : std::string(name);
}

// Truncating float -> uint8 with saturation. NaN maps to 0 (both comparisons are false).
inline uint8_t to_u8(float v) {
    return v > 0.0f ? (v < 255.0f ? static_cast<uint8_t>(v) : static_cast<uint8_t>(255)) : static_cast<uint8_t>(0);
}

} // namespace

struct Stylizer::Impl {
    ncnn::Net net;
    std::string input_blob;
    std::string output_blob;
    bool swap_rb = true;       // network wants BGR
    float in_scale = 1.0f;     // net_in = pixel * in_scale + in_bias
    float in_bias = 0.0f;
    float out_scale = 1.0f;    // pixel = net_out * out_scale + out_bias
    float out_bias = 0.0f;

    // Per-instance scratch reused across calls (one caller at a time per instance).
    ncnn::Mat in;
    ncnn::Mat out;

    bool ensure_input(int width, int height) {
        if (in.w == width && in.h == height && in.c == 3 && in.dims == 3 &&
            in.elemsize == 4u && in.elempack == 1 && in.refcount && *in.refcount == 1) {
            return true;
        }
        in.create(width, height, 3, static_cast<size_t>(4u));
        return !in.empty();
    }

    void fill_input(const uint8_t* rgb, int width, int height) {
        float* c0 = in.channel(swap_rb ? 2 : 0); // receives R
        float* c1 = in.channel(1);               // receives G
        float* c2 = in.channel(swap_rb ? 0 : 2); // receives B
        const size_t n = static_cast<size_t>(width) * static_cast<size_t>(height);
        const float s = in_scale;
        const float b = in_bias;
        for (size_t i = 0; i < n; ++i) {
            c0[i] = static_cast<float>(rgb[i * 3 + 0]) * s + b;
            c1[i] = static_cast<float>(rgb[i * 3 + 1]) * s + b;
            c2[i] = static_cast<float>(rgb[i * 3 + 2]) * s + b;
        }
    }

    // Run the net on `in`; on success `out` is an unpacked fp32 3 x in.h x in.w tensor.
    bool run() {
        out.release();
        const NcnnOutputSlot slot{output_blob.c_str(), &out, true};
        if (!extract_ncnn_outputs(net, input_blob.c_str(), in, &slot, 1)) {
            return false;
        }
        return is_unpacked_fp32_mat(out) && out.dims == 3 && out.d == 1 &&
               out.c == 3 && out.w == in.w && out.h == in.h;
    }

    void write_output(uint8_t* dst) const {
        const float* c0 = out.channel(swap_rb ? 2 : 0); // R
        const float* c1 = out.channel(1);               // G
        const float* c2 = out.channel(swap_rb ? 0 : 2); // B
        const size_t n = static_cast<size_t>(out.w) * static_cast<size_t>(out.h);
        const float s = out_scale;
        const float b = out_bias;
        for (size_t i = 0; i < n; ++i) {
            dst[i * 3 + 0] = to_u8(c0[i] * s + b);
            dst[i * 3 + 1] = to_u8(c1[i] * s + b);
            dst[i * 3 + 2] = to_u8(c2[i] * s + b);
        }
    }
};

Stylizer::Stylizer() : impl_(std::make_unique<Impl>()) {}

Stylizer::~Stylizer() = default;

int Stylizer::align_size(int value, int size_multiple) {
    const int m = std::clamp(size_multiple, 1, kMaxSizeMultiple);
    const int lo = ((kMinSide + m - 1) / m) * m;
    const int hi = (kMaxSide / m) * m;
    const int clamped = std::clamp(value, lo, hi);
    return std::clamp(((clamped + m / 2) / m) * m, lo, hi);
}

void Stylizer::reset() {
    loaded_ = false;
    uses_vulkan_ = false;
    uses_fp16_ = false;
    model_name_.clear();
    backend_label_.clear();
    impl_->in.release();
    impl_->out.release();
}

bool Stylizer::begin_load(const StylizerSpec& spec, std::string& err) {
    err.clear();
    reset();
    if (!spec.input_blob || !spec.output_blob || spec.input_blob[0] == '\0' || spec.output_blob[0] == '\0') {
        err = "Stylizer spec needs non-empty input and output blob names";
        impl_->net.clear();
        return false;
    }
    if (spec.size_multiple < 1 || spec.size_multiple > kMaxSizeMultiple) {
        err = "Stylizer spec size_multiple must be within 1.." + std::to_string(kMaxSizeMultiple);
        impl_->net.clear();
        return false;
    }
    impl_->input_blob = spec.input_blob;
    impl_->output_blob = spec.output_blob;
    impl_->swap_rb = (spec.color == StylizerSpec::Color::BGR);
    if (spec.range == StylizerSpec::Range::SignedUnit) {
        impl_->in_scale = 1.0f / 127.5f;
        impl_->in_bias = -1.0f;
        impl_->out_scale = 127.5f;
        impl_->out_bias = 127.5f;
    } else {
        impl_->in_scale = 1.0f;
        impl_->in_bias = 0.0f;
        impl_->out_scale = 1.0f;
        impl_->out_bias = 0.0f;
    }
    size_multiple_ = spec.size_multiple;
    return true;
}

bool Stylizer::finish_load(bool ok) {
    impl_->in.release();
    impl_->out.release();
    if (!ok) {
        model_name_.clear();
        return false;
    }
    loaded_ = true;
    uses_vulkan_ = impl_->net.opt.use_vulkan_compute;
    uses_fp16_ = ncnn_net_uses_fp16(impl_->net);
    backend_label_ = format_ncnn_backend_label(model_name_, impl_->net);
    if (uses_vulkan_) {
        backend_label_ += uses_fp16_ ? " fp16" : " fp32";
    }
    return true;
}

bool Stylizer::probe_inference() const {
    const int side = align_size(kProbeSide, size_multiple_);
    if (!impl_->ensure_input(side, side)) return false;
    impl_->in.fill(impl_->in_bias); // a black image in network units
    if (!impl_->run()) return false;
    return is_fp32_mat_finite(impl_->out);
}

bool Stylizer::load(const std::string& param_path, const std::string& bin_path,
                    const StylizerSpec& spec, const InferenceOptions& options, std::string& err) {
    if (!begin_load(spec, err)) return false;
    model_name_ = stem_from_param_path(param_path);

    const bool ok = load_ncnn_net_with_probe(
        impl_->net,
        {"Stylizer", model_name_, options.use_vulkan, options.cpu_threads, options.gpu_index, options.fp16},
        [&](std::string& attempt_err) {
            return load_ncnn_net_files(impl_->net, param_path, bin_path, "stylizer", attempt_err);
        },
        [&]() { return probe_inference(); },
        err);
    return finish_load(ok);
}

bool Stylizer::load_from_memory(const EmbeddedModelData& model,
                                const StylizerSpec& spec, const InferenceOptions& options, std::string& err) {
    if (!begin_load(spec, err)) return false;
    if (!validate_ncnn_embedded_model(model, "stylizer", err)) {
        impl_->net.clear();
        return false;
    }
    model_name_ = (model.name && model.name[0] != '\0') ? model.name : "stylizer";

    const bool ok = load_ncnn_net_with_probe(
        impl_->net,
        {"Stylizer", model_name_, options.use_vulkan, options.cpu_threads, options.gpu_index, options.fp16},
        [&](std::string& attempt_err) {
            return load_ncnn_net_memory(impl_->net,
                                        reinterpret_cast<const char*>(model.param_data), model.param_size,
                                        model.bin_data, model.bin_size, model_name_.c_str(), attempt_err);
        },
        [&]() { return probe_inference(); },
        err);
    return finish_load(ok);
}

bool Stylizer::check_dims(int width, int height, std::string& err) const {
    if (!loaded_) {
        err = "Stylizer is not loaded";
        return false;
    }
    if (width < kMinSide || height < kMinSide || width > kMaxSide || height > kMaxSide ||
        width % size_multiple_ != 0 || height % size_multiple_ != 0) {
        err = "Stylizer " + model_name_ + ": unsupported size " + std::to_string(width) + "x" +
              std::to_string(height) + " (each side must be " + std::to_string(kMinSide) + ".." +
              std::to_string(kMaxSide) + " and a multiple of " + std::to_string(size_multiple_) + ")";
        return false;
    }
    return true;
}

bool Stylizer::stylize(const uint8_t* rgb, int width, int height,
                       std::vector<uint8_t>& out_rgb, std::string& err) const {
    if (!check_dims(width, height, err)) return false;
    if (!rgb) {
        err = "Stylizer " + model_name_ + ": null input image";
        return false;
    }
    if (!impl_->ensure_input(width, height)) {
        err = "Stylizer " + model_name_ + ": out of memory for input tensor";
        return false;
    }
    impl_->fill_input(rgb, width, height);
    if (!impl_->run()) {
        err = "Stylizer " + model_name_ + ": inference failed at " + std::to_string(width) + "x" +
              std::to_string(height);
        return false;
    }
    out_rgb.resize(static_cast<size_t>(width) * static_cast<size_t>(height) * 3);
    impl_->write_output(out_rgb.data());
    err.clear();
    return true;
}

bool Stylizer::warmup(int width, int height, std::string& err) {
    if (!check_dims(width, height, err)) return false;
    if (!impl_->ensure_input(width, height)) {
        err = "Stylizer " + model_name_ + ": out of memory for input tensor";
        return false;
    }
    impl_->in.fill(impl_->in_bias + 127.0f * impl_->in_scale); // mid grey in network units
    const int passes = uses_vulkan_ ? kVulkanWarmupPasses : 1;
    for (int pass = 0; pass < passes; ++pass) {
        if (!impl_->run()) {
            err = "Stylizer " + model_name_ + ": warmup inference failed at " + std::to_string(width) +
                  "x" + std::to_string(height);
            return false;
        }
    }
    err.clear();
    return true;
}

} // namespace acam
