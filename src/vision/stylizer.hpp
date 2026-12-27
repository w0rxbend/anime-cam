#pragma once

#include "features/style_registry.hpp"
#include "vision/embedded_models.hpp"
#include "vision/types.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace acam {

// Describes how an image-to-image ncnn graph wants its pixels. Input and output are both
// planar 3xHxW float blobs of the same size, colour order and value range.
struct StylizerSpec {
    enum class Color {
        RGB,
        BGR,
    };
    enum class Range {
        Raw255,     // in: 0..255 as float, out: 0..255
        SignedUnit, // in: x / 127.5 - 1, out: (y + 1) * 127.5
    };

    Color color = Color::BGR;
    Range range = Range::Raw255;
    int size_multiple = 4;            // width and height must both be multiples of this
    const char* input_blob = "in0";   // copied at load time; need not outlive the call
    const char* output_blob = "out0";

    // DCT-Net head/background graphs (dctnet_<style>_{h,bg}): BGR, raw 0..255, in0 -> out0.
    static constexpr StylizerSpec dctnet() { return {}; }
    // AnimeGANv2 face_paint_512_v2: RGB, [-1, 1], in0 -> out0.
    static constexpr StylizerSpec face_paint() {
        return {Color::RGB, Range::SignedUnit, 4, "in0", "out0"};
    }
};

// One image-to-image stylization network (DCT-Net head or background model, AnimeGANv2
// face-paint) on ncnn, Vulkan with fp16 storage by default.
//
// Loading resolves the backend, runs an inference probe on a small zero image (requires a
// finite 3-channel output of the input size) plus Vulkan warmup passes, and falls back once
// to CPU when the Vulkan attempt fails. A failed load leaves the object unloaded.
//
// Thread-safety: stylize()/warmup() reuse per-instance scratch tensors, so call them from
// one thread at a time per instance. Different instances may run concurrently (also on the
// same GPU). load*() must not race with anything on the same instance.
class Stylizer {
public:
    static constexpr int kMinSide = kStyleMinSide; // smallest accepted width/height
    static constexpr int kMaxSide = kStyleMaxSide; // largest accepted width/height

    Stylizer();
    ~Stylizer();

    Stylizer(const Stylizer&) = delete;
    Stylizer& operator=(const Stylizer&) = delete;

    // Load from models/<name>.ncnn.{param,bin} style files. model_name() becomes the param
    // file stem (without ".ncnn.param" / ".param").
    [[nodiscard]] bool load(const std::string& param_path, const std::string& bin_path,
              const StylizerSpec& spec, const InferenceOptions& options, std::string& err);

    // Load from an embedded model descriptor. The weight buffer is referenced zero-copy: it
    // must outlive this object and be at least 4-byte aligned (embedded models are).
    [[nodiscard]] bool load_from_memory(const EmbeddedModelData& model,
                          const StylizerSpec& spec, const InferenceOptions& options, std::string& err);

    // Stylize a tightly packed RGB24 image. `out_rgb` is resized to width * height * 3 and
    // receives RGB24 of the same size (colour order/range converted per the spec, output
    // clamped to 0..255 and truncated like the reference pipelines). `rgb` and `out_rgb`
    // may be the same buffer. width/height must be multiples of spec.size_multiple within
    // kMinSide..kMaxSide. On failure returns false with `err` set and `out_rgb` untouched.
    [[nodiscard]] bool stylize(const uint8_t* rgb, int width, int height,
                 std::vector<uint8_t>& out_rgb, std::string& err) const;

    // Run the warmup passes for one input size (3 on Vulkan, 1 on CPU) so the first live
    // frame of that size does not pay for allocator growth / first-use GPU work.
    [[nodiscard]] bool warmup(int width, int height, std::string& err);

    // Round `value` to the nearest size accepted by stylize() for this spec (>= kMinSide,
    // <= kMaxSide, multiple of size_multiple). Usable before load with an explicit multiple.
    static int align_size(int value, int size_multiple = 4);

    bool is_loaded() const { return loaded_; }
    bool uses_vulkan() const { return loaded_ && uses_vulkan_; }
    bool uses_fp16() const { return loaded_ && uses_fp16_; }
    int size_multiple() const { return size_multiple_; }
    const std::string& model_name() const noexcept { return model_name_; }
    const std::string& backend_label() const noexcept { return backend_label_; }

private:
    void reset();
    bool begin_load(const StylizerSpec& spec, std::string& err);
    bool finish_load(bool ok);
    bool check_dims(int width, int height, std::string& err) const;
    bool probe_inference() const;

    struct Impl;
    std::unique_ptr<Impl> impl_;
    bool loaded_ = false;
    bool uses_vulkan_ = false;
    bool uses_fp16_ = false;
    int size_multiple_ = 4;
    std::string model_name_;
    std::string backend_label_;
};

} // namespace acam
