#pragma once

#include "vision/embedded_models.hpp"
#include "vision/types.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace acam {

// SCRFD (2.5g / 10g, 5 keypoints) face detector on ncnn.
//
// Loading resolves the backend (Vulkan device or CPU), runs an inference probe (plus Vulkan
// warmup passes) and falls back once to CPU when the Vulkan attempt fails. A failed load
// leaves the detector unloaded with empty model_name() / backend_label().
//
// Thread-safety: detect_rgb() is const and keeps no per-call state in the object, so one
// loaded instance may be used from several threads; load*() must not race with anything.
class FaceDetector {
public:
    FaceDetector();
    ~FaceDetector();

    FaceDetector(const FaceDetector&) = delete;
    FaceDetector& operator=(const FaceDetector&) = delete;

    // `target_size` is the long-side inference resolution: clamped to 160..960 and rounded
    // to a multiple of 32.
    [[nodiscard]] bool load(FaceModelKind kind, const std::string& param_path, const std::string& bin_path,
              const InferenceOptions& options, std::string& err, int target_size = 320);

    // Load model from a bounded embedded descriptor using param_size directly (no strnlen).
    // The weight buffer is referenced zero-copy: it must outlive this object and be at
    // least 4-byte aligned.
    [[nodiscard]] bool load_from_memory(FaceModelKind kind, const EmbeddedModelData& model,
                          const InferenceOptions& options, std::string& err, int target_size = 320);

    // Load model from in-memory buffers (e.g. embedded .rodata models).
    // Preconditions:
    // - param_mem must be NUL-terminated plain ncnn param text.
    // - bin_mem must remain valid for the entire lifetime of this FaceDetector (ncnn
    //   references weights zero-copy in place; static storage is recommended) and must
    //   be at least 4-byte aligned ((reinterpret_cast<uintptr_t>(bin_mem) % 4) == 0).
    [[nodiscard]] bool load_from_memory(FaceModelKind kind, const char* param_mem,
                          const unsigned char* bin_mem, size_t bin_size,
                          const InferenceOptions& options, std::string& err, int target_size = 320);

    // Convenience overloads: default GPU device, fp16 on.
    [[nodiscard]] bool load(FaceModelKind kind, const std::string& param_path, const std::string& bin_path,
              bool use_vulkan, int cpu_threads, std::string& err, int target_size = 320);
    [[nodiscard]] bool load_from_memory(FaceModelKind kind, const EmbeddedModelData& model,
                          bool use_vulkan, int cpu_threads, std::string& err, int target_size = 320);
    [[nodiscard]] bool load_from_memory(FaceModelKind kind, const char* param_mem,
                          const unsigned char* bin_mem, size_t bin_size,
                          bool use_vulkan, int cpu_threads, std::string& err, int target_size = 320);

    // Detect faces in a tightly packed RGB24 frame. Boxes and landmarks are in source
    // pixels, clamped to the frame; faces smaller than 8 px are dropped. Results are
    // sorted by box area, largest first. Returns empty when unloaded or on invalid input.
    std::vector<FaceBox> detect_rgb(const uint8_t* rgb, int width, int height,
                                    float conf_thres = 0.5f, float nms_thres = 0.4f) const;

    bool is_loaded() const { return loaded_; }
    bool uses_vulkan() const { return loaded_ && uses_vulkan_; }
    int target_size() const { return scrfd_target_size_; }
    const std::string& model_name() const noexcept { return model_name_; }
    const std::string& backend_label() const noexcept { return backend_label_; }

private:
    void reset_load_state();
    void prepare_metadata(FaceModelKind kind, int target_size);
    bool finish_load(bool ok);
    bool probe_inference() const;
    std::vector<FaceBox> detect_scrfd(const uint8_t* rgb, int width, int height,
                                      float conf_thres, float nms_thres) const;

    struct Impl;
    std::unique_ptr<Impl> impl_;
    bool loaded_ = false;
    bool uses_vulkan_ = false;
    FaceModelKind kind_ = FaceModelKind::Scrfd2_5gKps;
    int scrfd_target_size_ = 320;
    std::string model_name_;
    std::string backend_label_;
};

} // namespace acam
