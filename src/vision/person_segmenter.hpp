#pragma once

#include "vision/embedded_models.hpp"
#include "vision/types.hpp"

#include <chrono>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace acam {

// Model stems: models/<stem>.ncnn.{param,bin} and the embedded model table.
inline constexpr const char* kPersonSegModelName = "pphumanseg";
inline constexpr const char* kMattingModelName = "matting_large";

// The two person-mask networks this class can run.
enum class PersonSegKind {
    // PP-HumanSeg (Apache-2.0): 192x192 input, two-class logits. Cheap on the CPU; coarse
    // outline, unsure about unusual clothing and busy backgrounds.
    PPHumanSeg,
    // Longpipe "large" matting network (MIT weights): 640x400 input, soft alpha matte out.
    // Clearly better outline and far fewer background leaks; about 3x the CPU cost.
    Matting,
};

constexpr const char* person_seg_model_name(PersonSegKind kind) {
    return kind == PersonSegKind::Matting ? kMattingModelName : kPersonSegModelName;
}

[[nodiscard]] constexpr bool parse_person_seg_kind(std::string_view name, PersonSegKind& out) {
    if (name == kPersonSegModelName) {
        out = PersonSegKind::PPHumanSeg;
        return true;
    }
    if (name == kMattingModelName) {
        out = PersonSegKind::Matting;
        return true;
    }
    return false;
}

// How much of each pixel is the person: 0 = background, 255 = person. Row-major,
// width * height bytes, no padding. The mask always covers the whole frame it was made
// from, at whatever resolution `width` x `height` says (so it may be stretched).
struct PersonMask {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> data;

    bool valid() const {
        return width > 0 && height > 0 &&
               data.size() >= static_cast<size_t>(width) * static_cast<size_t>(height);
    }
};

// Person segmentation (PP-HumanSeg or the Longpipe matting network, see PersonSegKind) on
// ncnn, Vulkan with fp16 storage by default. The network looks at the whole frame
// squeezed to its fixed input size (mask_width() x mask_height()) and at one frame at a
// time, so the per-pixel probability is smoothed over time here.
//
// Loading resolves the backend, runs an inference probe plus the Vulkan warmup passes at
// the only size the network ever sees (so no separate warmup call is needed), and falls
// back once to the CPU when the Vulkan attempt fails. A failed load leaves the object
// unloaded. A network that fails kMaxFailures frames in a row on the GPU is reloaded on
// the CPU, once.
//
// Thread-safety: use one instance from one thread at a time. Different instances may run
// concurrently, also next to the other networks on the same GPU.
class PersonSegmenter {
public:
    static constexpr int kModelSize = 192; // PP-HumanSeg: side of the network input and of the mask
    static constexpr int kMattingWidth = 640;  // Matting: network input and mask size
    static constexpr int kMattingHeight = 400;
    static constexpr int kMaxFailures = 15; // failed frames in a row before the move to the CPU
    // A longer gap than this between two segment() calls restarts the temporal smoothing.
    static constexpr std::chrono::milliseconds kPauseReset{1000};

    PersonSegmenter();
    ~PersonSegmenter();

    PersonSegmenter(const PersonSegmenter&) = delete;
    PersonSegmenter& operator=(const PersonSegmenter&) = delete;

    // Load from models/<stem>.ncnn.{param,bin} style files.
    [[nodiscard]] bool load(const std::string& param_path, const std::string& bin_path,
              const InferenceOptions& options, std::string& err,
              PersonSegKind kind = PersonSegKind::PPHumanSeg);

    // Load from an embedded model descriptor. The weight buffer is referenced zero-copy: it
    // must outlive this object and be at least 4-byte aligned (embedded models are).
    [[nodiscard]] bool load_from_memory(const EmbeddedModelData& model,
                          const InferenceOptions& options, std::string& err,
                          PersonSegKind kind = PersonSegKind::PPHumanSeg);

    // Find the person in a tightly packed RGB24 frame of any size or aspect ratio.
    // `out` becomes a mask_width() x mask_height() mask of the whole frame: the temporally
    // smoothed probability. PP-HumanSeg: with a tightened outline (probabilities <= 0.2
    // map to 0, >= 0.8 to 255, smoothstep in between); bring it to frame size with
    // PersonMaskRefiner. Matting: the network's own soft alpha, unchanged. On failure
    // returns false with `err` set; `out` is then unspecified and must not be used (show
    // the frame unchanged, or only the new background if the room must stay private).
    [[nodiscard]] bool segment(const uint8_t* rgb, int width, int height, PersonMask& out, std::string& err);

    // Temporal smoothing of the probability (on by default): an exponential moving
    // average whose weight for the new frame grows with the size of the change, so that
    // real movement is followed at once and flicker of a few percent is damped. History
    // restarts by itself after reset_history(), a change of frame size, a failed frame or
    // a pause longer than kPauseReset. Turning it off also drops the history.
    void set_temporal_smoothing(bool enabled);
    bool temporal_smoothing() const { return temporal_; }
    void reset_history();

    bool is_loaded() const { return loaded_; }
    PersonSegKind kind() const { return kind_; }
    int mask_width() const { return kind_ == PersonSegKind::Matting ? kMattingWidth : kModelSize; }
    int mask_height() const { return kind_ == PersonSegKind::Matting ? kMattingHeight : kModelSize; }
    bool uses_vulkan() const { return loaded_ && uses_vulkan_; }
    bool uses_fp16() const { return loaded_ && uses_fp16_; }
    // True once repeated GPU failures moved the network to the CPU (see kMaxFailures).
    bool moved_to_cpu() const { return moved_to_cpu_; }
    const std::string& model_name() const noexcept { return model_name_; }
    const std::string& backend_label() const noexcept { return backend_label_; }

    // For tests: the next `runs` inferences fail, like after a GPU error.
    void fail_next_runs(int runs) { fail_runs_ = runs; }

private:
    void unload();
    bool load_with(const InferenceOptions& options, std::string& err);
    bool run_once(const uint8_t* rgb, int width, int height, PersonMask& out);

    struct Impl;
    std::unique_ptr<Impl> impl_;
    bool loaded_ = false;
    PersonSegKind kind_ = PersonSegKind::PPHumanSeg;
    bool uses_vulkan_ = false;
    bool uses_fp16_ = false;
    bool moved_to_cpu_ = false;
    bool temporal_ = true;
    int failures_ = 0; // in a row
    int fail_runs_ = 0;
    std::string model_name_;
    std::string backend_label_;
};

// How PersonMaskRefiner brings a small mask to frame size. Guided gives the cleaner
// outline where person and background differ in brightness; because it reads the frame,
// some sensor noise comes back into the outline (less with a larger eps). Bilinear is the
// calmest over time and costs a fraction.
enum class MaskUpsample {
    Bilinear, // plain bilinear: a soft ramp about one mask pixel wide, blind to the picture
    Guided,   // fast guided filter on the frame's luma: the outline snaps to edges in the picture
};

struct MaskRefineOptions {
    MaskUpsample mode = MaskUpsample::Guided;
    int threads = 1; // rows are split over the shared parallel_for pool when > 1
    // Guided only. The filter works on a grid of about kGridRows rows; `radius` is the
    // half-size of its window in grid cells (1..16) and `eps` the regulariser for luma in
    // 0..1 (larger = smoother, less snapping; 1e-4..1e-1).
    int radius = 2;
    float eps = 0.01f;
    // Guided only. Results <= tighten become 0 and >= 1 - tighten become 255 (0..0.45),
    // which takes back the widening of the outline that the filter's averaging causes.
    float tighten = 0.25f;
};

// Upsamples a PersonMask to frame size with edges that follow the picture. Holds only
// scratch memory, so one instance per calling thread; any mask and frame size per call.
class PersonMaskRefiner {
public:
    static constexpr int kGridRows = 180; // the guided filter's working grid is about this tall

    // `mask` covers the whole `width` x `height` RGB24 frame `rgb` (the frame it was made
    // from, or one that shows the same picture). `out` becomes a width x height mask.
    // `mask` and `out` must be different objects. Returns false with `err` set, and `out`
    // untouched, on a null frame, bad sizes or an invalid mask.
    [[nodiscard]] bool refine(const PersonMask& mask, const uint8_t* rgb, int width, int height,
                const MaskRefineOptions& options, PersonMask& out, std::string& err);

private:
    struct Grid;

    // The three stages of the guided filter; each reads what the one before left in the
    // scratch planes below.
    void sample_grid(const PersonMask& mask, const uint8_t* rgb, const Grid& grid, int threads);
    void fit_coefficients(const Grid& grid, int radius, float eps);
    void apply_coefficients(const uint8_t* rgb, const Grid& grid, float t_lo, int threads,
                            uint8_t* full) const;

    std::vector<float> luma_, prob_, mean_i_, mean_p_, corr_ii_, corr_ip_, a_, b_, tmp_;
};

} // namespace acam
