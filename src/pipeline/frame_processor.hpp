#pragma once

// The per-frame work of anime-cam, independent of where frames come from and
// where they go:
//
//   mirror -> SCRFD face detection (every n-th frame) -> FaceTracker smoothing
//          -> background: full-frame style model on a downscaled copy, upscaled
//             back (on a helper thread, in parallel with the face path)
//          -> per face: aligned crop -> head style model -> masked paste-back
//          -> strength blend with the original
//
// Eyes-only region (RenderSettings::eyes_only): the head model still runs on the
// aligned crop, but only two feathered eye patches of it - colour-matched per
// eye against the original crop - are pasted into the UNSTYLIZED camera frame;
// the background model is not run at all.
//
// Full-frame styles (StyleInfo::Kind::FullFrame, e.g. "ghibli") have no head
// model: the frame is scaled down, redrawn by the style's one network and scaled
// back. No detection, no tracking, no compositing; the background and region
// settings do not apply.
//
// Style switches are glitch-free: the requested style's networks are loaded and
// warmed up on a loader thread while the current style keeps rendering, then
// swapped in between two frames. Only the active style's networks stay loaded.
// A load that was superseded before it finished is dropped without being shown.
//
// A network that fails on three frames in a row is reloaded the
// same way; if it then keeps failing on Vulkan the style is reloaded on the CPU.
// Until a frame succeeds again backend_label() says so and FrameStats::stylized
// is false.
//
// Thread-safety: one thread calls load() and then process(); nothing else.

#include "capture/v4l2_camera.hpp"
#include "features/eye_region.hpp"
#include "features/face_align.hpp"
#include "features/face_tracker.hpp"
#include "features/image_ops.hpp"
#include "features/style_registry.hpp"
#include "pipeline/model_store.hpp"
#include "vision/face_detector.hpp"
#include "vision/stylizer.hpp"
#include "vision/types.hpp"

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace acam {

struct ProcessorOptions {
    InferenceOptions stylizer{};  // --cpu / --gpu / --fp32 / --threads
    InferenceOptions detector{};  // CPU with a couple of threads unless --detect-gpu
    FaceModelKind face_model = FaceModelKind::Scrfd2_5gKps;
    int face_size = 320;
    float face_conf = 0.5f;
    int detect_every = 1;
    float smoothing = 1.0f;
    int max_faces = 1;
    int style_size = 0;   // 0 = the style's own crop size
    int bg_width = 640;
    bool bg_width_explicit = false; // false: a style's own default_bg_width wins over bg_width
    int bg_every = 1;
    int threads = 4;      // threads for resize / warp / composite
    bool one_shot = false; // --image: no fades, no helper threads, style fixed at load()
    // Test seam: when set and it returns true, the next network run fails. Called
    // from the processing thread and the background helper thread.
    std::function<bool()> inference_fault{};
};

struct RenderSettings {
    const StyleInfo* style = nullptr; // nullptr = keep the active style
    bool stylize = true;
    float strength = 1.0f;
    bool mirror = false;
    bool background_stylized = true;
    bool eyes_only = false; // region "eyes"; ignored by full-frame styles
};

struct FrameStats {
    double detect_ms = 0.0;
    double bg_ms = 0.0;
    double head_ms = 0.0;
    double composite_ms = 0.0;
    double total_ms = 0.0;
    int faces = 0;                   // stylized faces composited into this frame
    bool stylized = false;           // false = passthrough frame, or a network failed
    bool background_stylized = false;
    bool eyes_only = false;          // the faces were composited as eye patches only
    bool full_frame = false;         // rendered by a full-frame style (no face path)
};

class FrameProcessor {
public:
    FrameProcessor(const ModelStore& store, const ProcessorOptions& options);
    ~FrameProcessor();

    FrameProcessor(const FrameProcessor&) = delete;
    FrameProcessor& operator=(const FrameProcessor&) = delete;

    // Load the face detector and the first style synchronously. `want_background`
    // = false skips the background network (one-shot mode with --background
    // original or --region eyes); full-frame styles load theirs regardless. frame_w / frame_h are only used to warm the background network
    // up at the right size (0 = unknown).
    bool load(const StyleInfo& style, bool want_background, int frame_w, int frame_h, std::string& err);

    // Process one frame. `in` is consumed (mirrored in place, or swapped into
    // `out` for passthrough); `out` receives an RGB24 frame of the same size.
    // `now_ms` is the capture time on any monotonic clock, in real milliseconds
    // (the time process() itself takes is added to it to tell a pause from a
    // slow frame). Never fails: when a network errors out the affected part of
    // the frame stays original.
    void process(FrameRGB& in, int64_t now_ms, const RenderSettings& settings, FrameRGB& out,
                 FrameStats& stats);

    const StyleInfo* active_style() const { return nets_ ? nets_->info : nullptr; }
    const ModelStore& store() const { return store_; }
    bool style_loading() const { return loader_.joinable(); }
    // True (once) when an asynchronous style load failed; `style` names the
    // style that could not be loaded.
    bool take_style_error(std::string& style, std::string& err);
    // Most recent inference failure (empty when none); cleared by the call.
    std::string take_runtime_warning();
    // What the recovery from repeated inference failures just did (empty when
    // nothing); cleared by the call. Rare, so callers need not rate-limit it.
    std::string take_recovery_notice();

    bool uses_vulkan() const;
    std::string backend_label() const;  // short, e.g. "Vulkan fp16 (AMD Radeon RX 580 Series)"
    // Changes whenever backend_label() may have changed (networks swapped,
    // inference started or stopped failing).
    uint64_t backend_epoch() const { return backend_epoch_; }
    std::string detector_label() const;
    std::string stylizer_label() const; // full labels of the loaded style networks

private:
    struct StyleNets {
        const StyleInfo* info = nullptr;
        CropSpec crop{};
        BorderMode border = BorderMode::Constant;
        Stylizer head;                // not loaded for full-frame styles
        std::unique_ptr<Stylizer> bg; // always set for full-frame styles
        std::vector<uint8_t> mask;    // crop.size * crop.size (empty for full-frame styles)

        // The network that decides the backend label.
        const Stylizer& primary() const { return (info->full_frame() && bg) ? *bg : head; }
    };

    struct Track {
        FaceTracker tracker;
        TrackedFace last{};
        std::vector<uint8_t> crop;     // aligned input crop
        std::vector<uint8_t> stylized; // head network output
        bool ready = false;            // `stylized` is valid for this frame

        // Eyes-only region.
        EyeColorMatcher eye_matcher;
        EyeWeightSmoother eye_fader;
        EyePoints eye_points{};
        EyeMasks eye_masks;
        EyeWeights eye_weights{};
        bool has_eye_points = false;
        uint64_t eye_track_id = 0;
        std::vector<uint8_t> eye_alpha; // combined mask handed to composite_face
    };

    class Worker;

    std::unique_ptr<StyleNets> build_style(const StyleInfo& style, bool want_background,
                                           int bg_w, int bg_h, std::string& err) const;
    void request_style(const StyleInfo& style, bool recovery);
    void poll_loader(const StyleInfo* requested);
    bool run_net(const Stylizer& net, const uint8_t* rgb, int width, int height, std::vector<uint8_t>& out,
                 std::string& err) const;
    void note_inference_result(bool failed);
    std::string backend_name() const;
    void background_dims(const StyleInfo& style, int frame_w, int frame_h, int& bg_w, int& bg_h) const;
    void run_background();
    void process_full_frame(FrameRGB& in, const RenderSettings& settings, float strength, bool resumed,
                            bool mirror_changed, FrameRGB& out, FrameStats& stats, bool& failed);
    const FaceObservation* observation_of(const TrackedFace& face) const;
    void prepare_eye_patches(Track& t, bool detected_now, int64_t now_ms);
    static void reset_eyes(Track& t);
    void track_faces(const FrameRGB& in, int64_t now_ms, bool detect_now, bool instant);
    FaceTrackerConfig tracker_config(bool instant) const;
    void set_warning(const std::string& text);

    const ModelStore& store_;
    ProcessorOptions opt_;

    FaceDetector detector_;
    std::unique_ptr<StyleNets> nets_;
    std::vector<Track> tracks_;
    std::vector<FaceObservation> observations_;

    // Asynchronous style loading.
    std::thread loader_;
    std::atomic<bool> loader_done_{false};
    std::unique_ptr<StyleNets> loaded_;
    std::string loaded_err_;
    const StyleInfo* loading_style_ = nullptr;
    bool recovering_ = false;                   // the running load re-loads the active style
    const StyleInfo* failed_style_ = nullptr;   // last failed switch; not retried until the request changes
    bool has_style_error_ = false;
    std::string style_error_name_;
    std::string style_error_;
    bool want_background_ = true;

    // Recovery from networks that fail at run time.
    int fail_streak_ = 0;     // consecutive stylized frames with a failed network
    int recover_stage_ = 0;   // 0 = nothing tried, 1 = reloaded, 2 = reloaded on the CPU
    bool degraded_ = false;   // fail_streak_ reached the limit and no frame succeeded since
    uint64_t backend_epoch_ = 0;

    // Background job state (written by process(), read by run_background()).
    std::unique_ptr<Worker> worker_;
    const uint8_t* bg_src_ = nullptr;
    uint8_t* bg_dst_ = nullptr;
    int bg_frame_w_ = 0;
    int bg_frame_h_ = 0;
    int bg_w_ = 0;
    int bg_h_ = 0;
    bool bg_infer_ = true;
    bool bg_ok_ = false;
    double bg_job_ms_ = 0.0;
    std::string bg_err_;
    std::vector<uint8_t> bg_in_;
    std::vector<uint8_t> bg_out_;
    bool bg_cache_valid_ = false;
    int bg_cache_w_ = 0;
    int bg_cache_h_ = 0;

    uint64_t frame_index_ = 0;
    bool has_last_ = false;
    int64_t last_ms_ = 0;      // capture time of the previous stylized frame
    int64_t last_done_ms_ = 0; // ... plus the time it took to process
    int last_w_ = 0;
    int last_h_ = 0;
    bool last_mirror_ = false;
    bool last_eyes_ = false;
    bool restart_tracking_ = false; // frames went by without the face path (full-frame style)
    bool force_detect_ = true;
    std::string warning_;
    std::string notice_;
};

} // namespace acam
