#pragma once

// The per-frame work of anime-cam, independent of where frames come from and
// where they go:
//
//   mirror -> SCRFD face detection (every n-th frame) -> FaceTracker smoothing
//          -> pre-style stage (optional, see below)
//          -> background: the style's background model on a downscaled copy, upscaled
//             back (on a helper thread, in parallel with the face path)
//          -> per face: aligned crop -> head style model -> masked paste-back
//          -> strength blend with the original
//
// Eyes-only region (RenderSettings::eyes_only): the head model still runs on the
// aligned crop, but only two feathered eye patches of it - colour-matched per
// eye against the original crop - are pasted into the UNSTYLIZED camera frame;
// the background model is not run at all.
//
// Pre-style stage (RenderSettings::backdrop / beauty), applied to the camera
// frame before any style network sees it:
//   person mask (PersonSegmenter, on a helper thread while the face detector
//   runs) -> the person composited over the chosen backdrop -> skin smoothing on
//   the tracked faces.
// Everything after it - the head crop, the background model, the eyes-only base and the strength blend - works on that frame, and so does
// passthrough (stylize off), which then is a plain virtual background. Once a
// backdrop is requested the real room is never shown: when the mask cannot be
// computed the frame is the backdrop alone (FrameStats::backdrop_only).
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
#include "features/backdrop.hpp"
#include "features/eye_region.hpp"
#include "features/face_align.hpp"
#include "features/face_tracker.hpp"
#include "features/image_ops.hpp"
#include "features/skin_smooth.hpp"
#include "features/style_registry.hpp"
#include "pipeline/model_store.hpp"
#include "vision/face_detector.hpp"
#include "vision/person_segmenter.hpp"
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
    int bg_every = 1;
    int threads = 4;      // threads for resize / warp / composite
    bool one_shot = false; // --image: no fades, no helper threads, style fixed at load()
    // Person mask for the virtual background. "auto" picks matting_large on the
    // GPU and pphumanseg on the CPU (whichever of the two is available).
    std::string matting_model = "auto";
    bool load_segmenter = true;      // false: no backdrop will ever be requested (one-shot without one)
    bool backdrop_required = false;  // a backdrop is on from the start: load() fails without a segmenter
    double backdrop_time = 0.0;      // one-shot: the time animated backdrops are drawn at, seconds
    // Test seam: when set and it returns true, the next network run fails. Called
    // from the processing thread and the background helper thread.
    std::function<bool()> inference_fault{};
    // Same for the person segmenter (processing thread or helper thread).
    std::function<bool()> segmenter_fault{};
};

struct RenderSettings {
    const StyleInfo* style = nullptr; // nullptr = keep the active style
    bool stylize = true;
    float strength = 1.0f;
    bool mirror = false;
    bool background_stylized = true;
    bool eyes_only = false; // region "eyes"
    // Pre-style stage. Both also work with stylize = false.
    BackdropSpec backdrop{};      // kind None = keep the real background
    float beauty = 0.0f;          // skin smoothing strength 0..1; 0 = off
    float beauty_detail = 0.35f;  // 0..1 share of the finest skin texture that is kept
};

struct FrameStats {
    double detect_ms = 0.0;
    double bg_ms = 0.0;
    double head_ms = 0.0;
    double composite_ms = 0.0;
    double seg_ms = 0.0;             // person mask: network + upsampling
    double pre_ms = 0.0;             // backdrop render + composite, skin smoothing
    double total_ms = 0.0;
    int faces = 0;                   // stylized faces composited into this frame
    int smoothed = 0;                // faces the skin smoothing was applied to
    bool pre_applied = false;        // the pre-style stage changed the frame
    bool backdrop = false;           // a backdrop is behind the person
    bool backdrop_only = false;      // no usable person mask: the frame is the backdrop alone
    bool stylized = false;           // false = passthrough frame, or a network failed
    bool background_stylized = false;
    bool eyes_only = false;          // the faces were composited as eye patches only
};

class FrameProcessor {
public:
    FrameProcessor(const ModelStore& store, const ProcessorOptions& options);
    ~FrameProcessor();

    FrameProcessor(const FrameProcessor&) = delete;
    FrameProcessor& operator=(const FrameProcessor&) = delete;

    // Load the face detector and the first style synchronously. `want_background`
    // = false skips the background network (one-shot mode with --background
    // original or --region eyes).
    // frame_w / frame_h are only used to warm the background network up at the
    // right size (0 = unknown).
    [[nodiscard]] bool load(const StyleInfo& style, bool want_background, int frame_w, int frame_h,
                            std::string& err);
    // Only what the pre-style stage needs (face detector, person segmenter): for
    // one-shot runs without a style. load() includes it.
    [[nodiscard]] bool load_base(std::string& err);

    // True when a backdrop can be composited (the person segmenter was loaded).
    // Fixed by load() / load_base(), so any thread may ask while process() runs
    // (the segmenter itself is reloaded on the helper thread when it moves to the CPU).
    bool backdrop_available() const { return backdrop_ready_; }
    const std::string& backdrop_unavailable_reason() const { return segmenter_err_; }
    std::string segmenter_label() const;
    // Pixels for BackdropKind::Image (copied). Call before process() starts.
    [[nodiscard]] bool set_backdrop_image(const FrameRGB& image);
    bool has_backdrop_image() const { return painter_.has_image(); }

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
    [[nodiscard]] bool take_style_error(std::string& style, std::string& err);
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
        Stylizer head;                // decides the backend label
        std::unique_ptr<Stylizer> bg; // only when the style has a background model and it is wanted
        std::vector<uint8_t> mask;    // crop.size * crop.size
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

        // Skin smoothing (pre-style stage).
        SkinSmoother skin;
        uint64_t skin_track_id = 0;
    };

    class Worker;

    // What the recovery from repeated inference failures has tried so far.
    enum class RecoverStage { None, Reloaded, ReloadedOnCpu };

    [[nodiscard]] std::unique_ptr<StyleNets> build_style(const StyleInfo& style, bool want_background,
                                                         int bg_w, int bg_h, std::string& err) const;
    [[nodiscard]] bool build_face_mask(const StyleInfo& style, int size, std::vector<uint8_t>& mask,
                                       std::string& err) const;
    void install_nets(std::unique_ptr<StyleNets> nets);
    void request_style(const StyleInfo& style, bool recovery);
    void poll_loader(const StyleInfo* requested);
    [[nodiscard]] bool run_net(const Stylizer& net, const uint8_t* rgb, int width, int height,
                               std::vector<uint8_t>& out, std::string& err) const;
    void note_inference_result(bool failed);
    std::string backend_name() const;
    void background_dims(int frame_w, int frame_h, int& bg_w, int& bg_h) const;
    void prepare_background_job(const FrameRGB& in, FrameRGB& out, bool resumed, bool mirror_changed);
    void run_background();
    bool post_or_run(void (FrameProcessor::*job)());
    [[nodiscard]] bool stylize_faces(const FrameRGB& in, bool eyes, bool eyes_changed, bool faces_hidden,
                                     bool detect_now, int64_t now_ms, FrameStats& stats);
    void composite_faces(const FrameRGB& in, FrameRGB& out, bool eyes, bool bg_done, float strength,
                         FrameStats& stats);
    [[nodiscard]] bool load_person_segmenter(std::string& err);
    void run_segmentation();
    void apply_backdrop(FrameRGB& in, int64_t now_ms, bool seg_posted, FrameStats& stats);
    void smooth_faces(FrameRGB& in, const RenderSettings& settings, float beauty, FrameStats& stats);
    const FaceObservation* observation_of(const TrackedFace& face) const;
    void prepare_eye_patches(Track& t, bool detected_now, int64_t now_ms);
    static void reset_eyes(Track& t);
    void track_faces(const FrameRGB& in, int64_t now_ms, bool detect_now, bool instant);
    void update_tracks_from_observations(int w, int h, int64_t now_ms);
    FaceTrackerConfig tracker_config(bool instant) const;
    void set_warning(const std::string& text);

    const ModelStore& store_;
    ProcessorOptions opt_;

    FaceDetector detector_;

    // Pre-style stage.
    PersonSegmenter segmenter_;
    std::string segmenter_err_;     // why segmenter_ is not loaded
    bool backdrop_ready_ = false;   // segmenter_ was loaded by load_base()
    bool segmenter_cpu_noted_ = false;
    PersonMaskRefiner refiner_;
    PersonMask seg_mask_;           // network resolution
    PersonMask seg_full_;           // frame resolution (PP-HumanSeg only)
    BackdropPainter painter_;
    bool painter_synced_ = false;
    BackdropSpec last_backdrop_{};  // of the previous processed frame
    std::vector<uint8_t> backdrop_buf_;
    // Segmentation job state (written by process(), read by run_segmentation()).
    const uint8_t* seg_src_ = nullptr;
    int seg_w_ = 0;
    int seg_h_ = 0;
    bool seg_ok_ = false;
    bool seg_use_full_ = false;
    double seg_job_ms_ = 0.0;
    std::string seg_err_;
    std::unique_ptr<StyleNets> nets_;
    std::vector<Track> tracks_;
    std::vector<FaceObservation> observations_;

    // Asynchronous style loading. No mutex: loaded_ and loaded_err_ belong to
    // the loader thread from request_style() until poll_loader() has joined it
    // (loader_done_ only says that the join will not block), and nothing the
    // loader reads (store_, opt_, want_background_) is written while it runs.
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
    RecoverStage recover_stage_ = RecoverStage::None;
    bool degraded_ = false;   // fail_streak_ reached the limit and no frame succeeded since
    uint64_t backend_epoch_ = 0;

    // Background job state (written by process(), read by run_background()).
    // worker_ runs one job at a time and process() does not touch the state of
    // a posted job before worker_->wait() returned, so none of it is locked.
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
    bool restart_tracking_ = false; // frames went by without the face path (nothing needed tracking)
    bool force_detect_ = true;
    std::string warning_;
    std::string notice_;
};

} // namespace acam
