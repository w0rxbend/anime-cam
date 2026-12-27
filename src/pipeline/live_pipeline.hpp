#pragma once

// Live threads around a FrameProcessor:
//
//   capture (caller) --LatestSlot--> VISION thread --LatestSlot--> SINK thread
//
// The caller publishes camera frames with submit(); the vision thread runs the
// FrameProcessor on the freshest one; the sink thread JPEG-encodes for the HTTP
// server (only while somebody wants a frame) and feeds the v4l2loopback output.
// Nothing ever queues: a slow stage simply skips frames.
//
// Output gating: while there is no consumer at all (no MJPEG viewer, no pending
// snapshot, no loopback) frames are dropped before any inference happens.

#include "capture/jpeg_encoder.hpp"
#include "capture/v4l2_camera.hpp"
#include "capture/v4l2_output.hpp"
#include "core/latest_slot.hpp"
#include "pipeline/frame_processor.hpp"
#include "server/stream_server.hpp"

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace acam {

struct PipelineFrame {
    FrameRGB rgb;
    int64_t t_ms = 0; // capture time, steady clock

    friend void swap(PipelineFrame& a, PipelineFrame& b) noexcept {
        using std::swap;
        swap(a.rgb, b.rgb);
        swap(a.t_ms, b.t_ms);
    }
};

struct LiveOptions {
    int jpeg_quality = 88;
    uint64_t max_frames = 0;     // stop processing after this many frames (0 = unlimited)
    bool always_process = false; // ignore output gating (benchmarks, --max-frames)
};

struct LiveStatus {
    double fps = 0.0;        // processed (output) frames per second
    double stylize_ms = 0.0; // whole frame, smoothed
    double detect_ms = 0.0;
    double bg_ms = 0.0;
    double head_ms = 0.0;
    double composite_ms = 0.0;
    double seg_ms = 0.0;     // person mask (virtual background)
    double pre_ms = 0.0;     // backdrop composite + skin smoothing
    double encode_ms = 0.0;
    int faces = 0;
    bool idle = true;        // no consumer (viewer, snapshot, loopback): nothing is being processed
    bool loading = false;    // a style switch is in progress
    std::string style;        // requested style
    std::string active_style; // style currently rendered
    std::string backend;
    bool stylize = true;
    float strength = 1.0f;
    bool mirror = false;
    bool background_stylized = true;
    bool eyes_only = false;  // requested region is "eyes"
    std::string backdrop = "none"; // requested backdrop: registry name, "#rrggbb", "blur:<n>" or "image"
    bool backdrop_only = false;    // no person mask on the last frame: only the backdrop is shown
    float beauty = 0.0f;
    float beauty_detail = 0.35f;
    uint64_t frames = 0;     // processed frames since start
    uint64_t dropped = 0;    // captured frames the vision thread never saw
    uint64_t rejected = 0;   // control values ignored since start (unknown names, missing models, ...)
    std::string rejected_note; // why the latest one was ignored; empty while rejected == 0
    // Averages over every stylized frame since start (for the exit summary).
    double avg_total_ms = 0.0;
    double avg_detect_ms = 0.0;
    double avg_bg_ms = 0.0;
    double avg_head_ms = 0.0;
    double avg_composite_ms = 0.0;
    double avg_seg_ms = 0.0;
    double avg_pre_ms = 0.0;
    uint64_t stylized_frames = 0; // frames with a style or the pre-style stage applied
};

// Backdrop names POST /api/control accepts with this processor: the registry
// names, plus "image" when a picture was given on the command line. Empty when
// no person segmenter is loaded.
std::vector<std::string> backdrop_choices(const FrameProcessor& processor);

class LivePipeline {
public:
    // `server` and `loopback` may be null; both must outlive the pipeline.
    LivePipeline(FrameProcessor& processor, StreamServer* server, V4L2Output* loopback,
                 const LiveOptions& options, const RenderSettings& initial);
    ~LivePipeline();

    LivePipeline(const LivePipeline&) = delete;
    LivePipeline& operator=(const LivePipeline&) = delete;

    void start();
    void stop(); // idempotent; joins both threads

    // Hand a captured frame over (swap): `frame` gets an older buffer back.
    void submit(PipelineFrame& frame);

    // Apply a POST /api/control request. Unknown style / background / region /
    // backdrop names, styles whose models are not installed and backdrops that
    // cannot be shown are ignored (the other values of the request still apply)
    // and reported through take_messages() and the "rejected" / "rejected_note"
    // telemetry fields. Image files are never accepted here: "image" only
    // switches back to the picture given on the command line.
    void apply_control(const ControlRequest& request);

    LiveStatus status() const;
    // Single-line telemetry JSON for StreamServer::publish_state().
    std::string telemetry_json(double capture_fps) const;

    // True once --max-frames frames were processed.
    bool finished() const { return finished_.load(std::memory_order_acquire); }

    // Warnings / notices raised by the worker threads, for the caller to print.
    std::vector<std::string> take_messages();

private:
    class MessageThrottle;

    void vision_loop();
    void sink_loop();
    void relay_processor_messages(MessageThrottle& warning_throttle);
    void record_frame(const FrameStats& fs, uint64_t processed, bool& first_sample, uint64_t& backend_epoch);
    bool has_consumer() const;
    void push_message(std::string text);
    std::string resolve_backdrop(const std::string& name, BackdropSpec& spec) const;

    FrameProcessor& processor_;
    StreamServer* server_ = nullptr;
    V4L2Output* loopback_ = nullptr;
    const LiveOptions opt_;
    BackdropSpec image_backdrop_{}; // the --backdrop <file> of this run, if any; fixed by the constructor

    LatestSlot<PipelineFrame> in_slot_;
    LatestSlot<FrameRGB> out_slot_;
    std::thread vision_thread_;
    std::thread sink_thread_;
    std::atomic<bool> stop_{false};
    std::atomic<bool> finished_{false};
    std::atomic<bool> encode_owed_{false}; // vision -> sink: the next frame was produced for an HTTP consumer
    bool started_ = false; // start() / stop() caller only

    // Lock order: settings_mu_ may be held while messages_mu_ is taken (never
    // the other way round); status_mu_ is never held together with another.
    mutable std::mutex settings_mu_; // guards settings_ and the rejection record
    RenderSettings settings_{};
    uint64_t rejected_ = 0;      // control values apply_control() ignored
    std::string rejected_note_;  // the message of the latest one

    mutable std::mutex status_mu_; // guards status_ and the sum_*_ms_ totals
    LiveStatus status_{};
    double sum_total_ms_ = 0.0;
    double sum_detect_ms_ = 0.0;
    double sum_bg_ms_ = 0.0;
    double sum_head_ms_ = 0.0;
    double sum_composite_ms_ = 0.0;
    double sum_seg_ms_ = 0.0;
    double sum_pre_ms_ = 0.0;

    std::mutex messages_mu_; // guards messages_
    std::vector<std::string> messages_;
};

} // namespace acam
