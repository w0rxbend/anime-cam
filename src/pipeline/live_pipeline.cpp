#include "pipeline/live_pipeline.hpp"

#include "core/format_utils.hpp"
#include "pipeline/signal_mask.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace acam {

namespace {

using Clock = std::chrono::steady_clock;

// Messages nobody collects are capped, so a caller that never asks cannot make
// the list grow without bound.
constexpr size_t kMaxPendingMessages = 32;
// A warning that repeats on every frame is reported this often at most.
constexpr int64_t kMessageIntervalMs = 5000;
// How long the worker threads wait for a frame before they look at stop_ again.
constexpr int kSlotWaitMs = 100;
// FPS window: at least this long, and closed after kFpsWindowMaxS at the latest.
constexpr double kFpsWindowS = 0.5;
constexpr double kFpsWindowMaxS = 2.0;

int64_t steady_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now().time_since_epoch()).count();
}

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

const char* json_bool(bool value) {
    return value ? "true" : "false";
}

void ema(double& acc, double sample, bool first) {
    constexpr double kAlpha = 0.15;
    acc = first ? sample : acc + kAlpha * (sample - acc);
}

// Public name of a backdrop: never the path of an image file.
std::string backdrop_label(const BackdropSpec& spec) {
    return spec.kind == BackdropKind::Image ? std::string("image") : backdrop_to_string(spec);
}

// The requested settings as the status reports them (everything but the style).
void copy_settings(const RenderSettings& settings, LiveStatus& st) {
    st.stylize = settings.stylize;
    st.strength = settings.strength;
    st.mirror = settings.mirror;
    st.background_stylized = settings.background_stylized;
    st.eyes_only = settings.eyes_only;
    st.backdrop = backdrop_label(settings.backdrop);
    st.beauty = settings.beauty;
    st.beauty_detail = settings.beauty_detail;
}

} // namespace

// Lets the first message through and then one per kMessageIntervalMs.
class LivePipeline::MessageThrottle {
public:
    [[nodiscard]] bool allow() {
        const int64_t now = steady_ms();
        if (has_last_ && now - last_ms_ < kMessageIntervalMs) {
            return false;
        }
        has_last_ = true;
        last_ms_ = now;
        return true;
    }

private:
    int64_t last_ms_ = 0;
    bool has_last_ = false;
};

LivePipeline::LivePipeline(FrameProcessor& processor, StreamServer* server, V4L2Output* loopback,
                           const LiveOptions& options, const RenderSettings& initial)
    : processor_(processor), server_(server), loopback_(loopback), opt_(options), settings_(initial) {
    if (settings_.style == nullptr) {
        settings_.style = processor_.active_style();
    }
    status_.backend = processor_.backend_label();
    status_.style = settings_.style ? std::string(settings_.style->name) : std::string();
    status_.active_style = status_.style;
    copy_settings(settings_, status_);
    if (settings_.backdrop.kind == BackdropKind::Image) {
        image_backdrop_ = settings_.backdrop;
    }
}

std::vector<std::string> backdrop_choices(const FrameProcessor& processor) {
    std::vector<std::string> names;
    if (!processor.backdrop_available()) {
        return names;
    }
    for (const BackdropInfo& info : backdrop_registry()) {
        names.emplace_back(info.name);
    }
    if (processor.has_backdrop_image()) {
        names.emplace_back("image");
    }
    return names;
}

LivePipeline::~LivePipeline() {
    stop();
}

void LivePipeline::start() {
    if (started_) {
        return;
    }
    started_ = true;
    stop_.store(false, std::memory_order_release);
    in_slot_.reopen();
    out_slot_.reopen();
    ScopedStopSignalMask sig_mask;
    vision_thread_ = std::thread([this] {
        block_stop_signals_in_this_thread();
        vision_loop();
    });
    sink_thread_ = std::thread([this] {
        block_stop_signals_in_this_thread();
        sink_loop();
    });
}

void LivePipeline::stop() {
    if (!started_) {
        return;
    }
    stop_.store(true, std::memory_order_release);
    in_slot_.close();
    out_slot_.close();
    if (vision_thread_.joinable()) {
        vision_thread_.join();
    }
    if (sink_thread_.joinable()) {
        sink_thread_.join();
    }
    started_ = false;
}

void LivePipeline::submit(PipelineFrame& frame) {
    in_slot_.publish(frame);
}

bool LivePipeline::has_consumer() const {
    if (opt_.always_process) {
        return true;
    }
    if (loopback_ != nullptr && loopback_->is_open()) {
        return true;
    }
    return server_ != nullptr && server_->wants_video_frame();
}

void LivePipeline::push_message(std::string text) {
    std::lock_guard<std::mutex> lk(messages_mu_);
    if (messages_.size() < kMaxPendingMessages) {
        messages_.push_back(std::move(text));
    }
}

std::vector<std::string> LivePipeline::take_messages() {
    std::lock_guard<std::mutex> lk(messages_mu_);
    std::vector<std::string> out;
    out.swap(messages_);
    return out;
}

// The backdrop a control request names. Returns why it cannot be shown, or an
// empty string when `spec` is good to use.
std::string LivePipeline::resolve_backdrop(const std::string& name, BackdropSpec& spec) const {
    std::string err;
    if (name == "image") {
        if (image_backdrop_.kind == BackdropKind::Image && processor_.has_backdrop_image()) {
            spec = image_backdrop_;
        } else {
            err = "no image backdrop was given on the command line (--backdrop <file.jpg>)";
        }
    } else if (parse_backdrop(name, spec, err) && spec.kind == BackdropKind::Image) {
        err = "image files can only be set with --backdrop on the command line";
    }
    if (err.empty() && spec.kind != BackdropKind::None && !processor_.backdrop_available()) {
        err = "no virtual background in this run: " + processor_.backdrop_unavailable_reason();
    }
    return err;
}

void LivePipeline::apply_control(const ControlRequest& request) {
    // One note per ignored value; every other value of the request still applies.
    // `shown` is what telemetry publishes instead of a note that names a local
    // path (missing model files): such details stay on the terminal.
    std::vector<std::string> notes;
    std::string latest_shown;
    const auto reject = [&](std::string note, std::string shown = {}) {
        latest_shown = shown.empty() ? note : std::move(shown);
        notes.push_back(std::move(note));
    };
    {
        std::lock_guard<std::mutex> lk(settings_mu_);
        if (request.style) {
            if (const StyleInfo* style = find_style(*request.style)) {
                if (style == settings_.style || processor_.store().style_available(*style)) {
                    settings_.style = style;
                } else {
                    reject("ignored style request: " + processor_.store().style_missing_error(*style),
                           "ignored style '" + *request.style + "': its model files are not installed");
                }
            } else {
                reject("ignored unknown style '" + *request.style + "' (available: " + style_names_csv() + ")");
            }
        }
        if (request.stylize) {
            settings_.stylize = *request.stylize;
        }
        if (request.strength) {
            settings_.strength = clamp_finite(*request.strength, 0.0f, 1.0f, settings_.strength);
        }
        if (request.mirror) {
            settings_.mirror = *request.mirror;
        }
        if (request.background) {
            if (is_valid_background(*request.background)) {
                settings_.background_stylized = (*request.background == kBackgroundStylized);
            } else {
                reject("ignored unknown background '" + *request.background + "' (stylized or original)");
            }
        }
        if (request.region) {
            if (is_valid_region(*request.region)) {
                settings_.eyes_only = (*request.region == kRegionEyes);
            } else {
                reject("ignored unknown region '" + *request.region + "' (face or eyes)");
            }
        }
        if (request.backdrop) {
            BackdropSpec spec;
            const std::string backdrop_err = resolve_backdrop(*request.backdrop, spec);
            if (backdrop_err.empty()) {
                settings_.backdrop = spec;
            } else if (processor_.backdrop_available()) {
                reject("ignored backdrop request: " + backdrop_err);
            } else {
                reject("ignored backdrop request: " + backdrop_err,
                       "ignored backdrop request: no virtual background in this run");
            }
        }
        if (request.beauty) {
            settings_.beauty = clamp_finite(*request.beauty, 0.0f, 1.0f, settings_.beauty);
        }
        if (request.beauty_detail) {
            settings_.beauty_detail = clamp_finite(*request.beauty_detail, 0.0f, 1.0f, settings_.beauty_detail);
        }
        if (!notes.empty()) {
            rejected_ += notes.size();
            rejected_note_ = std::move(latest_shown);
        }
    }
    for (std::string& note : notes) {
        push_message(std::move(note));
    }
}

LiveStatus LivePipeline::status() const {
    RenderSettings settings;
    {
        std::lock_guard<std::mutex> lk(settings_mu_);
        settings = settings_;
    }
    uint64_t rejected = 0;
    std::string rejected_note;
    {
        std::lock_guard<std::mutex> lk(settings_mu_);
        rejected = rejected_;
        rejected_note = rejected_note_;
    }
    LiveStatus st;
    {
        std::lock_guard<std::mutex> lk(status_mu_);
        st = status_;
        if (st.stylized_frames > 0) {
            const double n = static_cast<double>(st.stylized_frames);
            st.avg_total_ms = sum_total_ms_ / n;
            st.avg_detect_ms = sum_detect_ms_ / n;
            st.avg_bg_ms = sum_bg_ms_ / n;
            st.avg_head_ms = sum_head_ms_ / n;
            st.avg_composite_ms = sum_composite_ms_ / n;
            st.avg_seg_ms = sum_seg_ms_ / n;
            st.avg_pre_ms = sum_pre_ms_ / n;
        }
    }
    st.style = settings.style ? std::string(settings.style->name) : st.active_style;
    copy_settings(settings, st);
    if (settings.backdrop.kind == BackdropKind::None) {
        st.backdrop_only = false;
    }
    st.loading = st.style != st.active_style;
    st.dropped = in_slot_.dropped_count();
    st.rejected = rejected;
    st.rejected_note = std::move(rejected_note);
    return st;
}

std::string LivePipeline::telemetry_json(double capture_fps) const {
    const LiveStatus st = status();
    auto os = make_json_stream(2);
    os << "{\"fps\":" << sanitize_finite(static_cast<float>(st.fps))
       << ",\"stylize_ms\":" << sanitize_finite(static_cast<float>(st.stylize_ms))
       << ",\"face\":" << json_bool(st.faces > 0)
       << ",\"faces\":" << st.faces
       << ",\"style\":";
    write_json_string(os, st.style);
    os << ",\"active_style\":";
    write_json_string(os, st.active_style);
    os << ",\"loading\":" << json_bool(st.loading) << ",\"backend\":";
    write_json_string(os, st.backend);
    os << ",\"stylize\":" << json_bool(st.stylize)
       << ",\"strength\":" << sanitize_finite(st.strength)
       << ",\"mirror\":" << json_bool(st.mirror)
       << ",\"background\":";
    write_json_string(os, st.background_stylized ? kBackgroundStylized : kBackgroundOriginal);
    os << ",\"region\":";
    write_json_string(os, st.eyes_only ? kRegionEyes : kRegionFace);
    os << ",\"backdrop\":";
    write_json_string(os, st.backdrop);
    os << ",\"backdrop_only\":" << json_bool(st.backdrop_only)
       << ",\"beauty\":" << sanitize_finite(st.beauty)
       << ",\"beauty_detail\":" << sanitize_finite(st.beauty_detail)
       << ",\"seg_ms\":" << sanitize_finite(static_cast<float>(st.seg_ms))
       << ",\"pre_ms\":" << sanitize_finite(static_cast<float>(st.pre_ms));
    os << ",\"detect_ms\":" << sanitize_finite(static_cast<float>(st.detect_ms))
       << ",\"bg_ms\":" << sanitize_finite(static_cast<float>(st.bg_ms))
       << ",\"head_ms\":" << sanitize_finite(static_cast<float>(st.head_ms))
       << ",\"composite_ms\":" << sanitize_finite(static_cast<float>(st.composite_ms))
       << ",\"encode_ms\":" << sanitize_finite(static_cast<float>(st.encode_ms))
       << ",\"capture_fps\":" << sanitize_finite(static_cast<float>(capture_fps))
       << ",\"idle\":" << json_bool(st.idle)
       << ",\"frames\":" << st.frames
       << ",\"dropped\":" << st.dropped
       << ",\"rejected\":" << st.rejected << ",\"rejected_note\":";
    write_json_string(os, st.rejected_note);
    os << "}";
    return os.str();
}

// Vision thread: hands on what the processor reported while it rendered the
// last frame.
void LivePipeline::relay_processor_messages(MessageThrottle& warning_throttle) {
    std::string failed_style;
    std::string style_err;
    if (processor_.take_style_error(failed_style, style_err)) {
        // Fall back to the style that is still loaded.
        std::lock_guard<std::mutex> lk(settings_mu_);
        if (settings_.style != nullptr && settings_.style->name == failed_style) {
            settings_.style = processor_.active_style();
        }
        push_message("could not switch style: " + style_err);
    }
    std::string warning = processor_.take_runtime_warning();
    if (!warning.empty() && warning_throttle.allow()) {
        push_message(std::move(warning));
    }
    std::string notice = processor_.take_recovery_notice();
    if (!notice.empty()) {
        push_message(std::move(notice));
    }
}

// Vision thread: folds one processed frame into status_ and the run averages.
// `first_sample` restarts the smoothed timings after frames without any work.
void LivePipeline::record_frame(const FrameStats& fs, uint64_t processed, bool& first_sample,
                                uint64_t& backend_epoch) {
    const StyleInfo* active_style = processor_.active_style();
    std::lock_guard<std::mutex> lk(status_mu_);
    status_.frames = processed;
    status_.faces = std::max(fs.faces, fs.smoothed);
    status_.backdrop_only = fs.backdrop_only;
    status_.idle = false;
    if (active_style != nullptr && status_.active_style != active_style->name) {
        status_.active_style = std::string(active_style->name);
    }
    if (backend_epoch != processor_.backend_epoch()) {
        backend_epoch = processor_.backend_epoch();
        status_.backend = processor_.backend_label();
    }
    if (fs.stylized || fs.pre_applied) {
        ema(status_.seg_ms, fs.seg_ms, first_sample);
        ema(status_.pre_ms, fs.pre_ms, first_sample);
        sum_seg_ms_ += fs.seg_ms;
        sum_pre_ms_ += fs.pre_ms;
        ema(status_.stylize_ms, fs.total_ms, first_sample);
        ema(status_.detect_ms, fs.detect_ms, first_sample);
        ema(status_.bg_ms, fs.bg_ms, first_sample);
        ema(status_.head_ms, fs.head_ms, first_sample);
        ema(status_.composite_ms, fs.composite_ms, first_sample);
        first_sample = false;
        ++status_.stylized_frames;
        sum_total_ms_ += fs.total_ms;
        sum_detect_ms_ += fs.detect_ms;
        sum_bg_ms_ += fs.bg_ms;
        sum_head_ms_ += fs.head_ms;
        sum_composite_ms_ += fs.composite_ms;
    } else {
        status_.stylize_ms = 0.0;
        status_.detect_ms = status_.bg_ms = status_.head_ms = status_.composite_ms = 0.0;
        status_.seg_ms = status_.pre_ms = 0.0;
        first_sample = true;
    }
}

void LivePipeline::vision_loop() {
    PipelineFrame frame;
    FrameRGB out;
    FrameStats fs;
    uint64_t processed = 0;
    uint64_t window_frames = 0;
    auto window_start = Clock::now();
    bool first_sample = true;
    MessageThrottle warning_throttle;

    uint64_t backend_epoch = processor_.backend_epoch();

    while (!stop_.load(std::memory_order_acquire)) {
        const bool got = in_slot_.wait_take(frame, kSlotWaitMs);
        const bool active = has_consumer() && !finished_.load(std::memory_order_acquire);

        if (got && active) {
            // A frame that was started for an HTTP consumer is encoded even when
            // that consumer is gone by the time it is ready (a /snapshot.jpg
            // waiter that timed out): the next request then finds it cached.
            const bool for_http = server_ != nullptr && server_->wants_video_frame();
            RenderSettings settings;
            {
                std::lock_guard<std::mutex> lk(settings_mu_);
                settings = settings_;
            }
            processor_.process(frame.rgb, frame.t_ms, settings, out, fs);
            if (stop_.load(std::memory_order_acquire)) {
                break;
            }
            if (for_http) {
                encode_owed_.store(true, std::memory_order_release);
            }
            out_slot_.publish(out);
            ++processed;
            ++window_frames;

            relay_processor_messages(warning_throttle);
            record_frame(fs, processed, first_sample, backend_epoch);
            if (opt_.max_frames > 0 && processed >= opt_.max_frames) {
                finished_.store(true, std::memory_order_release);
            }
        }

        const auto now = Clock::now();
        const double dt = std::chrono::duration<double>(now - window_start).count();
        std::lock_guard<std::mutex> lk(status_mu_);
        // Idle means "no consumer", not "no frame lately": a slow source or
        // backend delivers frames more than a window apart while being watched.
        status_.idle = !active;
        if (!active) {
            status_.faces = 0;
        }
        // Close the window on two frames at the earliest (or after 2 s), so a
        // source slower than the window does not read as 0 FPS in between.
        if (dt >= kFpsWindowS && (window_frames >= 2 || !active || dt >= kFpsWindowMaxS)) {
            status_.fps = static_cast<double>(window_frames) / dt;
            window_frames = 0;
            window_start = now;
        }
    }
}

void LivePipeline::sink_loop() {
    JpegEncoder encoder;
    FrameRGB frame;
    std::vector<uint8_t> jpeg;
    bool first_encode = true;
    MessageThrottle error_throttle;
    const auto report = [&](std::string text) {
        if (error_throttle.allow()) {
            push_message(std::move(text));
        }
    };

    while (!stop_.load(std::memory_order_acquire)) {
        if (!out_slot_.wait_take(frame, kSlotWaitMs)) {
            continue;
        }
        if (frame.width <= 0 || frame.height <= 0) {
            continue;
        }
        const bool owed = encode_owed_.exchange(false, std::memory_order_acq_rel);
        if (server_ != nullptr && (owed || server_->wants_video_frame())) {
            const auto t0 = Clock::now();
            std::string err;
            if (encoder.encode_rgb(frame.data.data(), frame.width, frame.height, opt_.jpeg_quality, jpeg,
                                   err, JpegSubsampling::S444)) {
                server_->publish_video(std::move(jpeg));
                jpeg = std::vector<uint8_t>();
                const double ms = ms_since(t0);
                std::lock_guard<std::mutex> lk(status_mu_);
                ema(status_.encode_ms, ms, first_encode);
                first_encode = false;
            } else {
                report("JPEG encode failed: " + err);
            }
        }
        if (loopback_ != nullptr && loopback_->is_open()) {
            if (frame.width != loopback_->width() || frame.height != loopback_->height()) {
                report("loopback " + loopback_->path() + " was opened for " +
                       std::to_string(loopback_->width()) + "x" + std::to_string(loopback_->height()) +
                       " but frames are now " + std::to_string(frame.width) + "x" +
                       std::to_string(frame.height) + "; not writing");
            } else {
                std::string err;
                if (!loopback_->write_rgb(frame.data.data(), frame.width, frame.height, err)) {
                    report("loopback write failed: " + err);
                }
            }
        }
    }
}

} // namespace acam
